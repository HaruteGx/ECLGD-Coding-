"""Energy-conditioned keyframe planning and differentiable anchored curves."""

import torch
from torch import nn
from torch.nn import functional as F

from config import COORD_SCALE, MD_USE_PBC
from data.energy_keyframes import ENERGY_KEY_QUANTILES, ENERGY_KEY_ROLES, keyframe_time_gap
from utils.md import minimum_image_displacement_batched
from .anchored_bridge import gather_frames
from .temporal_utils import _backbone_frames
from .trajectory_refinement import _to_global, enforce_backbone_nodes, restore_pocket_from_backbone


def target_plan(batch):
    positions = batch["energy_key_positions"]
    return dict(
        key_positions=positions,
        key_mask=batch["energy_key_mask"],
        key_energy_delta=gather_frames(batch["future_energy_delta"], positions),
        key_coords=gather_frames(batch["future_coords"], positions),
        key_bb=gather_frames(batch["future_protein_bb"], positions),
    )


class InterfaceEnergyScorer(nn.Module):
    """Estimate relative MM/GBSA from contacts in each conformation."""

    def __init__(self, width):
        super().__init__()
        self.register_buffer("radial_centers", torch.linspace(2., 8., 7), persistent=False)
        self.pair_score = nn.Sequential(nn.Linear(11, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, coords, batch, boxes, freeze=False):
        source = batch["obs_coords"][:, -1].float()
        source_box = batch.get("source_box") if MD_USE_PBC else None
        boxes = boxes if MD_USE_PBC else None
        atomic_number = batch["node_atomic_numbers"].float() / 53.
        radius = batch["node_vdw_radius_A"].float() / 2.
        curves = []
        for b, trajectory in enumerate(coords.float()):
            active = batch["node_mask"][b].bool()
            ligand = batch["node_is_ligand"][b].bool()
            lig_ids = (active & ligand).nonzero().flatten()
            prot_ids = (active & ~ligand).nonzero().flatten()
            if not lig_ids.numel() or not prot_ids.numel():
                curves.append(trajectory.new_zeros(trajectory.shape[0]))
                continue
            frames = torch.cat((source[b:b + 1], trajectory), dim=0)
            matrices = None if boxes is None or source_box is None else torch.cat((source_box[b:b + 1], boxes[b]))
            chunk_size = max(1, min(16, 262144 // (lig_ids.numel() * prot_ids.numel())))
            energies = []
            for start in range(0, len(frames), chunk_size):
                xyz = frames[start:start + chunk_size]
                box = None if matrices is None else matrices[start:start + chunk_size]
                ligand_xyz = xyz[:, lig_ids, None]
                with torch.no_grad():
                    delta = minimum_image_displacement_batched(ligand_xyz - xyz[:, None, prot_ids], box)
                    near = delta.square().sum(-1).topk(min(8, prot_ids.numel()), largest=False).indices
                    right = prot_ids[near]
                frame_ids = torch.arange(len(xyz), device=xyz.device)[:, None, None]
                delta = minimum_image_displacement_batched(ligand_xyz - xyz[frame_ids, right], box)
                distance = delta.norm(dim=-1) * float(COORD_SCALE)
                radial = torch.exp(-0.5 * (distance[..., None] - self.radial_centers).square())
                left = lig_ids[None, :, None].expand_as(right)
                atoms = torch.stack((atomic_number[b, left], atomic_number[b, right],
                                     radius[b, left], radius[b, right]), dim=-1)
                features = torch.cat((radial, atoms), dim=-1)
                if freeze:
                    first, activation, last = self.pair_score
                    hidden = activation(F.linear(features, first.weight.detach(), first.bias.detach()))
                    pair_energy = F.linear(hidden, last.weight.detach(), last.bias.detach()).squeeze(-1)
                else:
                    pair_energy = self.pair_score(features).squeeze(-1)
                contact = torch.sigmoid(8. - distance)
                energies.append((pair_energy * contact).sum(dim=(-2, -1)).float() / lig_ids.numel() ** 0.5)
            energy = torch.cat(energies)
            curves.append(energy[1:] - energy[0])
        return torch.stack(curves)


def ligand_chirality_loss(coords, batch, boxes, frame_mask=None):
    """Protect source handedness for nonplanar, four-coordinate ligand centers."""
    bonds = batch.get("bond_edge_index")
    if bonds is None or not bonds.numel():
        return coords.new_zeros(())
    atom_count = coords.shape[2]
    source = batch["obs_coords"][:, -1].float()
    terms = []
    for b, trajectory in enumerate(coords.float()):
        offset = b * atom_count
        local = bonds - offset
        directed = local[:, ((local >= 0) & (local < atom_count)).all(dim=0)]
        adjacency = torch.cat((directed, directed.flip(0)), dim=1)
        adjacency = adjacency[:, adjacency[0] != adjacency[1]].unique(dim=1)
        adjacency = adjacency[:, batch["node_is_ligand"][b, adjacency].bool().all(dim=0)]
        degree = torch.bincount(adjacency[0], minlength=atom_count)
        sites = (degree == 4).nonzero().flatten()
        if not sites.numel():
            continue
        selected = adjacency[:, degree[adjacency[0]] == 4]
        order = (selected[0] * atom_count + selected[1]).argsort()
        neighbors = selected[1, order].reshape(-1, 4)
        frames = torch.cat((source[b:b + 1], trajectory), dim=0)[:, neighbors]
        vectors = frames[:, :, 1:] - frames[:, :, :1]
        if boxes is not None and MD_USE_PBC:
            matrices = torch.cat((batch["source_box"][b:b + 1], boxes[b]), dim=0)
            vectors = minimum_image_displacement_batched(vectors, matrices)
        first, second, third = F.normalize(vectors, dim=-1).unbind(dim=2)
        volume = (torch.linalg.cross(first, second, dim=-1) * third).sum(dim=-1)
        source_volume = volume[:1]
        active = source_volume.abs() >= 0.05
        if frame_mask is not None:
            active = active & frame_mask[b, :, None]
        inversion = F.relu(source_volume.abs() * 0.5 - source_volume.sign() * volume[1:])
        terms.append((inversion * active).sum() / active.expand_as(inversion).sum().clamp_min(1))
    return torch.stack(terms).mean() if terms else coords.new_zeros(())


class EnergyKeyframePlanner(nn.Module):
    """Forecast an energy curve and role-specific time slots, then decode geometry."""

    def __init__(self, width):
        super().__init__()
        roles = len(ENERGY_KEY_ROLES)
        self.time = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width))
        self.context = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU())
        self.energy = nn.Linear(width, 1)
        self.slots = nn.Linear(width, roles)
        self.present = nn.Linear(width, roles)
        self.roles = nn.Embedding(roles, width)
        self.energy_context = nn.Linear(1, width)
        self.backbone = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 9))
        self.atoms = nn.Sequential(nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))

    def forward(self, h, times, source_time):
        dt = (times - source_time[:, None]).float()
        time_features = torch.stack((dt / dt[:, -1:].clamp_min(1.0), torch.log1p(dt.clamp_min(0.0)) / 10.0), -1)
        context = self.context(h[:, None] + self.time(time_features))
        energy = self.energy(context).squeeze(-1)
        levels = torch.quantile(energy.float(), times.new_tensor(ENERGY_KEY_QUANTILES, dtype=torch.float32), dim=1).T
        span = (levels[:, 1] - levels[:, 0]).abs().clamp_min(0.025)
        level_error = (energy[:, None] - levels[:, :, None]).abs() / span[:, None, None]
        logits = self.slots(context).transpose(1, 2) - level_error
        return context, energy, logits, self.present(h)

    @staticmethod
    def select(logits, presence, times, source_time):
        B, K, T = logits.shape
        used = torch.zeros((B, T), device=logits.device, dtype=torch.bool)
        slots = torch.zeros((B, K), device=logits.device, dtype=torch.long)
        mask = presence >= 0
        has_role = mask.any(dim=1)
        mask = mask | ((~has_role)[:, None] & F.one_hot(presence.argmax(dim=1), K).bool())
        order = presence.argsort(dim=1, descending=True)
        b = torch.arange(B, device=logits.device)
        gap = keyframe_time_gap(times, source_time).clamp_min(1.0e-6)[:, None]
        horizon = (times[:, -1] - source_time).clamp_min(1.0e-6)[:, None]
        coverage = (times - source_time[:, None]).abs()
        nearest_key = torch.full_like(times, torch.inf)
        for k in range(K):
            role = order[:, k]
            active = mask[b, role] & ~used.all(dim=1)
            proximity_cost = F.relu(1.0 - nearest_key / gap)
            score = logits[b, role] - proximity_cost + 0.25 * coverage / horizon
            idx = score.masked_fill(used, -torch.inf).argmax(dim=1)
            slots[b, role] = idx
            mask[b, role] = active
            used[b, idx] = used[b, idx] | active
            distance = (times - times[b, idx][:, None]).abs()
            distance = distance.masked_fill(~active[:, None], torch.inf)
            nearest_key = torch.minimum(nearest_key, distance)
            coverage = torch.minimum(coverage, distance)
        return slots, mask

    def decode(self, context, energy, positions, mask, enc, batch, node_rot):
        source = batch["obs_coords"][:, -1]
        source_bb = batch["obs_protein_bb"][:, -1]
        key_energy = gather_frames(energy, positions)
        q = gather_frames(context, positions) + self.roles.weight[None] + self.energy_context(key_energy[..., None])
        local_bb = self.backbone(enc["res_h"][:, None] + q[:, :, None]).reshape(*q.shape[:2], -1, 3, 3)
        rotation, _ = _backbone_frames(source_bb)
        key_bb = source_bb[:, None] + _to_global(local_bb.float() * 0.1, rotation[:, None, :, None])
        key_bb = torch.where(batch["obs_protein_bb_mask"][:, -1:, :, None, None].bool(), key_bb, source_bb[:, None])
        protein = batch["node_mask"].bool() & ~batch["node_is_ligand"].bool()
        restored = restore_pocket_from_backbone(
            source, source_bb, key_bb, batch["node_residue_index"], protein, source_box=batch.get("source_box"),
        )
        base = torch.where(protein[:, None, :, None], restored, source[:, None])
        local_atoms = self.atoms(enc["node_h"][:, None] + q[:, :, None]).float() * 0.1
        key_coords = base + _to_global(local_atoms, node_rot)
        key_coords = torch.where(batch["node_mask"][:, None, :, None].bool(), key_coords, source[:, None])
        key_coords = enforce_backbone_nodes(key_coords, key_bb, batch["node_residue_index"], batch.get("node_backbone_slot"))
        return dict(key_positions=positions, key_mask=mask, key_coords=key_coords, key_bb=key_bb, key_energy_delta=key_energy)
