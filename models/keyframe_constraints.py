"""Physical and energy penalties for keyframes and the trajectory around them."""

import torch
from torch.nn import functional as F

from config import CLASH_DISTANCE_A, COORD_SCALE, MD_USE_PBC
from data.energy_keyframes import ENERGY_SCALE_KCAL_MOL, keyframe_time_gap
from utils.md import minimum_image_displacement_batched


def keyframe_timing_losses(logits, positions, present, times, source_time, distribution=None):
    if distribution is None:
        distribution = F.one_hot(positions, logits.shape[-1]).float()
    log_prob = logits.float().log_softmax(dim=-1)
    soft_ce = -(distribution * log_prob).sum(dim=-1)
    timing = (soft_ce * present).sum() / present.sum().clamp_min(1)
    # Expected overlap of the selected roles on a physical time grid.
    gap = keyframe_time_gap(times, source_time).clamp_min(1.0e-6)
    distance = (times[:, :, None] - times[:, None, :]).abs()
    near = F.relu(1.0 - distance / gap[:, None, None])
    probability = log_prob.exp()
    overlap = probability @ near @ probability.transpose(1, 2)
    pairs = (present[:, :, None] & present[:, None, :]).triu(1)
    overlap_loss = (overlap * pairs).sum() / pairs.sum().clamp_min(1)

    # Use the labelled anchors' coverage as the target on the irregular time grid.
    width = 2.0 * gap
    support = F.relu(1.0 - distance / width[:, None, None])
    role_mask = present[..., None]
    predicted_support = 1.0 - (1.0 - ((probability @ support) * role_mask).clamp(0., 1.)).prod(dim=1)
    labelled_support = 1.0 - (1.0 - ((distribution @ support) * role_mask).clamp(0., 1.)).prod(dim=1)
    elapsed = torch.cat((source_time[:, None], times), dim=1).diff(dim=1)
    source_support = F.relu(1.0 - (times - source_time[:, None]) / width[:, None])
    uncovered = F.relu(labelled_support - predicted_support) * (1.0 - source_support)
    coverage = overlap_loss + (uncovered * elapsed).sum() / elapsed.sum().clamp_min(1.0e-6)
    return timing, coverage


def keyframe_geometry_losses(coords, batch, boxes, key_mask):
    """Preserve ligand bond lengths and angles and penalize hard interface clashes."""
    source = batch["obs_coords"][:, -1].float()
    nodes = coords.shape[2]
    bonds = batch.get("bond_edge_index")
    if bonds is None:
        bonds = torch.empty((2, 0), device=coords.device, dtype=torch.long)
    losses = [[], [], []]
    for b, trajectory in enumerate(coords.float()):
        active = batch["node_mask"][b].bool()
        ligand = active & batch["node_is_ligand"][b].bool()
        lig_ids = ligand.nonzero().flatten()
        prot_ids = (active & ~ligand).nonzero().flatten()
        xyz = trajectory[key_mask[b]]
        if not len(xyz) or not lig_ids.numel():
            continue
        local_bonds = bonds - b * nodes
        local_bonds = local_bonds[:, ((local_bonds >= 0) & (local_bonds < nodes)).all(dim=0)]
        local_bonds = local_bonds[:, local_bonds[0] != local_bonds[1]]
        box = None if boxes is None or not MD_USE_PBC else boxes[b, key_mask[b]]
        source_box = None if box is None else batch["source_box"][b:b + 1]
        # Both directions of each covalent edge are needed for the angle triples.
        bond = local_bonds[:, ligand[local_bonds].all(dim=0)]
        directed = torch.cat((bond, bond.flip(0)), dim=1).unique(dim=1)
        center, neighbor = directed.unbind(0)
        if center.numel():
            reference = minimum_image_displacement_batched(source[b:b + 1, neighbor] - source[b:b + 1, center], source_box)
            predicted = minimum_image_displacement_batched(xyz[:, neighbor] - xyz[:, center], box)
            ref_len = reference.norm(dim=-1)
            good = (ref_len[0] * COORD_SCALE) > 0.1
            length_error = (predicted.norm(dim=-1) - ref_len).abs() * COORD_SCALE
            if good.any():
                losses[0].append(F.relu(length_error[:, good] - 0.05).square().mean())
            same_center = (center[:, None] == center[None, :]) & good[:, None] & good[None, :]
            first, second = same_center.triu(1).nonzero(as_tuple=True)
            if first.numel():
                ref_dir = F.normalize(reference, dim=-1, eps=1.0e-5)
                pred_dir = F.normalize(predicted, dim=-1, eps=1.0e-5)
                cosine_error = ((pred_dir[:, first] * pred_dir[:, second]).sum(-1)
                                - (ref_dir[:, first] * ref_dir[:, second]).sum(-1)).abs()
                losses[1].append(F.relu(cosine_error - 0.05).square().mean())
        if prot_ids.numel():
            # Find close pairs without retaining a ligand × protein activation tensor.
            with torch.no_grad():
                all_delta = minimum_image_displacement_batched(xyz[:, lig_ids, None] - xyz[:, None, prot_ids], box)
                radii = batch["node_vdw_radius_A"][b]
                cutoff = (0.65 * (radii[lig_ids, None] + radii[prot_ids][None])).clamp_min(CLASH_DISTANCE_A)
                ref_delta = minimum_image_displacement_batched(
                    source[b:b + 1, lig_ids, None] - source[b:b + 1, None, prot_ids], source_box,
                )
                cutoff = torch.minimum(cutoff, (ref_delta[0].norm(dim=-1) * COORD_SCALE - 0.10).clamp_min(0.0))
                left_bond, right_bond = torch.cat((local_bonds, local_bonds.flip(0)), dim=1).unbind(0)
                cross = ligand[left_bond] & (active & ~ligand)[right_bond]
                ligand_index = torch.searchsorted(lig_ids, left_bond[cross])
                protein_index = torch.searchsorted(prot_ids, right_bond[cross])
                cutoff[ligand_index, protein_index] = 0.
                overlap = cutoff - all_delta.norm(dim=-1) * COORD_SCALE
                t, left, right = (overlap > 0).nonzero(as_tuple=True)
            if t.numel():
                delta = xyz[t, lig_ids[left]] - xyz[t, prot_ids[right]]
                delta = minimum_image_displacement_batched(delta, None if box is None else box[t])
                penetration = F.relu(cutoff[left, right] - delta.norm(dim=-1) * COORD_SCALE)
                losses[2].append(penetration.square().sum() / (len(xyz) * lig_ids.numel()))
            else:
                losses[2].append(coords.new_zeros(()))
    return tuple(torch.stack(terms).mean() if terms else coords.new_zeros(()) for terms in losses)


def anchor_velocity_jumps(coords, source, times, source_time, boxes=None, source_box=None):
    """Change of one-sided finite-difference velocity at each interior anchor in Å/ps."""
    path = torch.cat((source[:, None], coords), dim=1).float()
    steps = path.diff(dim=1)
    if MD_USE_PBC and (boxes is not None or source_box is not None):
        if source_box is None:
            source_box = boxes[:, 0]
        matrices = (source_box[:, None].expand(-1, coords.shape[1], -1, -1) if boxes is None
                    else torch.cat((source_box[:, None], boxes[:, :-1]), dim=1))
        steps = torch.stack([minimum_image_displacement_batched(delta, box) for delta, box in zip(steps, matrices)])
    dt = torch.cat((source_time[:, None], times), dim=1).float().diff(dim=1).clamp_min(1.0e-6)
    velocity = steps * COORD_SCALE / dt[:, :, None, None]
    return velocity.diff(dim=1).norm(dim=-1)


def anchor_motion_loss(predicted, reference, anchors, node_mask, is_ligand, time_scale):
    """Penalize velocity discontinuities above the observed reference envelope."""
    excess = F.relu((predicted - reference.detach()) * time_scale[:, None, None] - 0.1)
    active = anchors[:, :-1, None] & node_mask[:, None].bool()
    error = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none")
    ligand = active & is_ligand[:, None].bool()
    protein = active & ~is_ligand[:, None].bool()
    return (error * ligand).sum() / ligand.sum().clamp_min(1) + (error * protein).sum() / protein.sum().clamp_min(1)


def structure_energy_agreement(scored, planned, calibration_error, valid):
    """Match the plan within scorer error, and protect separable energy rankings."""
    planned = planned.detach()
    tolerance = calibration_error.detach().clamp_min(0.5 / ENERGY_SCALE_KCAL_MOL)
    excess = F.relu((scored - planned).abs() - tolerance)
    values = F.smooth_l1_loss(excess, torch.zeros_like(excess), reduction="none")
    magnitude = (values * valid).sum() / valid.sum().clamp_min(1)
    separation = planned[:, :, None] - planned[:, None, :]
    scored_separation = scored[:, :, None] - scored[:, None, :]
    dependable = separation > tolerance[:, :, None] + tolerance[:, None, :]
    pairs = valid[:, :, None] & valid[:, None, :] & dependable
    ranking = (F.relu(0.5 * separation - scored_separation) * pairs).sum() / pairs.sum().clamp_min(1)
    return magnitude + ranking
