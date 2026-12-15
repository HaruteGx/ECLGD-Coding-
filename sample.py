from pathlib import Path
import os

import numpy as np
import torch

from config import (
    CLOUD_BOX_PADDING_A, CLOUD_GAUSS_SIGMA_A, CLOUD_GRID_SIZE, CLOUD_MAX_VOXEL_A,
    CLOUD_MIN_VOXEL_A, COORD_SCALE, DATA_ROOT, DEVICE, DYNAMIC_GRAPH_ENABLED,
    ENERGY_FRAME_INTERVAL_PS, ENERGY_SIDECAR_NAME, FUTURE_FRAMES, GRAPH_ROOT, MODEL_ARCHITECTURE, OBSERVED_FRAMES, OUT_ROOT,
    MD_ELECTRON_SHELLS, MD_PHYSICAL_TIME_DIM, MD_USE_PBC,
    TRAJ_EVAL_SAMPLE_STEPS,
)
from data.collate import collate_trajectory_batch
from data.dataset import load_observed_trajectory_sample
from data.energy_keyframes import ENERGY_KEY_ROLES, ENERGY_SCALE_KCAL_MOL, load_energy_sidecar
from models.temporal_cloud_diffusion import TemporalCloudDiffusionModel
from models.temporal_utils import _project_backbone_chain_geometry
from utils.geometry import apply_rt, kabsch, weighted_kabsch
from utils.ecloud import cloud_frame_from_atoms, protein_ligand_cloud_grid
from utils.pdb import write_pdb


def _env_bool(name, default=False):
    value = os.environ.get(name)
    if value in (None, ""):
        return bool(default)
    return str(value).strip().lower() not in ("0", "false", "no", "off")


def _env_int(name, default):
    value = os.environ.get(name)
    return int(value) if value not in (None, "") else int(default)


def _env_float(name, default):
    value = os.environ.get(name)
    return float(value) if value not in (None, "") else float(default)


def build_residue_index_map(resnames, resids, segids):
    residue_to_indices = {}
    for idx, (resn, resid, segid) in enumerate(zip(resnames, resids, segids)):
        key = (str(segid), int(resid), str(resn))
        residue_to_indices.setdefault(key, []).append(idx)
    return residue_to_indices


def find_atom_index_in_residue(atom_names, indices, target_name):
    target = str(target_name).strip().upper()
    for idx in indices:
        if str(atom_names[idx]).strip().upper() == target:
            return int(idx)
    return None


def reconstruct_full_protein_from_backbone(
    template_coords_A,
    atom_names,
    resnames,
    resids,
    segids,
    protein_res_keys,
    pred_bb_A,
):
    coords = np.asarray(template_coords_A, dtype=np.float32).copy()
    residue_to_indices = build_residue_index_map(resnames, resids, segids)
    for res_i, key in enumerate(protein_res_keys):
        indices = residue_to_indices.get(tuple(key), [])
        for atom_slot, atom_name in enumerate(("N", "CA", "C")):
            atom_idx = find_atom_index_in_residue(atom_names, indices, atom_name)
            if atom_idx is not None:
                coords[atom_idx] = pred_bb_A[res_i, atom_slot]
    return coords


def reconstruct_full_protein_rigid_residues(
    template_coords_A,
    atom_names,
    resnames,
    resids,
    segids,
    protein_res_keys,
    pred_bb_A,
):
    coords = np.asarray(template_coords_A, dtype=np.float32).copy()
    residue_to_indices = build_residue_index_map(resnames, resids, segids)
    for res_i, key in enumerate(protein_res_keys):
        indices = residue_to_indices.get(tuple(key), [])
        triad_indices = [
            find_atom_index_in_residue(atom_names, indices, atom_name)
            for atom_name in ("N", "CA", "C")
        ]
        if any(idx is None for idx in triad_indices):
            continue
        template_triad = torch.from_numpy(coords[np.asarray(triad_indices, dtype=int)].astype(np.float32))
        pred_triad = torch.from_numpy(pred_bb_A[res_i].astype(np.float32))
        try:
            R, t = kabsch(template_triad, pred_triad)
        except RuntimeError:
            continue
        residue_indices = np.asarray(indices, dtype=int)
        moved = apply_rt(torch.from_numpy(coords[residue_indices].astype(np.float32)), R, t)
        coords[residue_indices] = moved.cpu().numpy().astype(np.float32)
    return coords


def extract_protein_backbone_from_full_coords(
    coords_A,
    atom_names,
    resnames,
    resids,
    segids,
    protein_res_keys,
):
    residue_to_indices = build_residue_index_map(resnames, resids, segids)
    bb = np.zeros((len(protein_res_keys), 3, 3), dtype=np.float32)
    mask = np.zeros((len(protein_res_keys),), dtype=np.float32)
    for res_i, key in enumerate(protein_res_keys):
        indices = residue_to_indices.get(tuple(key), [])
        triad = [
            find_atom_index_in_residue(atom_names, indices, atom_name)
            for atom_name in ("N", "CA", "C")
        ]
        if any(idx is None for idx in triad):
            continue
        bb[res_i] = coords_A[np.asarray(triad, dtype=int)]
        mask[res_i] = 1.0
    return bb, mask


def _rigid_align_np(source_xyz, target_xyz):
    if int(source_xyz.shape[0]) < 3:
        return target_xyz.astype(np.float32)
    source = torch.from_numpy(source_xyz.astype(np.float32))
    target = torch.from_numpy(target_xyz.astype(np.float32))
    R, t = kabsch(source, target)
    moved = apply_rt(source, R, t)
    return moved.cpu().numpy().astype(np.float32)


def _wrap_angle(angle):
    return (float(angle) + np.pi) % (2.0 * np.pi) - np.pi


def _dihedral_np(p0, p1, p2, p3):
    b0 = p1 - p0
    b1 = p2 - p1
    b2 = p3 - p2
    b1 = b1 / max(float(np.linalg.norm(b1)), 1e-8)
    v = b0 - np.dot(b0, b1) * b1
    w = b2 - np.dot(b2, b1) * b1
    x = np.dot(v, w)
    y = np.dot(np.cross(b1, v), w)
    return float(np.arctan2(y, x))


def _rotate_around_axis(points, axis_start, axis_end, angle):
    axis = axis_end - axis_start
    norm = float(np.linalg.norm(axis))
    if norm < 1e-8:
        return points
    axis = axis / norm
    rel = points - axis_start
    c = np.cos(float(angle))
    s = np.sin(float(angle))
    rotated = (
        rel * c
        + np.cross(axis[None, :], rel) * s
        + axis[None, :] * (rel @ axis)[:, None] * (1.0 - c)
    )
    return rotated + axis_start


def _component_after_cut(adj, start, cut_a, cut_b):
    seen = {int(start)}
    stack = [int(start)]
    while stack:
        node = stack.pop()
        for nxt in adj.get(node, []):
            if (node == cut_a and nxt == cut_b) or (node == cut_b and nxt == cut_a):
                continue
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def _ligand_bond_graph(sel_global, ligand_mask, bonds):
    if bonds is None:
        return [], {}
    global_to_local = {int(g): int(i) for i, g in enumerate(sel_global)}
    pairs = []
    adj = {}
    for pair in np.asarray(bonds):
        if len(pair) < 2:
            continue
        a_global, b_global = int(pair[0]), int(pair[1])
        if a_global not in global_to_local or b_global not in global_to_local:
            continue
        a = global_to_local[a_global]
        b = global_to_local[b_global]
        if not (bool(ligand_mask[a]) and bool(ligand_mask[b])) or a == b:
            continue
        key = tuple(sorted((a, b)))
        if key in pairs:
            continue
        pairs.append(key)
        adj.setdefault(a, set()).add(b)
        adj.setdefault(b, set()).add(a)
    adj = {k: sorted(v) for k, v in adj.items()}
    return pairs, adj


def _rotatable_ligand_bonds(sel_global, ligand_mask, bonds):
    pairs, adj = _ligand_bond_graph(sel_global, ligand_mask, bonds)
    ligand_nodes = {int(i) for i, flag in enumerate(ligand_mask) if bool(flag)}
    rotatable = []
    for a, b in pairs:
        if len(adj.get(a, [])) <= 1 or len(adj.get(b, [])) <= 1:
            continue
        side_b = _component_after_cut(adj, b, a, b)
        side_a = ligand_nodes - side_b
        if a not in side_a or not side_a or not side_b:
            continue
        if len(side_a) < 2 or len(side_b) < 2:
            continue
        k_candidates = [x for x in adj.get(a, []) if x != b and x in side_a]
        l_candidates = [x for x in adj.get(b, []) if x != a and x in side_b]
        if not k_candidates or not l_candidates:
            continue
        rotatable.append((a, b, int(k_candidates[0]), int(l_candidates[0]), np.array(sorted(side_b), dtype=int)))
    return rotatable


def project_ligand_rigid_pose_torsions(source_sel_A, pred_sel_A, sel_global, ligand_mask, bonds, mode):
    mode = str(mode).strip().lower()
    if mode in ("raw", "atom", "atoms", "none", "off"):
        return pred_sel_A
    out = np.asarray(pred_sel_A, dtype=np.float32).copy()
    ligand_idx = np.nonzero(np.asarray(ligand_mask, dtype=bool))[0]
    if ligand_idx.size < 3:
        return out

    source_lig = np.asarray(source_sel_A[ligand_idx], dtype=np.float32)
    target_lig = np.asarray(pred_sel_A[ligand_idx], dtype=np.float32)
    posed_lig = _rigid_align_np(source_lig, target_lig)
    out[ligand_idx] = posed_lig

    if mode not in ("rigid_torsion", "rigid_torsions", "pose_torsion", "pose_torsions", "torsion", "torsions"):
        return out

    rotatable = _rotatable_ligand_bonds(sel_global, ligand_mask, bonds)
    if not rotatable:
        return out
    for a, b, k, l, moved_side in rotatable:
        current = _dihedral_np(out[k], out[a], out[b], out[l])
        target = _dihedral_np(pred_sel_A[k], pred_sel_A[a], pred_sel_A[b], pred_sel_A[l])
        delta = _wrap_angle(target - current)
        out[moved_side] = _rotate_around_axis(out[moved_side], out[a], out[b], delta)

    out[ligand_idx] = _rigid_align_np(out[ligand_idx], target_lig)
    return out.astype(np.float32)


def resolve_npz_path(source_npz, data_root=DATA_ROOT):
    path = Path(str(source_npz))
    candidates = []
    if path.is_absolute():
        candidates.append(path)
    candidates.extend([
        Path(data_root) / path,
        Path(data_root) / path.name,
        Path(data_root).parent / path,
    ])
    for sibling in ("npz dataset", "npzdata", "npz_data", "npz"):
        candidates.append(Path(data_root).parent / sibling / path.name)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        "Cannot resolve source_npz=%r. Tried:\n  %s"
        % (str(source_npz), "\n  ".join(str(x) for x in candidates))
    )


def _load_sampling_context(traj_name):
    traj_dir = Path(GRAPH_ROOT) / traj_name
    meta = torch.load(traj_dir / "meta.pt", map_location="cpu")
    npz_path = resolve_npz_path(meta["source_npz"], DATA_ROOT)
    data = np.load(npz_path, allow_pickle=True)
    return traj_dir, meta, data


def load_postprocess_context_from_traj_dir(traj_dir):
    traj_dir = Path(traj_dir)
    meta = torch.load(traj_dir / "meta.pt", map_location="cpu")
    npz_path = resolve_npz_path(meta["source_npz"], DATA_ROOT)
    data = np.load(npz_path, allow_pickle=True)
    return meta, data


def _checkpoint_diffusion_steps(ckpt):
    if "diffusion_steps" in ckpt:
        return int(ckpt["diffusion_steps"])
    return None


def _clamp_sample_steps(sample_steps, model):
    return max(1, min(int(sample_steps), int(getattr(model, "diffusion_steps", sample_steps))))


def _cloud_mold_fuse_pocket(pocket_xyz_A, protein_coords_A, meta):
    node_global = meta.get("node_global_indices", meta.get("sel_global_indices"))
    node_is_ligand = meta.get("node_is_ligand")
    node_feat = meta.get("node_feat")
    if node_global is None or node_is_ligand is None:
        return pocket_xyz_A

    node_global = node_global.cpu().numpy().astype(int)
    node_is_ligand = node_is_ligand.cpu().numpy().astype(bool)
    anchor_mask = (~node_is_ligand) & (node_global >= 0)
    if int(anchor_mask.sum()) < 3:
        return pocket_xyz_A

    source = torch.from_numpy(pocket_xyz_A[anchor_mask].astype(np.float32))
    target = torch.from_numpy(protein_coords_A[node_global[anchor_mask]].astype(np.float32))
    if node_feat is not None:
        feat = node_feat.cpu().numpy()
        weights = np.abs(feat[:, 4]) + 1e-3
        weights = torch.from_numpy(weights[anchor_mask].astype(np.float32))
    else:
        weights = torch.ones((source.shape[0],), dtype=torch.float32)
    R, t = weighted_kabsch(source, target, weights)
    fused = apply_rt(torch.from_numpy(pocket_xyz_A.astype(np.float32)), R, t)
    return fused.cpu().numpy().astype(np.float32)


def _anchored_cloud_grid_from_selection(sel_xyz_A, ligand_mask, meta):
    node_feat = meta["node_feat"].cpu().numpy().astype(np.float32)
    weights = (node_feat[:, 0] * 53.0).astype(np.float32)
    ligand_mask = np.asarray(ligand_mask, dtype=bool)
    center_A, voxel_A, _half_width_A = cloud_frame_from_atoms(
        sel_xyz_A,
        grid_size=CLOUD_GRID_SIZE,
        padding_A=CLOUD_BOX_PADDING_A,
        min_voxel_A=CLOUD_MIN_VOXEL_A,
        max_voxel_A=CLOUD_MAX_VOXEL_A,
    )
    cloud = protein_ligand_cloud_grid(
        sel_xyz_A.astype(np.float32),
        weights,
        ligand_mask,
        center_A,
        grid_size=CLOUD_GRID_SIZE,
        voxel_A=voxel_A,
        sigma_A=CLOUD_GAUSS_SIGMA_A,
    )
    center_norm = torch.from_numpy((center_A / float(COORD_SCALE)).astype(np.float32))
    voxel_norm = torch.tensor(float(voxel_A / float(COORD_SCALE)), dtype=torch.float32)
    return cloud, center_norm, voxel_norm


def _protein_cloud_grid_from_selection(protein_xyz_A, protein_weights):
    protein_xyz_A = np.asarray(protein_xyz_A, dtype=np.float32)
    if int(protein_xyz_A.shape[0]) < 1:
        raise ValueError("protein-only cloud generation needs at least one selected protein atom")
    protein_weights = np.asarray(protein_weights, dtype=np.float32)
    is_ligand = np.zeros((protein_xyz_A.shape[0],), dtype=bool)
    center_A, voxel_A, _half_width_A = cloud_frame_from_atoms(
        protein_xyz_A,
        grid_size=CLOUD_GRID_SIZE,
        padding_A=CLOUD_BOX_PADDING_A,
        min_voxel_A=CLOUD_MIN_VOXEL_A,
        max_voxel_A=CLOUD_MAX_VOXEL_A,
    )
    cloud = protein_ligand_cloud_grid(
        protein_xyz_A,
        protein_weights,
        is_ligand,
        center_A,
        grid_size=CLOUD_GRID_SIZE,
        voxel_A=voxel_A,
        sigma_A=CLOUD_GAUSS_SIGMA_A,
    )
    center_norm = torch.from_numpy((center_A / float(COORD_SCALE)).astype(np.float32))
    voxel_norm = torch.tensor(float(voxel_A / float(COORD_SCALE)), dtype=torch.float32)
    return cloud, center_norm, voxel_norm


def _project_sample_protein_backbone(pred_protein_bb_norm, batch=None):
    """Apply the same chain projection used inside diffusion before PDB/cloud postprocess."""
    if not torch.is_tensor(pred_protein_bb_norm):
        return pred_protein_bb_norm
    pred = pred_protein_bb_norm
    if pred.ndim != 3 or pred.shape[-2:] != (3, 3):
        return pred
    mask = None
    chain_pair_mask = None
    if batch is not None:
        batch_mask = batch.get("source_protein_bb_mask")
        if torch.is_tensor(batch_mask) and batch_mask.numel() > 0:
            mask = batch_mask[0].to(device=pred.device, dtype=torch.bool)
        batch_pair = batch.get("protein_chain_pair_mask")
        if torch.is_tensor(batch_pair) and batch_pair.numel() > 0:
            chain_pair_mask = batch_pair[0].to(device=pred.device, dtype=torch.bool)
    if mask is None:
        mask = torch.ones(pred.shape[0], device=pred.device, dtype=torch.bool)
    return _project_backbone_chain_geometry(
        pred,
        protein_mask=mask,
        chain_pair_mask=chain_pair_mask,
    )


def postprocess_prediction_arrays(
    src_frame,
    data,
    meta,
    pred_coords_norm,
    pred_protein_bb_norm,
    model,
    batch,
    ligand_sample_steps,
    preserve_anchor=False,
):
    coords_src_full_A = data["coords"][int(src_frame)].astype(np.float32)
    atom_names_full = data["atom_names"]
    resnames_full = data["resnames"]
    resids_full = data["resids"]
    segids_full = data["segids"]
    ligand_resnames = set(data["ligand_resnames"].tolist())
    sel_global = meta["sel_global_indices"].cpu().numpy().astype(int)
    protein_res_keys = meta["protein_res_keys"]
    if not preserve_anchor:
        pred_protein_bb_norm = _project_sample_protein_backbone(pred_protein_bb_norm, batch=batch)

    pred_bb_A = (pred_protein_bb_norm.detach().cpu().numpy() * float(COORD_SCALE)).astype(np.float32)
    protein_coords_A = reconstruct_full_protein_rigid_residues(
        template_coords_A=coords_src_full_A,
        atom_names=atom_names_full,
        resnames=resnames_full,
        resids=resids_full,
        segids=segids_full,
        protein_res_keys=protein_res_keys,
        pred_bb_A=pred_bb_A,
    )

    pocket_xyz_A = (pred_coords_norm.detach().cpu().numpy() * float(COORD_SCALE)).astype(np.float32)
    coords_out_A = protein_coords_A.copy()
    ligand_mask = np.asarray([str(resnames_full[g]) in ligand_resnames for g in sel_global], dtype=bool)
    protein_node_mask = ~ligand_mask
    # Keep the model's pocket side-chain reconstruction.  Only non-pocket
    # residues use the rigid backbone template; N/CA/C are overwritten below
    # so the all-atom output and the backbone branch cannot disagree.
    coords_out_A[sel_global[protein_node_mask]] = pocket_xyz_A[protein_node_mask]
    coords_out_A = reconstruct_full_protein_from_backbone(
        template_coords_A=coords_out_A,
        atom_names=atom_names_full,
        resnames=resnames_full,
        resids=resids_full,
        segids=segids_full,
        protein_res_keys=protein_res_keys,
        pred_bb_A=pred_bb_A,
    )
    bonds = data["bonds"] if "bonds" in data.files else None
    source_sel_A = coords_src_full_A[sel_global].astype(np.float32)
    if preserve_anchor:
        coords_out_A[sel_global] = pocket_xyz_A
    else:
        pocket_xyz_A = project_ligand_rigid_pose_torsions(
            source_sel_A=source_sel_A,
            pred_sel_A=pocket_xyz_A,
            sel_global=sel_global,
            ligand_mask=ligand_mask,
            bonds=bonds,
            mode="rigid_torsion",
        )
        coords_out_A[sel_global[ligand_mask]] = pocket_xyz_A[ligand_mask]
    selected_coords_A = coords_out_A[sel_global].astype(np.float32)
    post_bb_A, _post_bb_mask = extract_protein_backbone_from_full_coords(
        coords_out_A,
        atom_names_full,
        resnames_full,
        resids_full,
        segids_full,
        protein_res_keys,
    )
    return {
        "coords_out_A": coords_out_A.astype(np.float32),
        "selected_coords_norm": (selected_coords_A / float(COORD_SCALE)).astype(np.float32),
        "protein_bb_norm": (post_bb_A / float(COORD_SCALE)).astype(np.float32),
    }


def _write_prediction_pdb(
    traj_name,
    src_frame,
    horizon,
    sample_idx,
    data,
    meta,
    pred_coords_norm,
    pred_protein_bb_norm,
    model,
    batch,
    ligand_sample_steps,
    preserve_anchor=False,
):
    atom_names_full = data["atom_names"]
    resnames_full = data["resnames"]
    resids_full = data["resids"]
    segids_full = data["segids"]
    ligand_resnames = set(data["ligand_resnames"].tolist())

    post = postprocess_prediction_arrays(
        src_frame=src_frame,
        data=data,
        meta=meta,
        pred_coords_norm=pred_coords_norm,
        pred_protein_bb_norm=pred_protein_bb_norm,
        model=model,
        batch=batch,
        ligand_sample_steps=ligand_sample_steps,
        preserve_anchor=preserve_anchor,
    )
    coords_out_A = post["coords_out_A"]
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    target_tag = f"pred{int(src_frame) + int(horizon):04d}"
    out_pdb = OUT_ROOT / f"{traj_name}_src{int(src_frame):04d}_{target_tag}_sample{int(sample_idx):02d}.pdb"
    write_pdb(
        str(out_pdb),
        coords_out_A,
        atom_names_full,
        resnames_full,
        resids_full,
        segids_full,
        ligand_resnames=ligand_resnames,
    )
    print(
        "wrote:",
        out_pdb,
        "protein_mode=rigid_residue",
        "pocket_mode=electron_cloud_anchored_ligand",
        "ligand_mode=rigid_torsion_rediffusion",
    )


def _load_temporal_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    train_mode = str(ckpt.get("train_mode", "temporal_cloud_diffusion")).lower()
    if train_mode != "temporal_cloud_diffusion":
        raise ValueError(f"checkpoint train_mode={train_mode!r} is not supported by the temporal model")
    ckpt_arch = str(ckpt.get("model_architecture", "")).strip()
    if ckpt_arch != str(MODEL_ARCHITECTURE):
        raise RuntimeError(
            f"checkpoint architecture mismatch: checkpoint={ckpt_arch or 'legacy'} "
            f"current={MODEL_ARCHITECTURE}. The increment-diffusion state and heads changed dimensions; retrain or use a "
            "checkpoint produced by the current architecture."
        )
    expected_md = {
        "md_physical_time_dim": int(MD_PHYSICAL_TIME_DIM),
        "md_electron_shells": int(MD_ELECTRON_SHELLS),
        "md_use_pbc": bool(MD_USE_PBC),
        "dynamic_graph_enabled": bool(DYNAMIC_GRAPH_ENABLED),
    }
    mismatches = []
    for key, expected in expected_md.items():
        actual = ckpt.get(key, "<missing>")
        if actual == "<missing>" or actual != expected:
            mismatches.append(f"{key}: checkpoint={actual} current={expected}")
    if mismatches:
        raise RuntimeError("checkpoint MD configuration mismatch: " + "; ".join(mismatches))

    model = TemporalCloudDiffusionModel(
        observed_frames=int(ckpt.get("observed_frames", OBSERVED_FRAMES)),
        future_frames=int(ckpt.get("future_frames", FUTURE_FRAMES)),
        diffusion_steps=_checkpoint_diffusion_steps(ckpt),
    ).to(device)
    model.load_state_dict(ckpt["state"], strict=True)
    model.eval()
    return model, ckpt


@torch.no_grad()
def _pad_static_observed_context(batch, trained_observed):
    trained_observed = int(trained_observed)
    current = int(batch["obs_coords"].shape[1])
    if current >= trained_observed:
        return batch
    pad = trained_observed - current
    for key in (
        "obs_coords",
        "obs_velocity",
        "obs_cloud_grid_seq",
        "obs_cloud_center_seq",
        "obs_cloud_voxel_seq",
        "obs_protein_bb",
        "obs_protein_velocity",
        "obs_protein_bb_mask",
        "obs_times",
        "obs_box",
        "obs_box_mask",
    ):
        if key in batch and torch.is_tensor(batch[key]):
            batch[key] = torch.cat([batch[key][:, :1].expand(-1, pad, *batch[key].shape[2:]), batch[key]], dim=1)
    if "observed_frame_ids" in batch and torch.is_tensor(batch["observed_frame_ids"]):
        first_ids = batch["observed_frame_ids"][:, :1].expand(-1, pad)
        batch["observed_frame_ids"] = torch.cat([first_ids, batch["observed_frame_ids"]], dim=1)
    return batch


@torch.no_grad()
def _export_energy_keys(pred, frame_ids, times):
    mask = pred["key_mask"][0]
    positions = pred["key_positions"][0, mask]
    positions, order = positions.sort()
    roles = pred.get("key_roles", torch.arange(mask.numel(), device=mask.device)[None])[0, mask][order]
    return {
        "key_frame_ids": frame_ids[positions.cpu()],
        "keyframe_times": times[0, positions].detach().cpu(),
        "key_roles": [ENERGY_KEY_ROLES[int(role)] for role in roles.cpu()],
        "key_coords": pred["key_coords"][0, mask][order].detach().cpu(),
        "key_protein_bb": pred["key_bb"][0, mask][order].detach().cpu(),
        "key_energy_delta_kcal_mol": pred["key_energy_delta"][0, mask][order].detach().cpu() * ENERGY_SCALE_KCAL_MOL,
        "key_structure_energy_delta_kcal_mol": pred["key_structure_energy_delta"][0, mask][order].detach().cpu() * ENERGY_SCALE_KCAL_MOL,
        "forecast_energy_delta_kcal_mol": pred["forecast_energy_delta"][0].detach().cpu() * ENERGY_SCALE_KCAL_MOL,
        "time_unit": "ps",
        "energy_kind": "MISATO_MMGBSA_interaction_delta_from_source",
    }


def sample_fused(traj_name, ckpt_path, src_frame=OBSERVED_FRAMES - 1, horizon=FUTURE_FRAMES, n_samples=1):
    if not torch.cuda.is_available():
        raise RuntimeError("sampling requires CUDA; CPU sampling path has been removed")
    device = torch.device(DEVICE)
    traj_dir, meta, data = _load_sampling_context(traj_name)
    src_frame = int(src_frame)
    horizon = int(horizon)
    if src_frame < 0 or src_frame >= int(data["coords"].shape[0]):
        raise ValueError(f"src_frame={src_frame} out of range for {int(data['coords'].shape[0])} frames")
    if horizon < 1:
        raise ValueError("horizon must be >= 1")

    observed_frames = int(src_frame) + 1
    sample = load_observed_trajectory_sample(traj_dir, observed_frames=observed_frames)
    batch = collate_trajectory_batch([sample])
    batch = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in batch.items()}

    model, ckpt = _load_temporal_model(ckpt_path, device)
    trained_observed = int(ckpt.get("observed_frames", OBSERVED_FRAMES))
    trained_future = int(ckpt.get("future_frames", FUTURE_FRAMES))
    if observed_frames > trained_observed:
        print(
            f"[sample] observed_context_extend trained_observed={trained_observed} "
            f"sample_observed={observed_frames}; recurrent cell will consume the longer context"
        )
    batch = _pad_static_observed_context(batch, trained_observed)
    steps = max(horizon, trained_future)
    sample_steps = _env_int("SAMPLE_STEPS", TRAJ_EVAL_SAMPLE_STEPS)
    sample_steps = _clamp_sample_steps(sample_steps, model)
    frame_ids = torch.arange(src_frame + 1, src_frame + steps + 1, dtype=torch.long)
    if model.energy_keyframes and (traj_dir / ENERGY_SIDECAR_NAME).is_file():
        grid = load_energy_sidecar(traj_dir, timestamps_only=True)
        ids = frame_ids.tolist()
        if all(fid in grid for fid in ids):
            batch["future_times"] = torch.tensor([[grid[fid] for fid in ids]], device=device, dtype=torch.float32)
        else:
            last_id = max(grid)
            known = [grid[fid] for fid in ids if fid in grid]
            if ENERGY_FRAME_INTERVAL_PS <= 0 or any(fid <= last_id and fid not in grid for fid in ids):
                raise ValueError("Missing future timestamps; provide the sampling grid or a verified interval for extrapolation")
            extra = [grid[last_id] + (fid - last_id) * ENERGY_FRAME_INTERVAL_PS for fid in ids if fid > last_id]
            batch["future_times"] = torch.tensor([known + extra], device=device, dtype=torch.float32)
    if model.energy_keyframes and ckpt.get("energy_keyframe_stage") == "planner":
        times, _, _ = model._future_time_context(batch, steps)
        plan = model.predict_energy_keyframes(batch, times)
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        path = OUT_ROOT / f"{traj_name}_src{src_frame:04d}_energy_keyframes.pt"
        torch.save({"traj_name": traj_name, "src_frame": src_frame, "frame_ids": frame_ids,
                    "future_times": times[0].cpu(), "coord_scale": float(COORD_SCALE),
                    **_export_energy_keys(plan, frame_ids, times)}, path)
        print("wrote energy keyframes:", path)
        return

    print(
        f"[sample] rollout_steps={steps} trajectory_increment_diffusion_steps={sample_steps} "
        "protein_mode=rigid_residue "
        "pocket_mode=electron_cloud_anchored_ligand "
        "ligand_mode=conditioned_increment_residual_diffusion"
    )
    for sample_idx in range(int(n_samples)):
        pred = model.predict_future(
            batch,
            steps=steps,
            sample_steps=sample_steps,
        )
        OUT_ROOT.mkdir(parents=True, exist_ok=True)
        traj_path = OUT_ROOT / (
            f"{traj_name}_src{int(src_frame):04d}_predtraj{int(steps):04d}_sample{int(sample_idx):02d}.pt"
        )
        save_obj = {
            "traj_name": traj_name,
            "src_frame": int(src_frame),
            "frame_ids": frame_ids,
            "pred_coords": pred["pred_coords"][0].detach().cpu(),
            "predicted_joint_density_field": {
                key: (None if value is None else value.detach().cpu())
                for key, value in pred["predicted_joint_density_field"].items()
            },
            "predicted_joint_density_unit": "e/angstrom^3",
            "predicted_joint_density_kind": "learned_joint_density_approximation_not_a_QM_calculation",
            "pred_protein_bb": pred["pred_protein_bb"][0].detach().cpu(),
            "future_times": pred.get("future_times", torch.empty(0))[0].detach().cpu()
            if torch.is_tensor(pred.get("future_times")) else pred.get("future_times"),
            "coord_scale": float(COORD_SCALE),
        }
        if torch.is_tensor(pred.get("coarse_frame_offsets")):
            save_obj["coarse_frame_ids"] = (pred["coarse_frame_offsets"] + int(src_frame)).detach().cpu()
        if torch.is_tensor(pred.get("keyframe_scores")):
            save_obj["keyframe_scores"] = pred["keyframe_scores"][0].detach().cpu()
        if torch.is_tensor(pred.get("keyframe_attention")):
            save_obj["keyframe_attention"] = pred["keyframe_attention"][0].detach().cpu()
        if torch.is_tensor(pred.get("keyframe_times")):
            save_obj["keyframe_times"] = pred["keyframe_times"][0].detach().cpu()
        if model.energy_keyframes:
            save_obj.update(_export_energy_keys(pred, frame_ids, pred["future_times"]))
            save_obj["anchor_mask"] = pred["anchor_mask"][0].detach().cpu()
            save_obj["bridge_energy_delta_kcal_mol"] = pred["bridge_energy_delta"][0].detach().cpu() * ENERGY_SCALE_KCAL_MOL
            save_obj["structure_energy_delta_kcal_mol"] = pred["structure_energy_delta"][0].detach().cpu() * ENERGY_SCALE_KCAL_MOL
        torch.save(save_obj, traj_path)
        print("wrote trajectory:", traj_path)
        frame_idx = horizon - 1
        _write_prediction_pdb(
            traj_name=traj_name,
            src_frame=src_frame,
            horizon=horizon,
            sample_idx=sample_idx,
            data=data,
            meta=meta,
            pred_coords_norm=pred["pred_coords"][0, frame_idx],
            pred_protein_bb_norm=pred["pred_protein_bb"][0, frame_idx],
            model=model,
            batch=batch,
            ligand_sample_steps=sample_steps,
            preserve_anchor=model.energy_keyframes and bool(pred["anchor_mask"][0, frame_idx]),
        )


if __name__ == "__main__":
    sample_fused(
        traj_name="1AD8-MOL",
        ckpt_path="outputs/checkpoints/ckpt_epoch1.pt",
        src_frame=0,
        horizon=99,
        n_samples=1,
    )
