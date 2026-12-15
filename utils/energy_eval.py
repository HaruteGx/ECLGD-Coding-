"""Compare energy curves on matching frames and with a common evaluator."""

import torch

from config import COORD_SCALE, MD_USE_PBC
from utils.md import conservative_acceleration, reduced_force_field_kwargs


ENERGY_CURVE_METRICS = (
    "keyframe_mae_kcal_mol",
    "relative_curve_mae_kcal_mol",
    "fluctuation_std_error_kcal_mol",
    "keyframe_jump_mae_kcal_mol",
)
PROXY_ENERGY_METRIC_KEYS = tuple(
    f"{kind}_{metric}"
    for kind in ("proxy_potential", "proxy_interface")
    for metric in ENERGY_CURVE_METRICS
)


def energy_key_index(source_frame, future_frame_ids, key_frame=None):
    """Return the zero-based index in a curve that includes the source frame."""
    ids = [int(source_frame), *map(int, future_frame_ids)]
    if len(ids) < 2 or any(left >= right for left, right in zip(ids, ids[1:])):
        raise ValueError("Energy evaluation requires strictly increasing source and future frame IDs")
    if key_frame is not None:
        if key_frame not in ids[1:]:
            raise ValueError(f"Energy key frame {key_frame} is not in the evaluated future frames")
        return ids.index(key_frame)
    midpoint_twice = ids[0] + ids[-1]
    return min(range(1, len(ids)), key=lambda i: abs(2 * ids[i] - midpoint_twice))


def summarize_energy_curves(predicted, reference, key_index):
    """Summarize two one-dimensional curves in kcal/mol, with source at index zero.

    NaNs represent missing labels. Compare only frame pairs that are available
    in both curves, and compare jumps only across adjacent entries of the grid.
    """
    pred = torch.as_tensor(predicted)
    ref = torch.as_tensor(reference, device=pred.device)
    if pred.ndim != 1 or pred.shape != ref.shape or not 0 < key_index < pred.numel():
        raise ValueError("Energy curves must have equal lengths and include the source and key frame")
    delta = pred - ref
    valid = torch.isfinite(pred) & torch.isfinite(ref)
    future_valid = valid[1:]
    metrics = {
        "matched_future_frames": int(future_valid.sum().item()),
        "future_frames": int(pred.numel() - 1),
    }
    if bool(valid[key_index]):
        metrics["keyframe_mae_kcal_mol"] = delta[key_index].abs().item()
    if bool(valid[0]) and bool(future_valid.any()):
        metrics["relative_curve_mae_kcal_mol"] = (delta[1:][future_valid] - delta[0]).abs().mean().item()
    if metrics["matched_future_frames"] >= 2:
        pred_std = pred[1:][future_valid].std(unbiased=False)
        ref_std = ref[1:][future_valid].std(unbiased=False)
        metrics["fluctuation_std_error_kcal_mol"] = (pred_std - ref_std).abs().item()
    jumps = delta.diff()[key_index - 1:key_index + 1]
    jump_valid = (valid[1:] & valid[:-1])[key_index - 1:key_index + 1]
    if bool(jump_valid.any()):
        metrics["keyframe_jump_mae_kcal_mol"] = jumps[jump_valid].abs().mean().item()
    return metrics


@torch.no_grad()
def reduced_energy_curves(predicted, reference, batch):
    """Score predicted and reference coordinates with the same reduced potential.

    Curves have shape [B,T+1]. Reference source geometry, atom selection and
    periodic boxes are shared. The source itself is evaluated only once.
    """
    source = batch["source_coords"]
    if predicted.ndim != 4 or predicted.shape != reference.shape or predicted.shape[1] < 1:
        raise ValueError("Prediction and reference must have the same [B,T,N,3] shape")
    if source.shape != predicted[:, 0].shape or predicted.shape[-1] != 3:
        raise ValueError("Energy evaluation requires matching source and future atom coordinates")
    if not bool(torch.isfinite(source).all() & torch.isfinite(predicted).all() & torch.isfinite(reference).all()):
        raise ValueError("Energy evaluation requires finite coordinates")
    boxes = batch.get("future_box") if MD_USE_PBC else None
    source_box = batch.get("source_box") if MD_USE_PBC else None
    kwargs = dict(
        reference_coords=source,
        node_mask=batch["node_mask"],
        node_masses=batch["node_masses"],
        node_feat=batch["node_feat"],
        node_vdw_radius_A=batch["node_vdw_radius_A"],
        bond_edge_index=batch["bond_edge_index"],
        node_is_ligand=batch["node_is_ligand"],
        reference_boxes=source_box,
        coord_scale=float(COORD_SCALE),
        return_energy=True,
        return_interface_energy=True,
        **reduced_force_field_kwargs(),
    )

    def score(coords, box):
        _, potential, interface = conservative_acceleration(coords, boxes=box, **kwargs)
        return torch.stack((potential, interface), dim=-1)

    source_energy = score(source, source_box)
    pred_curve, ref_curve = [source_energy], [source_energy]
    for t in range(predicted.shape[1]):
        box = boxes[:, t] if boxes is not None else None
        pred_curve.append(score(predicted[:, t], box))
        ref_curve.append(score(reference[:, t], box))
    pred_energy = torch.stack(pred_curve, dim=1)
    ref_energy = torch.stack(ref_curve, dim=1)
    return {
        "proxy_potential": (pred_energy[..., 0], ref_energy[..., 0]),
        "proxy_interface": (pred_energy[..., 1], ref_energy[..., 1]),
    }
