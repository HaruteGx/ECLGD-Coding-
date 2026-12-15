"""Per-frame energy labels and deterministic keyframe targets for MISATO windows."""

from pathlib import Path

import numpy as np
import torch

from config import COORD_SCALE, ENERGY_KEY_MIN_GAP_FRACTION, ENERGY_SIDECAR_NAME
from utils.md import minimum_image_displacement_batched


# Slot order is semantic, not chronological. The bridge uses their frame IDs.
ENERGY_KEY_ROLES = ("low", "high", "lower_middle", "middle", "upper_middle")
ENERGY_KEY_QUANTILES = (0.10, 0.90, 0.30, 0.50, 0.70)
ENERGY_SCALE_KCAL_MOL = 10.0


def load_energy_sidecar(traj_dir, timestamps_only=False):
    path = Path(traj_dir) / ENERGY_SIDECAR_NAME
    if not path.is_file():
        raise FileNotFoundError(f"Missing energy/time labels: {path}; run preprocess.import_misato_energy")
    with np.load(path, allow_pickle=False) as data:
        if str(data["traj_name"].item()) != path.parent.name:
            raise ValueError(f"Trajectory identity mismatch in {path}")
        ids = data["frame_ids"]
        times = data["time_ps"].astype(np.float64)
        if not timestamps_only:
            energy = data["interaction_energy_kcal_mol"].astype(np.float64)
            valid = data["valid_mask"]
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or not ids.size or (ids < 0).any()
            or (np.diff(ids.astype(np.int64)) <= 0).any()
            or times.shape != ids.shape or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
        raise ValueError(f"Invalid frame IDs or physical times in {path}")
    if timestamps_only:
        return dict(zip(ids.tolist(), times.tolist()))
    if energy.shape != ids.shape or valid.shape != ids.shape or valid.dtype.kind != "b" or not np.isfinite(energy[valid]).all():
        raise ValueError(f"Invalid energy labels in {path}")
    return {int(fid): (float(t), float(e), bool(m)) for fid, t, e, m in zip(ids, times, energy, valid)}


def energy_window(energy_by_frame, frame_ids):
    try:
        records = [energy_by_frame[int(fid)] for fid in frame_ids]
    except KeyError as exc:
        raise ValueError(f"Energy sidecar lacks the physical timestamp of frame {exc.args[0]}") from exc
    times = torch.tensor([item[0] for item in records], dtype=torch.float32)
    values = torch.tensor([item[1] if item[2] else 0.0 for item in records], dtype=torch.float32)
    return times, values, torch.tensor([item[2] for item in records], dtype=torch.bool)


def keyframe_time_gap(times, source_time):
    return (times[..., -1] - source_time).clamp_min(0) * ENERGY_KEY_MIN_GAP_FRACTION


def select_energy_keyframes(energy, valid, coords, source, ligand_mask, boxes=None, *, times=None,
                            source_time=None, return_distribution=False):
    """Select robust energy levels with distinct times and ligand conformations."""
    slot_ids = torch.zeros(len(ENERGY_KEY_ROLES), dtype=torch.long)
    slot_mask = torch.zeros_like(slot_ids, dtype=torch.bool)
    distribution = energy.new_zeros((len(ENERGY_KEY_ROLES), len(energy)))
    if not bool(valid.any()):
        return (slot_ids, slot_mask, distribution) if return_distribution else (slot_ids, slot_mask)
    # Smooth only across neighbors with known labels. Select actual frames.
    values = torch.where(valid, energy, 0.0)
    kernel = values.new_ones((1, 1, 3))
    smoothed = torch.nn.functional.conv1d(values[None, None], kernel, padding=1).view(-1)
    smoothed = smoothed / torch.nn.functional.conv1d(valid.float()[None, None], kernel, padding=1).view(-1).clamp_min(1.0)
    quantiles = smoothed.new_tensor(ENERGY_KEY_QUANTILES)
    levels = torch.quantile(smoothed[valid], quantiles)
    energy_range = levels[1] - levels[0]
    use_extrema = bool(energy_range >= 0.25)
    ligand = ligand_mask if bool(ligand_mask.any()) else torch.ones_like(ligand_mask)
    delta = coords[:, ligand] - source[None, ligand]
    if boxes is not None:
        delta = minimum_image_displacement_batched(delta, boxes)
    delta = delta.flatten(1)
    separation = torch.cdist(delta, delta) * (float(COORD_SCALE) / max(1, int(ligand.sum())) ** 0.5)
    if times is None:
        times = torch.arange(1, len(energy) + 1, dtype=energy.dtype)
        source_time = times.new_zeros(())
    elif source_time is None:
        raise ValueError("source_time is required when selecting keyframes on a physical time grid")
    minimum_gap = keyframe_time_gap(times, source_time).clamp_min(1.0e-6)
    chosen = []
    for role in range(len(ENERGY_KEY_ROLES)):
        if role < 2 and not use_extrema:
            continue
        cost = (smoothed - levels[role]).abs() / energy_range.clamp_min(0.25)
        if chosen:
            nearest = separation[:, chosen].amin(dim=-1)
            cost = cost + torch.exp(-nearest / 0.5) * 0.2
            distinct = ((times[:, None] - times[chosen]).abs().amin(dim=-1) >= minimum_gap)
            distinct[chosen] = False
        else:
            distinct = torch.ones_like(valid)
        eligible = valid & distinct
        if bool(eligible.any()):
            idx = int(cost.masked_fill(~eligible, float("inf")).argmin())
            chosen.append(idx)
            slot_ids[role] = idx
            slot_mask[role] = True
    if not return_distribution:
        return slot_ids, slot_mask
    for role in slot_mask.nonzero().flatten():
        center = slot_ids[role]
        dt = (times - times[center]).abs()
        de = (smoothed - smoothed[center]).abs()
        rmsd = separation[center]
        energy_tolerance = (0.12 * energy_range).clamp_min(0.25)
        window = (dt <= minimum_gap * 0.5) & (de <= energy_tolerance) & (rmsd <= 0.5) & valid
        distances = (dt / (minimum_gap * 0.5)).square() + (de / energy_tolerance).square() + (rmsd / 0.5).square()
        distribution[role] = torch.softmax((-distances).masked_fill(~window, -torch.inf), dim=0)
    return slot_ids, slot_mask, distribution
