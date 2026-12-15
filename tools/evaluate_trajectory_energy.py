"""Evaluate a saved sample against cached reference coordinates and optional MM/GBSA curves."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from config import COORD_SCALE, ENERGY_SIDECAR_NAME, GRAPH_ROOT
from data.dataset import _frame_box, _load_frames, _load_meta_features, _node_is_ligand
from utils.energy_eval import energy_key_index, reduced_energy_curves, summarize_energy_curves


def _load_mmgbsa_curve(path, traj_name, frame_ids):
    with np.load(path, allow_pickle=False) as data:
        if str(data["traj_name"].item()) != traj_name:
            raise ValueError(f"MM/GBSA trajectory name mismatch in {path}; expected {traj_name}")
        ids = data["frame_ids"]
        values = data["interaction_energy_kcal_mol"]
        if ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids) or (ids < 0).any():
            raise ValueError(f"Expected unique nonnegative integer MM/GBSA frame IDs in {path}")
        if values.shape != ids.shape or values.dtype.kind not in "fi":
            raise ValueError(f"Invalid MM/GBSA energy values in {path}")
        valid = data["valid_mask"] if "valid_mask" in data else np.isfinite(values)
        if valid.shape != ids.shape or valid.dtype.kind != "b" or not np.isfinite(values[valid]).all():
            raise ValueError(f"Invalid MM/GBSA label mask or nonfinite valid energy in {path}")
    by_frame = dict(zip(ids[valid].tolist(), values[valid].tolist()))
    return torch.tensor([by_frame.get(fid, float("nan")) for fid in frame_ids], dtype=torch.float64)


def _curve_report(pred, ref, key_frames):
    summaries = {frame: summarize_energy_curves(pred, ref, index) for frame, index in key_frames.items()}
    if len(summaries) == 1:
        metrics = next(iter(summaries.values()))
    else:
        metrics = {}
        for name in sorted(set().union(*(summary.keys() for summary in summaries.values()))):
            values = [summary[name] for summary in summaries.values() if name in summary]
            metrics[name] = values[0] if name.endswith("future_frames") else sum(values) / len(values)
    result = {
        "metrics": metrics,
        "predicted_kcal_mol": [value if np.isfinite(value) else None for value in pred.tolist()],
        "reference_kcal_mol": [value if np.isfinite(value) else None for value in ref.tolist()],
    }
    if len(summaries) > 1:
        result["metrics_by_key_frame"] = summaries
    return result


def evaluate_prediction(prediction, graph_root, device, key_frame=None, reference_mmgbsa=None, predicted_mmgbsa=None):
    if (reference_mmgbsa is None) != (predicted_mmgbsa is None):
        raise ValueError("Provide both reference and predicted MM/GBSA curves computed with the same protocol")
    saved = torch.load(prediction, map_location="cpu", weights_only=True)
    traj_name = saved["traj_name"]
    if not isinstance(traj_name, str) or not traj_name or Path(traj_name).name != traj_name or traj_name == "..":
        raise ValueError("Prediction contains an invalid cache trajectory name")
    future_ids = np.asarray(saved["frame_ids"])
    if future_ids.ndim != 1 or future_ids.dtype.kind not in "iu" or (future_ids < 0).any():
        raise ValueError("Prediction frame_ids must be a vector of nonnegative integers")
    source_id = int(saved["src_frame"])
    if source_id < 0:
        raise ValueError("Prediction source frame must be nonnegative")
    future_ids = future_ids.tolist()
    frame_ids = [source_id, *future_ids]
    if key_frame is None and "key_frame_ids" in saved:
        chosen = np.asarray(saved["key_frame_ids"])
        if chosen.ndim != 1 or chosen.dtype.kind not in "iu" or not chosen.size or len(np.unique(chosen)) != len(chosen):
            raise ValueError("Expected unique integer key_frame_ids in the saved sample")
        key_frames = {fid: energy_key_index(source_id, future_ids, fid) for fid in chosen.tolist()}
    else:
        key_index = energy_key_index(source_id, future_ids, key_frame)
        key_frames = {frame_ids[key_index]: key_index}
    pred = saved.get("pred_coords")
    if not torch.is_tensor(pred) or pred.ndim != 3 or pred.shape[0] != len(future_ids) or pred.shape[-1] != 3:
        raise ValueError("Prediction pred_coords must have shape [number of frame_ids, atoms, 3]")
    saved_scale = float(saved["coord_scale"])
    if not np.isfinite(saved_scale) or saved_scale <= 0:
        raise ValueError("Prediction coord_scale must be finite and positive")
    pred = pred.to(device=device, dtype=torch.float32).unsqueeze(0) * (saved_scale / float(COORD_SCALE))

    traj_dir = Path(graph_root) / traj_name
    meta = _load_meta_features(traj_dir)
    frames = _load_frames(traj_dir, frame_ids)
    coords = torch.stack([frame["coords"].float() for frame in frames]).to(device)
    boxes = torch.stack([_frame_box(frame)[0] for frame in frames]).to(device)
    node_is_ligand = _node_is_ligand(meta["meta"], coords.shape[1])[None].to(device)
    batch = {
        "source_coords": coords[:1],
        "source_box": boxes[:1],
        "future_box": boxes[None, 1:],
        "node_mask": torch.ones_like(node_is_ligand, dtype=torch.bool),
        "node_feat": meta["meta"]["node_feat"][None].to(device),
        "node_masses": meta["node_masses"][None].to(device),
        "node_vdw_radius_A": meta["node_vdw_radius_A"][None].to(device),
        "node_is_ligand": node_is_ligand,
        "bond_edge_index": meta["bond_edge_index"].to(device),
    }
    curves = reduced_energy_curves(pred, coords[None, 1:], batch)
    report = {
        "traj_name": traj_name,
        "source_frame": source_id,
        "key_frames": list(key_frames),
        "frame_ids": frame_ids,
        **{kind: _curve_report(p[0], r[0], key_frames) for kind, (p, r) in curves.items()},
    }
    if len(key_frames) == 1:
        report["key_frame"] = next(iter(key_frames))
    sidecar = traj_dir / ENERGY_SIDECAR_NAME
    forecast = saved.get("forecast_energy_delta_kcal_mol")
    structure_energy = saved.get("structure_energy_delta_kcal_mol")
    if sidecar.is_file() and (forecast is not None or structure_energy is not None):
        reference = _load_mmgbsa_curve(sidecar, traj_name, frame_ids)
        for label, curve in (("forecast_interaction_delta", forecast), ("structure_interaction_delta", structure_energy)):
            if curve is not None:
                relative_curve = torch.cat((torch.zeros(1, dtype=curve.dtype), curve))
                result = _curve_report(relative_curve, reference - reference[0], key_frames)
                report[label] = result
    if reference_mmgbsa is not None:
        ref = _load_mmgbsa_curve(reference_mmgbsa, traj_name, frame_ids)
        pred_mmgbsa = _load_mmgbsa_curve(predicted_mmgbsa, traj_name, frame_ids)
        report["mmgbsa_interface"] = _curve_report(pred_mmgbsa, ref, key_frames)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prediction", type=Path, help="Trajectory .pt written by main.py --sample")
    parser.add_argument("--graph-root", type=Path, default=GRAPH_ROOT)
    parser.add_argument("--device", default="cpu", help="Use cuda for large trajectories if available")
    parser.add_argument("--key-frame", type=int, help="Limit to one absolute frame ID (default: saved anchors, or midpoint)")
    parser.add_argument("--reference-mmgbsa", type=Path)
    parser.add_argument("--predicted-mmgbsa", type=Path)
    args = parser.parse_args()
    report = evaluate_prediction(
        args.prediction, args.graph_root, torch.device(args.device), args.key_frame,
        args.reference_mmgbsa, args.predicted_mmgbsa,
    )
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
