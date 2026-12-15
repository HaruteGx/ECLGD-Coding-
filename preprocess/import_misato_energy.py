"""Attach MISATO interaction energy and physical time to verified graph-cache trajectories."""

import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from config import DATA_ROOT, ENERGY_SIDECAR_NAME, GRAPH_ROOT


def import_energy(group, raw_npz, traj_dir, step_ps=None, origin_ps=0.0, overwrite=False):
    path = Path(traj_dir) / ENERGY_SIDECAR_NAME
    if not path.parent.is_dir() or not (path.parent / "meta.pt").is_file():
        raise ValueError(f"Build the graph cache before importing labels: {path.parent}")
    if path.exists() and not overwrite:
        raise FileExistsError(f"Energy sidecar already exists: {path}")
    with np.load(raw_npz, allow_pickle=False) as raw:
        coords = raw["coords"]
    upstream = group["trajectory_coordinates"]
    if upstream.shape != coords.shape or coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError(f"Coordinate shapes differ from MISATO for {raw_npz}: {coords.shape} vs {upstream.shape}")
    for start in range(0, len(coords), 8):
        if not np.allclose(upstream[start:start + 8], coords[start:start + 8], atol=0.02, rtol=0):
            raise ValueError(f"MISATO coordinate, atom order or frame order mismatch at frame {start} in {raw_npz}")
    frame_ids = np.arange(len(coords), dtype=np.int64)
    energy = np.asarray(group["frames_interaction_energy"], dtype=np.float64).reshape(-1)
    if "time_ps" in group:
        times = np.asarray(group["time_ps"], dtype=np.float64)
    elif step_ps is not None and np.isfinite(step_ps) and step_ps > 0:
        times = origin_ps + frame_ids * step_ps
    else:
        raise ValueError("MISATO group has no time_ps field; supply the verified --time-step-ps")
    if (energy.shape != frame_ids.shape or times.shape != frame_ids.shape
            or not np.isfinite(times).all() or (np.diff(times) <= 0).any()):
        raise ValueError(f"Invalid MISATO energy or time grid for {raw_npz}")
    temporary_path = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as temp:
            temporary_path = Path(temp.name)
            np.savez_compressed(
                temp, traj_name=path.parent.name, frame_ids=frame_ids, time_ps=times,
                interaction_energy_kcal_mol=energy, valid_mask=np.isfinite(energy),
                energy_source="MISATO frames_interaction_energy",
            )
        if overwrite:
            os.replace(temporary_path, path)
        elif os.name == "nt":
            os.rename(temporary_path, path)
        else:
            os.link(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", type=Path, required=True)
    parser.add_argument("--graph-root", type=Path, default=GRAPH_ROOT)
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT)
    parser.add_argument("--traj", action="append", help="Cache name such as 10GS-MOL; repeat or omit for all caches")
    parser.add_argument("--time-step-ps", type=float, help="Verified interval between saved snapshots in ps")
    parser.add_argument("--time-origin-ps", type=float, default=0.0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    try:
        import h5py
    except ImportError as exc:
        raise SystemExit("Install h5py to read the MISATO HDF5 file (python -m pip install h5py)") from exc
    names = args.traj or sorted(p.name for p in args.graph_root.iterdir() if (p / "meta.pt").is_file())
    if not names:
        parser.error("no cached trajectories found")
    failed = 0
    with h5py.File(args.hdf5, "r") as handle:
        for name in names:
            if not name or Path(name).name != name or name == "..":
                parser.error(f"invalid cache name: {name}")
            pdb_id = name.split("-", 1)[0].upper()
            try:
                path = import_energy(
                    handle[pdb_id], args.data_root / f"{name}.npz", args.graph_root / name,
                    args.time_step_ps, args.time_origin_ps, args.overwrite,
                )
                print(f"imported {path}", flush=True)
            except FileExistsError as exc:
                print(f"skipped {exc}", flush=True)
            except (KeyError, ValueError, OSError) as exc:
                failed += 1
                print(f"failed {name}: {exc}", flush=True)
    if failed:
        raise SystemExit(f"Failed to import {failed} trajectories")


if __name__ == "__main__":
    main()
