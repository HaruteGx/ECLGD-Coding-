"""Regression checks for labelled planning and multi-anchor trajectory sampling."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from data.collate import collate_trajectory_batch
from data.dataset import load_observed_trajectory_sample, load_trajectory_sample
from data.energy_keyframes import select_energy_keyframes
from models.anchored_bridge import bridge_curve, gather_frames
from config import COORD_SCALE
from models.energy_keyframes import EnergyKeyframePlanner, InterfaceEnergyScorer, ligand_chirality_loss
from models.keyframe_constraints import (anchor_motion_loss, anchor_velocity_jumps, keyframe_geometry_losses,
                                         keyframe_timing_losses, structure_energy_agreement)
from models.temporal_model import TemporalCloudDiffusionModel
from preprocess import build_graph_cache
from preprocess.import_misato_energy import import_energy
from sample import _export_energy_keys, postprocess_prediction_arrays
from tools.evaluate_trajectory_energy import evaluate_prediction
from train import _masked_rmse_A, evaluate_temporal_diffusion


class EnergyKeyframeTests(unittest.TestCase):
    def test_irregular_time_interpolation_and_flat_labels(self):
        curve = bridge_curve(torch.tensor([0.]), torch.tensor([[0., 12., 0., 18., 0.]]),
                             torch.tensor([[False, True, False, True, False]]),
                             torch.tensor([0.]), torch.tensor([[1., 4., 5., 8., 9.]]))
        torch.testing.assert_close(curve, torch.tensor([[3., 12., 13.5, 18., 18.]]))
        selected, valid = select_energy_keyframes(torch.ones(12), torch.ones(12, dtype=torch.bool),
                                                   torch.zeros(12, 1, 3), torch.zeros(1, 3), torch.ones(1, dtype=torch.bool))
        self.assertFalse(valid[:2].any())
        self.assertEqual(len(selected[valid].unique()), int(valid.sum()))

    def test_chirality_penalizes_reflection(self):
        source = torch.tensor([[[0., 0., 0.], [1., 1., 1.], [1., -1., -1.],
                                [-1., 1., -1.], [-1., -1., 1.]]])
        batch = {"obs_coords": source[:, None], "node_is_ligand": torch.ones(1, 5, dtype=torch.bool),
                 "bond_edge_index": torch.tensor([[1, 0, 4, 0, 0, 3, 0, 2], [0, 4, 0, 2, 1, 0, 3, 0]])}
        self.assertEqual(float(ligand_chirality_loss(source[:, None], batch, None)), 0.)
        mirror = source * torch.tensor([-1., 1., 1.])
        self.assertGreater(float(ligand_chirality_loss(mirror[:, None], batch, None)), 0.)

    def test_geometry_penalizes_distortion_and_masks_inactive_anchors(self):
        source = torch.tensor([[[0., 0., 0.], [1.4, 0., 0.], [0., 1.4, 0.], [4., 0., 0.]]]) / COORD_SCALE
        batch = {"obs_coords": source[:, None], "node_mask": torch.ones(1, 4, dtype=torch.bool),
                 "node_is_ligand": torch.tensor([[True, True, True, False]]),
                 "node_vdw_radius_A": torch.full((1, 4), 1.7),
                 "bond_edge_index": torch.tensor([[0, 1, 0], [1, 0, 2]])}
        distorted = source.clone()
        distorted[0, 1] = torch.tensor([3.6, 0.2, 0.]) / COORD_SCALE
        distorted[0, 2] = torch.tensor([1., 1., 0.]) / COORD_SCALE
        coords = torch.stack((distorted, source), dim=1).requires_grad_()
        valid = keyframe_geometry_losses(coords, batch, None, torch.tensor([[True, False]]))
        hidden = keyframe_geometry_losses(coords, batch, None, torch.tensor([[False, True]]))
        self.assertTrue(all(v > 0 for v in valid))
        self.assertTrue(all(v == 0 for v in hidden))
        sum(valid).backward()
        self.assertTrue(torch.isfinite(coords.grad).all() and (coords.grad[:, 0] != 0).any())
        self.assertTrue((coords.grad[:, 1] == 0).all())

    def test_keyframe_coverage_and_soft_labels_use_physical_time(self):
        times = torch.tensor([[1., 2., 4., 25., 50., 75., 100.]])
        source_time = torch.tensor([0.])
        valid = torch.ones(7, dtype=torch.bool)
        energy = torch.tensor([-3., -3., -3., -1., 2., 2., 3.])
        positions, present, soft = select_energy_keyframes(
            energy, valid, torch.zeros(7, 1, 3), torch.zeros(1, 3), torch.ones(1, dtype=torch.bool),
            times=times[0], source_time=source_time[0], return_distribution=True,
        )
        torch.testing.assert_close(soft.sum(-1), present.float())
        self.assertGreater(int(soft[0].count_nonzero()), 1)
        self.assertEqual(float(soft[0, -1]), 0.)
        chosen_times = times[0, positions[present]].sort().values
        self.assertGreaterEqual(float(chosen_times.diff().amin()), 100. / 12.)
        logits = torch.tensor([[[5., 4.8, 0., 4.6, 0., 0., 0.], [4.8, 5., 0., 0., 4.6, 0., 0.]]])
        slots, mask = EnergyKeyframePlanner.select(logits, torch.tensor([[2., 1.]]), times, source_time)
        self.assertEqual(slots[mask].tolist(), [0, 4])
        role_positions = torch.tensor([[0, 4]])
        role_mask = torch.ones((1, 2), dtype=torch.bool)
        crowded = torch.full((1, 2, 7), -6.)
        crowded[:, :, 0] = 6.
        spread = crowded.clone()
        spread[:, 1, 0], spread[:, 1, 4] = -6., 6.
        _, crowded_loss = keyframe_timing_losses(crowded, role_positions, role_mask, times, source_time)
        _, spread_loss = keyframe_timing_losses(spread, role_positions, role_mask, times, source_time)
        self.assertGreater(float(crowded_loss), float(spread_loss))

    def test_anchor_motion_penalizes_an_unphysical_jump_on_irregular_grid(self):
        times = torch.tensor([[2., 5., 9.]])
        path = torch.zeros(1, 3, 1, 3)
        path[0, :, 0, 0] = times[0] / COORD_SCALE
        source = torch.zeros(1, 1, 3)
        source_time = torch.zeros(1)
        straight = anchor_velocity_jumps(path, source, times, source_time)
        torch.testing.assert_close(straight, torch.zeros_like(straight))
        kink = path.clone()
        kink[:, 1, :, 0] += 0.5
        jumps = anchor_velocity_jumps(kink, source, times, source_time)
        nodes = torch.ones(1, 1, dtype=torch.bool)
        active = torch.tensor([[False, True, False]])
        self.assertGreater(anchor_motion_loss(jumps, straight, active, nodes, nodes, torch.tensor([3.])), 0.)
        self.assertEqual(anchor_motion_loss(jumps, straight, torch.tensor([[False, False, True]]),
                                            nodes, nodes, torch.tensor([3.])), 0.)

    def test_energy_agreement_has_a_calibrated_tolerance_and_coordinate_gradient(self):
        plan = torch.tensor([[0., 1.]], requires_grad=True)
        error = torch.full((1, 2), 0.1)
        valid = torch.ones((1, 2), dtype=torch.bool)
        self.assertEqual(structure_energy_agreement(torch.tensor([[0.02, 0.98]]), plan, error, valid), 0.)
        reversed_score = torch.tensor([[0.9, 0.1]], requires_grad=True)
        loss = structure_energy_agreement(reversed_score, plan, error, valid)
        self.assertGreater(float(loss), 0.)
        loss.backward()
        self.assertGreater(float(reversed_score.grad[0, 0]), 0.)
        self.assertLess(float(reversed_score.grad[0, 1]), 0.)
        self.assertIsNone(plan.grad)

    def test_energy_scorer_sees_new_protein_contacts(self):
        scorer = InterfaceEnergyScorer(8)
        with torch.no_grad():
            for param in scorer.parameters():
                param.zero_()
            scorer.pair_score[-1].bias.fill_(1.)
        source = torch.zeros(1, 1, 10, 3)
        source[0, 0, 1:9, 0] = 8. / COORD_SCALE
        source[0, 0, -1, 0] = 12. / COORD_SCALE
        trajectory = source.clone()
        trajectory[0, 0, -1, 0] = 4. / COORD_SCALE
        trajectory.requires_grad_()
        batch = {"obs_coords": source, "node_mask": torch.ones(1, 10, dtype=torch.bool),
                 "node_is_ligand": torch.arange(10)[None] == 0, "node_atomic_numbers": torch.full((1, 10), 6),
                 "node_vdw_radius_A": torch.full((1, 10), 1.7)}
        score = scorer(trajectory, batch, None, freeze=True)
        self.assertGreater(float(score), 0.3)
        score.sum().backward()
        self.assertLess(float(trajectory.grad[0, 0, -1, 0]), 0.)
        self.assertTrue(all(p.grad is None for p in scorer.parameters()))

    def test_full_mode_with_10_observed_and_90_forecast(self):
        self._run_full_mode(torch.device("cpu"))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required for mixed-precision smoke test")
    def test_full_mode_on_cuda(self):
        self._run_full_mode(torch.device("cuda"))

    def _run_full_mode(self, device):
        torch.manual_seed(8)
        with TemporaryDirectory(prefix="ecmd_energy_test_") as tmp:
            root = Path(tmp)
            frame = np.arange(100, dtype=np.float32)
            coords = np.repeat(np.array([[[0., 1., 0.], [1., 0., 0.], [2., 0., 0.], [1., 1., 0.],
                                          [4., 0., 0.], [4., 1., 0.]]], dtype=np.float32), len(frame), axis=0)
            coords[:, 4:, 2] = np.sin(frame[:, None] / 10)
            raw = root / "source.npz"
            np.savez(raw, coords=coords, atomic_numbers=np.array([7, 6, 6, 6, 6, 6]),
                     box=np.full((len(frame), 3), 40., dtype=np.float32),
                     atom_names=np.array(["N", "CA", "C", "CB", "C1", "C2"]),
                     resnames=np.array(["ALA"] * 4 + ["LIG"] * 2), resids=np.array([1] * 4 + [2] * 2),
                     segids=np.array(["A"] * 6), ligand_resnames=np.array(["LIG"]), times=frame)
            cache = root / "synthetic"
            with patch.object(build_graph_cache, "CLOUD_GRID_SIZE", 8), patch.object(build_graph_cache, "GRAPH_CACHE_CLOUD_DEVICE", "cpu"):
                build_graph_cache.process_one(raw, cache)
            energies = 8 * np.sin(frame / 12) - 20
            upstream = {"trajectory_coordinates": coords, "frames_interaction_energy": energies}
            with self.assertRaisesRegex(ValueError, "time_ps"):
                import_energy(upstream, raw, cache)
            with self.assertRaisesRegex(ValueError, "order mismatch"):
                import_energy({**upstream, "trajectory_coordinates": coords[:, ::-1]}, raw, cache, step_ps=80)
            import_energy(upstream, raw, cache, step_ps=80, origin_ps=2000)
            with patch("data.dataset.ENERGY_KEYFRAMES", True):
                batch = collate_trajectory_batch([load_trajectory_sample(cache, 10, 90, start_frame=0)])
                observed = collate_trajectory_batch([load_observed_trajectory_sample(cache, observed_frames=10)])
            self.assertEqual(float(batch["source_time"][0]), 2720.)
            self.assertEqual(float(batch["future_times"][0, -1]), 9920.)
            self.assertEqual(int(batch["energy_key_mask"].sum()), 5)
            torch.testing.assert_close(batch["energy_key_distribution"].sum(-1), batch["energy_key_mask"].float())
            batch = {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}
            observed = {k: v.to(device) if torch.is_tensor(v) else v for k, v in observed.items()}
            with patch("models.cloud_encoder.CLOUD_GRID_SIZE", 8), patch("models.temporal_model.CLOUD_GRID_SIZE", 8), \
                 patch("models.temporal_model.MODEL_DIM", 16), patch("models.temporal_model.ENERGY_KEYFRAMES", True):
                model = TemporalCloudDiffusionModel(observed_frames=10, future_frames=90, diffusion_steps=4).to(device)
                for stage in ("planner", "bridge", "joint"):
                    model.energy_stage = stage
                    model.train()
                    model.zero_grad(set_to_none=True)
                    dtype = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float16
                    with torch.autocast(device.type, dtype=dtype) if device.type == "cuda" else nullcontext():
                        loss, _, _ = model(batch)
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    gradients = [param.grad for param in model.parameters() if param.grad is not None]
                    self.assertTrue(gradients and all(torch.isfinite(grad).all() for grad in gradients))
                torch.manual_seed(17)
                prediction = model.predict_future(batch, steps=90, sample_steps=2)
                torch.manual_seed(17)
                observed_prediction = model.predict_future(observed, steps=90, sample_steps=2)
                self.assertTrue(torch.equal(prediction["key_positions"], observed_prediction["key_positions"]))
                self.assertTrue(torch.equal(prediction["key_mask"], observed_prediction["key_mask"]))
                self.assertTrue(torch.equal(prediction["future_times"], observed_prediction["future_times"]))
                if device.type == "cpu":
                    self.assertTrue(torch.equal(prediction["pred_coords"], observed_prediction["pred_coords"]))
                else:
                    # Untrained CUDA rollouts can amplify scatter reduction roundoff between anchors.
                    torch.testing.assert_close(prediction["key_coords"], observed_prediction["key_coords"], atol=2e-5, rtol=1e-5)
                    self.assertTrue(torch.isfinite(observed_prediction["pred_coords"]).all())
                self.assertEqual(prediction["pred_coords"].shape[1], 90)
                mask = prediction["key_mask"]
                positions = prediction["key_positions"]
                for field, anchor in (("pred_coords", "key_coords"), ("pred_protein_bb", "key_bb")):
                    self.assertTrue(torch.equal(gather_frames(prediction[field], positions)[mask], prediction[anchor][mask]))
                ids = torch.arange(10, 100)
                exported = _export_energy_keys(prediction, ids, prediction["future_times"])
                output = root / "prediction.pt"
                torch.save({**exported, "traj_name": cache.name, "src_frame": 9, "frame_ids": ids,
                            "coord_scale": build_graph_cache.COORD_SCALE, "pred_coords": prediction["pred_coords"][0].cpu()}, output)
                report = evaluate_prediction(output, root, torch.device("cpu"))
                self.assertEqual(report["key_frames"], exported["key_frame_ids"].tolist())
                self.assertIn("forecast_interaction_delta", report)
                meta = torch.load(cache / "meta.pt", map_location="cpu", weights_only=False)
                with np.load(raw) as data:
                    post = postprocess_prediction_arrays(9, data, meta, exported["key_coords"][0],
                                                         exported["key_protein_bb"][0], None, batch, 0, preserve_anchor=True)
                np.testing.assert_allclose(post["selected_coords_norm"], exported["key_coords"][0].numpy(), atol=1e-7)
                with patch("train.TRAJ_EVAL_SAMPLE_STEPS", 2), patch("train.TRAJ_EVAL_ORACLE_KEYFRAMES", True), \
                     patch("train.MD_ENERGY_EVAL_ENABLED", True):
                    metrics = evaluate_temporal_diffusion(model, [batch], device, eval_seed=33)
                    self.assertIn("oracle_non_anchor_pocket_traj_rmse_A", metrics)
                    self.assertIn("oracle_anchor_ligand_jump_mae_A_per_ps", metrics)
                    self.assertIn("key_energy_agreement_mae_kcal_mol", metrics)
                    self.assertIn("key_max_uncovered_interval_ps", metrics)
                    self.assertIn("proxy_interface_relative_curve_mae_kcal_mol", metrics)
                    self.assertEqual(metrics["anchor_max_abs_error_A"], 0.)
                    model.energy_stage = "planner"
                    metrics = evaluate_temporal_diffusion(model, [batch], device, eval_seed=33)
                    self.assertEqual(metrics["samples"], 1)
                    self.assertIn("key_time_mae_ps", metrics)

    def test_rmse_uses_euclidean_atom_distance(self):
        xyz = torch.tensor([[[3., 4., 0.]]])
        with patch("train.COORD_SCALE", 1.):
            self.assertEqual(float(_masked_rmse_A(xyz, torch.zeros_like(xyz), torch.ones(1, 1))), 5.)


if __name__ == "__main__":
    unittest.main()
