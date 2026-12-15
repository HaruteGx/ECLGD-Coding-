import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import train
from config import COORD_SCALE, GRAPH_CACHE_SCHEMA_VERSION, PACKED_FRAMES_NAME
from tools.evaluate_trajectory_energy import evaluate_prediction
from utils.energy_eval import energy_key_index, summarize_energy_curves


class EnergyEvaluationTests(unittest.TestCase):
    def test_frame_selection(self):
        frames = list(range(10, 100))
        self.assertEqual(frames[energy_key_index(9, frames) - 1], 54)
        self.assertEqual(energy_key_index(9, [10, 20]), 1)
        self.assertEqual(energy_key_index(9, frames, 55), 46)
        with self.assertRaises(ValueError):
            energy_key_index(9, frames, 9)
        with self.assertRaises(ValueError):
            energy_key_index(9, [10, 10])

    def test_metrics_use_common_frames_and_both_neighbor_jumps(self):
        actual = torch.tensor([10.0, 20.0, 50.0, 60.0])
        predicted = torch.tensor([11.0, 21.0, 54.0, 59.0])
        metrics = summarize_energy_curves(predicted, actual, key_index=2)
        self.assertEqual(metrics["keyframe_mae_kcal_mol"], 4.0)
        self.assertAlmostEqual(metrics["relative_curve_mae_kcal_mol"], 5 / 3)
        self.assertEqual(metrics["keyframe_jump_mae_kcal_mol"], 4.0)
        predicted[[0, 1]] = float("nan")
        missing = summarize_energy_curves(predicted, actual, key_index=2)
        self.assertEqual(missing["matched_future_frames"], 2)
        self.assertEqual(missing["keyframe_jump_mae_kcal_mol"], 5.0)
        self.assertNotIn("relative_curve_mae_kcal_mol", missing)
        predicted[2] = float("nan")
        missing_key = summarize_energy_curves(predicted, actual, key_index=2)
        self.assertNotIn("keyframe_mae_kcal_mol", missing_key)
        self.assertNotIn("keyframe_jump_mae_kcal_mol", missing_key)

    def test_periodic_evaluation_aggregates_available_metrics(self):
        class EchoModel(torch.nn.Module):
            def predict_future(self, batch, **kwargs):
                return {"pred_coords": batch["future_coords"], "pred_protein_bb": batch["future_protein_bb"]}

        coords = torch.tensor([[[0.0, 0.0, 0.0], [0.3, 0.0, 0.0]]])
        bb = torch.zeros((1, 1, 1, 3, 3))
        batch = {
            "obs_coords": coords[:, None], "future_coords": coords[:, None], "source_coords": coords,
            "obs_protein_bb": bb, "future_protein_bb": bb, "future_protein_bb_mask": torch.ones(1, 1, 1),
            "node_mask": torch.ones((1, 2), dtype=torch.bool), "node_feat": torch.zeros((1, 2, 5)),
            "node_masses": torch.ones((1, 2)), "node_vdw_radius_A": torch.full((1, 2), 1.7),
            "node_is_ligand": torch.tensor([[False, True]]), "bond_edge_index": torch.empty((2, 0), dtype=torch.long),
            "frame_id": [9], "future_frame_ids": [[10]],
        }
        with patch.object(train, "MD_VALIDATION_METRICS", False), patch.object(train, "MD_ENERGY_EVAL_ENABLED", True):
            sums = train.evaluate_temporal_diffusion(EchoModel(), [batch], torch.device("cpu"))
        valid_key = "proxy_interface_keyframe_mae_kcal_mol"
        unavailable_key = "proxy_interface_fluctuation_std_error_kcal_mol"
        metrics = train._mean_metric_sums(sums, [], torch.device("cpu"), counted_keys=(valid_key, unavailable_key))
        self.assertEqual(metrics[valid_key], 0.0)
        self.assertNotIn(unavailable_key, metrics)

    def test_saved_trajectory_and_mmgbsa_sidecars(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            cache = root / "toy"
            cache.mkdir()
            torch.save({
                "cache_schema_version": GRAPH_CACHE_SCHEMA_VERSION,
                "pocket_selection_mode": "full_protein_dynamic_residue",
                "protein_res_keys": [("A", 1, "ALA")],
                "node_feat": torch.zeros(2, 5),
                "node_is_ligand": torch.tensor([False, True]),
                "node_vdw_radius_A": torch.tensor([1.7, 1.7]),
            }, cache / "meta.pt")
            frame_ids = [9, 10, 54, 99]
            coords = torch.tensor([[[0.0, 0.0, 0.0], [x, 0.0, 0.0]] for x in (3.0, 4.0, 5.0, 6.0)])
            coords /= float(COORD_SCALE)
            torch.save({"frame_ids": frame_ids, "frames": [{"coords": xyz} for xyz in coords]},
                       cache / PACKED_FRAMES_NAME)
            prediction = root / "sample.pt"
            torch.save({
                "traj_name": "toy", "src_frame": 9, "frame_ids": torch.tensor(frame_ids[1:]),
                "coord_scale": COORD_SCALE, "pred_coords": coords[1:],
            }, prediction)
            ref = root / "ref.npz"
            pred = root / "pred.npz"
            np.savez(ref, traj_name="toy", frame_ids=frame_ids, interaction_energy_kcal_mol=[10, 20, 50, 60])
            np.savez(pred, traj_name="toy", frame_ids=[99, 54, 9, 10],
                     interaction_energy_kcal_mol=[59, 54, 11, 999], valid_mask=[True, True, True, False])
            report = evaluate_prediction(prediction, root, torch.device("cpu"), reference_mmgbsa=ref, predicted_mmgbsa=pred)
            self.assertEqual(report["key_frame"], 54)
            self.assertEqual(report["proxy_potential"]["metrics"]["relative_curve_mae_kcal_mol"], 0.0)
            self.assertEqual(report["proxy_interface"]["metrics"]["keyframe_mae_kcal_mol"], 0.0)
            self.assertEqual(report["mmgbsa_interface"]["predicted_kcal_mol"], [11, None, 54, 59])
            self.assertEqual(report["mmgbsa_interface"]["metrics"]["matched_future_frames"], 2)
            self.assertEqual(report["mmgbsa_interface"]["metrics"]["keyframe_mae_kcal_mol"], 4.0)

            saved = torch.load(prediction, weights_only=True)
            saved["pred_coords"][1, 1, 0] = 3.0 / float(COORD_SCALE)
            torch.save(saved, prediction)
            shifted = evaluate_prediction(prediction, root, torch.device("cpu"))
            self.assertGreater(shifted["proxy_interface"]["metrics"]["keyframe_mae_kcal_mol"], 0.0)


if __name__ == "__main__":
    unittest.main()
