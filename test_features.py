import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import gradcam
import train


class FeatureTests(unittest.TestCase):
    def test_scheduler_uses_validation_loss_and_logs_training_lr(self):
        for scheduler in ("plateau", "none"):
            with self.subTest(scheduler=scheduler), tempfile.TemporaryDirectory() as temporary:
                output_dir = Path(temporary) / "run"
                loader = DataLoader(TensorDataset(torch.zeros(10, 2), torch.arange(10)), batch_size=10)
                test_data = type("TestData", (), {"classes": [str(i) for i in range(10)]})()
                losses = iter([1.0, 0.9, 0.95, 0.96, 0.88])
                accuracies = iter([0.5, 0.55, 0.6, 0.65, 0.7])

                def fake_epoch(_model, _loader, _criterion, _device, optimizer=None, mixup_alpha=0):
                    return (1.0, 0.5) if optimizer is not None else (next(losses), next(accuracies))

                arguments = [
                    "train.py", "--device", "cpu", "--epochs", "5", "--output-dir", str(output_dir),
                    "--lr-scheduler", scheduler, "--lr-patience", "1", "--lr-factor", "0.5",
                    "--early-stopping-patience", "0",
                ]
                with patch.object(sys, "argv", arguments), \
                        patch.object(train, "build_loaders", return_value=(loader, loader, loader, test_data)), \
                        patch.object(train, "BasicCNN", side_effect=lambda: nn.Linear(2, 2)), \
                        patch.object(train, "run_epoch", side_effect=fake_epoch), \
                        patch.object(train, "evaluate_test", return_value=(0.5, np.full(10, 0.5))):
                    train.main()
                with (output_dir / "history.csv").open(encoding="utf-8", newline="") as file:
                    history = list(csv.DictReader(file))
                learning_rates = [float(row["learning_rate"]) for row in history]
                expected = [0.001, 0.001, 0.001, 0.001, 0.0005 if scheduler == "plateau" else 0.001]
                self.assertEqual(learning_rates, expected)
                summary = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
                self.assertEqual(summary["best_epoch"], 5)

    def test_gradcam_produces_heatmap_without_modifying_model(self):
        torch.manual_seed(42)
        model = train.BasicCNN().eval()
        image = torch.rand(3, 32, 32)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        heatmap = gradcam.gradcam(model, image, 3)
        other_heatmap = gradcam.gradcam(model, image, 4)
        self.assertEqual(heatmap.shape, (32, 32))
        self.assertTrue(np.isfinite(heatmap).all())
        self.assertGreaterEqual(heatmap.min(), 0)
        self.assertLessEqual(heatmap.max(), 1)
        self.assertFalse(np.allclose(heatmap, other_heatmap))
        self.assertEqual(len(model.features[8]._forward_hooks), 0)
        for name, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, before[name]))


if __name__ == "__main__":
    unittest.main()
