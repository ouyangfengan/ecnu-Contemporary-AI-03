import argparse
import csv
import json
import math
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


STRATEGIES = (
    ("baseline", False, False, False),
    ("mixup", True, False, False),
    ("color_jitter", False, True, False),
    ("random_erasing", False, False, True),
    ("all", True, True, True),
)


def write_comparison(rows, output_dir):
    with (output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(9, 5))
    for row in rows:
        with (output_dir / row["run_dir"] / "history.csv").open(encoding="utf-8", newline="") as file:
            history = list(csv.DictReader(file))
        ax.plot([int(item["epoch"]) for item in history],
                [float(item["val_accuracy"]) for item in history], label=row["strategy"])
    ax.set(xlabel="Epoch", ylabel="Validation accuracy", title="Augmentation comparison")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "validation_comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Compare five CIFAR-10 augmentation strategies")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--resume", action="store_true",
                        help="reuse completed strategies and rerun unfinished ones in a new directory")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--lr-scheduler", choices=("plateau", "none"), default="none")
    parser.add_argument("--lr-patience", type=int, default=2)
    parser.add_argument("--lr-factor", type=float, default=0.5)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--early-stopping-patience", type=int, default=5)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive and finite")
    if not math.isfinite(args.mixup_alpha) or args.mixup_alpha <= 0:
        parser.error("mixup alpha must be positive and finite for this comparison")
    if args.lr_patience < 0:
        parser.error("learning rate patience must be nonnegative")
    if not math.isfinite(args.lr_factor) or not 0 < args.lr_factor < 1:
        parser.error("learning rate factor must be finite and between 0 and 1")
    if args.early_stopping_patience < 0:
        parser.error("early stopping patience must be nonnegative")
    if not math.isfinite(args.early_stopping_min_delta) or args.early_stopping_min_delta < 0:
        parser.error("early stopping min delta must be finite and nonnegative")
    if args.resume and not args.output_dir:
        parser.error("--resume requires --output-dir")

    output_dir = Path(args.output_dir) if args.output_dir else (
        Path("runs") / f"comparison_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    config_path = output_dir / "comparison_config.json"
    if args.resume:
        saved_config = json.loads(config_path.read_text(encoding="utf-8"))
        legacy_defaults = {"lr_scheduler": "none", "lr_patience": 2, "lr_factor": 0.5}
        for key, value in vars(args).items():
            if key not in ("output_dir", "resume") and saved_config.get(key, legacy_defaults.get(key)) != value:
                parser.error(f"resume parameter {key} does not match the original comparison")
    else:
        output_dir.mkdir(parents=True, exist_ok=False)
        config_path.write_text(json.dumps(vars(args), indent=2), encoding="utf-8")
    script = Path(__file__).resolve().with_name("train.py")
    common = [
        sys.executable, "-u", str(script),
        "--data-dir", args.data_dir,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--learning-rate", str(args.learning_rate),
        "--lr-scheduler", args.lr_scheduler,
        "--lr-patience", str(args.lr_patience),
        "--lr-factor", str(args.lr_factor),
        "--early-stopping-patience", str(args.early_stopping_patience),
        "--early-stopping-min-delta", str(args.early_stopping_min_delta),
        "--seed", str(args.seed),
        "--device", args.device,
    ]
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    rows = []
    for name, mixup, color_jitter, random_erasing in STRATEGIES:
        print(f"\n=== {name} ===", flush=True)
        candidates = [output_dir / name, *sorted(output_dir.glob(f"{name}_retry[0-9]*"))]
        completed = next((path for path in candidates if (path / "summary.json").is_file()), None) if args.resume else None
        if completed is not None:
            run_dir = completed.name
            print(f"Reusing completed run: {run_dir}", flush=True)
        else:
            run_dir = name
            retry = 1
            while (output_dir / run_dir).exists() or (output_dir / f"{run_dir}.log").exists():
                run_dir = f"{name}_retry{retry}"
                retry += 1
            command = common + [
                "--output-dir", str(output_dir / run_dir),
                "--mixup-alpha", str(args.mixup_alpha if mixup else 0),
                "--color-jitter" if color_jitter else "--no-color-jitter",
                "--random-erasing" if random_erasing else "--no-random-erasing",
            ]
            with (output_dir / f"{run_dir}.log").open("x", encoding="utf-8") as log:
                process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace", env=env)
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                return_code = process.wait()
            if return_code:
                raise RuntimeError(f"Strategy {name} failed with exit code {return_code}; see {run_dir}.log")
        summary = json.loads((output_dir / run_dir / "summary.json").read_text(encoding="utf-8"))
        rows.append({
            "strategy": name,
            "run_dir": run_dir,
            "mixup": mixup,
            "color_jitter": color_jitter,
            "random_erasing": random_erasing,
            "best_val_accuracy": summary["best_val_accuracy"],
            "best_val_loss": summary["best_val_loss"],
            "test_accuracy": summary["test_accuracy"],
            "best_epoch": summary["best_epoch"],
            "epochs_completed": summary["epochs_completed"],
            "stopped_early": summary["stopped_early"],
            "training_seconds": summary["training_seconds"],
        })
        write_comparison(rows, output_dir)
        print(f"Comparison updated: {output_dir / 'comparison.csv'}", flush=True)


if __name__ == "__main__":
    main()
