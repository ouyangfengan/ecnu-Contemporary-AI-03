import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from train import BasicCNN, load_checkpoint


def gradcam(model, image, target_class):
    activations = []

    def capture(_module, _inputs, output):
        output.retain_grad()
        activations.append(output)

    handle = model.features[8].register_forward_hook(capture)
    try:
        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(image.unsqueeze(0))
            logits[0, target_class].backward()
            features = activations[0]
            weights = features.grad.mean(dim=(2, 3), keepdim=True)
            heatmap = (weights * features).sum(dim=1, keepdim=True).relu()
            heatmap = F.interpolate(heatmap, size=image.shape[-2:], mode="bilinear", align_corners=False)
            heatmap = heatmap[0, 0].detach()
            maximum = heatmap.max()
            if maximum > 0:
                heatmap = heatmap / maximum
            return heatmap.cpu().numpy()
    finally:
        handle.remove()


def save_examples(examples, test_data, output_path):
    if not examples:
        return
    fig, axes = plt.subplots(len(examples), 2, figsize=(8, 3 * len(examples)), squeeze=False)
    for axes_row, example in zip(axes, examples):
        image = test_data.data[example["test_index"]]
        axes_row[0].imshow(image)
        axes_row[0].set_title(f"Original #{example['test_index']}")
        axes_row[1].imshow(image)
        axes_row[1].imshow(example["heatmap"], cmap="jet", vmin=0, vmax=1, alpha=0.5 * example["heatmap"])
        axes_row[1].set_title(
            f"True: {example['true_label']}; Pred: {example['predicted_label']}\n"
            f"Predicted-class Grad-CAM; confidence: {example['confidence']:.3f}"
        )
        for axis in axes_row:
            axis.axis("off")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Visualize CIFAR-10 predictions with Grad-CAM")
    parser.add_argument("--checkpoint", required=True, help="path to a trained best_model.pt")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--examples-per-group", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.examples_per_group < 1 or args.batch_size < 1:
        parser.error("examples per group and batch size must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable; use --device cpu or install CUDA-enabled PyTorch")

    device = torch.device(args.device)
    checkpoint = load_checkpoint(args.checkpoint, device)
    model = BasicCNN().to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])
    test_data = datasets.CIFAR10(args.data_dir, train=False, download=False, transform=transform)
    loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)

    output_dir = Path(args.output_dir) if args.output_dir else (
        Path("runs") / f"gradcam_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    groups = {"correct": [], "incorrect": []}
    offset = 0
    for images, labels in loader:
        images = images.to(device)
        with torch.no_grad():
            probabilities = model(images).softmax(dim=1)
            confidence, predictions = probabilities.max(dim=1)
        for i in range(len(labels)):
            label = labels[i].item()
            prediction = predictions[i].item()
            group = "correct" if label == prediction else "incorrect"
            if len(groups[group]) >= args.examples_per_group:
                continue
            groups[group].append({
                "test_index": offset + i,
                "true_label": test_data.classes[label],
                "predicted_label": test_data.classes[prediction],
                "confidence": confidence[i].item(),
                "heatmap": gradcam(model, images[i], prediction),
            })
        offset += len(labels)
        if all(len(examples) >= args.examples_per_group for examples in groups.values()):
            break

    with (output_dir / "samples.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["group", "test_index", "true_label",
                                                  "predicted_label", "confidence"])
        writer.writeheader()
        for group, examples in groups.items():
            for example in examples:
                writer.writerow({key: value for key, value in {"group": group, **example}.items()
                                 if key != "heatmap"})
            save_examples(examples, test_data, output_dir / f"gradcam_{group}.png")
    metadata = vars(args) | {"checkpoint_epoch": checkpoint.get("epoch"),
                             "target_layer": "features[8]", "target_class": "predicted",
                             "selection": "first correct and incorrect samples in test order",
                             "sample_counts": {key: len(value) for key, value in groups.items()}}
    (output_dir / "config.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Grad-CAM output: {output_dir}; sample counts: {metadata['sample_counts']}", flush=True)


if __name__ == "__main__":
    main()
