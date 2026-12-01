import argparse
import csv
import json
import random
import time
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


class BasicCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class EarlyStopping:
    def __init__(self, patience, min_delta):
        self.patience = patience
        self.min_delta = min_delta
        self.best_accuracy = None
        self.bad_epochs = 0

    def step(self, accuracy):
        if self.patience == 0:
            return False
        if (self.best_accuracy is None
                or (accuracy > self.best_accuracy and accuracy - self.best_accuracy >= self.min_delta)):
            self.best_accuracy = accuracy
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def load_checkpoint(path, device):
    # PyTorch 2.0's weights-only loader internally triggers this deprecation warning.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="TypedStorage is deprecated\\.", category=UserWarning)
        return torch.load(path, map_location=device, weights_only=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def stratified_split(targets, seed):
    labels = np.asarray(targets)
    rng = np.random.default_rng(seed)
    train_indices, val_indices = [], []
    for label in range(10):
        indices = rng.permutation(np.flatnonzero(labels == label))
        if len(indices) != 5000:
            raise ValueError(f"Expected 5000 training images for class {label}, got {len(indices)}")
        val_indices.extend(indices[:1000].tolist())
        train_indices.extend(indices[1000:].tolist())
    return train_indices, val_indices


def build_loaders(data_dir, batch_size, seed, device, color_jitter=True, random_erasing=True):
    normalize = transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    train_transforms = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    if color_jitter:
        train_transforms.append(transforms.ColorJitter(brightness=0.2, contrast=0.2))
    train_transforms.extend([transforms.ToTensor(), normalize])
    if random_erasing:
        train_transforms.append(transforms.RandomErasing(p=0.5))
    train_transform = transforms.Compose(train_transforms)
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    train_data = datasets.CIFAR10(data_dir, train=True, download=True, transform=train_transform)
    val_data = datasets.CIFAR10(data_dir, train=True, download=False, transform=eval_transform)
    test_data = datasets.CIFAR10(data_dir, train=False, download=True, transform=eval_transform)
    train_indices, val_indices = stratified_split(train_data.targets, seed)
    generator = torch.Generator().manual_seed(seed)
    options = {"batch_size": batch_size, "num_workers": 0, "pin_memory": device.type == "cuda"}
    train_loader = DataLoader(Subset(train_data, train_indices), shuffle=True, generator=generator, **options)
    val_loader = DataLoader(Subset(val_data, val_indices), shuffle=False, **options)
    test_loader = DataLoader(test_data, shuffle=False, **options)
    return train_loader, val_loader, test_loader, test_data


def run_epoch(model, loader, criterion, device, optimizer=None, mixup_alpha=0.0):
    training = optimizer is not None
    model.train(training)
    loss_sum, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            mixup = training and mixup_alpha > 0 and labels.size(0) > 1
            if mixup:
                weight = np.random.beta(mixup_alpha, mixup_alpha)
                indices = torch.randperm(labels.size(0), device=device)
                images = weight * images + (1 - weight) * images[indices]
                paired_labels = labels[indices]
            outputs = model(images)
            if mixup:
                loss = weight * criterion(outputs, labels) + (1 - weight) * criterion(outputs, paired_labels)
            else:
                loss = criterion(outputs, labels)
            if training:
                loss.backward()
                optimizer.step()
            size = labels.size(0)
            loss_sum += loss.item() * size
            predictions = outputs.argmax(dim=1)
            if mixup:
                correct += (weight * (predictions == labels).sum().item()
                            + (1 - weight) * (predictions == paired_labels).sum().item())
            else:
                correct += (predictions == labels).sum().item()
            count += size
    return loss_sum / count, correct / count


def save_history(history, output_dir):
    with (output_dir / "history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for axis, metric, ylabel in zip(axes, ("loss", "accuracy"), ("Loss", "Accuracy")):
        for split in ("train", "val"):
            axis.plot([row["epoch"] for row in history], [row[f"{split}_{metric}"] for row in history], label=split)
        axis.set(xlabel="Epoch", ylabel=ylabel)
        axis.grid(alpha=0.3)
        axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def evaluate_test(model, loader, test_data, device, output_dir):
    model.eval()
    predictions, labels_all, confidence = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            logits = model(images.to(device))
            probabilities = logits.softmax(dim=1)
            conf, pred = probabilities.max(dim=1)
            predictions.extend(pred.cpu().tolist())
            confidence.extend(conf.cpu().tolist())
            labels_all.extend(labels.tolist())
    labels_all, predictions = np.array(labels_all), np.array(predictions)
    matrix = np.zeros((10, 10), dtype=np.int64)
    np.add.at(matrix, (labels_all, predictions), 1)
    class_accuracy = np.diag(matrix) / matrix.sum(axis=1)
    total_accuracy = float((predictions == labels_all).mean())
    classes = test_data.classes

    with (output_dir / "confusion_matrix.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *classes])
        for name, row in zip(classes, matrix):
            writer.writerow([name, *row.tolist()])
    with (output_dir / "class_accuracy.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "correct", "total", "accuracy"])
        for i, name in enumerate(classes):
            writer.writerow([name, int(matrix[i, i]), int(matrix[i].sum()), float(class_accuracy[i])])
        writer.writerow(["overall", int(np.trace(matrix)), int(matrix.sum()), total_accuracy])

    fig, ax = plt.subplots(figsize=(10, 8))
    image = ax.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=ax, label="Number of images")
    ax.set(xticks=range(10), yticks=range(10), xticklabels=classes, yticklabels=classes,
           xlabel="Predicted label", ylabel="True label", title="CIFAR-10 confusion matrix")
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
    threshold = matrix.max() / 2
    for i in range(10):
        for j in range(10):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > threshold else "black", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    wrong = np.flatnonzero(predictions != labels_all)
    with (output_dir / "misclassifications.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["test_index", "true_label", "predicted_label", "predicted_confidence"])
        for i in wrong:
            writer.writerow([int(i), classes[labels_all[i]], classes[predictions[i]], confidence[i]])
    if len(wrong):
        fig, axes = plt.subplots(3, 4, figsize=(12, 9))
        for axis, index in zip(axes.flat, wrong[:12]):
            axis.imshow(test_data.data[index])
            axis.set_title(f"True: {classes[labels_all[index]]}\nPred: {classes[predictions[index]]}")
            axis.axis("off")
        for axis in axes.flat[min(len(wrong), 12):]:
            axis.axis("off")
        fig.tight_layout()
        fig.savefig(output_dir / "misclassifications.png", dpi=150)
        plt.close(fig)
    return total_accuracy, class_accuracy


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate a basic CIFAR-10 CNN")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--lr-scheduler", choices=("plateau", "none"), default="plateau",
                        help="reduce learning rate when validation loss plateaus")
    parser.add_argument("--lr-patience", type=int, default=2,
                        help="scheduler patience in epochs")
    parser.add_argument("--lr-factor", type=float, default=0.5,
                        help="factor applied when the learning rate is reduced")
    parser.add_argument("--mixup-alpha", type=float, default=0.2,
                        help="MixUp beta distribution parameter; set to 0 to disable")
    parser.add_argument("--color-jitter", action=argparse.BooleanOptionalAction, default=True,
                        help="enable or disable brightness and contrast jitter")
    parser.add_argument("--random-erasing", action=argparse.BooleanOptionalAction, default=True,
                        help="enable or disable random erasing")
    parser.add_argument("--early-stopping-patience", type=int, default=5,
                        help="epochs without meaningful validation accuracy improvement; 0 disables early stopping")
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.001,
                        help="minimum absolute validation accuracy improvement to reset early stopping")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or not np.isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("epochs, batch size, and learning rate must be positive and finite")
    if not np.isfinite(args.mixup_alpha) or args.mixup_alpha < 0:
        parser.error("mixup alpha must be finite and nonnegative")
    if args.lr_patience < 0:
        parser.error("learning rate patience must be nonnegative")
    if not np.isfinite(args.lr_factor) or not 0 < args.lr_factor < 1:
        parser.error("learning rate factor must be finite and between 0 and 1")
    if args.early_stopping_patience < 0:
        parser.error("early stopping patience must be nonnegative")
    if not np.isfinite(args.early_stopping_min_delta) or args.early_stopping_min_delta < 0:
        parser.error("early stopping min delta must be finite and nonnegative")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the GPU PyTorch installation or explicitly use --device cpu.")
    device = torch.device(args.device)
    set_seed(args.seed)
    output_dir = Path(args.output_dir) if args.output_dir else Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=False)
    train_loader, val_loader, test_loader, test_data = build_loaders(
        args.data_dir, args.batch_size, args.seed, device, args.color_jitter, args.random_erasing
    )
    model = BasicCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = (torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
    ) if args.lr_scheduler == "plateau" else None)
    config = vars(args) | {
        "device_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "train_size": len(train_loader.dataset),
        "validation_size": len(val_loader.dataset),
        "test_size": len(test_loader.dataset),
        "parameters": sum(p.numel() for p in model.parameters()),
    }
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"Device: {config['device_name']}; output: {output_dir}", flush=True)
    best_accuracy, best_loss, best_epoch = -1.0, float("inf"), 0
    early_stopping = EarlyStopping(args.early_stopping_patience, args.early_stopping_min_delta)
    stopped_early = False
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        learning_rate = optimizer.param_groups[0]["lr"]
        train_loss, train_accuracy = run_epoch(model, train_loader, criterion, device, optimizer, args.mixup_alpha)
        val_loss, val_accuracy = run_epoch(model, val_loader, criterion, device)
        history.append({"epoch": epoch, "train_loss": train_loss, "train_accuracy": train_accuracy,
                        "val_loss": val_loss, "val_accuracy": val_accuracy, "learning_rate": learning_rate})
        save_history(history, output_dir)
        if val_accuracy > best_accuracy or (val_accuracy == best_accuracy and val_loss < best_loss):
            best_accuracy, best_loss, best_epoch = val_accuracy, val_loss, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": config}, output_dir / "best_model.pt")
        print(f"Epoch {epoch:02d}/{args.epochs}: train loss={train_loss:.4f} acc={train_accuracy:.4f}; "
              f"val loss={val_loss:.4f} acc={val_accuracy:.4f}; lr={learning_rate:.6g}", flush=True)
        if scheduler is not None:
            scheduler.step(val_loss)
            next_lr = optimizer.param_groups[0]["lr"]
            if next_lr < learning_rate:
                print(f"Learning rate reduced to {next_lr:.6g} for the next epoch.", flush=True)
        if early_stopping.step(val_accuracy) and epoch < args.epochs:
            stopped_early = True
            print(f"Early stopping at epoch {epoch}: validation accuracy has not improved by "
                  f"{args.early_stopping_min_delta:g} for {args.early_stopping_patience} epochs.", flush=True)
            break
    training_seconds = time.perf_counter() - started
    checkpoint = load_checkpoint(output_dir / "best_model.pt", device)
    model.load_state_dict(checkpoint["model"])
    total_accuracy, class_accuracy = evaluate_test(model, test_loader, test_data, device, output_dir)
    summary = {"best_epoch": best_epoch, "epochs_completed": len(history), "stopped_early": stopped_early,
               "best_val_accuracy": best_accuracy, "best_val_loss": best_loss,
               "test_accuracy": total_accuracy, "training_seconds": training_seconds,
               "class_accuracy": dict(zip(test_data.classes, class_accuracy.tolist()))}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Best epoch: {best_epoch}; test accuracy: {total_accuracy:.4f}; output: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
