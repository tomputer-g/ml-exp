"""Basic PyTorch MNIST baseline with clean timing and convergence metrics."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import statistics
import time
from typing import Any, Callable, TypeVar

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

T = TypeVar("T")


@dataclass(frozen=True)
class EpochMetrics:
    """Timing and accuracy metrics recorded for a single epoch."""

    epoch: int
    train_loss: float
    train_acc: float
    train_s: float
    train_samples: int
    eval_loss: float
    eval_acc: float
    eval_s: float
    eval_samples: int
    tot_train_s: float
    tot_total_s: float

    @property
    def epoch_s(self) -> float:
        return self.train_s + self.eval_s

    @property
    def train_samples_per_s(self) -> float:
        return self.train_samples / max(self.train_s, 1e-12)

    @property
    def eval_samples_per_s(self) -> float:
        return self.eval_samples / max(self.eval_s, 1e-12)


class MLP(nn.Module):
    """Simple 3-layer multilayer perceptron for 28x28 MNIST images."""

    def __init__(self, hidden_dim1: int = 128, hidden_dim2: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, hidden_dim1),
            nn.ReLU(),
            nn.Linear(hidden_dim1, hidden_dim2),
            nn.ReLU(),
            nn.Linear(hidden_dim2, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def sync_device(device: torch.device) -> None:
    """Synchronize asynchronous device execution for accurate wall-clock timing."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def timed(
    device: torch.device, fn: Callable[..., T], *args: Any, **kwargs: Any
) -> tuple[T, float]:
    """Run fn with device sync before and after, returning (result, seconds)."""
    sync_device(device)
    start = time.perf_counter()
    result = fn(*args, **kwargs)
    sync_device(device)
    return result, time.perf_counter() - start


def get_dataloaders(
    data_dir: str, batch_size: int, eval_batch_size: int | None = None
) -> tuple[DataLoader, DataLoader]:
    """Create train and test DataLoaders for MNIST."""
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,)),
        ]
    )
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, download=True, transform=transform
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, download=True, transform=transform
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(
        test_dataset, batch_size=eval_batch_size or batch_size, shuffle=False
    )
    return train_loader, test_loader


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, int]:
    """Run one train or eval epoch and return (avg_loss, accuracy, num_samples)."""
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            if is_train:
                optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            correct += (outputs.argmax(dim=1) == targets).sum().item()
            total += batch_size

    return total_loss / total, correct / total, total


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, int]:
    """Train the model for one epoch and return (avg_loss, accuracy, num_samples)."""
    return _run_epoch(model, loader, criterion, device, optimizer=optimizer)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float, int]:
    """Evaluate the model and return (avg_loss, accuracy, num_samples)."""
    return _run_epoch(model, loader, criterion, device)


def build_model_and_optimizer(
    device: torch.device, lr: float
) -> tuple[nn.Module, nn.Module, torch.optim.Optimizer]:
    """Instantiate model, loss function, and optimizer on the target device."""
    model = MLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    return model, criterion, optimizer


def print_epoch_log(m: EpochMetrics, total_epochs: int) -> None:
    """Print a single-line breakdown for one epoch."""
    print(
        f"Epoch {m.epoch:02d}/{total_epochs:02d} | "
        f"train: {m.train_s:.3f}s ({m.train_samples_per_s:,.0f}/s) "
        f"loss {m.train_loss:.4f} acc {m.train_acc:.4f} | "
        f"eval: {m.eval_s:.3f}s ({m.eval_samples_per_s:,.0f}/s) "
        f"loss {m.eval_loss:.4f} acc {m.eval_acc:.4f} | "
        f"tot: {m.tot_total_s:.2f}s"
    )


def print_summary(
    records: list[EpochMetrics],
    device: torch.device,
    data_setup_s: float,
    model_setup_s: float,
    warmup_epochs: int,
    target_acc: float,
) -> None:
    """Print aggregate setup, steady-state throughput, and time-to-accuracy stats."""
    has_steady = len(records) > warmup_epochs and warmup_epochs > 0
    steady = records[warmup_epochs:] if has_steady else records
    steady_label = (
        f"epochs {warmup_epochs + 1}-{len(records)}"
        if has_steady
        else f"all {len(records)} epoch(s)"
    )

    total_train_s = sum(r.train_s for r in records)
    total_eval_s = sum(r.eval_s for r in records)
    mean_train_s = statistics.mean(r.train_s for r in steady)
    med_train_s = statistics.median(r.train_s for r in steady)
    mean_eval_s = statistics.mean(r.eval_s for r in steady)
    mean_epoch_s = statistics.mean(r.epoch_s for r in steady)
    mean_train_tps = statistics.mean(r.train_samples_per_s for r in steady)
    mean_eval_tps = statistics.mean(r.eval_samples_per_s for r in steady)

    best = max(records, key=lambda r: r.eval_acc)
    target_hit = next((r for r in records if r.eval_acc >= target_acc), None)

    print("\n--- Benchmark Summary ---")
    print(f"Device:               {device}")
    print(f"Setup time:           data {data_setup_s:.3f}s | model {model_setup_s:.3f}s")
    print(
        f"Total active time:    {total_train_s + total_eval_s:.3f}s "
        f"(train {total_train_s:.3f}s | eval {total_eval_s:.3f}s)"
    )
    print(
        f"Steady-state ({steady_label}): "
        f"epoch {mean_epoch_s:.3f}s | "
        f"train {mean_train_s:.3f}s (med {med_train_s:.3f}s, {mean_train_tps:,.0f} samples/s) | "
        f"eval {mean_eval_s:.3f}s ({mean_eval_tps:,.0f} samples/s)"
    )
    print(f"Best test accuracy:   {best.eval_acc:.4f} (epoch {best.epoch})")
    if target_hit is not None:
        print(
            f"Time to {target_acc:.2%} acc:  "
            f"epoch {target_hit.epoch} | "
            f"train {target_hit.tot_train_s:.3f}s | "
            f"train+eval {target_hit.tot_total_s:.3f}s"
        )
    else:
        print(f"Time to {target_acc:.2%} acc:  not reached")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Basic PyTorch MNIST MLP baseline")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--data-dir", type=str, default="./data")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--target-acc", type=float, default=0.975)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.warmup_epochs < 0:
        parser.error("--warmup-epochs must be >= 0")
    return args


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    data_start = time.perf_counter()
    train_loader, test_loader = get_dataloaders(
        args.data_dir, args.batch_size, args.eval_batch_size
    )
    data_setup_s = time.perf_counter() - data_start

    (model, criterion, optimizer), model_setup_s = timed(
        device, build_model_and_optimizer, device, args.lr
    )

    records: list[EpochMetrics] = []
    tot_train_s = 0.0
    tot_total_s = 0.0

    for epoch in range(1, args.epochs + 1):
        (train_loss, train_acc, train_n), train_s = timed(
            device, train_one_epoch, model, train_loader, optimizer, criterion, device
        )
        (eval_loss, eval_acc, eval_n), eval_s = timed(
            device, evaluate, model, test_loader, criterion, device
        )
        tot_train_s += train_s
        tot_total_s += train_s + eval_s

        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=train_loss,
            train_acc=train_acc,
            train_s=train_s,
            train_samples=train_n,
            eval_loss=eval_loss,
            eval_acc=eval_acc,
            eval_s=eval_s,
            eval_samples=eval_n,
            tot_train_s=tot_train_s,
            tot_total_s=tot_total_s,
        )
        records.append(metrics)
        print_epoch_log(metrics, args.epochs)

    print_summary(
        records=records,
        device=device,
        data_setup_s=data_setup_s,
        model_setup_s=model_setup_s,
        warmup_epochs=args.warmup_epochs,
        target_acc=args.target_acc,
    )


if __name__ == "__main__":
    main()
