from __future__ import annotations

from pathlib import Path

import csv
import matplotlib.pyplot as plt


def read_log(csv_path: str | Path) -> tuple[list[int], list[float], list[float]]:
    steps: list[int] = []
    train_losses: list[float] = []
    val_losses: list[float] = []

    with Path(csv_path).open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    return steps, train_losses, val_losses


def main() -> None:
    log_path = Path("outputs_lr1e-4/train_log_lr1e-4.csv")
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    steps, train_losses, val_losses = read_log(log_path)

    plt.figure(figsize=(8, 5))
    plt.plot(steps, train_losses, label="Train loss")
    plt.plot(steps, val_losses, label="Validation loss")
    plt.xlabel("Training step")
    plt.ylabel("Cross-entropy loss")
    plt.title("Training and validation loss")
    plt.legend()
    plt.tight_layout()

    output_path = figures_dir / "loss_curve_lr1e-4.png"
    plt.savefig(output_path, dpi=200)
    plt.show()

    print(f"Saved figure to: {output_path}")


if __name__ == "__main__":
    main()