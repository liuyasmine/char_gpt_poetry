from __future__ import annotations

from pathlib import Path
import csv
import matplotlib.pyplot as plt


def read_log(csv_path: str | Path) -> tuple[list[int], list[float], list[float]]:
    steps: list[int] = []
    train_losses: list[float] = []
    val_losses: list[float] = []

    with Path(csv_path).open("r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            train_losses.append(float(row["train_loss"]))
            val_losses.append(float(row["val_loss"]))

    return steps, train_losses, val_losses


def plot_val_comparison(
    baseline_csv: str | Path,
    experiment_csv: str | Path,
    baseline_label: str,
    experiment_label: str,
    title: str,
    output_path: str | Path,
) -> None:
    steps_base, _, val_base = read_log(baseline_csv)
    steps_exp, _, val_exp = read_log(experiment_csv)

    plt.figure(figsize=(8, 5))
    plt.plot(steps_base, val_base, label=baseline_label)
    plt.plot(steps_exp, val_exp, label=experiment_label)
    plt.xlabel("Training step")
    plt.ylabel("Validation loss")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.show()

    print(f"Saved figure to: {output_path}")


def main() -> None:
    figures_dir = Path("figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    #Context length comparison
    plot_val_comparison(
        baseline_csv="outputs/train_log_baseline.csv",
        experiment_csv="outputs_ctx128/train_log_ctx128.csv",
        baseline_label="Baseline (context=256)",
        experiment_label="Experiment (context=128)",
        title="Validation loss: context length comparison",
        output_path=figures_dir / "compare_context_val_loss.png",
    )

    #Layer comparison
    plot_val_comparison(
        baseline_csv="outputs/train_log_baseline.csv",
        experiment_csv="outputs_layers4/train_log_layers4.csv",
        baseline_label="Baseline (layers=6)",
        experiment_label="Experiment (layers=4)",
        title="Validation loss: layer depth comparison",
        output_path=figures_dir / "compare_layers_val_loss.png",
    )

    #Learning rate comparison
    plot_val_comparison(
        baseline_csv="outputs/train_log_baseline.csv",
        experiment_csv="outputs_lr1e-4/train_log_lr1e-4.csv",
        baseline_label="Baseline (lr=3e-4)",
        experiment_label="Experiment (lr=1e-4)",
        title="Validation loss: learning rate comparison",
        output_path=figures_dir / "compare_lr_val_loss.png",
    )


if __name__ == "__main__":
    main()