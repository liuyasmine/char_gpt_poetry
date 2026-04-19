from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import csv
import time

import torch

from dataset import prepare_data, get_batch, decode
from model import CharGPTModel


@dataclass
class TrainConfig:
    data_path: str = "data/poems.txt"
    context_length = 256
    batch_size = 32
    n_embd = 256
    num_heads = 8
    num_layers = 6
    dropout = 0.1
    learning_rate = 3e-4
    max_steps = 20000
    eval_interval = 500
    eval_iters = 100
    sample_interval = 2000
    sample_tokens = 500
    checkpoint_interval = 2000
    out_dir: str = "outputs"
    checkpoint_dir: str = "checkpoints"
    log_file: str = "outputs/train_log_big.csv"
    resume_from: str | None = "checkpoints/checkpoint_step_10000.pt"
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


@torch.no_grad()
def estimate_loss(
    model: CharGPTModel,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    config: TrainConfig,
) -> dict[str, float]:
    model.eval()
    losses: dict[str, float] = {}

    for split_name, split_data in [("train", train_data), ("val", val_data)]:
        split_losses = torch.zeros(config.eval_iters)
        for k in range(config.eval_iters):
            x, y = get_batch(
                split_data=split_data,
                batch_size=config.batch_size,
                context_length=config.context_length,
                device=config.device,
            )
            _, loss = model(x, y)
            if loss is None:
                raise RuntimeError("Loss should not be None during evaluation.")
            split_losses[k] = loss.item()
        losses[split_name] = split_losses.mean().item()

    model.train()
    return losses


@torch.no_grad()
def generate_sample(
    model: CharGPTModel,
    itos: dict[int, str],
    device: str,
    max_new_tokens: int,
) -> str:
    model.eval()
    start = torch.zeros((1, 1), dtype=torch.long, device=device)
    generated = model.generate(start, max_new_tokens=max_new_tokens)[0].tolist()
    text = decode(generated, itos)
    model.train()
    return text


def save_checkpoint(
    model: CharGPTModel,
    optimizer: torch.optim.Optimizer,
    config: TrainConfig,
    step: int,
    text_data,
    checkpoint_path: Path,
) -> None:
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": asdict(config),
            "vocab_size": text_data.vocab_size,
            "chars": text_data.chars,
        },
        checkpoint_path,
    )


def append_log_row(log_path: Path, step: int, train_loss: float, val_loss: float) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = log_path.exists()

    with log_path.open("a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["step", "train_loss", "val_loss"])
        writer.writerow([step, train_loss, val_loss])


def main() -> None:
    config = TrainConfig()

    out_dir = Path(config.out_dir)
    checkpoint_dir = Path(config.checkpoint_dir)
    log_path = Path(config.log_file)

    out_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print("Using device:", config.device)

    text_data = prepare_data(Path(config.data_path))
    print(f"Loaded corpus with {len(text_data.text):,} characters")
    print(f"Vocab size: {text_data.vocab_size}")

    model = CharGPTModel(
        vocab_size=text_data.vocab_size,
        context_length=config.context_length,
        n_embd=config.n_embd,
        num_heads=config.num_heads,
        num_layers=config.num_layers,
        dropout=config.dropout,
    ).to(config.device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    start_step = 0

    if config.resume_from is not None:
        checkpoint = torch.load(config.resume_from, map_location=config.device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_step = int(checkpoint["step"]) + 1
        print(f"Resumed from checkpoint: {config.resume_from}")
        print(f"Resuming at step: {start_step}")

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {num_params:,}")

    start_time = time.time()

    for step in range(start_step, config.max_steps):
        if step % config.eval_interval == 0 or step == config.max_steps - 1:
            losses = estimate_loss(
                model=model,
                train_data=text_data.train_data,
                val_data=text_data.val_data,
                config=config,
            )
            elapsed = time.time() - start_time
            print(
                f"step {step:5d} | "
                f"train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | "
                f"time {elapsed:.1f}s"
            )
            append_log_row(log_path, step, losses["train"], losses["val"])

        if step > 0 and step % config.sample_interval == 0:
            sample_text = generate_sample(
                model=model,
                itos=text_data.itos,
                device=config.device,
                max_new_tokens=config.sample_tokens,
            )
            sample_path = out_dir / f"sample_step_{step}.txt"
            sample_path.write_text(sample_text, encoding="utf-8")

            print("\n")
            print(f"SAMPLE AT STEP {step}")
            print("\n")
            print(sample_text)
            print("\n")

        x, y = get_batch(
            split_data=text_data.train_data,
            batch_size=config.batch_size,
            context_length=config.context_length,
            device=config.device,
        )

        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("Loss should not be None during training.")

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step > 0 and step % config.checkpoint_interval == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_step_{step}.pt"
            save_checkpoint(
                model=model,
                optimizer=optimizer,
                config=config,
                step=step,
                text_data=text_data,
                checkpoint_path=checkpoint_path,
            )
            print(f"Saved checkpoint to: {checkpoint_path}")

    final_checkpoint_path = checkpoint_dir / "final_model.pt"
    save_checkpoint(
        model=model,
        optimizer=optimizer,
        config=config,
        step=config.max_steps - 1,
        text_data=text_data,
        checkpoint_path=final_checkpoint_path,
    )

    final_sample = generate_sample(
        model=model,
        itos=text_data.itos,
        device=config.device,
        max_new_tokens=1000,
    )
    final_sample_path = out_dir / "final_sample.txt"
    final_sample_path.write_text(final_sample, encoding="utf-8")

    print(f"Saved final checkpoint to: {final_checkpoint_path}")
    print(f"Saved final sample to: {final_sample_path}")
    print(f"Saved training log to: {log_path}")


if __name__ == "__main__":
    main()