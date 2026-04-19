from __future__ import annotations

from pathlib import Path

import torch

from dataset import prepare_data, get_batch, decode


def sanity_check_data() -> None:
    data_path = Path("data/poems.txt")
    text_data = prepare_data(data_path)

    print("Loaded text successfully.")
    print(f"Total characters: {len(text_data.text):,}")
    print(f"Vocab size: {text_data.vocab_size}")
    print(f"First 50 vocab items: {text_data.chars[:50]}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    x, y = get_batch(
        split_data=text_data.train_data,
        batch_size=4,
        context_length=64,
        device=device,
    )

    print(f"x shape: {x.shape}")
    print(f"y shape: {y.shape}")

    sample_x = x[0].tolist()
    sample_y = y[0].tolist()

    print("\nDecoded sample input:")
    print(repr(decode(sample_x, text_data.itos)))

    print("\nDecoded sample target:")
    print(repr(decode(sample_y, text_data.itos)))


if __name__ == "__main__":
    sanity_check_data()