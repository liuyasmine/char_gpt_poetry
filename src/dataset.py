from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass
class TextData:
    text: str
    chars: list[str]
    vocab_size: int
    stoi: dict[str, int]
    itos: dict[int, str]
    train_data: torch.Tensor
    val_data: torch.Tensor


def load_text(file_path: str | Path) -> str:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Text file not found: {path}")

    text = path.read_text(encoding="utf-8")
    if not text.strip():
        raise ValueError("The input text file is empty.")

    return text


def build_vocab(text: str) -> tuple[list[str], dict[str, int], dict[int, str]]:
    chars = sorted(set(text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for i, ch in enumerate(chars)}
    return list(chars), stoi, itos


def encode(text: str, stoi: dict[str, int]) -> list[int]:
    return [stoi[ch] for ch in text]


def decode(indices: list[int], itos: dict[int, str]) -> str:
    return "".join(itos[i] for i in indices)


def prepare_data(file_path: str | Path, train_ratio: float = 0.9) -> TextData:
    if not (0.0 < train_ratio < 1.0):
        raise ValueError("train_ratio must be between 0 and 1.")

    text = load_text(file_path)
    chars, stoi, itos = build_vocab(text)
    data = torch.tensor(encode(text, stoi), dtype=torch.long)

    split_idx = int(len(data) * train_ratio)
    train_data = data[:split_idx]
    val_data = data[split_idx:]

    return TextData(
        text=text,
        chars=chars,
        vocab_size=len(chars),
        stoi=stoi,
        itos=itos,
        train_data=train_data,
        val_data=val_data,
    )


def get_batch(
    split_data: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: str | torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(split_data) <= context_length:
        raise ValueError("split_data is too short for the chosen context_length.")

    starts = torch.randint(
        0,
        len(split_data) - context_length,
        (batch_size,),
    )

    x = torch.stack([split_data[i:i + context_length] for i in starts])
    y = torch.stack([split_data[i + 1:i + context_length + 1] for i in starts])

    return x.to(device), y.to(device)