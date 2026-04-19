from __future__ import annotations

from pathlib import Path
import torch

from dataset import prepare_data, encode, decode
from model import CharGPTModel


def load_model(checkpoint_path: str | Path, data_path: str | Path, device: str):
    checkpoint = torch.load(checkpoint_path, map_location=device)

    text_data = prepare_data(data_path)

    model = CharGPTModel(
        vocab_size=text_data.vocab_size,
        context_length=256,
        n_embd=256,
        num_heads=8,
        num_layers=6,
        dropout=0.1,
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    return model, text_data


@torch.no_grad()
def generate_from_prompt(
    model: CharGPTModel,
    prompt: str,
    stoi: dict[str, int],
    itos: dict[int, str],
    device: str,
    max_new_tokens: int = 400,
) -> str:
    # make sure every char in the prompt exists in vocab
    unknown_chars = sorted(set(ch for ch in prompt if ch not in stoi))
    if unknown_chars:
        raise ValueError(f"Prompt contains unknown characters: {unknown_chars}")

    prompt_ids = encode(prompt, stoi)
    idx = torch.tensor(prompt_ids, dtype=torch.long, device=device).unsqueeze(0)

    generated_ids = model.generate(idx, max_new_tokens=max_new_tokens)[0].tolist()
    return decode(generated_ids, itos)


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"

    checkpoint_path = Path("checkpoints/final_model.pt")
    data_path = Path("data/poems.txt")

    model, text_data = load_model(checkpoint_path, data_path, device)

    prompt = """Je suis un petit oiseau qui rêve toujours,
"""

    generated_text = generate_from_prompt(
        model=model,
        prompt=prompt,
        stoi=text_data.stoi,
        itos=text_data.itos,
        device=device,
        max_new_tokens=500,
    )

    print("PROMPT:")
    print(repr(prompt))
    print("\n")
    print("GENERATED:")
    print(generated_text)

if __name__ == "__main__":
    main()