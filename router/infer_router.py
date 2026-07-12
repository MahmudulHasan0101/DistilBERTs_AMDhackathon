"""Loads the fine-tuned DistilBERT router and predicts easy/hard for a prompt.

This never calls Fireworks - it's a local forward pass, so it costs zero
tokens under the hackathon's scoring rules. That's the entire point of
fine-tuning a router instead of asking an LLM to classify difficulty.

Model weights live in the top-level routing_model/ directory (a standard
transformers save_pretrained() output: config.json, model.safetensors,
tokenizer.json, tokenizer_config.json, vocab.txt, special_tokens_map.json).
Override with the ROUTING_MODEL_DIR env var if you want to point at a
different checkpoint without editing code.
"""
import os
from pathlib import Path

import torch
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

CHECKPOINT_DIR = Path(os.environ.get(
    "ROUTING_MODEL_DIR",
    Path(__file__).resolve().parent.parent / "routing_model",
))

_model = None
_tokenizer = None
_device = None


def _load():
    global _model, _tokenizer, _device
    if _model is not None:
        return
    if not CHECKPOINT_DIR.exists():
        raise FileNotFoundError(
            f"No router model found at {CHECKPOINT_DIR}. "
            f"Copy your trained DistilBERT checkpoint's files "
            f"(config.json, model.safetensors, tokenizer.json, "
            f"tokenizer_config.json, vocab.txt, special_tokens_map.json) "
            f"into that directory."
        )
    _device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    if torch.cuda.is_available():
        _device = torch.device("cuda")
    _tokenizer = DistilBertTokenizerFast.from_pretrained(CHECKPOINT_DIR)
    _model = DistilBertForSequenceClassification.from_pretrained(CHECKPOINT_DIR).to(_device)
    _model.eval()


def predict(prompt: str) -> str:
    """Returns "easy" or "hard"."""
    _load()
    enc = _tokenizer(prompt, truncation=True, padding=True, max_length=256, return_tensors="pt").to(_device)
    with torch.no_grad():
        logits = _model(**enc).logits
    label_id = logits.argmax(dim=-1).item()
    return "hard" if label_id == 1 else "easy"


if __name__ == "__main__":
    import sys
    print(predict(sys.argv[1] if len(sys.argv) > 1 else "What is 2 + 2?"))
