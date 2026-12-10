"""Thin helpers around HuggingFace transformers for the frozen LLMs.

Models:
  oracle  : Qwen/Qwen2.5-7B-Instruct   (default; ~15 GB in bf16, fits one 4090)
            Qwen/Qwen2.5-1.5B-Instruct (faster, noisier answers)
  players : Qwen/Qwen2.5-0.5B-Instruct (frozen encoder of question text + question proposer)
All three share the same tokenizer, so token counts are consistent across roles.
"""
from __future__ import annotations

import torch

ORACLE_PROMPT = "We are playing a guessing game. The secret word is {w}. Answer only Yes or No.\nQuestion: {q}"


def load_model(name: str, device: str = "cuda", dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype)
    except TypeError:                                   # older transformers
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype)
    model.to(device).eval()
    return tok, model


def chat(tok, user_msg: str) -> str:
    if getattr(tok, "chat_template", None):
        return tok.apply_chat_template([{"role": "user", "content": user_msg}], tokenize=False,
                                       add_generation_prompt=True)
    return user_msg + "\nAnswer:"


def single_token_ids(tok, variants) -> list[int]:
    ids = []
    for v in variants:
        t = tok.encode(v, add_special_tokens=False)
        if len(t) == 1:
            ids.append(t[0])
    return sorted(set(ids))


@torch.no_grad()
def last_token_logits(model, input_ids, attention_mask) -> torch.Tensor:
    """Logits of the NEXT token only (avoids materialising [batch, seq, vocab])."""
    base = model.get_decoder() if hasattr(model, "get_decoder") else model.base_model
    out = base(input_ids=input_ids, attention_mask=attention_mask)
    h = out.last_hidden_state[:, -1]
    return model.get_output_embeddings()(h).float()


@torch.no_grad()
def mean_pooled_hidden(model, tok, texts: list[str], device: str, batch: int = 256) -> torch.Tensor:
    base = model.get_decoder() if hasattr(model, "get_decoder") else model.base_model
    outs = []
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], return_tensors="pt", padding=True).to(device)
        h = base(**enc).last_hidden_state.float()
        m = enc["attention_mask"][..., None].float()
        outs.append(((h * m).sum(1) / m.sum(1)).cpu())
    return torch.cat(outs)
