"""Autoregressive text generation from GPT-2, using the sampling strategies in sampling.py."""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from sampling import sample_next


MODEL_NAME = "gpt2"
tok = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).eval()


@torch.no_grad()
def generate(prompt, max_new=50, seed=None, **sampling_kwargs):
    """Generate up to max_new tokens after prompt using the given sampling_kwargs (see sample_next)."""
    if seed is not None:
        torch.manual_seed(seed)
    ids = tok(prompt, return_tensors="pt").input_ids
    out = model(ids, use_cache=True)
    past = out.past_key_values
    logits = out.logits[0, -1]
    generated = []
    for _ in range(max_new):
        next_id = sample_next(logits, **sampling_kwargs)
        if next_id.item() == tok.eos_token_id:
            break
        generated.append(next_id.item())
        out = model(next_id.view(1, 1), past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[0, -1]
    return prompt + tok.decode(generated)


if __name__ == "__main__":
    print(generate("the future of artificial intelligence is", temperature=0.8, top_p=0.9, seed=42))
