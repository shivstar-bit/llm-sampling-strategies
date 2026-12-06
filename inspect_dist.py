"""Inspect how each sampling filter reshapes GPT-2's next-token distribution for a single prompt."""

import torch
import torch.nn.functional as F
from generate import model, tok
from sampling import *

prompt = "the capital of France is "

ids = tok(prompt, return_tensors="pt").input_ids
with torch.no_grad():
    logits = model(ids).logits[0, -1]


def report(name, lg):
    probs = F.softmax(lg, -1)
    alive = (probs > 0).sum().item()
    top = torch.topk(probs, 5)
    toks = [f"{tok.decode(i)!r}:{p:.3f}" for p, i in zip(top.values, top.indices)]
    print(f"{name:<22} alive={alive:>6}  top5={toks}")

p = F.softmax(logits, -1)
print("Entropy (nats):", -(p * p.log()).sum().item(), "\n")

report("original", logits)
for T in [0.3, 0.7, 1.0, 1.5, 2.0]:
    report(f"temperature={T}", apply_temperature(logits, T))
for k in [1, 5, 50]:
    report(f"top_k={k}", top_k_filter(logits, k))
for tp in [0.5, 0.9, 0.95]:
    report(f"top_p={tp}", top_p_filter(logits, tp))
for mp in [0.02, 0.1, 0.3]:
    report(f"min_p={mp}", min_p_filter(logits, mp))
for ty in [0.2, 0.5, 0.9]:
    report(f"typical={ty}", typical_filter(logits, ty))