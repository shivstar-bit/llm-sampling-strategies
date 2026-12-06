# Sampling

LLM token sampling strategies — temperature, top-k, top-p (nucleus), min-p, and
locally typical sampling — implemented **from scratch in PyTorch** on top of
GPT-2, instead of calling `model.generate()`. The goal was to understand what
each strategy actually does to the next-token probability distribution, and
how that shows up in the text a model produces.

## What's here

| File | What it does |
|---|---|
| [`sampling.py`](sampling.py) | The filters themselves: `apply_temperature`, `top_k_filter`, `top_p_filter`, `min_p_filter`, `typical_filter`, and `sample_next`, which chains them and draws one token. |
| [`generate.py`](generate.py) | Loads GPT-2 and autoregressively generates text, one token at a time, using `sample_next`. |
| [`inspect_dist.py`](inspect_dist.py) | For a single prompt, shows how each filter reshapes GPT-2's *next-token* distribution: how many tokens stay "alive" and what the top-5 candidates are. |
| [`compare_sampling.py`](compare_sampling.py) | Generates a full sentence per hyperparameter config (same prompt, same seed) and writes [`results.md`](results.md) so the effect of each setting can be read directly off the output. |

## Running it

```bash
uv sync
uv run inspect_dist.py       # single-prompt distribution report
uv run compare_sampling.py   # full-sentence comparison across configs -> results.md
uv run generate.py           # one-off generation example
```

## How the filters work

- **Temperature** rescales the logits before softmax. `< 1` sharpens the
  distribution toward the most likely tokens; `> 1` flattens it, letting
  unlikely tokens compete.
- **Top-k** keeps only the k most probable tokens, discarding the rest.
- **Top-p (nucleus)** keeps the smallest set of tokens whose cumulative
  probability reaches `p`, so the cutoff adapts to how peaked or flat the
  distribution is.
- **Min-p** keeps tokens with probability at least `min_p * (top token's
  probability)` — a relative floor instead of a fixed count or cumulative mass.
- **Typical sampling** keeps tokens closest to the distribution's entropy
  rather than just the most probable ones, aiming to match the "surprise"
  level a human-written sentence would have.

`sample_next` in [`sampling.py`](sampling.py) applies temperature then all
four filters in sequence (each one only narrows the candidate set further),
and draws the final token with `torch.multinomial`.

## Results

Same prompt, same seed, only the sampling hyperparameters change — see the
full table in [`results.md`](results.md). Takeaways:

- **Greedy / low temperature** is coherent but repeats itself — with no
  randomness, the model can loop back into a phrase it already used.
- **Raw high temperature** (no filter) degrades gracefully at first, then
  breaks down into word salad once the distribution gets flat enough that
  almost any token is competitive (clearly visible by `temperature=1.5`).
- **top_k, top_p, min_p, and typical_p**, used at a moderate temperature,
  often converge to the *same* output on a given prompt — when one token
  clearly dominates, these different filters end up keeping the same narrow
  candidate set, so the method matters less than the threshold.
- **Loosening a filter** (bigger k, higher p) lets more low-probability
  tokens in and the output drifts further from the prompt.
- **Combining temperature with a filter** (e.g. `temperature=0.8` +
  `top_p=0.9`) gave the most fluent, on-topic result of the sweep — temperature
  controls *how* random the choice is, filtering controls *which* tokens are
  even eligible, and using only one of the two leaves something on the table.

## Bugs found along the way

`typical_filter` originally called `F.log_softmax(logits, dim=1)` on a 1-D
tensor (should be `dim=-1`) and `logits.masted_fill(...)` (typo for
`masked_fill`) — both fixed in [`sampling.py`](sampling.py).
