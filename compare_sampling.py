"""Generate full sentences from the same prompt/seed under different sampling
hyperparameters, then print and save a side-by-side comparison so the effect
of each strategy can be read directly off the output.
"""

from pathlib import Path

from generate import generate

PROMPT = "the future of artificial intelligence is"
MAX_NEW = 40
SEED = 42  # same seed for every config, so only the sampling params change

CONFIGS = [
    ("greedy", dict(temperature=0.0)),
    ("temperature=0.3", dict(temperature=0.3)),
    ("temperature=0.7", dict(temperature=0.7)),
    ("temperature=1.0", dict(temperature=1.0)),
    ("temperature=1.5", dict(temperature=1.5)),
    ("top_k=5", dict(temperature=1.0, top_k=5)),
    ("top_k=50", dict(temperature=1.0, top_k=50)),
    ("top_p=0.9", dict(temperature=1.0, top_p=0.9)),
    ("top_p=0.95", dict(temperature=1.0, top_p=0.95)),
    ("min_p=0.05", dict(temperature=1.0, min_p=0.05)),
    ("typical_p=0.9", dict(temperature=1.0, typical_p=0.9)),
    ("temp=0.8 + top_p=0.9", dict(temperature=0.8, top_p=0.9)),
]

REPORT_PATH = Path(__file__).parent / "results.md"


def run():
    results = []
    for name, params in CONFIGS:
        text = generate(PROMPT, max_new=MAX_NEW, seed=SEED, **params)
        results.append((name, params, text))
    return results


def render_markdown(results):
    lines = [
        "# Sampling comparison results",
        "",
        f"Prompt: `{PROMPT}`  |  seed: `{SEED}`  |  max_new: `{MAX_NEW}`",
        "",
        "| Config | Params | Generated text |",
        "|---|---|---|",
    ]
    for name, params, text in results:
        clean_text = text.replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {name} | `{params}` | {clean_text} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    results = run()

    print("\n" + "=" * 100)
    print("SUMMARY: generated text per hyperparameter config")
    print("=" * 100)
    for name, params, text in results:
        print(f"\n[{name}]  params={params}")
        print(f"  -> {text}")

    REPORT_PATH.write_text(render_markdown(results), encoding="utf-8")
    print(f"\nSaved markdown report to {REPORT_PATH}")
