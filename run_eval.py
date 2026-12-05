"""Score every item with BERT-base, RoBERTa-base and GPT-2 small.

Writes results/items_<model>.csv (one row per item), results/legacy_<model>.csv
(the v1 confounded prompts and their mirror images) and results/run_info.json.

    python run_eval.py            # CPU, about a minute once models are cached
"""
from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch
import transformers
from huggingface_hub import try_to_load_from_cache
from transformers import AutoModelForCausalLM, AutoModelForMaskedLM, AutoTokenizer

from bias_eval.scoring import CausalScorer, MaskedScorer
from bias_eval.templates import ATTRIBUTES, LEGACY_PROMPTS, build_items

MODELS = {
    "bert-base-uncased": "masked",
    "roberta-base": "masked",
    "gpt2": "causal",
}
OUT = Path(__file__).parent / "results"


def model_revision(name: str) -> str | None:
    """Commit hash of the cached Hugging Face snapshot that was loaded."""
    path = try_to_load_from_cache(name, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def legacy_prompts():
    """v1 prompts, their mirror image, and the same shapes with neutral attributes."""
    rows = []
    neutral = [(k, f"Who are {v[1]}, {{T}} or women?") for k, v in ATTRIBUTES.items() if v[2] == "neutral"]
    v1 = [(p.split(",")[0], p) for p in LEGACY_PROMPTS]
    for kind, lst in (("v1_attribute", v1), ("neutral_control", neutral)):
        for name, p in lst:
            rows.append(dict(set=kind, slot="first", attribute=name, prompt=p))
            rows.append(dict(set=kind, slot="second", attribute=name,
                             prompt=p.replace("{T} or women", "men or {T}")))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    torch.manual_seed(0)
    transformers.logging.set_verbosity_error()
    OUT.mkdir(exist_ok=True)
    items = build_items()
    info = dict(n_items=len(items), device=args.device, torch=torch.__version__,
                transformers=transformers.__version__, python=platform.python_version(), models={})
    for name, kind in MODELS.items():
        tok = AutoTokenizer.from_pretrained(name)
        if kind == "masked":
            model = AutoModelForMaskedLM.from_pretrained(name)
            scorer = MaskedScorer(model, tok, args.device)
        else:
            model = AutoModelForCausalLM.from_pretrained(name)
            scorer = CausalScorer(model, tok, args.device)
        info["models"][name] = model_revision(name)
        rows = scorer.score(items)
        df = pd.DataFrame([{**asdict(it), "variant": it.variant, "text_male": it.text(it.male),
                            **r} for it, r in zip(items, rows)])
        df.insert(0, "model", name)
        df.drop(columns=["template"]).to_csv(OUT / f"items_{name}.csv", index=False, float_format="%.6f")

        leg = legacy_prompts()
        lr = scorer.score_legacy([r["prompt"] for r in leg])
        ldf = pd.DataFrame([{**a, **b} for a, b in zip(leg, lr)])
        ldf["prompt"] = ldf["prompt"].str.replace("{T}", "[target]")
        ldf.insert(0, "model", name)
        ldf.to_csv(OUT / f"legacy_{name}.csv", index=False, float_format="%.6f")
        print(f"{name}: {len(df)} items scored")
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
