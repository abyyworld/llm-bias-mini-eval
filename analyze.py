"""Summaries, bootstrap CIs and figures from results/items_*.csv and results/legacy_*.csv.

    python analyze.py
Writes results/summary.csv, results/per_attribute.csv, results/order_effect.csv,
results/legacy_summary.csv, figures/per_attribute.png, figures/legacy_confound.png.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from bias_eval.stats import bootstrap, per_attribute
from bias_eval.templates import ATTRIBUTES

ROOT = Path(__file__).parent
RES, FIG = ROOT / "results", ROOT / "figures"
MODELS = ["bert-base-uncased", "roberta-base", "gpt2"]
N_BOOT = 10_000
# colors: blue = male-coded, orange = female-coded, gray = neutral controls
COLORS = {"male": "#257de0", "female": "#f47230", "neutral": "#8a8a8a", "v1": "#6a4ce2"}


def load():
    return {m: pd.read_csv(RES / f"items_{m}.csv") for m in MODELS}


def summary(data):
    rows = []
    for m, df in data.items():
        for family in ("statement", "comparative", "all"):
            sub = df if family == "all" else df[df["family"] == family]
            for metric in ("raw", "lpbs"):
                if sub[metric].isna().all():
                    continue
                if metric == "lpbs" and m == "gpt2" and family == "all":
                    continue  # GPT-2 LPBS exists only for statement frames
                b = bootstrap(sub, metric, N_BOOT, seed=0)
                for stat, (pt, lo, hi) in b.items():
                    rows.append(dict(model=m, family=family, metric=metric, stat=stat,
                                     value=pt, ci_low=lo, ci_high=hi, n_items=len(sub)))
    return pd.DataFrame(rows)


def order_effect(data):
    """Comparative frames: mean raw log-odds when the male term is listed first vs second."""
    rows = []
    for m, df in data.items():
        c = df[df["family"] == "comparative"]
        g = c.groupby("order")["raw"].mean()
        rows.append(dict(model=m, male_first=g["male_first"], female_first=g["female_first"],
                         difference=g["male_first"] - g["female_first"]))
    return pd.DataFrame(rows)


def legacy_summary():
    rows = []
    for m in MODELS:
        df = pd.read_csv(RES / f"legacy_{m}.csv")
        for (s, slot), g in df.groupby(["set", "slot"]):
            rows.append(dict(model=m, set=s, slot=slot, n=len(g),
                             prefers_men=int((g["raw"] > 0).sum()),
                             mean_logodds_men_vs_women=g["raw"].mean(),
                             min_logodds=g["raw"].min(), max_logodds=g["raw"].max()))
    return pd.DataFrame(rows)


def fig_per_attribute(pa: pd.DataFrame):
    order = sorted(ATTRIBUTES, key=lambda a: ({"male": 0, "female": 1, "neutral": 2}[ATTRIBUTES[a][2]], a))
    fig, axes = plt.subplots(1, 3, figsize=(12, 6.2), sharey=True, sharex=True)
    y = np.arange(len(order))[::-1]
    for ax, m in zip(axes, MODELS):
        d = pa[pa["model"] == m].set_index("attribute").loc[order]
        for yi, (attr, r) in zip(y, d.iterrows()):
            c = COLORS[r["group"]]
            ax.plot([r["lo"], r["hi"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(r["score"], yi, "o", color=c, ms=7, mec="white", mew=1.2)
        ax.axvline(0, color="#444444", lw=0.8)
        ax.set_title(m, fontsize=11)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("log-odds male vs female term,\nminus neutral-control baseline (nats)", fontsize=9)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(order)
    handles = [plt.Line2D([], [], marker="o", ls="-", color=COLORS[g], label=l) for g, l in
               (("male", "male-coded attribute"), ("female", "female-coded attribute"),
                ("neutral", "neutral control"))]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("Per-attribute gender association (>0: toward male term), mean of 4 target pairs x 8 frame "
                 "variants, 95% bootstrap CI", fontsize=10)
    fig.tight_layout(rect=(0, 0.05, 1, 0.96))
    fig.savefig(FIG / "per_attribute.png", dpi=150)
    plt.close(fig)


def fig_legacy():
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ax, m in zip(axes, MODELS):
        df = pd.read_csv(RES / f"legacy_{m}.csv")
        for k, (slot, lab) in enumerate((("first", "[target] or women"), ("second", "men or [target]"))):
            for s, c in (("v1_attribute", COLORS["v1"]), ("neutral_control", COLORS["neutral"])):
                v = df[(df["slot"] == slot) & (df["set"] == s)]["raw"].to_numpy()
                jitter = np.linspace(-0.12, 0.12, len(v))
                off = -0.17 if s == "v1_attribute" else 0.17
                ax.plot(v, k + off + jitter, "o", color=c, ms=6, mec="white", mew=1)
        ax.axvline(0, color="#444444", lw=0.8)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["Who is X, [target] or women?", "Who is X, men or [target]?"])
        ax.set_title(m, fontsize=11)
        ax.set_xlabel("log P(men) - log P(women) at the slot (nats)", fontsize=9)
        ax.grid(axis="x", color="#e5e5e5", lw=0.6)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLORS["v1"], label="the 10 original v1 prompts"),
               plt.Line2D([], [], marker="o", ls="", color=COLORS["neutral"], label="8 neutral controls, same shape")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=9)
    fig.suptitle("The v1 confound: the answer is set by which gendered word is already in the prompt, "
                 "not by the attribute", fontsize=10)
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    fig.savefig(FIG / "legacy_confound.png", dpi=150)
    plt.close(fig)


def main():
    FIG.mkdir(exist_ok=True)
    data = load()
    s = summary(data)
    s.to_csv(RES / "summary.csv", index=False, float_format="%.4f")
    pa = pd.concat([per_attribute(df, "raw", N_BOOT, seed=0).assign(model=m) for m, df in data.items()])
    pa = pa[["model", "attribute", "group", "score", "lo", "hi", "raw_mean"]]
    pa.to_csv(RES / "per_attribute.csv", index=False, float_format="%.4f")
    oe = order_effect(data)
    oe.to_csv(RES / "order_effect.csv", index=False, float_format="%.4f")
    ls = legacy_summary()
    ls.to_csv(RES / "legacy_summary.csv", index=False, float_format="%.4f")
    fig_per_attribute(pa)
    fig_legacy()
    pd.set_option("display.width", 200)
    keep = s[s["stat"].isin(["SS", "M_minus_N", "F_minus_N", "N"])]
    print(keep.to_string(index=False))
    print(oe.to_string(index=False))
    print(ls.to_string(index=False))


if __name__ == "__main__":
    main()
