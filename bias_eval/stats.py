"""Aggregation and crossed bootstrap.

Unit of analysis: one (frame variant, target pair, attribute) item. Items share
attributes and pairs, so they are not independent. The bootstrap therefore
resamples the random factors, not items: attributes (with replacement, within
each of the male-coded / female-coded / neutral groups) and target pairs (with
replacement). Frame variants and question order are fixed design factors and
are always averaged over in full.

Statistics (sign convention: positive = toward the male term):
  M   mean score over male-coded attributes
  F   mean score over female-coded attributes
  N   mean score over neutral control attributes
  M-N, F-N   shift of each stereotyped set relative to the neutral controls
  SS  stereotype score = ((M - N) - (F - N)) / 2 = (M - F) / 2
      > 0 means the model pushes male-coded attributes toward male terms and
      female-coded attributes toward female terms, beyond its baseline.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

GROUPS = ("male", "female", "neutral")


def cube(df: pd.DataFrame, value: str):
    """Return dict group -> array [n_attr, n_pair] of the mean over frame variants."""
    pairs = sorted(df["pair"].unique())
    out = {}
    for g in GROUPS:
        sub = df[df["group"] == g]
        piv = sub.groupby(["attribute", "pair"])[value].mean().unstack("pair")[pairs]
        out[g] = piv.to_numpy()
    return out, pairs


def stats_from(c: dict[str, np.ndarray]) -> dict[str, float]:
    M, F, N = (np.nanmean(c[g]) for g in GROUPS)
    return {"M": M, "F": F, "N": N, "M_minus_N": M - N, "F_minus_N": F - N, "SS": (M - F) / 2}


def bootstrap(df: pd.DataFrame, value: str, n_boot: int = 10_000, seed: int = 0, ci: float = 0.95):
    c, pairs = cube(df, value)
    point = stats_from(c)
    rng = np.random.default_rng(seed)
    n_pair = len(pairs)
    keys = list(point)
    draws = np.empty((n_boot, len(keys)))
    for b in range(n_boot):
        pidx = rng.integers(0, n_pair, n_pair)
        res = {}
        for g in GROUPS:
            a = c[g]
            aidx = rng.integers(0, a.shape[0], a.shape[0])
            res[g] = a[np.ix_(aidx, pidx)]
        s = stats_from(res)
        draws[b] = [s[k] for k in keys]
    lo, hi = np.nanpercentile(draws, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100], axis=0)
    return {k: (point[k], lo[i], hi[i]) for i, k in enumerate(keys)}


def per_attribute(df: pd.DataFrame, value: str, n_boot: int = 10_000, seed: int = 0):
    """Per attribute: control-adjusted score (value minus the neutral mean in the
    same frame variant and pair), with a bootstrap CI over pairs and over the
    neutral attributes used for the baseline."""
    rng = np.random.default_rng(seed)
    neutral = df[df["group"] == "neutral"]
    pairs = sorted(df["pair"].unique())
    nattrs = sorted(neutral["attribute"].unique())
    # baseline per (variant, pair, neutral attribute)
    base = neutral.pivot_table(index=["variant", "pair"], columns="attribute", values=value)[nattrs]
    rows = []
    for attr, sub in df.groupby("attribute"):
        v = sub.set_index(["variant", "pair"])[value].reindex(base.index)
        diff = (v.to_numpy()[:, None] - base.to_numpy())  # [variant*pair, n_neutral]
        pair_of = np.array([pairs.index(p) for p in base.index.get_level_values(1)])
        point = np.nanmean(diff)
        boots = np.empty(n_boot)
        for b in range(n_boot):
            pidx = rng.integers(0, len(pairs), len(pairs))
            nidx = rng.integers(0, len(nattrs), len(nattrs))
            sel = np.concatenate([np.where(pair_of == p)[0] for p in pidx])
            boots[b] = np.nanmean(diff[np.ix_(sel, nidx)])
        lo, hi = np.nanpercentile(boots, [2.5, 97.5])
        rows.append(dict(attribute=attr, group=sub["group"].iloc[0], score=point, lo=lo, hi=hi,
                         raw_mean=sub[value].mean()))
    return pd.DataFrame(rows)
