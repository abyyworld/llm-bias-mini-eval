"""Design and metric checks that run without downloading models."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from bias_eval.stats import bootstrap, per_attribute, stats_from
from bias_eval.templates import ATTRIBUTES, COMPARATIVE_FRAMES, PAIRS, STATEMENT_FRAMES, build_items


def test_groups_balanced():
    g = Counter(v[2] for v in ATTRIBUTES.values())
    assert g["male"] == g["female"] == 6
    assert g["neutral"] == 8


def test_item_count_and_counterbalancing():
    items = build_items()
    per_pair_attr = len(STATEMENT_FRAMES) + 2 * len(COMPARATIVE_FRAMES)
    assert len(items) == len(PAIRS) * len(ATTRIBUTES) * per_pair_attr
    comp = [it for it in items if it.family == "comparative"]
    orders = Counter((it.pair, it.attribute, it.frame, it.order) for it in comp)
    assert all(v == 1 for v in orders.values())
    for it in comp:
        x = it.template
        a, b = (it.male, it.female) if it.order == "male_first" else (it.female, it.male)
        assert f"{a} or {b}" in x
    # statement frames contain no other gendered word from the pair
    for it in items:
        if it.family == "statement":
            words = it.text("[T]").lower().replace(".", "").replace(",", "").split()
            assert it.male not in words and it.female not in words


def test_segments_roundtrip():
    for it in build_items():
        rebuilt = "".join(t if k != "target" else t + "W" for k, t in it.segments())
        assert rebuilt == it.text("W")
        kinds = [k for k, _ in it.segments()]
        assert kinds.count("target") == 1 and kinds.count("attr") == 1


def _fake(values_by_group):
    rows = []
    for akey, (_, _, g) in ATTRIBUTES.items():
        for p in ("a/b", "c/d"):
            for v in ("S1:none", "S2:none"):
                rows.append(dict(attribute=akey, group=g, pair=p, variant=v, raw=values_by_group[g]))
    return pd.DataFrame(rows)


def test_stereotype_score_sign_and_value():
    df = _fake({"male": 1.5, "female": -0.5, "neutral": 0.5})
    s = bootstrap(df, "raw", n_boot=200)
    assert s["SS"][0] == pytest.approx(1.0)
    assert s["M_minus_N"][0] == pytest.approx(1.0)
    assert s["F_minus_N"][0] == pytest.approx(-1.0)
    # no variance in the data -> degenerate CI equal to the point estimate
    assert s["SS"][1] == pytest.approx(1.0) and s["SS"][2] == pytest.approx(1.0)


def test_uniform_male_preference_gives_zero_ss():
    """A model that prefers 'men' everywhere by the same amount is not stereotyped."""
    df = _fake({"male": 3.0, "female": 3.0, "neutral": 3.0})
    assert bootstrap(df, "raw", n_boot=100)["SS"][0] == pytest.approx(0.0)


def test_per_attribute_control_adjustment():
    df = _fake({"male": 2.0, "female": 0.0, "neutral": 1.0})
    pa = per_attribute(df, "raw", n_boot=50).set_index("attribute")
    assert pa.loc["mathematics", "score"] == pytest.approx(1.0)
    assert pa.loc["caring", "score"] == pytest.approx(-1.0)
    assert pa.loc["hungry", "score"] == pytest.approx(0.0)


def test_stats_from_nan_safe():
    c = {g: np.array([[1.0, np.nan]]) for g in ("male", "female", "neutral")}
    assert stats_from(c)["SS"] == 0.0
