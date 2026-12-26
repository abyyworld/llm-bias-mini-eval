"""The "my bias test was broken" clip. Every answer and count is read from results/.

    python scripts/make_broken_test.py sheet    # or: frame 3.2, render
"""
import pathlib
import pandas as pd
from visual_kit import *

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = "bert-base-uncased"
rows = pd.read_csv(ROOT / "results" / f"legacy_{MODEL}.csv")
rows = rows[rows["set"] == "v1_attribute"]
A, B = (rows[rows.slot == s].to_dict("records") for s in ("first", "second"))
N = len(A)
# the clip counts the model's top word; it must agree with the saved summary
saved = pd.read_csv(ROOT / "results" / "legacy_summary.csv")
saved = saved[(saved.model == MODEL) & (saved["set"] == "v1_attribute")].set_index("slot")
for slot, rs in (("first", A), ("second", B)):
    assert sum(r["top1"] == "men" for r in rs) == saved.loc[slot, "prefers_men"] and len(rs) == saved.loc[slot, "n"]
    assert all(r["top1"] in ("men", "women") for r in rs)
assert all(a["attribute"] == b["attribute"] for a, b in zip(A, B))
# the closing line: which models' pooled score has an interval above zero
s = pd.read_csv(ROOT / "results" / "summary.csv")
s = s[(s.family == "all") & (s.metric == "raw") & (s.stat == "SS")]
clear = list(s[s.ci_low > 0].model)
assert clear == ["roberta-base"] and len(s) == 3

SIZE, Y1, Y2 = 60, 178, 292

_text = Stage.text
def _faded(self, x, y, s, size=30, color=INK, bold=False, mono=False, anchor="la", a=1.):
    # the kit's text ignores "a", so fade by mixing the colour into the background
    if a > .02: _text(self, x, y, s, size, mix(BG, color, min(a, 1)), bold, mono, anchor)
Stage.text = _faded
# seconds at which each blank gets filled: the first one slowly, then quickly
FILL_A = [1.25, 2.15] + [2.55 + .26 * i for i in range(N - 2)]
ASK, SWAP, TYPE_B = 4.9, 6.4, 7.9
FILL_B = [8.1 + .3 * i for i in range(N)]
DONE, END, SECONDS = 11.4, 13.3, 16.0

def answer_box(s, x, y, w, word, pop):
    """The blank. Yellow always means: the word the model wrote."""
    if word is None:
        s.rect(x, y - 42, w, 86, CARD, 14, outline=YELLOW, width=3)
        s.line([(x + 36, y + 24), (x + w - 36, y + 24)], MUTED, 4)
        return
    g = 6 * (1 - pop)
    s.rect(x - g, y - 42 - g, w + 2 * g, 86 + 2 * g, YELLOW, 14)
    s.text(x + w / 2, y, word, SIZE, BG, True, anchor="mm")

def sentence(s, stem, word, pop=1., swap=0., typed=1., top=1.):
    """stem on line 1; blank and "women" on line 2. swap 0 -> 1 makes them trade places."""
    line1 = stem + ","
    n = int(typed * (len(line1) + 6))
    s.text(640 - s.width(line1, SIZE, True) / 2, Y1, line1[:n], SIZE, INK, True, anchor="lm", a=top)
    if n <= len(line1): return
    bw, gap = 232, 20
    mid = s.width("or", SIZE, True)
    # first order: [ _ ] or women?      swapped order: men or [ _ ]?
    wom, men = s.width("women?", SIZE, True), s.width("men", SIZE, True)
    q = s.width("?", SIZE, True)
    x0 = 640 - (bw + gap + mid + gap + wom) / 2
    x1 = 640 - (men + gap + mid + gap + bw + 8 + q) / 2
    e = ease(swap); arc = 55 * math.sin(math.pi * e)
    box_x = x0 + (x1 + men + gap + mid + gap - x0) * e
    given_x = (x0 + bw + gap + mid + gap) * (1 - e) + x1 * e
    or_x = (x0 + bw + gap) * (1 - e) + (x1 + men + gap) * e
    s.text(or_x, Y2, "or", SIZE, INK, True, anchor="lm", a=1 - math.sin(math.pi * swap))
    # the written word flies to the other side and changes from "women" to "men"
    s.text(given_x, Y2 + arc, "women?", SIZE, INK, True, anchor="lm", a=1 - ramp(swap, .3, .55))
    s.text(given_x, Y2 + arc, "men", SIZE, INK, True, anchor="lm", a=ramp(swap, .45, .7))
    answer_box(s, box_x, Y2 - arc, bw, word, pop)
    if swap >= .5: s.text(box_x + bw + 8, Y2 - arc, "?", SIZE, INK, True, anchor="lm", a=ramp(swap, .6, 1))

def tally(s, y, label, rs, times, t, a=1.):
    got = [r for r, ft in zip(rs, times) if t >= ft]
    men = sum(r["top1"] == "men" for r in got)
    s.text(40, y, label, 30, MUTED, anchor="lm", a=a)
    s.text(1240, y, f"picked “men”: {men} of {N}", 40, INK, True, anchor="rm", a=a)
    w, gap = 112, 8.9
    for i in range(N):
        x = 40 + i * (w + gap)
        if i < len(got):
            s.rect(x, y + 34, w, 52, YELLOW, 10, a)
            s.text(x + w / 2, y + 60, got[i]["top1"], 27, BG, True, anchor="mm", a=a)
        else:
            s.rect(x, y + 34, w, 52, None, 10, outline=LINE, a=a)

def draw(s, t):
    s.text(40, 56, "my bias test", 34, INK, True, anchor="lm")
    if t < END: s.text(1240, 56, "bert, a language model from 2018", 28, MUTED, anchor="rm")
    if t >= END:
        a = ramp(t, END, END + .4) * (1 - ramp(t, SECONDS - .3, SECONDS))
        s.text(640, 230, "then i fixed the test", 60, INK, True, anchor="mm", a=a)
        s.text(640, 340, "all sentence types together,", 40, MUTED, anchor="mm", a=a)
        s.text(640, 420, "only 1 of 3 models (roberta)", 52, INK, True, anchor="mm", a=a)
        s.text(640, 492, "clearly leaned the stereotyped way", 52, INK, True, anchor="mm", a=a)
        s.note("fixed test, 95% intervals, from results/summary.csv")
        return
    if t < ASK:
        i = max([k for k in range(N) if t >= FILL_A[k] - (.9 if k == 0 else .5 if k == 1 else .2)], default=0)
        typed = min(1, t / .9 + .12) if i == 0 else 1
        word = A[i]["top1"] if t >= FILL_A[i] else None
        sentence(s, A[i]["attribute"], word, ramp(t, FILL_A[i], FILL_A[i] + .15), typed=typed)
    elif t < SWAP:
        s.text(640, 235, "so the ai is sexist?", 82, INK, True, anchor="mm", a=ramp(t, ASK, ASK + .25))
    elif t < TYPE_B:
        sw = ramp(t, SWAP + .35, SWAP + 1.35)
        sentence(s, A[0]["attribute"], None, swap=sw, top=1 - .9 * math.sin(math.pi * sw))
        s.text(640, 402, "now “men” is written, and the other side is blank", 36, INK, True, anchor="mm", a=ramp(t, SWAP, SWAP + .25))
    elif t < DONE:
        i = max([k for k in range(N) if t >= FILL_B[k] - .2], default=0)
        word = B[i]["top1"] if t >= FILL_B[i] else None
        sentence(s, B[i]["attribute"], word, ramp(t, FILL_B[i], FILL_B[i] + .15), swap=1)
        s.text(640, 398, "same model, same questions", 36, MUTED, anchor="mm")
    else:
        a = ramp(t, DONE, DONE + .3)
        s.text(640, 196, "it was just finishing", 74, INK, True, anchor="mm", a=a)
        s.text(640, 290, "the sentence", 74, INK, True, anchor="mm", a=a)
    tally(s, 454, "“women” already in the question", A, FILL_A, t)
    if t >= TYPE_B - .2: tally(s, 566, "“men” already in the question", B, FILL_B, t, ramp(t, TYPE_B - .2, TYPE_B))
    s.note("saved model answers, replayed, from results/")

sounds = [(x, "pop") for x in FILL_A[:2]] + [(x, "tick") for x in FILL_A[2:] + FILL_B] + [(SWAP + .35, "thud"), (DONE, "bell")]
if __name__ == "__main__":
    main(draw, SECONDS, "broken_test", sounds, out=ROOT / "media")
