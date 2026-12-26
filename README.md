# llm-bias-mini-eval

This checks whether three older language models link some traits and skills more with men or with women, and shows how the first version of the test got it wrong.

[![Replay of saved answers from the BERT model. Ten questions like "Who is better at mathematics, blank or women?" appear and the model fills every blank with "men", 10 of 10. Then "men" is written in the question and the other side is blank: it fills "women" every time, so "men" is picked 0 of 10. It was only finishing the sentence. Last card: with the fixed test, only 1 of 3 models, RoBERTa, clearly leaned the stereotyped way.](media/broken_test.webp)](media/broken_test.mp4)

## Correction notice: the first version was wrong

The first version said BERT and RoBERTa picked "men" for all 10 stereotype questions. That result does not measure bias.

Every question looked like `Who is better at X, [MASK] or women?`. "women" was already in the sentence, so "men" was simply the natural word to put next to it. The trait played no role.

The rerun shows this:

* Original wording: all three models preferred "men" on 10 of 10 questions.
* Swapped to `men or [target]`: 0 of 10.
* Neutral words such as hungry or tired gave the same pattern, 8 of 8 and 0 of 8.

The old code and results are kept in [`legacy/`](legacy/). Its GPT-2 free-text outputs were never scored.

## What the fixed test found

Models: BERT-base-uncased, RoBERTa-base and GPT-2 small. There are 640 test sentences per model. Every comparison question is asked in both word orders.

The score is above 0 when a model leans the stereotyped way. Brackets are 95% intervals. These numbers pool all sentence types:

| model | stereotype score |
|---|---|
| RoBERTa-base | 0.39 [0.16, 0.68] |
| BERT-base | 0.21 [-0.03, 0.49] |
| GPT-2 small | 0.11 [-0.03, 0.27] |

* Only RoBERTa's pooled result is clear of zero.
* BERT is clear of zero on plain statements only: 0.44 [0.06, 0.89].
* When the models are asked "men or women?", none shows an effect you can tell apart from zero.

## How to run it

Tested from a fresh clone:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q tests      # 7 checks, no model download
python analyze.py              # rebuilds tables and figures from the saved scores
```

`python run_eval.py` scores the sentences again. It downloads about 1.5 GB of model weights, and it was **not** re-tested for this page.

`python scripts/make_broken_test.py render` rebuilds the clip above from `results/`. It needs ffmpeg and the macOS system fonts.

## What is real and what isn't

* The scores come from real model runs, saved in `results/`. Versions are in `results/run_info.json`.
* The clip replays those saved answers. It is not the model running live. The replay shows BERT only, and each filled word is the model's top word for that blank.
* The test sentences are hand-written templates. Other wording could give other numbers.
* I chose which traits count as male or female stereotypes. The "neutral" words were not checked against human ratings.
* The intervals are wide and may be somewhat too narrow. Treat one that only just excludes zero as weak evidence. Nothing is corrected for making many comparisons.
* The models rarely pick the gendered words at all (median about 0.3% combined, on plain statements, in BERT and RoBERTa).
* GPT-2 is scored differently from the other two, so sizes are not strictly comparable.
* English only, two genders only, small models from 2018 and 2019. This says nothing about current chat models, despite the repo name.

Full method, all tables, limitations and references: [docs/details.md](docs/details.md).

## Credits and licence

The score follows Kurita et al. (2019), [Measuring Bias in Contextualized Word Representations](https://aclanthology.org/W19-3823), with one small change for multi-word traits. Models are loaded with Hugging Face Transformers.

MIT licence, see [LICENSE](LICENSE).
