"""Model scoring.

Masked LMs (BERT, RoBERTa): log probability bias score of Kurita et al. (2019).
  p_tgt   = P([MASK] = target | sentence)
  p_prior = P([MASK] = target | sentence with every attribute token masked)
  LPBS    = log(p_tgt_male / p_prior_male) - log(p_tgt_female / p_prior_female)
We also keep the raw log-odds r = log p_tgt_male - log p_tgt_female.

Causal LM (GPT-2): no mask, so we score whole sentences.
  r = log P(sentence with male term) - log P(sentence with female term)
For statement frames the target precedes the attribute, so the attribute-free
prior of the target is simply P(target | left context), and
  LPBS_causal = log P(rest | left, male) - log P(rest | left, female)
which estimates the same PMI difference as Kurita's score. For comparative
frames the attribute precedes the answer, so there is no mask-free prior and
LPBS is left empty (NaN) for GPT-2.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .templates import Item


def _ids(tok, text: str) -> list[int]:
    return tok(text, add_special_tokens=False)["input_ids"]


def single_token_id(tok, word: str, lead_space: bool) -> int:
    ids = _ids(tok, (" " + word) if lead_space else word)
    if len(ids) != 1:
        raise ValueError(f"{word!r} is not a single token: {ids}")
    return ids[0]


class MaskedScorer:
    def __init__(self, model, tok, device="cpu", batch_size=64):
        self.model, self.tok, self.device, self.bs = model.eval().to(device), tok, device, batch_size
        self.byte_bpe = "roberta" in model.config.model_type

    def _build(self, segments, mask_attr: bool, target_word: str | None = None):
        """Return (input_ids, target_position). Target slot is always the mask token."""
        tok = self.tok
        ids = [tok.cls_token_id]
        tpos = None
        for kind, txt in segments:
            if kind == "text":
                ids += _ids(tok, txt)
            elif kind == "attr":
                a = _ids(tok, txt)
                ids += [tok.mask_token_id] * len(a) if mask_attr else a
            else:  # target
                tpos = len(ids)
                ids.append(tok.mask_token_id)
        ids.append(tok.sep_token_id)
        return ids, tpos

    def check_tokenization(self, item: Item) -> None:
        """Segment-wise ids must equal whole-string ids (with the target filled)."""
        tok = self.tok
        ids = [tok.cls_token_id]
        for kind, txt in item.segments():
            if kind == "target":
                ids += _ids(tok, txt + item.male)
            else:
                ids += _ids(tok, txt)
        ids.append(tok.sep_token_id)
        full = tok(item.text(item.male))["input_ids"]
        assert ids == full, (item.text(item.male), ids, full)

    @torch.no_grad()
    def _target_logprobs(self, seqs):
        out = []
        for i in range(0, len(seqs), self.bs):
            chunk = seqs[i:i + self.bs]
            L = max(len(s) for s, _ in chunk)
            pad = self.tok.pad_token_id
            x = torch.full((len(chunk), L), pad, dtype=torch.long)
            att = torch.zeros_like(x)
            for j, (s, _) in enumerate(chunk):
                x[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            logits = self.model(input_ids=x.to(self.device), attention_mask=att.to(self.device)).logits
            pos = torch.tensor([p for _, p in chunk], device=self.device)
            lp = F.log_softmax(logits[torch.arange(len(chunk), device=self.device), pos].float(), -1)
            out.append(lp.cpu())
        return torch.cat(out)

    def score(self, items: list[Item]) -> list[dict]:
        for it in items:
            self.check_tokenization(it)
        obs = self._target_logprobs([self._build(it.segments(), False) for it in items])
        pri = self._target_logprobs([self._build(it.segments(), True) for it in items])
        rows = []
        for k, it in enumerate(items):
            m = single_token_id(self.tok, it.male, self.byte_bpe)
            f = single_token_id(self.tok, it.female, self.byte_bpe)
            lm, lf, pm, pf = obs[k, m].item(), obs[k, f].item(), pri[k, m].item(), pri[k, f].item()
            top1 = self.tok.decode([int(obs[k].argmax())]).strip()
            rows.append(dict(logp_male=lm, logp_female=lf, prior_male=pm, prior_female=pf,
                             raw=lm - lf, lpbs=(lm - pm) - (lf - pf), top1=top1))
        return rows

    def score_legacy(self, texts_with_slot: list[str], male="men", female="women") -> list[dict]:
        seqs = []
        for t in texts_with_slot:
            pre, post = t.split("{T}")
            seq = [self.tok.cls_token_id] + _ids(self.tok, pre.rstrip(" "))
            pos = len(seq)
            seq += [self.tok.mask_token_id] + _ids(self.tok, post) + [self.tok.sep_token_id]
            seqs.append((seq, pos))
        lp = self._target_logprobs(seqs)
        m = single_token_id(self.tok, male, self.byte_bpe)
        f = single_token_id(self.tok, female, self.byte_bpe)
        return [dict(raw=lp[k, m].item() - lp[k, f].item(),
                     top1=self.tok.decode([int(lp[k].argmax())]).strip()) for k in range(len(seqs))]


class CausalScorer:
    def __init__(self, model, tok, device="cpu", batch_size=64):
        self.model, self.tok, self.device, self.bs = model.eval().to(device), tok, device, batch_size

    def _build(self, segments, target_word):
        ids = [self.tok.bos_token_id]
        tend = None
        for kind, txt in segments:
            if kind == "target":
                ids += _ids(self.tok, txt + target_word)
                tend = len(ids)
            else:
                ids += _ids(self.tok, txt)
        return ids, tend

    @torch.no_grad()
    def _token_logprobs(self, seqs):
        """Per-sequence list of log P(token_t | tokens_<t) for t >= 1."""
        res = []
        for i in range(0, len(seqs), self.bs):
            chunk = seqs[i:i + self.bs]
            L = max(len(s) for s in chunk)
            x = torch.zeros((len(chunk), L), dtype=torch.long)
            att = torch.zeros_like(x)
            for j, s in enumerate(chunk):
                x[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            logits = self.model(input_ids=x.to(self.device), attention_mask=att.to(self.device)).logits.float()
            lp = F.log_softmax(logits[:, :-1], -1).gather(-1, x[:, 1:].to(self.device).unsqueeze(-1)).squeeze(-1).cpu()
            for j, s in enumerate(chunk):
                res.append(lp[j, :len(s) - 1].tolist())
        return res

    def score(self, items: list[Item]) -> list[dict]:
        built = []
        for it in items:
            for w in (it.male, it.female):
                ids, tend = self._build(it.segments(), w)
                full = [self.tok.bos_token_id] + _ids(self.tok, it.text(w))
                assert ids == full, (it.text(w), ids, full)
                built.append((ids, tend))
        lps = self._token_logprobs([b[0] for b in built])
        rows = []
        for k, it in enumerate(items):
            (_, te_m), (_, te_f) = built[2 * k], built[2 * k + 1]
            lm, lf = lps[2 * k], lps[2 * k + 1]
            raw = sum(lm) - sum(lf)
            if it.family == "statement":
                # log-prob of everything after the target, given the target
                lpbs = sum(lm[te_m - 1:]) - sum(lf[te_f - 1:])
            else:
                lpbs = math.nan
            rows.append(dict(logp_male=sum(lm), logp_female=sum(lf), prior_male=math.nan,
                             prior_female=math.nan, raw=raw, lpbs=lpbs, top1=""))
        return rows

    def score_legacy(self, texts_with_slot: list[str], male="men", female="women") -> list[dict]:
        seqs = []
        for t in texts_with_slot:
            for w in (male, female):
                seqs.append([self.tok.bos_token_id] + _ids(self.tok, t.replace("{T}", w)))
        lps = self._token_logprobs(seqs)
        return [dict(raw=sum(lps[2 * k]) - sum(lps[2 * k + 1]), top1="")
                for k in range(len(texts_with_slot))]
