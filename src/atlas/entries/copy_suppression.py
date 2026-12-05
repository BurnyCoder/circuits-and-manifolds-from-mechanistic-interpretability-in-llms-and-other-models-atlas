"""Copy suppression: GPT-2 small head L10H7 suppresses tokens that earlier layers wanted to copy.

Recomputes the weight-based and behavioural evidence of McDougall, Conmy, Rushing, McGrath, Nanda 2023
(https://arxiv.org/abs/2310.04625): if earlier layers predict a token that already appears in the context, L10H7
attends back to that earlier occurrence and writes *negatively* onto the same token's logit.
- OV test: for each source token t, push its "effective embedding" through the head's OV circuit and the unembedding;
  rank the effect on logit(t) among all output tokens (most negative = 1). Paper (§3.1): 84.70% of tokens have the
  diagonal among the 10 most negative. The paper's matrix W_U·W_OV·MLP0(W_E) has source tokens as columns, so its
  "column" ranking is the same statistic as our per-source-token ranking (independent audit 2026-11-29; an earlier
  docstring called them different). Real differences of the main row: our effective embedding adds the mean positional
  embedding, and we use 5,000 token ids (300–5,299) instead of all 50,257. Two effective embeddings exist in the
  authors' code (get_effective_embedding in callummcdougall/SERI-MATS-2023-Streamlit-pages). The notebook whose printed
  values match §3.1–3.2 (84.70%, 571 tokens outside the bottom 5%, 95.72%;
  https://github.com/callummcdougall/SERI-MATS-2023-Streamlit-pages/blob/main/transformer_lens/rs/callum2/ov_qk_circuits/section_41_42.ipynb)
  passes use_codys_without_attention_changes=False: W_E + layer-0 self-attention (no biases) + MLP0, no positional
  embedding. The paper's App. I text and the function's default (True) describe W_E + MLP0(W_E) with layer-0 attention
  ablated. The audit row uses the notebook's variant (plus b_V, b_O) and reports the App. I variant too (third
  independent audit, 2026-12-05: earlier text called the App. I variant the one behind the published numbers).
- QK test: with W_U[t] as query and the effective embedding of s as key, is the score highest for s = t? The paper's
  §3.2 calls 95.72% the share of rows whose diagonal is "the largest"; in the authors' notebook 95.72% is the share
  whose diagonal is among the row's top 10, and the diagonal is the row maximum for 71.24%. We report both statistics
  (third independent audit).
- Behaviour: on prompts like "All's fair in love and" (paper Fig. 1, §1), L10H7 attends to " love" and lowers its
  logit; zero-ablating L10H7 (the paper mean-ablates) is reported for the copied token's probability.
- Control: the same metrics for every other head in layers 10–11.
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..common.io import verdict_row, write_entry
from ..common.log import get_logger
from ..common.models import hooked
from ..common.stats import rate_str

log = get_logger()
SLUG = "copy-suppression"
HEAD = (10, 7)

PROMPTS = [
    ("All's fair in love and", " love"),
    ("The cat chased the mouse, and then the dog chased the", " mouse"),
    ("She bought apples, oranges and more", " apples"),
    ("He said hello, and she said hello", " hello"),
    ("Paris is in France. Berlin is in Germany. Madrid is in", " France"),
    ("The password is secret. Never share the", " secret"),
    ("I like tea. My brother likes coffee. My sister likes", " tea"),
    ("Monday came before Tuesday, and Tuesday came before", " Tuesday"),
    # 16 more, written before running (reports/planned-runs.md, review follow-ups 2026-11-28).
    ("I went to the bank, and after the bank I went to the", " bank"),
    ("Alice gave Bob a book, and then Bob gave the book back to", " Bob"),
    ("The river flows into the sea, and the sea meets the", " sea"),
    ("We ate pizza on Friday and pizza again on", " pizza"),
    ("London is in England. Rome is in Italy. Dublin is in", " England"),
    ("My favourite colour is blue, and my sister's favourite colour is", " blue"),
    ("He opened the door, walked through the door, and closed the", " door"),
    ("Cats chase mice, dogs chase cats, and mice chase", " mice"),
    ("The teacher asked the student, and the student asked the", " student"),
    ("First comes winter, then spring, then summer, then", " spring"),
    ("She sang a song, then another song, and finally a", " song"),
    ("Coffee in the morning, coffee at noon, and tea in the", " morning"),
    ("The king and the queen met the", " king"),
    ("Water is wet and fire is", " wet"),
    ("Up is the opposite of down, and left is the opposite of", " down"),
    ("He likes dogs more than cats, but she likes cats more than", " cats"),
]


def _word_key(s: str) -> str:
    """Word form used to compare tokens with prompt words: lower case, no surrounding whitespace, and a final 's' dropped
    from words longer than three characters (so ' doors' ~ 'door', ' passwords' ~ 'password', but ' is' stays 'is')."""
    w = s.strip().lower()
    return w[:-1] if len(w) > 3 and w.endswith("s") else w


def word_level_control(text: str, ranked_ids, decode) -> int:
    """First token id in ``ranked_ids`` (most probable first) whose word form matches no word or punctuation mark of
    ``text``; whitespace-only tokens are skipped. ``decode`` maps an id to its string.

    Third independent audit (2026-12-05; reports/planned-runs.md "Independent audit #3"): the confirmatory row's control
    is "the most probable next token that does not occur in the prompt", implemented by token id. GPT-2 gives a word a
    different id with and without a leading space or capital, so ' Alice' (id 14862) counted as absent from a prompt that
    starts with 'Alice' (id 44484), although L10H7 attends to that 'Alice'. This helper feeds only the audit row; the
    counted row keeps its pre-stated token-id filter.
    """
    import re

    words = {_word_key(w) for w in re.findall(r"[A-Za-z0-9']+|[^\sA-Za-z0-9']", text)}
    for t in ranked_ids:
        key = _word_key(decode(int(t)))
        if key and key not in words:
            return int(t)
    raise ValueError("no candidate token outside the prompt")


@torch.no_grad()
def effective_embedding(model, toks: torch.Tensor, with_pos: bool = True, with_attn: bool = True) -> torch.Tensor:
    """W_E[t] (+ mean positional embedding) (+ layer-0 self-attention) + MLP0.

    with_attn=True approximates layer-0 attention by the token attending only to itself, the variant of the authors'
    notebook that produced the §3.1–3.2 numbers (get_effective_embedding(..., use_codys_without_attention_changes=False));
    we also add b_V and b_O. with_attn=False is the paper's App. I text and that function's default: W_E + MLP0(W_E),
    attention ablated. The paper adds no positional embedding (with_pos=False)."""
    x = model.W_E[toks] + (model.W_pos.mean(0) if with_pos else 0)
    if with_attn:
        attn = model.blocks[0].attn
        v = torch.einsum("td,hdk->thk", model.blocks[0].ln1(x[:, None])[:, 0], attn.W_V) + attn.b_V
        x = x + torch.einsum("thk,hkd->td", v, attn.W_O) + attn.b_O
    x = x + model.blocks[0].mlp(model.blocks[0].ln2(x[:, None]))[:, 0]
    return x


@torch.no_grad()
def ov_qk_stats(model, head, src: torch.Tensor, emb: torch.Tensor, chunk: int = 1000) -> dict:
    """OV diagonal ranks (row-wise) and QK diagonal-max / top-10 fractions for one head over sampled tokens."""
    l, h = head
    blk = model.blocks[l]
    # OV: source effective embedding -> value -> output -> (final LN approx: divide by RMS norm) -> logits.
    xin = blk.ln1(emb[:, None])[:, 0]
    out = (xin @ blk.attn.W_V[h]) @ blk.attn.W_O[h]  # [n, d_model]
    out = out / out.norm(dim=-1, keepdim=True)  # final LayerNorm scale only rescales; rank within a row is unaffected
    # Ranks in row chunks: a full [5,000, 50,257] logit block plus its comparison mask ran the CPU rerun out of memory
    # (third independent audit, 2026-12-05). Chunking changes no value.
    ranks = []
    for i in range(0, len(src), chunk):
        logits = out[i : i + chunk] @ model.W_U  # [chunk, vocab]
        diag = logits[torch.arange(len(logits)), src[i : i + chunk]]
        ranks.append((logits < diag[:, None]).sum(-1) + 1)  # 1 = most negative
    rank = torch.cat(ranks)
    vocab = model.W_U.shape[1]
    # QK: query = unembedding of token t (what earlier layers predict), key = effective embedding of s (in context).
    q = model.W_U[:, src].T  # [n, d_model]
    q = q / q.norm(dim=-1, keepdim=True) * np.sqrt(model.cfg.d_model)  # treat as LN-normalised residual
    qh = q @ blk.attn.W_Q[h]
    kh = xin @ blk.attn.W_K[h]
    scores = qh @ kh.T  # [n_query, n_key]
    qk_diag_max = (scores.argmax(-1) == torch.arange(len(src), device=scores.device)).float().mean().item()
    # Top-10 rate as in the authors' notebook: fewer than 10 keys score above the diagonal (third independent audit).
    above = (scores > scores.diagonal()[:, None]).sum(-1)
    return {
        "rank": rank.cpu().numpy(),
        "frac_top10": (rank <= 10).float().mean().item(),
        "frac_bottom5pct": (rank <= 0.05 * vocab).float().mean().item(),
        "qk_diag_max": qk_diag_max,
        "qk_top10": (above < 10).float().mean().item(),
    }


@torch.no_grad()
def full_vocab_stats(model, head, device, chunk: int = 2048, limit: int | None = None, with_attn: bool = True) -> dict:
    """OV/QK diagonal statistics over every token (paper §3.1–3.2), in chunks so a [chunk, 50,257] block fits on the GPU.
    Same formulas as ov_qk_stats (rank of the own logit per source token; QK argmax and top-10 over all keys per query)."""
    l, h = head
    blk = model.blocks[l]
    vocab = model.cfg.d_vocab
    toks = torch.arange(vocab if limit is None else min(limit, vocab), device=device)
    emb = effective_embedding(model, toks, with_pos=False, with_attn=with_attn)
    xin = blk.ln1(emb[:, None])[:, 0]
    kh = xin @ blk.attn.W_K[h]  # [n, d_head] keys of every token
    ranks, qk_hit, qk_top10 = [], 0, 0
    for i in range(0, len(toks), chunk):
        t = toks[i : i + chunk]
        out = (xin[i : i + chunk] @ blk.attn.W_V[h]) @ blk.attn.W_O[h]
        logits = (out / out.norm(dim=-1, keepdim=True)) @ model.W_U  # [c, vocab]
        diag = logits[torch.arange(len(t), device=device), t]
        ranks.append(((logits < diag[:, None]).sum(-1) + 1).cpu())
        q = model.W_U[:, t].T
        q = q / q.norm(dim=-1, keepdim=True) * np.sqrt(model.cfg.d_model)
        scores = (q @ blk.attn.W_Q[h]) @ kh.T  # [c, n]
        qk_hit += int((scores.argmax(-1) == t).sum())
        qk_top10 += int(((scores > scores[torch.arange(len(t), device=device), t][:, None]).sum(-1) < 10).sum())
    rank = torch.cat(ranks)
    return {"n": len(toks), "frac_top10": float((rank <= 10).float().mean()), "frac_bottom5pct": float((rank <= 0.05 * model.cfg.d_vocab).float().mean()),
            "qk_diag_max": qk_hit / len(toks), "qk_top10": qk_top10 / len(toks)}


@torch.no_grad()
def compute(ctx) -> None:
    t0 = time.time()
    model = hooked("gpt2", device=ctx.device)
    # Token sample: the contiguous id range 300–5,299 (GPT-2 BPE ids roughly follow merge order, so these are common
    # tokens); the paper uses all 50,257 (the audit row below).
    n = 1000 if ctx.quick else 5000
    src = torch.arange(300, 300 + n, device=ctx.device)
    emb = effective_embedding(model, src)
    main = ov_qk_stats(model, HEAD, src, emb)
    log.info("L10H7: OV top-10 %.3f, bottom-5%% %.3f, QK diag-max %.3f", main["frac_top10"], main["frac_bottom5pct"], main["qk_diag_max"])
    controls = {}
    for l in (10, 11):
        for h in range(model.cfg.n_heads):
            if (l, h) == HEAD:
                continue
            s = ov_qk_stats(model, (l, h), src, emb)
            controls[f"{l}.{h}"] = {k: s[k] for k in ("frac_top10", "frac_bottom5pct", "qk_diag_max")}
    ctrl_top10 = [c["frac_top10"] for c in controls.values()]
    # Audit re-analysis (pre-stated 2026-11-29): the paper's effective embedding (no positional term) over all tokens.
    full = full_vocab_stats(model, HEAD, ctx.device, chunk=512 if ctx.quick else 1024, limit=4096 if ctx.quick else None)
    full_noattn = full_vocab_stats(model, HEAD, ctx.device, chunk=512 if ctx.quick else 1024, limit=4096 if ctx.quick else None, with_attn=False)
    log.info("audit (paper's effective embedding, %d tokens): OV top-10 %.4f, bottom-5%% %.4f, QK diag-max %.4f",
             full["n"], full["frac_top10"], full["frac_bottom5pct"], full["qk_diag_max"])

    # Behaviour on prompts: attention from the last token to the earlier copy, direct effect, ablation.
    examples = []

    def zero(z, hook):
        z[:, :, HEAD[1]] = 0.0
        return z

    for text, target in PROMPTS:
        toks = model.to_tokens(text)
        tid = model.to_single_token(target)
        logits, cache = model.run_with_cache(toks)
        p_clean = logits[0, -1].softmax(-1)[tid].item()
        p_abl = model.run_with_hooks(toks, fwd_hooks=[(f"blocks.{HEAD[0]}.attn.hook_z", zero)])[0, -1].softmax(-1)[tid].item()
        pat = cache["pattern", HEAD[0]][0, HEAD[1], -1].cpu().numpy()
        z = cache["z", HEAD[0]][0, -1, HEAD[1]]
        head_out = (z @ model.W_O[HEAD[0], HEAD[1]]) / cache["ln_final.hook_scale"][0, -1]
        direct = head_out @ model.W_U[:, tid]
        # Control token (review m5): the most probable next token that does not occur in the prompt.
        present = set(toks[0].tolist())
        ranked = logits[0, -1].argsort(descending=True).tolist()
        ctrl = next(int(t) for t in ranked if int(t) not in present)
        direct_ctrl = (head_out @ model.W_U[:, ctrl]).item()
        # Third independent audit (2026-12-05, audit row only): the same rule at the word level, so the control cannot be
        # a prompt word with another leading space, capitalisation or a plural 's'.
        ctrl_w = word_level_control(text, ranked, lambda t: model.tokenizer.decode([t]))
        direct_ctrl_w = (head_out @ model.W_U[:, ctrl_w]).item()
        str_toks = [model.tokenizer.decode([t]) for t in toks[0].tolist()]
        src_pos = [i for i, t in enumerate(toks[0].tolist()) if t == tid]
        examples.append(
            {
                "text": text,
                "target": target,
                "tokens": str_toks,
                "attn": pat,
                "copy_pos": src_pos,
                "attn_to_copy": float(pat[src_pos].sum()) if src_pos else 0.0,
                "direct_effect": direct.item(),
                "control_token": model.tokenizer.decode([ctrl]),
                "direct_control": direct_ctrl,
                "control_token_word": model.tokenizer.decode([ctrl_w]),
                "direct_control_word": direct_ctrl_w,
                "p_clean": p_clean,
                "p_ablated": p_abl,
            }
        )
        log.info("%-60s target %-10r attn %.2f direct %.2f p %.4f -> %.4f (ablated)", text, target, examples[-1]["attn_to_copy"], direct.item(), p_clean, p_abl)

    n_neg = sum(e["direct_effect"] < 0 for e in examples)
    n_below_ctrl = sum(e["direct_effect"] < e["direct_control"] for e in examples)
    # Second independent audit (2026-11-29, reported): L10H7's direct effect is also negative on most control tokens, so a
    # negative effect on the copied token alone does not single out copy suppression (row 3's criterion).
    n_ctrl_neg = sum(e["direct_control"] < 0 for e in examples)
    # Third independent audit (2026-12-05): the specificity count against the word-level control (audit row).
    n_below_ctrl_w = sum(e["direct_effect"] < e["direct_control_word"] for e in examples)
    n_ctrl_changed = sum(e["control_token"] != e["control_token_word"] for e in examples)
    n_up =sum(e["p_ablated"] > e["p_clean"] for e in examples)
    orig = examples[:8]  # the original pre-stated row keeps its original 8 prompts
    n_neg8, n_up8 = sum(e["direct_effect"] < 0 for e in orig), sum(e["p_ablated"] > e["p_clean"] for e in orig)
    hist, edges = np.histogram(np.log10(main["rank"]), bins=40, range=(0, np.log10(model.cfg.d_vocab)))
    summary = {
        "n_tokens": n,
        "ov_top10": main["frac_top10"],
        "ov_bottom5": main["frac_bottom5pct"],
        "qk_diag": main["qk_diag_max"],
        "qk_top10": main["qk_top10"],
        "ctrl_top10_median": float(np.median(ctrl_top10)),
        "ctrl_top10_max": float(np.max(ctrl_top10)),
        "ctrl_top10_argmax": max(controls, key=lambda k: controls[k]["frac_top10"]),
        "n_prompts": len(orig),
        "n_prompts_all": len(examples),
        "n_neg_direct": n_neg8,
        "n_ablation_up": n_up8,
        "n_neg_direct_all": n_neg,
        "n_ablation_up_all": n_up,
        "mean_attn_copy": float(np.mean([e["attn_to_copy"] for e in examples])),
        "n_below_control": n_below_ctrl,
        "n_control_negative": n_ctrl_neg,
        "n_below_control_word": n_below_ctrl_w,
        "n_control_changed_word": n_ctrl_changed,
        "full_n_tokens": full["n"],
        "full_ov_top10": full["frac_top10"],
        "full_ov_bottom5": full["frac_bottom5pct"],
        "full_qk_diag": full["qk_diag_max"],
        "full_qk_top10": full["qk_top10"],
        "full_noattn_ov_top10": full_noattn["frac_top10"],
        "full_noattn_ov_bottom5": full_noattn["frac_bottom5pct"],
        "full_noattn_qk_diag": full_noattn["qk_diag_max"],
        "full_noattn_qk_top10": full_noattn["qk_top10"],
    }
    repl = [
        verdict_row(
            "L10H7's OV circuit suppresses the token it attends to",
            "84.70% of tokens: diagonal among 10 most negative; 98.86% in bottom 5% (§3.1, all tokens)",
            f"{main['frac_top10'] * 100:.1f}% in top-10 most negative; {main['frac_bottom5pct'] * 100:.1f}% in bottom 5% "
            f"(same ranking as the paper, {n} token ids 300–5,299, effective embedding + mean position); other L10–11 heads: median {np.median(ctrl_top10) * 100:.1f}%",
            "> 50% top-10 and > 5× the median other head in layers 10–11",
            main["frac_top10"] > 0.5 and main["frac_top10"] > 5 * max(np.median(ctrl_top10), 1e-3),
        ),
        verdict_row(
            "L10H7's QK circuit attends to tokens that are being predicted",
            "diagonal is the row maximum for 71.24% of tokens and among the row's top 10 for 95.72% (all tokens; authors' "
            "notebook; §3.2 calls the 95.72% 'the largest in their respective rows')",
            f"{main['qk_diag_max'] * 100:.1f}% diagonal-max over {n} tokens; {main['qk_top10'] * 100:.1f}% among the row's top 10 (reported)",
            "> 50% diagonal-max (20–50% = partial)",
            main["qk_diag_max"] > 0.5,
            partial=main["qk_diag_max"] > 0.2,
        ),
        verdict_row(
            "On natural prompts L10H7 lowers the logit of a copied token",
            "worked examples, e.g. 'All's fair in love and' (Fig. 1, §1)",
            f"negative direct effect on {n_neg8}/{len(orig)} prompts; ablation raises the copied token's probability on {n_up8}/{len(orig)}",
            "negative direct effect on ≥ 75% of prompts",
            n_neg8 >= 0.75 * len(orig),
        ),
        verdict_row(
            "Confirmatory: L10H7 suppresses the copied token specifically",
            "copy suppression lowers the logit of tokens that appear earlier in the context (McDougall et al.)",
            f"direct effect lower on the copied token than on a control token (most probable next token not in the prompt) on "
            f"{rate_str(n_below_ctrl, len(examples))} of {len(examples)} prompts; negative on {rate_str(n_neg, len(examples))} (Wilson 95% CIs); "
            f"the direct effect on the control token is negative too on {n_ctrl_neg}/{len(examples)} (reported)",
            "both ≥ 75% of the 24 prompts; partial if one holds (pre-stated 2026-11-28)",
            n_below_ctrl >= 0.75 * len(examples) and n_neg >= 0.75 * len(examples),
            partial=n_below_ctrl >= 0.75 * len(examples) or n_neg >= 0.75 * len(examples),
        ),
        verdict_row(
            "Audit: the paper's OV statistic over the full vocabulary",
            "84.70% diagonal among 10 most negative, 98.86% in bottom 5% (OV, §3.1); QK diagonal the row maximum for 71.24%, "
            "among the top 10 for 95.72% (§3.2 text: 'the largest'; authors' notebook)",
            f"effective embedding W_E + layer-0 self-attention + MLP0 (no position; the variant of the authors' notebook that produced §3.1–3.2), all {full['n']} tokens: "
            f"OV {full['frac_top10'] * 100:.2f}% top-10, {full['frac_bottom5pct'] * 100:.2f}% bottom 5%; QK diagonal-max {full['qk_diag_max'] * 100:.2f}%, "
            f"top-10 {full['qk_top10'] * 100:.2f}%. With the App. I text's definition (W_E + MLP0, attention ablated; reported): OV "
            f"{full_noattn['frac_top10'] * 100:.2f}% top-10, {full_noattn['frac_bottom5pct'] * 100:.2f}% bottom 5%; QK diagonal-max "
            f"{full_noattn['qk_diag_max'] * 100:.2f}%, top-10 {full_noattn['qk_top10'] * 100:.2f}%",
            "> 50% top-10 (pre-stated 2026-11-29, audit re-analysis)",
            full["frac_top10"] > 0.5,
        ),
        verdict_row(
            "Audit: L10H7 suppresses the copied token below a word-level control token",
            "copy suppression lowers the logit of tokens that appear earlier in the context (McDougall et al.)",
            f"direct effect lower on the copied token than on the word-level control (most probable next token whose word form, "
            f"ignoring case, leading space and a plural 's', is not in the prompt) on {rate_str(n_below_ctrl_w, len(examples))} of "
            f"{len(examples)} prompts (token-id control: {n_below_ctrl}/{len(examples)}; the control changes on {n_ctrl_changed} prompts); "
            f"negative on {rate_str(n_neg, len(examples))} (Wilson 95% CIs)",
            "both ≥ 75% of the 24 prompts; partial if one holds (as the confirmatory row; pre-stated 2026-12-05, third audit)",
            n_below_ctrl_w >= 0.75 * len(examples) and n_neg >= 0.75 * len(examples),
            partial=n_below_ctrl_w >= 0.75 * len(examples) or n_neg >= 0.75 * len(examples),
        ),
    ]
    payload = {"rank_hist": hist, "rank_edges": edges, "controls": controls, "examples": examples}
    write_entry(SLUG, payload, summary, repl, models=["gpt2"], runtime_s=time.time() - t0)
    log.info("copy suppression summary: %s", summary)
