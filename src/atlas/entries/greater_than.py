"""Greater-than circuit in GPT-2 small: "The war lasted from the year 1732 to the year 17" -> a year > 32.

Recomputes Hanna, Liu, Variengien 2023, "How does GPT-2 compute greater-than?" (https://arxiv.org/abs/2305.00586):
- probability difference PD = sum_{y > YY} p(y) - sum_{y <= YY} p(y) over the 100 two-digit continuations
  (paper: 81.7% for GPT-2 small). Our p(y) is renormalised over the 100 year tokens; Hanna et al.'s code
  (github.com/hannamw/gpt2-greater-than) uses the full-vocabulary softmax, which the audit row reports (2026-11-29);
- the year x next-year probability heatmap has a sharp edge at the start year (paper Fig. 2);
- circuit: heads 5.1, 5.5, 6.9, 7.10, 8.8, 8.11, 9.1 move the start year to the END token; MLPs 9–11 compute
  "years greater than YY" and MLP 8 feeds them, mostly indirectly (paper §3.3, §4). The circuit we patch is the
  paper's: those heads plus MLPs 8–11. We patch components with activations from the corrupted "01" start year
  (the paper's 01-dataset) and measure PD for every on/off combination of {circuit heads, MLP8, MLP9, MLP10, MLP11};
- control: patch random head sets of the same size (drawn from all 144 heads, so a set can include circuit heads,
  which makes the control conservative).
Deviations: one century (17) and 12 nouns (1,164 prompts) vs the paper's centuries 11–17, 120 FrameNet nouns and
10,000 prompts; renormalised probabilities (see the audit row).
"""

from __future__ import annotations

import itertools
import time

import numpy as np
import torch

from ..common.io import verdict_row, write_entry
from ..common.log import get_logger
from ..common.models import hooked
from ..common.stats import bootstrap_ci, ci_str, group_bootstrap

log = get_logger()
SLUG = "greater-than"
HEADS = [(5, 1), (5, 5), (6, 9), (7, 10), (8, 8), (8, 11), (9, 1)]
MLPS = [8, 9, 10, 11]
NOUNS = "war deal contract expedition project voyage reign siege trial journey dynasty campaign".split()
CENTURY = "17"


def build(model, quick: bool):
    """Prompts for start years YY in 02..98 whose 4-digit year tokenizes as '17' + 'YY'; corrupted with '01'."""
    years = []
    for yy in range(2, 99):
        toks = model.to_str_tokens(f" {CENTURY}{yy:02d}", prepend_bos=False)
        if len(toks) == 2 and toks[1] == f"{yy:02d}":
            years.append(yy)
    nouns = NOUNS[:3] if quick else NOUNS
    clean, corrupt, yys = [], [], []
    for n in nouns:
        for yy in years:
            clean.append(f"The {n} lasted from the year {CENTURY}{yy:02d} to the year {CENTURY}")
            corrupt.append(f"The {n} lasted from the year {CENTURY}01 to the year {CENTURY}")
            yys.append(yy)
    tc, tx = model.to_tokens(clean), model.to_tokens(corrupt)
    assert tc.shape == tx.shape
    # Token ids for the 100 two-digit continuations "00".."99" (those that are single tokens).
    cont = [model.to_single_token(f"{y:02d}") for y in range(100)]
    return tc, tx, np.array(yys), years, torch.tensor(cont)


def probs_matrix(logits: torch.Tensor, cont: torch.Tensor) -> torch.Tensor:
    """[n, 100] next-token probabilities over the two-digit year tokens (renormalised over those 100)."""
    p = logits[:, -1].softmax(-1)[:, cont.to(logits.device)]
    return p / p.sum(-1, keepdim=True)


def prob_diff(p: torch.Tensor, yys: np.ndarray) -> np.ndarray:
    y = torch.arange(100, device=p.device)[None]
    yy = torch.tensor(yys, device=p.device)[:, None]
    return ((p * (y > yy)).sum(-1) - (p * (y <= yy)).sum(-1)).cpu().numpy()


@torch.no_grad()
def run_patched(model, tc, cache_x, heads, mlps):
    """Forward on clean prompts with the given heads' z and MLP outputs replaced by the corrupted run's."""
    hooks = []
    by_layer: dict[int, list[int]] = {}
    for l, h in heads:
        by_layer.setdefault(l, []).append(h)
    for l, hs in by_layer.items():
        def hz(z, hook, l=l, hs=hs):
            z[:, :, hs] = cache_x["z", l][:, :, hs]
            return z

        hooks.append((f"blocks.{l}.attn.hook_z", hz))
    for l in mlps:
        def hm(x, hook, l=l):
            return cache_x[f"blocks.{l}.hook_mlp_out"]

        hooks.append((f"blocks.{l}.hook_mlp_out", hm))
    return model.run_with_hooks(tc, fwd_hooks=hooks)


@torch.no_grad()
def compute(ctx) -> None:
    t0 = time.time()
    model = hooked("gpt2", device=ctx.device)
    tc_all, tx_all, yys, years, cont = build(model, ctx.quick)
    groups = ["circuit heads"] + [f"MLP {l}" for l in MLPS]
    masks = list(itertools.product([0, 1], repeat=len(groups)))
    yy_index = {yy: i for i, yy in enumerate(years)}
    rng = np.random.default_rng(ctx.seed)
    rand_sets = [[divmod(int(i), 12) for i in rng.choice(144, len(HEADS), replace=False)] for _ in range(10 if ctx.quick else 30)]
    # Faithfulness: patch every attention head NOT in the circuit (all positions); keep all MLPs clean. MLPs 0–7 are not
    # patched because at the YY position they are part of the token's embedding pathway (patching them deletes the
    # start year itself, the circuit's input), found in the quick smoke test, see reports/experiments/learnings.md.
    others = [(l, h) for l in range(12) for h in range(12) if (l, h) not in HEADS]
    # Accumulators (process prompts in chunks: full logits for ~1,200 prompts would not fit in 8 GB).
    pd_clean, pd_corrupt, pd_circuit_only = [], [], []
    pd_raw, year_mass = [], []  # audit: full-vocabulary probabilities (Hanna et al.'s code), and the year-token mass
    combo_pd = [[] for _ in masks]
    combo_mat = np.zeros((len(masks), len(years), 100))
    cnt = np.zeros(len(years))
    rand_pd = [[] for _ in rand_sets]
    for s in range(0, len(yys), 128):
        tc, tx, yc = tc_all[s : s + 128].to(ctx.device), tx_all[s : s + 128].to(ctx.device), yys[s : s + 128]
        _, cache_x = model.run_with_cache(tx, names_filter=lambda n: n.endswith("hook_z") or n.endswith("hook_mlp_out"))
        logits_clean = model(tc)
        p_clean = probs_matrix(logits_clean, cont)
        p_full = logits_clean[:, -1].softmax(-1)[:, cont.to(logits_clean.device)]
        pd_raw.append(prob_diff(p_full, yc))
        year_mass.append(p_full.sum(-1).cpu().numpy())
        pd_clean.append(prob_diff(p_clean, yc))
        pd_corrupt.append(prob_diff(probs_matrix(model(tx), cont), yc))
        rows = np.array([yy_index[y] for y in yc])
        np.add.at(cnt, rows, 1)
        for mi, mask in enumerate(masks):
            heads = HEADS if mask[0] else []
            mlps = [l for on, l in zip(mask[1:], MLPS) if on]
            p = probs_matrix(run_patched(model, tc, cache_x, heads, mlps), cont) if (heads or mlps) else p_clean
            combo_pd[mi].append(prob_diff(p, yc))
            np.add.at(combo_mat[mi], rows, p.cpu().numpy())
        pd_circuit_only.append(prob_diff(probs_matrix(run_patched(model, tc, cache_x, others, []), cont), yc))
        for ri, rs in enumerate(rand_sets):
            rand_pd[ri].append(prob_diff(probs_matrix(run_patched(model, tc, cache_x, rs, []), cont), yc))
        del cache_x
    pd_clean, pd_corrupt, pd_circuit_only = (np.concatenate(x) for x in (pd_clean, pd_corrupt, pd_circuit_only))
    raw = bootstrap_ci(np.concatenate(pd_raw))
    year_mass = float(np.concatenate(year_mass).mean())
    combos = [{"mask": list(m), "pd": float(np.concatenate(combo_pd[i]).mean()), "matrix": combo_mat[i] / cnt[:, None]} for i, m in enumerate(masks)]
    rand_pd = [float(np.concatenate(r).mean()) for r in rand_pd]

    full = bootstrap_ci(pd_clean)
    # Reported (second independent audit, 2026-11-29): the 12 nouns per start year are not independent, so also resample
    # whole start years (cluster bootstrap, common.stats.group_bootstrap). No verdict uses a CI here.
    full_year = group_bootstrap(yys, lambda i: pd_clean[i].mean())
    circ = bootstrap_ci(pd_circuit_only)
    heads_only = combos[int("10000", 2)]["pd"]
    all_mlps = combos[int("01111", 2)]["pd"]
    everything = combos[-1]["pd"]
    summary = {
        "n_prompts": int(len(yys)),
        "n_years": len(years),
        "pd_clean": full[0],
        "pd_clean_lo_by_year": full_year[0],
        "pd_clean_hi_by_year": full_year[1],
        "pd_corrupt": float(pd_corrupt.mean()),
        "pd_heads_patched": heads_only,
        "pd_mlps_patched": all_mlps,
        "pd_all_patched": everything,
        "pd_circuit_only": circ[0],
        "faithful_frac": circ[0] / full[0],
        "rand_pd_median": float(np.median(rand_pd)),
        "pd_raw": raw[0],
        "pd_raw_lo": raw[1],
        "pd_raw_hi": raw[2],
        "year_mass": year_mass,
    }
    repl = [
        verdict_row(
            "GPT-2 small predicts years greater than the start year",
            "probability difference 81.7%",
            f"PD = {ci_str(*full, pct=True)} over {len(yys)} prompts (CI over prompts; resampling the {len(years)} start years instead: [{full_year[0] * 100:.1f}, {full_year[1] * 100:.1f}])",
            "PD > 50%",
            full[0] > 0.5,
        ),
        verdict_row(
            "The identified heads + MLPs 8–11 carry the computation",
            "patching the circuit with '01' activations destroys PD; circuit-only PD 72.7%, stated as 89.5% of the unpatched PD (§3.2; 72.7/81.7 = 89.0%)",
            # circuit-only here = all 137 non-circuit heads patched, MLPs untouched (see compute())
            f"heads patched → {heads_only * 100:.1f}%, MLPs 8–11 patched → {all_mlps * 100:.1f}%, both → {everything * 100:.1f}%; "
            f"circuit-only → {circ[0] * 100:.1f}% ({circ[0] / full[0] * 100:.0f}% of full)",
            "patching heads+MLPs drops PD below 30% of full, and circuit-only keeps ≥ 60% of full (first condition only = partial)",
            everything < 0.3 * full[0] and circ[0] >= 0.6 * full[0],
            partial=everything < 0.3 * full[0],
        ),
        verdict_row(
            "Random heads are not the circuit",
            "(control, ours)",
            f"patching {len(HEADS)} random heads → median PD {np.median(rand_pd) * 100:.1f}% (circuit heads → {heads_only * 100:.1f}%)",
            "random median PD > circuit-heads PD + 10 points",
            np.median(rand_pd) > heads_only + 0.1,
        ),
        verdict_row(
            "Audit: GPT-2 small predicts later years with full-vocabulary probabilities (Hanna et al.'s code)",
            "probability difference 81.7% (p_y from the full softmax in the paper's code)",
            f"PD = {ci_str(*raw, pct=True)} with unnormalised p_y (renormalised: {full[0] * 100:.1f}%); mean probability on the 100 year tokens {year_mass * 100:.0f}%",
            "PD > 50% (pre-stated 2026-11-29, audit re-analysis)",
            raw[0] > 0.5,
        ),
    ]
    payload = {
        "years": years,
        "groups": groups,
        "heads": [f"{l}.{h}" for l, h in HEADS],
        "combos": combos,
        "rand_pd": rand_pd,
    }
    write_entry(SLUG, payload, summary, repl, models=["gpt2"], runtime_s=time.time() - t0, ndigits=3)
    log.info("greater-than summary: %s", summary)
