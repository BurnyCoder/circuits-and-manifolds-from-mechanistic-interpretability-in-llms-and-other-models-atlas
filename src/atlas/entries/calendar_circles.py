"""Days of the week and months of the year live on circles (Engels et al. 2024), and the circle is causally used.

Recomputes Engels, Michaud, Liao, Gurnee, Tegmark, "Not All Language Model Features Are One-Dimensionally Linear"
(https://arxiv.org/abs/2405.14860, ICLR 2025):
- Geometry: residual-stream activations at day/month tokens, with the template's mean removed (so only the
  day/month identity remains), projected on their top principal components, arrange the 7 days / 12 months in their
  cyclic order (paper Fig. 1: GPT-2 small layer 7; Mistral 7B in Fig. 15, App. F.2). We test cyclic order with a
  permutation null (exact p = 2n/n! for a perfect order; audit 2026-11-29) and compare against sets of random words.
  The cyclic-order score is 1.0 for any monotone angular order, open arcs included, so the second audit (2026-11-29)
  adds a circularity row: the wrap gap (last class back to the first) vs ordered, non-cyclic word sets.
- SAE view (GPT-2 small, layer 7, SAELens ``gpt2-small-res-jb``, the Bloom 2024 SAEs the paper uses): reconstructing
  day-token activations from the SAE latents that fire most on days gives the circle; we also show which days each
  latent responds to (in practice most top latents are specific to one day/month or active on all of them; few span
  neighbouring days; audit 2026-11-29), the "capture vs. dilution" question of Bhalla et al. 2026 ("Do Sparse Autoencoders Capture Concept Manifolds?",
  https://arxiv.org/abs/2604.28119).
- Causal test (Qwen3-1.7B, day arithmetic it solves, "If today is Monday, then two days later it is"): patching
  the 2-D circle component at the day token to another day's position is tested for shifting the model's answer by the
  same amount (it does so in a minority of prompts; paper §5 uses circular probes on Mistral/Llama); control: the same
  patch in a random 2-D subspace, plus the share of answers moved to some other day (disruption baseline).
"""

from __future__ import annotations

import time

import numpy as np
import torch

from ..common.geometry import cyclic_order_pvalue, cyclic_order_score, pca
from ..common.io import verdict_row, write_entry
from ..common.log import get_logger
from ..common.models import hooked
from ..common.stats import rate_str

log = get_logger()
SLUG = "calendar-circles"
DAYS = [" Monday", " Tuesday", " Wednesday", " Thursday", " Friday", " Saturday", " Sunday"]
MONTHS = [" January", " February", " March", " April", " May", " June", " July", " August", " September", " October", " November", " December"]
# Random-word control pool (review m3: was 20 words, so the 40 sets overlapped heavily). Filtered to single GPT-2 tokens at
# run time (93 of these 94 are; "parrot" is not), as pre-stated in reports/planned-runs.md (review follow-ups 2026-11-28).
CONTROL_WORDS = (" apple river chair window garden doctor bottle mountain pencil yellow castle engine ocean ticket violin basket rabbit summer"
                 " silver forest table lamp horse bread cloud stone paper glass music island bridge flower kitchen wallet camera jacket guitar"
                 " planet market letter candle pocket hammer mirror button carpet tiger desert valley village school church garage butter cheese"
                 " coffee orange lemon cotton copper marble shadow thunder winter feather pillow ladder bucket rocket circle square corner finger"
                 " shoulder blanket captain farmer singer driver dragon monkey turtle spider parrot salmon tomato potato cookie pepper sugar ribbon"
                 " helmet tunnel harbor").split()
# Ordered but non-cyclic word sets (second independent audit, 2026-11-29): the null for the circularity audit row. Sizes 7
# and 12 use the first 7 / all 12 words; a set is used only if every word is a single GPT-2 token with a leading space.
ORDERED_CONTROLS = {
    "number words": [" one", " two", " three", " four", " five", " six", " seven", " eight", " nine", " ten", " eleven", " twelve"],
    "ordinals": [" first", " second", " third", " fourth", " fifth", " sixth", " seventh", " eighth", " ninth", " tenth", " eleventh", " twelfth"],
    "letters": [" A", " B", " C", " D", " E", " F", " G", " H", " I", " J", " K", " L"],
    "digits": [" 1", " 2", " 3", " 4", " 5", " 6", " 7", " 8", " 9", " 10", " 11", " 12"],
}
TEMPLATES = [
    "I will see you on{X}.",
    "The meeting was moved to{X}.",
    "We usually go shopping on{X} afternoon.",
    "Her birthday party is on{X}.",
    "Everything changed that{X} evening.",
    "The report is due next{X}.",
    "He called me last{X} night.",
    "Let's plan the trip for{X}.",
    "The store is closed every{X}.",
    "It rained all day on{X}.",
    "My favourite time is{X} morning.",
    "They arrived early on{X}.",
    "The concert happens in{X}.",
    "School starts again in{X}.",
    "Prices usually rise in{X}.",
    "We first met in{X}.",
]
# Day-arithmetic prompts Qwen3-1.7B actually solves. CPU check 2026-11-27: "the day after" 7/7, "two days later" 6/7;
# Engels et al.'s "Let's do some day of the week math. N days from D is" scored 0-57% per N, so centroids built from
# the correct answer did not reflect what the model represents. Prefixes add paraphrase variety for averaging.
DAY_TASK = {1: "If today is{d}, then the day after is", 2: "If today is{d}, then two days later it is", 3: "If today is{d}, then three days later it is"}
DAY_PREFIXES = ["", "Quick calendar question. ", "Think about the days of the week. "]


def day_prompts() -> list[tuple[int, int, str]]:
    """(k, start day d, prompt) for every offset k in DAY_TASK, start day and prefix; the answer day is (d + k) % 7."""
    return [(k, d, pre + DAY_TASK[k].format(d=DAYS[d])) for pre in DAY_PREFIXES for k in DAY_TASK for d in range(7)]


def _positions(tok, texts: list[str], word: str) -> list[int]:
    """Index of the (single) token of ``word`` in each text (prefix tokenized separately; word has a leading space)."""
    out = []
    for t in texts:
        prefix = t[: t.index(word)]
        out.append(len(tok(prefix, add_special_tokens=False).input_ids))
    return out


def _single(tok, words: list[str]) -> bool:
    return all(len(tok(w, add_special_tokens=False).input_ids) == 1 for w in words)


@torch.no_grad()
def activations(model_fwd, tok, words: list[str], layer: int, device, bos: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Residual activation at each word token for every template: returns X [n, d], word labels, template labels."""
    X, y, g = [], [], []
    for ti, tpl in enumerate(TEMPLATES):
        texts = [tpl.replace("{X}", w) for w in words]
        pos = [_positions(tok, [t], w)[0] for t, w in zip(texts, words)]
        for t, w, p in zip(texts, words, pos):
            ids = tok(t, add_special_tokens=False, return_tensors="pt").input_ids
            if bos:
                ids = torch.cat([torch.tensor([[tok.bos_token_id]]), ids], 1)
                p += 1
            h = model_fwd(ids.to(device), layer)  # [1, pos, d]
            X.append(h[0, p].float().cpu().numpy())
            y.append(words.index(w))
            g.append(ti)
    return np.stack(X), np.array(y), np.array(g)


def wrap_ratio(angles: np.ndarray) -> float:
    """Angular gap from the last class back to the first ÷ median of the other consecutive gaps, measured in the direction
    the classes run. ≈ 1 when the classes close into an evenly spaced circle; large on an open arc.

    The cyclic-order score is 1.0 for *any* monotone angular order, open arcs included: PCA of an ordered, non-cyclic code
    (e.g. tuning curves along a line) gives a horseshoe arc that also scores 1.0 (second independent audit, 2026-11-29).
    The wrap gap is what tells the two apart. NaN unless the angles are monotone in class order (score 1.0)."""
    if cyclic_order_score(angles) != 1.0:
        return float("nan")
    for sign in (1, -1):
        gaps = np.mod(sign * (np.roll(angles, -1) - angles), 2 * np.pi)  # gap i: class i -> i + 1; last: class n-1 -> 0
        if np.isclose(gaps.sum(), 2 * np.pi):
            return float(gaps[-1] / np.median(gaps[:-1]))
    return float("nan")


def max_gap_ratio(angles: np.ndarray) -> float:
    """Largest gap between angularly neighbouring classes ÷ median of the other gaps: order-free, so it also catches an
    open arc whose opening is not between the last and first class (second audit, after an independent code review)."""
    a = np.sort(np.mod(angles, 2 * np.pi))
    gaps = np.sort(np.diff(np.r_[a, a[0] + 2 * np.pi]))
    return float(gaps[-1] / np.median(gaps[:-1]))


def circularity_verdict(days_ratio: float, months_ratio: float, ordered: list[dict]) -> tuple[bool | None, bool, dict]:
    """(passed, partial, closes) of the circularity audit row (criterion pre-stated in planned-runs.md, audit #2): days and
    months each need a smaller wrap ratio than every size-matched ordered non-cyclic set whose angles are monotone
    (score 1.0); a size with no such set counts as not shown; n/a if neither size has one."""
    mono = {n: [o for o in ordered if o["n"] == n and o["score"] == 1.0] for n in (7, 12)}
    closes = {nm: bool(mono[n]) and r < min(o["wrap_ratio"] for o in mono[n]) for nm, n, r in (("days", 7, days_ratio), ("months", 12, months_ratio))}
    passed = None if not (mono[7] or mono[12]) else closes["days"] and closes["months"]
    return passed, closes["days"] != closes["months"], closes


def circle_stats(X: np.ndarray, y: np.ndarray, g: np.ndarray, n_cls: int) -> dict:
    """Remove template means, PCA, class-mean angles in PC1–PC2, cyclic-order score + permutation p-value."""
    Xc = X.copy()
    for t in np.unique(g):
        Xc[g == t] -= Xc[g == t].mean(0)
    scores, comps, var, mu = pca(Xc, 3)
    means = np.stack([scores[y == c, :2].mean(0) for c in range(n_cls)])
    ang = np.arctan2(means[:, 1], means[:, 0])
    s = cyclic_order_score(ang)
    # Geometric comparison (review m3, reported): share of the class means' variance in their own top-2 PCs.
    full_means = np.stack([Xc[y == c].mean(0) for c in range(n_cls)])
    var2 = float(pca(full_means, 2)[2].sum())
    return {"points": scores, "labels": y, "means": means, "var": var, "score": s, "p": cyclic_order_pvalue(s, n_cls, 5000), "comps": comps, "mu": mu,
            "var2_means": var2}


def gpt2_part(ctx) -> dict:
    model = hooked("gpt2", device=ctx.device)
    tok = model.tokenizer

    def fwd(ids, layer):
        _, cache = model.run_with_cache(ids, names_filter=f"blocks.{layer}.hook_resid_pre", stop_at_layer=layer + 1)
        return cache[f"blocks.{layer}.hook_resid_pre"]

    out = {}
    for name, words in (("days", DAYS), ("months", MONTHS)):
        assert _single(tok, words), name
        X, y, g = activations(fwd, tok, words, 7, ctx.device, bos=True)
        st = circle_stats(X, y, g, len(words))
        out[name] = st
        out[name + "_X"] = (X, y, g)
        log.info("GPT-2 L7 %s: cyclic order %.2f (p=%.2g), PC var %s", name, st["score"], st["p"], np.round(st["var"], 3))
    # Control: random word sets of the same sizes.
    rng = np.random.default_rng(ctx.seed)
    ctrl = []
    pool = [w for w in CONTROL_WORDS if _single(tok, [" " + w])]
    log.info("random-word control pool: %d single-token words", len(pool))
    for n in (7, 12):
        for _ in range(5 if ctx.quick else 20):
            words = [" " + w for w in rng.choice(pool, n, replace=False)]
            X, y, g = activations(fwd, tok, words, 7, ctx.device, bos=True)
            st = circle_stats(X, y, g, n)
            ctrl.append({"n": n, "score": st["score"], "p": st["p"], "var2_means": st["var2_means"]})
    out["control"] = ctrl
    out["pool_size"] = len(pool)
    # Circularity audit (reported as an "Audit:" row): wrap ratio of days/months vs ordered non-cyclic sets, same pipeline.
    for name in ("days", "months"):
        m = out[name]["means"]
        out[name]["wrap_ratio"] = wrap_ratio(np.arctan2(m[:, 1], m[:, 0]))
        out[name]["max_gap_ratio"] = max_gap_ratio(np.arctan2(m[:, 1], m[:, 0]))
    ordered = []
    for set_name, words in ORDERED_CONTROLS.items():
        for n in (7, 12):
            if not _single(tok, words[:n]):
                continue
            X, y, g = activations(fwd, tok, words[:n], 7, ctx.device, bos=True)
            st = circle_stats(X, y, g, n)
            ang = np.arctan2(st["means"][:, 1], st["means"][:, 0])
            ordered.append({"set": set_name, "n": n, "score": st["score"], "wrap_ratio": wrap_ratio(ang), "max_gap_ratio": max_gap_ratio(ang)})
            log.info("GPT-2 L7 ordered control %s (n=%d): order %.2f, wrap ratio %.2f", set_name, n, st["score"], ordered[-1]["wrap_ratio"])
    out["ordered_controls"] = ordered
    log.info("GPT-2 L7 wrap ratio: days %.2f, months %.2f", out["days"]["wrap_ratio"], out["months"]["wrap_ratio"])

    # SAE view: GPT-2 small layer-7 residual SAE (Bloom 2024, via SAELens).
    from sae_lens import SAE

    loaded = SAE.from_pretrained(release="gpt2-small-res-jb", sae_id="blocks.7.hook_resid_pre", device=ctx.device)
    sae = loaded[0] if isinstance(loaded, tuple) else loaded
    for name in ("days", "months"):
        X, y, g = out[name + "_X"]
        with torch.no_grad():
            f = sae.encode(torch.tensor(X, device=ctx.device)).cpu().numpy()  # [n, 24576]
        n_cls = len(np.unique(y))
        cls_mean = np.stack([f[y == c].mean(0) for c in range(n_cls)])  # [cls, feats]
        top = np.argsort(-cls_mean.max(0))[:24]  # latents most strongly active on some day/month
        top = top[cls_mean[:, top].max(0) > 0]
        Wd = sae.W_dec.detach().cpu().numpy()
        recon = f[:, top] @ Wd[top]
        st = circle_stats(recon, y, g, n_cls)
        out[name]["sae"] = {
            "features": top.tolist(),
            "tiling": cls_mean[:, top].T,  # [features, classes] mean activation
            "points": st["points"],
            "means": st["means"],
            "score": st["score"],
            "p": st["p"],
            "var": st["var"],
        }
        log.info("GPT-2 SAE %s: %d latents, cyclic order %.2f (p=%.2g)", name, len(top), st["score"], st["p"])
    return out


def qwen_part(ctx) -> dict:
    """Geometry layer sweep + causal circle patching on Qwen3-1.7B."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    name = "Qwen/Qwen3-1.7B"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to(ctx.device).eval()
    layers = model.model.layers
    assert _single(tok, DAYS) and _single(tok, MONTHS)

    def fwd(ids, layer):
        store = {}
        h = layers[layer].register_forward_hook(lambda m, i, o: store.__setitem__("h", o[0] if isinstance(o, tuple) else o))
        model(ids)
        h.remove()
        return store["h"]

    sweep_layers = [2, 5, 8, 11, 14, 17, 20] if not ctx.quick else [5, 11]
    geo = {}
    for L in sweep_layers:
        for nm, words in (("days", DAYS), ("months", MONTHS)):
            X, y, g = activations(fwd, tok, words, L, ctx.device, bos=False)
            st = circle_stats(X, y, g, len(words))
            geo.setdefault(nm, []).append({"layer": L, "score": st["score"], "p": st["p"], "var": st["var"], "points": st["points"], "means": st["means"], "_st": st, "_X": (X, y, g)})
        log.info("Qwen3 L%d: days order %.2f, months order %.2f", L, geo["days"][-1]["score"], geo["months"][-1]["score"])

    # Causal test on day arithmetic the model solves ("If today is Monday, then two days later it is" -> answer day).
    day_ids = [tok(w, add_special_tokens=False).input_ids[0] for w in DAYS]
    prompts = day_prompts()

    @torch.no_grad()
    def answer(text, hook_layer=None, pos=None, delta=None):
        ids = tok(text, add_special_tokens=False, return_tensors="pt").input_ids.to(ctx.device)
        hk = None
        if hook_layer is not None:
            def fn(m, i, o):
                hs = o[0] if isinstance(o, tuple) else o
                hs[:, pos] = hs[:, pos] + delta.to(hs.dtype)
                return o
            hk = layers[hook_layer].register_forward_hook(fn)
        logits = model(ids).logits[0, -1]
        if hk:
            hk.remove()
        return int(logits[day_ids].float().argmax().item())  # index of the predicted day among the 7

    clean_correct = [answer(t) == (d + k) % 7 for k, d, t in prompts]
    acc = float(np.mean(clean_correct))
    log.info("Qwen3 day-arithmetic accuracy: %.3f", acc)
    rng = np.random.default_rng(ctx.seed)
    causal = []
    for entry in geo["days"]:
        L = entry["layer"]
        st = entry["_st"]
        comps = st["comps"]  # top-3 PCs of template-demeaned day activations
        X, y, g = entry["_X"]
        # Class means of the *demeaned* activations in the 2-D circle plane, and in a random 2-D plane (control).
        Xc = X.copy()
        for t in np.unique(g):
            Xc[g == t] -= Xc[g == t].mean(0)
        P2 = comps[:2]
        R = np.linalg.qr(rng.normal(size=(X.shape[1], 2)))[0].T
        m_circle = np.stack([(Xc[y == c] @ P2.T).mean(0) for c in range(7)])
        m_rand = np.stack([(Xc[y == c] @ R.T).mean(0) for c in range(7)])
        succ, succ_rand, other, other_rand = [], [], [], []
        for k, d, text in prompts:
            if not clean_correct[prompts.index((k, d, text))]:
                continue
            j = int(rng.integers(1, 7))  # shift the start day by j
            target = (d + j + k) % 7
            pos = len(tok(text[: text.index(DAYS[d])], add_special_tokens=False).input_ids)  # index of the start-day token
            d_circle = P2.T @ (m_circle[(d + j) % 7] - m_circle[d])  # move along the circle from day d to day d + j
            d_rand = R.T @ (m_rand[(d + j) % 7] - m_rand[d])
            d_rand = d_rand / (np.linalg.norm(d_rand) + 1e-8) * np.linalg.norm(d_circle)  # same displacement, random plane
            for delta, acc_list, oth_list in ((d_circle, succ, other), (d_rand, succ_rand, other_rand)):
                pred = answer(text, L, pos, torch.tensor(delta, device=ctx.device))
                acc_list.append(pred == target)
                # Disruption baseline (second independent audit, reported): answers moved to a day that is neither the clean
                # answer nor the target. A patch that only scrambled the answer would land on the target 1/6 of the time.
                oth_list.append(pred not in (target, (d + k) % 7))
        causal.append({"layer": L, "success": float(np.mean(succ)) if succ else 0.0, "success_random_plane": float(np.mean(succ_rand)) if succ_rand else 0.0, "n": len(succ),
                       "other_day": float(np.mean(other)) if other else 0.0, "other_day_random_plane": float(np.mean(other_rand)) if other_rand else 0.0})
        log.info("Qwen3 L%d causal circle patch: %.3f (random plane %.3f, n=%d)", L, causal[-1]["success"], causal[-1]["success_random_plane"], len(succ))
    for nm in geo:
        for e in geo[nm]:
            e.pop("_st")
            e.pop("_X")
    del model
    torch.cuda.empty_cache()
    return {"geo": geo, "accuracy": acc, "causal": causal, "n_prompts": len(prompts)}


def causal_verdict(causal: list[dict]) -> tuple[bool, bool, dict]:
    """(passed, partial, reported layer) for the causal row, per its criterion: "some layer reaches ≥ 50% success with
    its random-plane control ≤ 20%" (partial: some layer's success exceeds its random plane by > 20 points).

    Every layer is checked (second independent audit, 2026-11-29: the old code tested only the layer with the highest
    success). The reported layer is the first passing layer, else the one with the highest success."""
    ok = [c for c in causal if c["success"] >= 0.5 and c["success_random_plane"] <= 0.2]
    partial = any(c["success"] > c["success_random_plane"] + 0.2 for c in causal)
    return bool(ok), partial, ok[0] if ok else max(causal, key=lambda c: c["success"])


def compute(ctx) -> None:
    t0 = time.time()
    g2 = gpt2_part(ctx)
    qw = qwen_part(ctx)
    ctrl = g2["control"]
    ctrl_rate = float(np.mean([c["p"] < 0.05 for c in ctrl]))
    causal_pass, causal_partial, best_q = causal_verdict(qw["causal"])
    best_days = max(qw["geo"]["days"], key=lambda e: e["score"])
    best_months = max(qw["geo"]["months"], key=lambda e: e["score"])
    summary = {
        "g2_days_score": g2["days"]["score"],
        "g2_days_p": g2["days"]["p"],
        "g2_months_score": g2["months"]["score"],
        "g2_months_p": g2["months"]["p"],
        "g2_sae_days_score": g2["days"]["sae"]["score"],
        "g2_sae_months_score": g2["months"]["sae"]["score"],
        "g2_sae_days_n": len(g2["days"]["sae"]["features"]),
        "ctrl_sig_rate": ctrl_rate,
        "g2_days_var2": g2["days"]["var2_means"],
        "g2_months_var2": g2["months"]["var2_means"],
        "ctrl_var2_p95_7": float(np.quantile([c["var2_means"] for c in ctrl if c["n"] == 7], 0.95)),
        "ctrl_var2_p95_12": float(np.quantile([c["var2_means"] for c in ctrl if c["n"] == 12], 0.95)),
        "n_ctrl": len(ctrl),
        "q_days_best_score": best_days["score"],
        "q_days_best_layer": best_days["layer"],
        "q_months_best_score": best_months["score"],
        "q_months_best_layer": best_months["layer"],
        "q_acc": qw["accuracy"],
        # q_causal_best*: the reported layer of causal_verdict, i.e. the first passing layer if any layer passes, otherwise
        # the layer with the highest success (no layer passes in the stored runs).
        "q_causal_best": best_q["success"],
        "q_causal_best_layer": best_q["layer"],
        "q_causal_best_rand": best_q["success_random_plane"],
        "q_causal_n": best_q["n"],
        "q_causal_best_other_day": best_q["other_day"],
        # Circularity audit (second independent audit): wrap ratio of the GPT-2 L7 class means (≈ 1 for a closed circle).
        "g2_days_wrap_ratio": g2["days"]["wrap_ratio"],
        "g2_months_wrap_ratio": g2["months"]["wrap_ratio"],
    }
    # Size-matched ordered, non-cyclic control sets whose angles are also monotone (the ones the cyclic-order score
    # cannot tell from a circle). Days/months "close into a circle" if their wrap ratio is below all of them.
    circ_pass, circ_partial, _ = circularity_verdict(g2["days"]["wrap_ratio"], g2["months"]["wrap_ratio"], g2["ordered_controls"])
    ordered_txt = "; ".join(f"{o['set']} ({o['n']}): order {o['score']:.2f}, wrap ratio "
                            + ("n/a (not monotone)" if np.isnan(o["wrap_ratio"]) else f"{o['wrap_ratio']:.2f}") for o in g2["ordered_controls"])
    summary["g2_days_max_gap_ratio"] = g2["days"]["max_gap_ratio"]
    summary["g2_months_max_gap_ratio"] = g2["months"]["max_gap_ratio"]
    repl = [
        verdict_row(
            "Days and months are arranged in cyclic order (GPT-2 small, layer 7)",
            "circles for days, months, years in GPT-2 L7 (Fig. 1)",
            f"days order {g2['days']['score']:.2f} (p = {g2['days']['p']:.2g}); months {g2['months']['score']:.2f} (p = {g2['months']['p']:.2g}); "
            f"random-word control significant in {ctrl_rate * 100:.1f}% of {len(ctrl)} sets ({g2['pool_size']}-word pool); "
            f"class-mean variance in 2 PCs: days {g2['days']['var2_means']:.2f}, months {g2['months']['var2_means']:.2f} vs random-set 95th pct "
            f"{summary['ctrl_var2_p95_7']:.2f} (7 words), {summary['ctrl_var2_p95_12']:.2f} (12 words)",
            "both p < 0.05 and control false-positive rate ≤ 10% (only one of days/months = partial)",
            g2["days"]["p"] < 0.05 and g2["months"]["p"] < 0.05 and ctrl_rate <= 0.10,
            partial=(g2["days"]["p"] < 0.05) != (g2["months"]["p"] < 0.05),
        ),
        verdict_row(
            "SAE latents reconstruct the circle",
            "SAE-cluster reconstruction shows the circle (Fig. 1)",
            f"reconstruction from the top {len(g2['days']['sae']['features'])} day latents: cyclic order {g2['days']['sae']['score']:.2f}; months {g2['months']['sae']['score']:.2f}",
            "cyclic order ≥ 0.7 for both",
            g2["days"]["sae"]["score"] >= 0.7 and g2["months"]["sae"]["score"] >= 0.7,
        ),
        verdict_row(
            "The circle is causally used for day arithmetic (Qwen3-1.7B)",
            "circular-probe patching shifts the logit difference toward the target in Mistral 7B / Llama 3 8B (§5, Fig. 6); the paper reports no success rate",
            f"accuracy {qw['accuracy'] * 100:.0f}% on {qw['n_prompts']} prompts; {'first passing' if causal_pass else 'best'} layer {best_q['layer']}: patch success "
            f"{rate_str(round(best_q['success'] * best_q['n']), best_q['n'])} vs {rate_str(round(best_q['success_random_plane'] * best_q['n']), best_q['n'])} "
            f"for a norm-matched random 2-D plane (n = {best_q['n']}; Wilson 95% CIs); success at all "
            f"{len(qw['causal'])} layers tried: " + ", ".join(f"L{c['layer']} {c['success'] * 100:.0f}%" for c in qw["causal"])
            + f"; at layer {best_q['layer']} the patch moved {best_q['other_day'] * 100:.0f}% of answers to a day that is neither the "
            "clean answer nor the target (a pure scramble would hit the target 1/6 of the time)",
            "some layer reaches ≥ 50% success with its random-plane control ≤ 20% (every layer checked; some layer's success > its random plane + 20 points = partial)",
            causal_pass,
            partial=causal_partial,
        ),
        verdict_row(
            "Audit: the day and month codes close into a circle, unlike ordered non-cyclic word sets",
            "circles for days and months in GPT-2 L7 (Fig. 1)",
            f"wrap gap ÷ median other gap (1 = evenly closed circle): days {g2['days']['wrap_ratio']:.2f}, months {g2['months']['wrap_ratio']:.2f}; "
            f"ordered non-cyclic sets, same pipeline: {ordered_txt}. Order-free largest-gap ratio (reported): days "
            f"{g2['days']['max_gap_ratio']:.2f}, months {g2['months']['max_gap_ratio']:.2f}"
            + (" (equal to the wrap ratios: the largest gap is the wrap gap)" if np.allclose(
                [g2["days"]["max_gap_ratio"], g2["months"]["max_gap_ratio"]], [g2["days"]["wrap_ratio"], g2["months"]["wrap_ratio"]]) else ""),
            "days and months each have a smaller wrap ratio than every size-matched ordered non-cyclic set whose angles are also "
            "in monotone order (a size with no such set counts as not shown); partial if one of the two; n/a if neither size has "
            "such a set (pre-stated 2026-11-29, audit re-analysis)",
            circ_pass,
            partial=circ_partial,
        ),
    ]
    clean = lambda st: {k: st[k] for k in ("points", "labels", "means", "var", "score", "p", "sae") if k in st}  # noqa: E731
    payload = {
        "days": DAYS,
        "months": MONTHS,
        "gpt2": {"days": clean(g2["days"]), "months": clean(g2["months"]), "control": ctrl, "ordered_controls": g2["ordered_controls"]},
        "qwen": qw,
    }
    write_entry(SLUG, payload, summary, repl, models=["gpt2", "Qwen/Qwen3-1.7B"], runtime_s=time.time() - t0, ndigits=3)
    log.info("calendar summary: %s", summary)
