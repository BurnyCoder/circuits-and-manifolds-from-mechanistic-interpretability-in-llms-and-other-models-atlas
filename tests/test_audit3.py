"""Ground-truth tests for the third independent audit (2026-12-05; reports/planned-runs.md, "Independent audit #3").

Each test plants a case where the earlier code disagreed with what its row claims to measure and checks the fix.
"""

import json

from atlas.common.env import RESULTS, SITE_DATA
from atlas.entries.copy_suppression import word_level_control


def test_word_level_control_skips_prompt_words_in_another_form():
    """The confirmatory copy-suppression row filtered control tokens by token id, so ' Alice' (GPT-2 id 14862) passed as
    "not in the prompt" when the prompt starts with 'Alice' (id 44484, no leading space). The word-level control skips
    candidates whose word form (lower case, no surrounding space, a final 's' dropped) matches a prompt word."""
    vocab = {0: " Alice", 1: " King", 2: " doors", 3: " passwords", 4: " up", 5: " Carol", 6: " ", 7: "."}
    decode = vocab.__getitem__
    assert word_level_control("Alice gave Bob a book", [0, 5], decode) == 5  # case and leading space
    assert word_level_control("The king and the queen met the", [1, 5], decode) == 5  # capital letter
    assert word_level_control("He opened the door, and closed the", [2, 5], decode) == 5  # plural of a prompt word
    assert word_level_control("The password is secret.", [3, 7, 5], decode) == 5  # plural, then punctuation in the prompt
    assert word_level_control("Up is the opposite of down", [4, 5], decode) == 5  # 'Up' at the start
    assert word_level_control("Alice gave Bob", [6, 5], decode) == 5  # whitespace-only tokens are never a control


def test_word_level_control_keeps_genuinely_new_words():
    """A candidate that matches no prompt word is kept, including short words that merely end in 's'."""
    vocab = {0: " war", 1: " is", 2: " rats"}
    decode = vocab.__getitem__
    assert word_level_control("All's fair in love and", [0, 1], decode) == 0
    assert word_level_control("Water is wet and fire", [1, 2], decode) == 2  # ' is' is a prompt word
    assert word_level_control("Cats chase mice, dogs chase cats, and mice chase", [2], decode) == 2


def test_site_summary_matches_results_summary():
    """The site JSON's `summary` (read by the page templates) must carry the same numbers as results/<slug>/metrics.json.
    Before this audit the site copy was rounded to 4 decimals and the templates rounded again, so five displayed values
    were off in the last digit (e.g. IOI 90.6% instead of 90.7%)."""
    for metrics in sorted(RESULTS.glob("*/metrics.json")):
        site = SITE_DATA / f"{metrics.parent.name}.json"
        if not site.exists():
            continue
        ours = json.loads(metrics.read_text(encoding="utf-8")).get("summary", {})
        shown = json.loads(site.read_text(encoding="utf-8")).get("summary", {})
        assert shown == ours, metrics.parent.name


def test_ov_qk_stats_chunking_changes_nothing_and_top10_bounds_argmax():
    """Chunked OV ranks (added so the CPU rerun fits in memory) equal the one-block computation, and the QK top-10 rate
    (the statistic behind McDougall et al.'s 95.72%, per the authors' notebook) is at least the diagonal-max rate."""
    import torch
    from transformer_lens import HookedTransformer, HookedTransformerConfig

    from atlas.entries.copy_suppression import effective_embedding, ov_qk_stats

    torch.manual_seed(0)
    cfg = HookedTransformerConfig(n_layers=1, d_model=16, n_heads=2, d_head=8, d_mlp=32, d_vocab=60, n_ctx=8, act_fn="relu", device="cpu")  # CPU only: the audit uses no GPU
    model = HookedTransformer(cfg)
    src = torch.arange(5, 45)
    emb = effective_embedding(model, src)
    one = ov_qk_stats(model, (0, 1), src, emb, chunk=1000)
    many = ov_qk_stats(model, (0, 1), src, emb, chunk=7)
    assert (one["rank"] == many["rank"]).all()
    assert one["qk_top10"] >= one["qk_diag_max"]
    assert 0 <= one["qk_diag_max"] <= 1 and 0 <= one["qk_top10"] <= 1
