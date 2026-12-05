"""Ground-truth test for atlas.verdict_diff: a planted results folder and a planted "old" revision.

One row keeps its verdict and value (not listed), one changes verdict, one becomes post-hoc, one renamed row changes
value, and one row is new (not listed: new rows belong to the audit table).
"""

import json

from atlas import verdict_diff

OLD = [
    {"claim": "same", "verdict": "pass", "ours": "1"},
    {"claim": "flips", "verdict": "fail", "ours": "2"},
    {"claim": "reclassified", "verdict": "pass", "ours": "3"},
    {"claim": "old name", "verdict": "fail", "ours": "4"},
]
NEW = [
    {"claim": "same", "verdict": "pass", "ours": "1"},
    {"claim": "flips", "verdict": "partial", "ours": "2b"},
    {"claim": "reclassified", "verdict": "pass", "ours": "3", "post_hoc": "not blind"},
    {"claim": "new name", "verdict": "fail", "ours": "4b"},
    {"claim": "Audit: added", "verdict": "pass", "ours": "5"},
]


def test_changes_lists_verdict_post_hoc_and_value_changes(tmp_path, monkeypatch):
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "replication.json").write_text(json.dumps(NEW), encoding="utf-8")
    monkeypatch.setattr(verdict_diff, "RESULTS", tmp_path)
    monkeypatch.setattr(verdict_diff, "ROOT", tmp_path)
    monkeypatch.setattr(verdict_diff, "RENAMED", {"new name": "old name"})
    monkeypatch.setattr(verdict_diff, "_old_rows", lambda path, rev: OLD)
    got = {claim: (verdict_diff._verdict(prev), verdict_diff._verdict(row)) for _, claim, prev, row in verdict_diff.changes()}
    assert got == {"flips": ("fail", "partial"), "reclassified": ("pass", "pass (post-hoc)"), "new name": ("fail", "fail")}
    table = verdict_diff.table()
    assert "**fail → partial**" in table and "fail (unchanged)" in table and "Audit: added" not in table


def test_fixed_end_revision_ignores_the_working_tree(tmp_path, monkeypatch):
    """A finished audit compares base → its end revision; later edits to results/ must not change its table."""
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "replication.json").write_text(json.dumps([{"claim": "flips", "verdict": "pass", "ours": "9"}]),
                                                      encoding="utf-8")  # a later rerun, after the audit ended
    monkeypatch.setattr(verdict_diff, "RESULTS", tmp_path)
    monkeypatch.setattr(verdict_diff, "ROOT", tmp_path)
    monkeypatch.setattr(verdict_diff, "_old_rows", lambda path, rev: {"base": OLD, "end": NEW}[rev])
    got = {claim: verdict_diff._verdict(row) for _, claim, _, row in verdict_diff.changes("base", "end", {"new name": "old name"})}
    assert got == {"flips": "partial", "reclassified": "pass (post-hoc)", "new name": "fail"}
    assert "After the audit (`end`)" in verdict_diff.table("base", "end", {})


def test_audit_table_lists_only_rows_added_since_base(tmp_path, monkeypatch):
    from atlas import report

    (tmp_path / "toy").mkdir()
    rows = NEW + [{"claim": "Audit: second", "verdict": "fail", "ours": "6"}]
    (tmp_path / "toy" / "replication.json").write_text(json.dumps(rows), encoding="utf-8")
    for mod in (verdict_diff, report):
        monkeypatch.setattr(mod, "RESULTS", tmp_path)
        monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(verdict_diff, "_old_rows", lambda path, rev: NEW)  # "Audit: added" existed at the base
    table = report.audit_table("base")
    assert "Audit: second" in table and "Audit: added" not in table


def test_only_the_newest_audit_is_open():
    """A finished audit must name its end revision, or later reruns would rewrite its generated tables."""
    from atlas import report

    assert all(a["end"] for a in report.AUDITS[:-1])


def test_label_changes_lists_wording_edits_only(tmp_path, monkeypatch):
    """Third audit: stored label patches (published / criterion / note) are listed; value and verdict edits are not."""
    old = [{"claim": "a", "verdict": "pass", "ours": "1", "criterion": "> 1", "published": "p"}]
    new = [{"claim": "a", "verdict": "pass", "ours": "1b", "criterion": "> 1 (= partial)", "published": "p", "note": "n"},
           {"claim": "Audit: added", "verdict": "pass", "ours": "5", "criterion": "c"}]
    (tmp_path / "toy").mkdir()
    (tmp_path / "toy" / "replication.json").write_text(json.dumps(new), encoding="utf-8")
    monkeypatch.setattr(verdict_diff, "RESULTS", tmp_path)
    monkeypatch.setattr(verdict_diff, "ROOT", tmp_path)
    monkeypatch.setattr(verdict_diff, "_old_rows", lambda path, rev: old)
    got = [(c, f, o, n) for _, c, f, o, n in verdict_diff.label_changes("base")]
    assert got == [("a", "criterion", "> 1", "> 1 (= partial)"), ("a", "note", "", "n")]
    assert "Audit: added" not in verdict_diff.label_table("base")
