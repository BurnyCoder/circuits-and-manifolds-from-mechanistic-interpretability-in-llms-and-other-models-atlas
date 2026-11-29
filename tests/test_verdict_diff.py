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
