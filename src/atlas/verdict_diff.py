"""Compare every verdict row in ``results/`` with the same row at an earlier git revision.

Local context: rows are matched by claim text (plus an explicit map for renamed claims); a row is listed when its
verdict, its post-hoc status or its measured value (``ours``) changed. Rows that did not exist at the revision (for
example the audit's "Audit:" re-analyses) are not listed here; ``report.audit_table`` lists those.
The comparison runs from a base revision to either the working tree or a fixed end revision. A finished audit's
report uses a fixed end (its merge commit), so later reruns cannot rewrite its record.
Global context: each independent audit (reports/reviews/independent-audit-*.md) uses this, via ``atlas.report``, to
show every verdict its bug fixes and reclassifications changed, from the stored results rather than hand-typed
numbers. Needs git; without it the table says so.

Usage: ``uv run python -m atlas.verdict_diff [BASE [END]]`` (default: the first audit's base, against the working tree).
"""

from __future__ import annotations

import json
import subprocess
import sys

from .common.env import RESULTS, ROOT

# Merge commit of the repository just before the first independent audit started (PR #7, 2026-11-28).
AUDIT_BASE = "cd88a13"
# Merge commit of the first audit (PR #8): its end, and the base of the second independent audit (2026-11-29).
AUDIT_END = AUDIT2_BASE = "3614d7d"
# The commit holding the second audit's final results; its generated tables are read there from now on.
AUDIT2_END = "bba4743"
# Merge commit of the repository just before the third independent audit started (PR #10, 2026-12-05).
AUDIT3_BASE = "1964b43"
# The commit holding the third audit's final results (CPU rerun and label patches); its tables are read there from now on.
AUDIT3_END = "77baf73"
# Claims renamed by the first audit: new text -> text at AUDIT_BASE.
RENAMED = {
    "Swapping J-space coefficients (NNLS variant; not the paper's gradient-pursuit decomposition) swaps the concept":
        "Swapping J-space coefficients (paper-style sparse NNLS decomposition) swaps the concept",
}
# Claims renamed by the second audit: new text -> text at AUDIT2_BASE.
RENAMED_2: dict[str, str] = {
    "Induction requires a previous-token head (composition type not isolated)": "Induction requires a previous-token head (K-composition)",
}
# Claims renamed by the third audit: new text -> text at AUDIT3_BASE.
RENAMED_3: dict[str, str] = {}


def _old_rows(path: str, rev: str) -> list[dict]:
    """Rows of ``path`` (repo-relative, POSIX) at ``rev``; [] if the file did not exist there."""
    try:
        return json.loads(subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=ROOT, text=True, encoding="utf-8",
                                                  stderr=subprocess.DEVNULL))
    except subprocess.CalledProcessError:
        return []


def rows_at(path, end: str | None) -> list[dict]:
    """Rows of the replication file ``path`` in the working tree (``end`` None) or at revision ``end``."""
    if end is None:
        return json.loads(path.read_text(encoding="utf-8"))
    return _old_rows(path.relative_to(ROOT).as_posix(), end)


def _verdict(row: dict) -> str:
    return row.get("verdict", "n/a") + (" (post-hoc)" if row.get("post_hoc") else "")


def changes(rev: str = AUDIT_BASE, end: str | None = None, renamed: dict | None = None) -> list[tuple[str, str, dict, dict]]:
    """(slug, claim, old row, new row) for every row whose verdict, post-hoc status or ``ours`` changed between ``rev``
    and ``end`` (the working tree when None). ``renamed`` maps a claim's text at ``end`` to its text at ``rev``
    (default: the first audit's renames)."""
    renamed = RENAMED if renamed is None else renamed
    out = []
    for f in sorted(RESULTS.glob("*/replication.json")):
        old = {r["claim"]: r for r in _old_rows(f.relative_to(ROOT).as_posix(), rev)}
        for row in rows_at(f, end):
            prev = old.get(renamed.get(row["claim"], row["claim"]))
            if prev and (_verdict(prev) != _verdict(row) or prev.get("ours") != row.get("ours")):
                out.append((f.parent.name, row["claim"], prev, row))
    return out


def table(rev: str = AUDIT_BASE, end: str | None = None, renamed: dict | None = None) -> str:
    """Markdown table of ``changes(rev, end, renamed)``; verdict changes are in bold."""
    try:
        rows = changes(rev, end, renamed)
    except (OSError, subprocess.SubprocessError):
        return f"(git is not available, so the comparison with `{rev}` could not be generated.)"

    def cell(t: object) -> str:  # keep Markdown table cells intact
        return str(t).replace("|", "\\|").replace("\n", " ")

    after = "After the audit" if end is None else f"After the audit (`{end}`)"
    lines = [f"| Entry | Row | Before the audit (`{rev}`) | {after} | Verdict |", "|---|---|---|---|---|"]
    for slug, claim, prev, row in rows:
        v_old, v_new = _verdict(prev), _verdict(row)
        verdict = f"**{v_old} → {v_new}**" if v_old != v_new else f"{v_new} (unchanged)"
        lines.append(f"| {slug} | {cell(claim)} | {cell(prev.get('ours', ''))} | {cell(row.get('ours', ''))} | {verdict} |")
    return "\n".join(lines)


# Row fields that carry wording rather than measurements; ``label_table`` lists their edits (third audit).
LABEL_FIELDS = ("published", "criterion", "note")


def label_changes(rev: str, end: str | None = None, renamed: dict | None = None) -> list[tuple[str, str, str, str, str]]:
    """(slug, claim, field, old text, new text) for every ``LABEL_FIELDS`` edit between ``rev`` and ``end`` in rows that
    existed at ``rev``: the stored label patches an audit made without rerunning, plus wording changed by reruns."""
    renamed = {} if renamed is None else renamed
    out = []
    for f in sorted(RESULTS.glob("*/replication.json")):
        old = {r["claim"]: r for r in _old_rows(f.relative_to(ROOT).as_posix(), rev)}
        for row in rows_at(f, end):
            prev = old.get(renamed.get(row["claim"], row["claim"]))
            for field in LABEL_FIELDS if prev else ():
                if prev.get(field, "") != row.get(field, ""):
                    out.append((f.parent.name, row["claim"], field, prev.get(field, ""), row.get(field, "")))
    return out


def label_table(rev: str, end: str | None = None, renamed: dict | None = None) -> str:
    """Markdown table of ``label_changes``; an empty cell means the field did not exist."""
    try:
        rows = label_changes(rev, end, renamed)
    except (OSError, subprocess.SubprocessError):
        return f"(git is not available, so the comparison with `{rev}` could not be generated.)"
    def cell(t: object) -> str:  # keep Markdown table cells intact
        return str(t).replace("|", "\\|").replace("\n", " ")

    lines = [f"| Entry | Row | Field | Before (`{rev}`) | After |", "|---|---|---|---|---|"]
    lines += [f"| {s} | {cell(c)} | {fl} | {cell(o)} | {cell(n)} |" for s, c, fl, o, n in rows]
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(sys.argv[1] if len(sys.argv) > 1 else AUDIT_BASE, sys.argv[2] if len(sys.argv) > 2 else None))
