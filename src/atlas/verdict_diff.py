"""Compare every verdict row in ``results/`` with the same row at an earlier git revision.

Local context: rows are matched by claim text (plus an explicit map for renamed claims); a row is listed when its
verdict, its post-hoc status or its measured value (``ours``) changed. Rows that did not exist at the revision (for
example the audit's "Audit:" re-analyses) are not listed here; ``report.audit_table`` lists those.
Global context: the independent audit (reports/reviews/independent-audit-2026-11-28.md) uses this, via
``atlas.report``, to show every verdict its bug fixes and reclassifications changed, from the stored results rather
than hand-typed numbers. Needs git; without it the table says so.

Usage: ``uv run python -m atlas.verdict_diff [REV]`` (default: the last commit before the audit).
"""

from __future__ import annotations

import json
import subprocess
import sys

from .common.env import RESULTS, ROOT

# Merge commit of the repository just before the independent audit started (PR #7, 2026-11-28).
AUDIT_BASE = "cd88a13"
# Claims renamed by the audit: new text -> text at AUDIT_BASE.
RENAMED = {
    "Swapping J-space coefficients (NNLS variant; not the paper's gradient-pursuit decomposition) swaps the concept":
        "Swapping J-space coefficients (paper-style sparse NNLS decomposition) swaps the concept",
}


def _old_rows(path: str, rev: str) -> list[dict]:
    """Rows of ``path`` (repo-relative, POSIX) at ``rev``; [] if the file did not exist there."""
    try:
        return json.loads(subprocess.check_output(["git", "show", f"{rev}:{path}"], cwd=ROOT, text=True, encoding="utf-8",
                                                  stderr=subprocess.DEVNULL))
    except subprocess.CalledProcessError:
        return []


def _verdict(row: dict) -> str:
    return row.get("verdict", "n/a") + (" (post-hoc)" if row.get("post_hoc") else "")


def changes(rev: str = AUDIT_BASE) -> list[tuple[str, str, dict, dict]]:
    """(slug, claim, old row, new row) for every row whose verdict, post-hoc status or ``ours`` changed since ``rev``."""
    out = []
    for f in sorted(RESULTS.glob("*/replication.json")):
        old = {r["claim"]: r for r in _old_rows(f.relative_to(ROOT).as_posix(), rev)}
        for row in json.loads(f.read_text(encoding="utf-8")):
            prev = old.get(RENAMED.get(row["claim"], row["claim"]))
            if prev and (_verdict(prev) != _verdict(row) or prev.get("ours") != row.get("ours")):
                out.append((f.parent.name, row["claim"], prev, row))
    return out


def table(rev: str = AUDIT_BASE) -> str:
    """Markdown table of ``changes(rev)``; verdict changes are in bold."""
    try:
        rows = changes(rev)
    except (OSError, subprocess.SubprocessError):
        return f"(git is not available, so the comparison with `{rev}` could not be generated.)"

    def cell(t: object) -> str:  # keep Markdown table cells intact
        return str(t).replace("|", "\\|").replace("\n", " ")

    lines = [f"| Entry | Row | Before the audit (`{rev}`) | After the audit | Verdict |", "|---|---|---|---|---|"]
    for slug, claim, prev, row in rows:
        v_old, v_new = _verdict(prev), _verdict(row)
        verdict = f"**{v_old} → {v_new}**" if v_old != v_new else f"{v_new} (unchanged)"
        lines.append(f"| {slug} | {cell(claim)} | {cell(prev.get('ours', ''))} | {cell(row.get('ours', ''))} | {verdict} |")
    return "\n".join(lines)


if __name__ == "__main__":
    print(table(sys.argv[1] if len(sys.argv) > 1 else AUDIT_BASE))
