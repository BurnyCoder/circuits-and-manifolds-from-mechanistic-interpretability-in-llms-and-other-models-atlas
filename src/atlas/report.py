"""Regenerate every results table in README.md and reports/ from ``results/<slug>/*.json``.

Local context: prose files carry marker pairs ``<!-- table:NAME -->`` … ``<!-- /table:NAME -->``; this script
rewrites only the text between them, so hand-written explanations survive and every number in a table comes from a
results file (CLAUDE.md: "no hand-typed numbers, and one command regenerates all tables").
Global context: entry modules write ``results/<slug>/{metrics,replication}.json`` via ``common.io.write_entry``; the
website reads the same verdict rows from ``site/public/data/<slug>.json``.

Usage: ``uv run python -m atlas.report``
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

from . import verdict_diff as vd
from .common.env import RESULTS, ROOT
from .common.post_hoc import RETESTS
from .verdict_diff import table as verdict_changes  # rows changed between two revisions (needs git)

EXPERIMENTS = ROOT / "reports" / "experiments"
REVIEWS = ROOT / "reports" / "reviews"
# Files whose `scoreboard` table lists every recomputed entry.
SCOREBOARD_FILES = [ROOT / "README.md", EXPERIMENTS / "experiments.md"]
# Each independent audit's report and the revisions its generated tables compare (`audit`: the "Audit:" rows it added;
# `audit-changes`: the rows it changed). `end` is the audit's merge commit, or None while it is open (working tree).
# A finished audit's tables are read at its end revision, so later reruns never rewrite its record.
AUDITS = [
    {"file": REVIEWS / "independent-audit-2026-11-28.md", "base": vd.AUDIT_BASE, "end": vd.AUDIT_END, "renamed": vd.RENAMED},
    {"file": REVIEWS / "independent-audit-2-2026-11-29.md", "base": vd.AUDIT2_BASE, "end": vd.AUDIT2_END, "renamed": vd.RENAMED_2},
    # Open audit: compared with the working tree until its final-results commit is set as its end.
    {"file": REVIEWS / "independent-audit-3-2026-12-05.md", "base": vd.AUDIT3_BASE, "end": vd.AUDIT3_END, "renamed": vd.RENAMED_3},
]
VERDICT_ICON = {"pass": "✅ pass", "partial": "🟡 partial", "fail": "❌ fail", "n/a": "n/a"}


def load_results() -> dict[str, dict]:
    """Map slug -> {'meta', 'summary', 'replication'} for every results/<slug>/ folder with verdict rows.

    Support files without claims (e.g. ``gpt2-map``, the Model Explorer's head scores) are skipped.
    """
    out = {}
    for d in sorted(p for p in RESULTS.iterdir() if (p / "metrics.json").exists()):
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        rep_file = d / "replication.json"
        rep = json.loads(rep_file.read_text(encoding="utf-8")) if rep_file.exists() else []
        if not rep or metrics.get("meta", {}).get("quick"):
            continue  # no claims, or a --quick smoke-test output
        out[d.name] = {"meta": metrics.get("meta", {}), "summary": metrics.get("summary", {}), "replication": rep}
    return out


def _cell(text: object) -> str:
    """Make a value safe inside a Markdown table cell (pipes would split the cell)."""
    return str(text).replace("|", "\\|").replace("\n", " ")


def scoreboard_table(res: dict[str, dict], from_dir: Path = ROOT) -> str:
    """One row per entry: models, claims, pass / partial / fail counts, runtime, link to its report.

    Links are written relative to ``from_dir`` (the directory of the file the table goes into).
    """
    lines = ["| Entry | Models | Pre-stated verdict rows | ✅ pass | 🟡 partial | ❌ fail | Post-hoc rows (not counted) | Runtime (s) | Generated (UTC) |",
             "|---|---|---|---|---|---|---|---|---|"]
    totals = {"pass": 0, "partial": 0, "fail": 0, "claims": 0, "post_hoc": 0, "retested": 0, "controlled": 0}
    for slug, r in res.items():
        # Post-hoc rows (analysis chosen after seeing results for that claim) are listed but never counted.
        pre = [row for row in r["replication"] if not row.get("post_hoc")]
        n_post = len(r["replication"]) - len(pre)
        verdicts = [row.get("verdict", "n/a") for row in pre]
        counts = {k: verdicts.count(k) for k in ("pass", "partial", "fail")}
        for k, v in counts.items():
            totals[k] += v
        totals["claims"] += len(verdicts)
        totals["post_hoc"] += n_post
        # Counted rows linked to a counted confirmatory row (common/post_hoc.py RETESTS; second independent audit): a
        # "Confirmatory:" row re-tests the same claim, so that claim appears twice in the counts; a "Confirmatory control:"
        # row is a control of a related claim. The column used to say "claims".
        for prefix, conf in RETESTS.get(slug, {}).items():
            src = next((row for row in pre if row.get("claim", "").startswith(prefix)), None)
            tgt = next((row for row in pre if row.get("claim", "").startswith(conf)), None)
            if src is not None and tgt is not None:
                totals["controlled" if conf.startswith("Confirmatory control") else "retested"] += 1
        meta = r["meta"]
        runtime = meta.get("runtime_s")
        link = Path(os.path.relpath(EXPERIMENTS / slug / "experiment.md", from_dir)).as_posix()
        lines.append(
            f"| [{slug}]({link}) | {_cell(', '.join(meta.get('models', [])))} | "
            f"{len(verdicts)} | {counts['pass']} | {counts['partial']} | {counts['fail']} | {n_post} | "
            f"{'' if runtime is None else round(runtime)} | {meta.get('generated', '')} |"
        )
    lines.append(f"| **Total ({len(res)} entries)** | | **{totals['claims']}** | **{totals['pass']}** | "
                 f"**{totals['partial']}** | **{totals['fail']}** | **{totals['post_hoc']}** | | |")
    lines.append("")
    distinct = totals["claims"] - totals["retested"]
    lines.append(f"{totals['retested']} of the {totals['claims']} counted rows are claims that a counted confirmatory row re-tests, and "
                 f"{totals['controlled']} more have a counted confirmatory control of a related claim, so the counts cover {distinct} "
                 f"distinct claims ({distinct - totals['controlled']} if those controls are read as re-tests).")
    return "\n".join(lines)


def verdict_cell(row: dict) -> str:
    """Verdict with icon, plus the annotations of common/post_hoc.py: the post-hoc reason (row not counted), the verdict
    of the confirmatory re-test of the same claim, and a note on what the verdict does not show."""
    v = VERDICT_ICON.get(row.get("verdict", "n/a"), row.get("verdict"))
    if row.get("post_hoc"):
        v += f" (post-hoc: {_cell(row['post_hoc'])})"
    if row.get("retest"):
        v += f" · confirmatory re-test: {VERDICT_ICON.get(row['retest'], row['retest'])}"
    if row.get("note"):
        v += f" · ⚠ {_cell(row['note'])}"
    return v


def headline_table(res: dict[str, dict]) -> str:
    """One row per entry: its first (headline) claim, the published value, ours, and the verdict. The verdict cell also
    shows the confirmatory re-test of the same claim and any note (independent audit 2026-11-28: a bare row-0 verdict
    overstated five entries whose confirmatory re-tests were weaker)."""
    lines = ["| Entry | Headline claim | Published | Ours | Verdict |", "|---|---|---|---|---|"]
    for slug, r in res.items():
        row = r["replication"][0]
        lines.append(f"| {slug} | " + " | ".join(_cell(row.get(k, "")) for k in ("claim", "published", "ours"))
                     + f" | {verdict_cell(row)} |")
    return "\n".join(lines)


CONTENT = ROOT / "site" / "src" / "content" / "entries"
FIDELITY_ICON = {"recomputed": "🟢 recomputed", "replicated": "🔵 open replication", "redrawn": "🟠 redrawn"}
SITE_URL = "https://burnycoder.github.io/circuits-and-manifolds-from-mechanistic-interpretability-in-llms-and-other-models-atlas/#/entry/"


def audit_table(base: str, end: str | None = None) -> str:
    """The paper-faithful re-analysis rows (claim starts with "Audit:") one audit added: present at ``end`` (working
    tree when None) and absent at ``base``. Audit rows are post-hoc and never counted."""
    lines = ["| Entry | Audit re-analysis | Published | Ours | Criterion | Verdict |", "|---|---|---|---|---|---|"]
    try:
        for f in sorted(RESULTS.glob("*/replication.json")):
            before = {r["claim"] for r in vd._old_rows(f.relative_to(ROOT).as_posix(), base)}
            for row in vd.rows_at(f, end):
                if row.get("claim", "").startswith("Audit:") and row["claim"] not in before:
                    lines.append(f"| {f.parent.name} | " + " | ".join(_cell(row.get(k, "")) for k in ("claim", "published", "ours", "criterion"))
                                 + f" | {VERDICT_ICON.get(row.get('verdict', 'n/a'))} |")
    except OSError:  # git missing: say so instead of writing a silently empty table
        return f"(git is not available, so the audit rows added since `{base}` could not be listed.)"
    return "\n".join(lines)


def catalogue_table() -> str:
    """Every atlas entry (from the site's Markdown frontmatter): title, category, models, fidelity, evidence."""
    import yaml  # PyYAML, a transitive dependency of transformers / huggingface_hub

    metas = []
    for f in CONTENT.glob("*.md"):
        front = f.read_text(encoding="utf-8").split("---")[1]
        metas.append(yaml.safe_load(front))
    metas.sort(key=lambda m: m.get("order", 999))
    lines = ["| Entry | Category | Models | Data | Evidence |", "|---|---|---|---|---|"]
    for m in metas:
        lines.append(f"| [{_cell(m['title'])}]({SITE_URL}{m['slug']}) | {m['category']} | {_cell(', '.join(m['models']))} | "
                     f"{FIDELITY_ICON.get(m['fidelity'], m['fidelity'])} | {m['evidence']} |")
    return "\n".join(lines)


def replication_table(rows: list[dict]) -> str:
    """Published claim vs our measurement vs the pre-stated criterion (from reports/planned-runs.md) vs verdict."""
    lines = ["| Claim | Published | Ours | Criterion | Verdict |", "|---|---|---|---|---|"]
    for row in rows:
        lines.append("| " + " | ".join(_cell(row.get(k, "")) for k in ("claim", "published", "ours", "criterion"))
                     + f" | {verdict_cell(row)} |")
    return "\n".join(lines)


def summary_table(summary: dict) -> str:
    """Every scalar in the entry's summary dict (the same values the website templates read)."""
    lines = ["| Key | Value |", "|---|---|"]
    for k, v in summary.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            lines.append(f"| `{k}` | {_cell(v)} |")
    return "\n".join(lines)


def replace_block(text: str, name: str, body: str) -> str:
    """Replace the content between <!-- table:name --> and <!-- /table:name --> (markers kept)."""
    pattern = re.compile(rf"(<!-- table:{re.escape(name)} -->)(.*?)(<!-- /table:{re.escape(name)} -->)", re.DOTALL)
    return pattern.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", text)


def update_file(path: Path, tables: dict[str, str]) -> bool:
    """Rewrite all marker blocks present in ``path``; return True if the file changed."""
    if not path.exists():
        return False
    old = path.read_text(encoding="utf-8")
    new = old
    for name, body in tables.items():
        new = replace_block(new, name, body)
    if new != old:
        path.write_text(new, encoding="utf-8")
    return new != old


def ensure_experiment_file(slug: str) -> Path:
    """Create reports/experiments/<slug>/experiment.md with empty marker blocks if it does not exist yet."""
    path = EXPERIMENTS / slug / "experiment.md"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            f"# Experiment: {slug}\n\n## Results vs published claims\n\n<!-- table:replication -->\n"
            "<!-- /table:replication -->\n\n## All summary values\n\n<!-- table:summary -->\n<!-- /table:summary -->\n",
            encoding="utf-8",
        )
    return path


def main() -> None:
    res = load_results()
    changed = []
    for f in SCOREBOARD_FILES:
        tables = {"scoreboard": scoreboard_table(res, f.parent), "headlines": headline_table(res), "catalogue": catalogue_table()}
        if update_file(f, tables):
            changed.append(f)
    for a in AUDITS:
        tables = {"audit": audit_table(a["base"], a["end"]), "audit-changes": verdict_changes(a["base"], a["end"], a["renamed"]),
                  "audit-labels": vd.label_table(a["base"], a["end"], a["renamed"])}
        if update_file(a["file"], tables):
            changed.append(a["file"])
    for slug, r in res.items():
        f = ensure_experiment_file(slug)
        if update_file(f, {"replication": replication_table(r["replication"]), "summary": summary_table(r["summary"])}):
            changed.append(f)
    print(f"{len(res)} entries; updated {len(changed)} files:")
    for f in changed:
        print("  ", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
