"""Style guard: no em dashes (U+2014) in the repository's own prose and code.

Local context: the project's writing uses plain punctuation (colon, comma, parentheses, semicolon) instead of em
dashes; this test keeps them from creeping back into Markdown, code comments, docstrings and site text.
Global context: data files are exempt on purpose. site/public/data/*.json and results/ hold raw model outputs and
vocabulary tokens (e.g. Qwen3-generated stories, tokens made of dash runs), which must stay exactly as the models
produced them.
"""

import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EM_DASH = chr(0x2014)  # written as a code point so this file contains no em dash itself
CHECKED = {".md", ".py", ".ts", ".tsx", ".css", ".html", ".yml", ".yaml", ".toml", ".sh", ".example", ".gitignore"}


def tracked_text_files() -> list[Path]:
    # `git ls-files` lists exactly the committed files (not .venv, node_modules or dist); filter by extension.
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout.decode()
    return [ROOT / f for f in out.split("\0") if f and (Path(f).suffix or Path(f).name) in CHECKED]


def test_no_em_dashes_in_prose_or_code():
    hits = [
        f"{p.relative_to(ROOT).as_posix()}:{i}"
        for p in tracked_text_files()
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if EM_DASH in line
    ]
    assert not hits, "em dashes found (use a colon, comma, parentheses or semicolon): " + ", ".join(hits[:20])
