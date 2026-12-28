"""Validate README links, generated preview files, and repository hygiene."""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_no_empty_source_directories():
    for folder in ("fundamentals", "simulations", "tools", "docs", "tests"):
        d = ROOT / folder
        assert d.is_dir(), f"Missing directory: {folder}"
        files = [p for p in d.rglob("*") if p.is_file() and "__pycache__" not in p.parts]
        assert len(files) > 0, f"Directory is empty: {folder}"


def test_readme_relative_links_exist():
    readme = ROOT / "README.md"
    assert readme.is_file(), "README.md must exist"
    text = readme.read_text(encoding="utf-8")

    # Match markdown links/images ![alt](path) or [label](path)
    targets = re.findall(r"!\[[^\]]*\]\(([^)]+)\)|\[[^\]]+\]\(([^)]+)\)", text)
    html_srcs = re.findall(r'src="([^"]+)"', text)
    all_refs = [a or b for a, b in targets] + html_srcs

    missing = []
    for ref in all_refs:
        if ref.startswith(("http://", "https://", "mailto:", "#")):
            continue
        clean = ref.split("#", 1)[0].strip()
        if not clean:
            continue
        if not (ROOT / clean).exists():
            missing.append(clean)

    assert not missing, f"Broken relative links in README.md: {missing}"


def test_all_registered_gifs_exist():
    from tools.run import REGISTRY

    missing = []
    for name in REGISTRY:
        gif = ROOT / "outputs" / "gifs" / f"{name}.gif"
        if not gif.is_file() or gif.stat().st_size == 0:
            missing.append(str(gif.relative_to(ROOT)))
    assert not missing, f"Missing or empty simulation GIFs: {missing}"
