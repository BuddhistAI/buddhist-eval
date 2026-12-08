"""Bump buddhist-eval's version everywhere it is written, and print the new one.

Usage: python .github/scripts/bump_version.py {major,minor,patch}

The version lives in pyproject.toml, src/buddhist_eval/__init__.py and the
package's own entry in uv.lock. All three must agree before the bump.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEMVER = r"(\d+)\.(\d+)\.(\d+)"

# Each pattern captures (prefix)(version)(suffix) for exactly one occurrence.
TARGETS: dict[Path, re.Pattern[str]] = {
    ROOT / "pyproject.toml": re.compile(
        r'(\[project\][^\[]*?\nversion = ")' + SEMVER + r'(")', re.S
    ),
    ROOT / "src" / "buddhist_eval" / "__init__.py": re.compile(
        r'(\n__version__ = ")' + SEMVER + r'(")'
    ),
    ROOT / "uv.lock": re.compile(
        r'(\[\[package\]\]\nname = "buddhist-eval"\nversion = ")' + SEMVER + r'(")'
    ),
}


def bump(version: tuple[int, int, int], part: str) -> tuple[int, int, int]:
    major, minor, patch = version
    if part == "major":
        return major + 1, 0, 0
    if part == "minor":
        return major, minor + 1, 0
    if part == "patch":
        return major, minor, patch + 1
    raise SystemExit(f"unknown bump {part!r}; use major, minor or patch")


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    part = sys.argv[1]

    texts: dict[Path, str] = {}
    versions: dict[Path, tuple[int, int, int]] = {}
    for path, pattern in TARGETS.items():
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8")
        matches = list(pattern.finditer(text))
        if len(matches) != 1:
            raise SystemExit(f"{path.relative_to(ROOT)}: found {len(matches)} version strings, expected 1")
        texts[path] = text
        versions[path] = tuple(int(g) for g in matches[0].group(2, 3, 4))

    if len(set(versions.values())) != 1:
        found = {str(p.relative_to(ROOT)): ".".join(map(str, v)) for p, v in versions.items()}
        raise SystemExit(f"version strings disagree: {found}")

    new = ".".join(map(str, bump(next(iter(versions.values())), part)))
    for path, text in texts.items():
        updated = TARGETS[path].sub(lambda m: f"{m.group(1)}{new}{m.group(5)}", text)
        path.write_text(updated, encoding="utf-8")
    print(new)


if __name__ == "__main__":
    main()
