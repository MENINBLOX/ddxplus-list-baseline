"""Compare a rerun with the results of the paper.

    python3 scripts/compare_results.py outputs/validation results/validation
    python3 scripts/compare_results.py outputs/test results/test

Every JSON file of the first directory is compared with the one of the same name in the second, value by value,
leaving out what describes a run (provenance, start times, commits, the list of checked files); patient-level files are
compared line by line. Exits with status 1 when anything differs or a file is missing.
"""

import gzip
import json
import sys
from pathlib import Path
from typing import Any

RUN_KEYS = {"provenance", "run", "commit", "reproduces"}


def values(node: Any, path: str = "") -> dict[str, Any]:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k not in RUN_KEYS:
                out.update(values(v, f"{path}/{k}"))
        return out
    if isinstance(node, list):
        out = {f"{path}#": len(node)}
        for i, v in enumerate(node):
            out.update(values(v, f"{path}/{i}"))
        return out
    return {path: node}


def read(path: Path) -> Any:
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text().splitlines()]
    return json.loads(path.read_text())


def compare(new: Path, stored: Path) -> str | None:
    """What differs, or None."""
    if new.name.endswith(".jsonl.gz"):
        a, b = (gzip.decompress(p.read_bytes()).splitlines() for p in (new, stored))
        n = sum(x != y for x, y in zip(a, b, strict=False)) + abs(len(a) - len(b))
        return f"{n} of {len(b)} patients differ" if n else None
    a, b = values(read(new)), values(read(stored))
    keys = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k) or (k in a) != (k in b))
    return f"{len(keys)} of {len(b)} values differ, first {keys[:3]}" if keys else None


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    new, stored = Path(sys.argv[1]), Path(sys.argv[2])
    failed = False
    for path in sorted(p for p in stored.rglob("*") if p.is_file()):
        name = path.relative_to(stored)
        difference = compare(new / name, path) if (new / name).exists() else "missing"
        failed |= difference is not None
        print(f"{'equal' if difference is None else difference}: {name}")
    sys.exit(failed)


if __name__ == "__main__":
    main()
