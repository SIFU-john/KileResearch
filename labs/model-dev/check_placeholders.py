"""Check that every {{RESULT: partNN.key}} in the model-dev articles maps to a real metrics.json value.

    python check_placeholders.py --smoke   # Phase A: keys exist in the CPU smoke-test outputs
    python check_placeholders.py           # Phase C: keys exist in the real H100 results
    python check_placeholders.py --list    # print every placeholder and its current value

Keys are dot paths into metrics.json; list items use their index, e.g. part12.scoreboard.0.accuracy.
It also counts {{CHECK: ...}} markers: an article is ready only when it has zero of both.
"""
import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kilegpt.common import REPO, results_root  # noqa: E402

RESULT = re.compile(r"\{\{RESULT:\s*([a-z0-9_]+)\.([A-Za-z0-9_.]+)\s*\}\}")
CHECK = re.compile(r"\{\{CHECK:")
FIGURE = re.compile(r"\{\{FIGURE:\s*([a-z0-9_]+)/([A-Za-z0-9_.-]+)\s*\}\}")


def resolve(obj, path):
    for part in path.split("."):
        if isinstance(obj, list) and part.isdigit() and int(part) < len(obj):
            obj = obj[int(part)]
        elif isinstance(obj, dict) and part in obj:
            obj = obj[part]
        else:
            raise KeyError(part)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    root = results_root(args.smoke)
    cache, missing, total, checks, figs_missing = {}, [], 0, 0, []
    for md in sorted((REPO / "articles" / "model-dev").glob("*.md")):
        text = md.read_text()
        n_check = len(CHECK.findall(text))
        checks += n_check
        for part, key in RESULT.findall(text):
            total += 1
            if part not in cache:
                p = root / part / "metrics.json"
                cache[part] = json.loads(p.read_text()) if p.exists() else None
            try:
                if cache[part] is None:
                    raise KeyError("no metrics.json")
                val = resolve(cache[part], key)
                if args.list:
                    print(f"{md.name}: {part}.{key} = {str(val)[:80]!r}")
            except KeyError as e:
                missing.append(f"{md.name}: {part}.{key}  (missing: {e})")
        for part, fname in FIGURE.findall(text):
            if not (root / part / fname).exists():
                figs_missing.append(f"{md.name}: {part}/{fname}")
        print(f"{md.name}: {len(RESULT.findall(text))} RESULT, {n_check} CHECK, {len(FIGURE.findall(text))} FIGURE")
    print(f"\n{total} RESULT placeholders, {len(missing)} unresolved; {checks} CHECK markers; "
          f"{len(figs_missing)} figures missing (results dir: {root})")
    for m in missing + figs_missing:
        print("  MISSING", m)
    sys.exit(1 if missing or figs_missing else 0)


if __name__ == "__main__":
    main()
