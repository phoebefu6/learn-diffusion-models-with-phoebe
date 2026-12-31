"""Compare the Python canon with the browser-engine canon BY VALUE (never a text diff).

    python3 materials/compare-ladder.py canon-python.json canon-node.json [--plant]

Every number must agree to 1e-5. --plant moves one Python value by 0.1 percent first, and the script must
then fail: a comparer that cannot fail proves nothing.
"""
import json
import sys


def walk(a, b, path, bad, seen):
    if isinstance(a, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                bad.append(f"{path}.{k}: missing on one side")
            else:
                walk(a[k], b[k], f"{path}.{k}", bad, seen)
    elif isinstance(a, list):
        if len(a) != len(b):
            bad.append(f"{path}: length {len(a)} vs {len(b)}")
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}[{i}]", bad, seen)
    else:
        seen.append(abs(a - b))
        if not abs(a - b) <= 1e-5:
            bad.append(f"{path}: {a} vs {b}")


def main():
    files = [a for a in sys.argv[1:] if not a.startswith("--")]
    py, nd = (json.load(open(f)) for f in files)
    if "--plant" in sys.argv:
        py["scale"][3][5]["cover"] *= 1.001
    bad, seen = [], []
    walk(py, nd, "", bad, seen)
    print(f"compared {len(seen)} values, {len(bad)} mismatches, largest gap {max(seen):.2e}")
    for b in bad[:20]:
        print("  ", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
