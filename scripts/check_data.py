"""Checks a filled-in evaluation folder and lists any problems row by row.

    python -m scripts.check_data --data eval/real
"""
import argparse

from scripts.dataset import check, summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="eval/real")
    a = ap.parse_args()
    problems, warnings = check(a.data)
    print(summary(a.data))
    if warnings:
        print(f"\n{len(warnings)} warning(s):")
        for w in warnings:
            print("  -", w)
    if problems:
        print(f"\n{len(problems)} problem(s):")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print("All good. Next: python -m scripts.evaluate --data", a.data)


if __name__ == "__main__":
    main()
