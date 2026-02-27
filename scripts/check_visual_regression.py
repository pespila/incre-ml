from __future__ import annotations

import argparse
from pathlib import Path

from PIL import Image, ImageChops, ImageStat


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare screenshot against visual baseline"
    )
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--actual", required=True)
    parser.add_argument("--diff-output", default="artifacts/demo-home.diff.png")
    parser.add_argument(
        "--mean-diff-threshold",
        type=float,
        default=6.0,
        help="Max mean per-channel absolute pixel difference (0-255 scale)",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    baseline_path = Path(args.baseline)
    actual_path = Path(args.actual)
    diff_path = Path(args.diff_output)
    diff_path.parent.mkdir(parents=True, exist_ok=True)

    if not baseline_path.exists():
        print(
            f"Baseline not found at {baseline_path}; skipping comparison (bootstrap mode)."
        )
        return 0
    if not actual_path.exists():
        raise FileNotFoundError(f"Actual screenshot not found: {actual_path}")

    baseline = Image.open(baseline_path).convert("RGBA")
    actual = Image.open(actual_path).convert("RGBA")

    if baseline.size != actual.size:
        raise ValueError(
            f"Image size mismatch: baseline={baseline.size}, actual={actual.size}. "
            "Refresh baseline or stabilize viewport."
        )

    diff = ImageChops.difference(baseline, actual)
    diff.save(diff_path)

    stat = ImageStat.Stat(diff)
    mean_diff = max(float(m) for m in stat.mean[:3])
    print(f"Visual diff mean (max RGB channel): {mean_diff:.3f}")
    print(f"Diff image saved to: {diff_path}")

    if mean_diff > float(args.mean_diff_threshold):
        raise AssertionError(
            f"Visual regression exceeded threshold: {mean_diff:.3f} > "
            f"{args.mean_diff_threshold:.3f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
