"""Reproduce the He I 10830 homogeneous-slab reference calculation.

Usage (from the repository root):

    python examples/run_end_to_end.py
    python examples/run_end_to_end.py --output-dir <path>

The input is ``examples/inputs/end_to_end_slab.json``. The script runs the
validated integrated workflow ``atomic_physics_engine.run_engine`` and writes
``result.json`` and ``result.h5`` to the output directory.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from atomic_physics_engine import run_engine  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "examples" / "outputs" / "reproduced_end_to_end",
        help="Directory where result.json and result.h5 are written.",
    )
    args = parser.parse_args()

    config = json.loads(
        (ROOT / "examples" / "inputs" / "end_to_end_slab.json").read_text(
            encoding="utf-8"
        )
    )
    result = run_engine(
        config,
        base_dir=ROOT,
        output_dir=args.output_dir,
        output_stem="result",
    )
    summary = result.synthesis_result.stokes["summary"]
    print(f"status: {result.status}")
    print(f"backend: {result.synthesis_result.backend['identifier']}")
    print(f"wavelength points: {summary['n_points']}")
    for name in ("I", "Q", "U", "V"):
        print(f"  max |{name}|: {summary[name]['max_abs']:.6e}")
    print(f"output directory: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
