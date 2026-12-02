#!/usr/bin/env python
"""Reproduce Q4 downstream conditional index rasters and Chinese figures."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import q4_2d_corridor_projection
import q4_2d_corridor_figures


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path,
                        help="isolated directory for reproducibility audit")
    args = parser.parse_args()
    sys.argv = [sys.argv[0]]
    if args.output_dir:
        results = args.output_dir.resolve() / "results"
        figures = args.output_dir.resolve() / "figures"
        q4_2d_corridor_projection.main(output_dir=results)
        q4_2d_corridor_figures.DATA = results
        q4_2d_corridor_figures.OUT = figures
        figures.mkdir(parents=True, exist_ok=True)
    else:
        q4_2d_corridor_projection.main()
    q4_2d_corridor_figures.main()
