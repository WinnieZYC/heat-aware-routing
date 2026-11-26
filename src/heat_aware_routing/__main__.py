"""Command-line entry point for one OD and a time budget."""

import argparse
from dataclasses import asdict
import json
from pathlib import Path

import pandas as pd

from .router import OptimizationNotProven, solve_route


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the coolest walk within a time budget.")
    parser.add_argument("--edges", type=Path, required=True, help="Street-edge CSV or Parquet file.")
    parser.add_argument("--origin", type=int, required=True)
    parser.add_argument("--destination", type=int, required=True)
    parser.add_argument("--budget", type=float, required=True, help="Total walking time in minutes.")
    parser.add_argument("--hour", metavar="HHMM", help="Suffix for the hourly UTCI and coverage columns.")
    parser.add_argument("--speed", type=float, default=4.0, help="Walking speed in km/h.")
    parser.add_argument("--minimum-coverage", type=float, default=0.5)
    parser.add_argument("--tolerance", type=float, default=0.01, help="Optimality gap in degrees Celsius.")
    parser.add_argument("--time-limit", type=float, default=600, help="Solver time limit in seconds.")
    args = parser.parse_args()

    try:
        suffix = args.edges.suffix.lower()
        if suffix == ".csv":
            edges = pd.read_csv(args.edges)
        elif suffix == ".parquet":
            edges = pd.read_parquet(args.edges)
        else:
            parser.error("--edges must point to a .csv or .parquet file.")
        result = solve_route(
            edges,
            args.origin,
            args.destination,
            budget_min=args.budget,
            hour=args.hour,
            walking_speed_kmh=args.speed,
            minimum_coverage=args.minimum_coverage,
            tolerance_c=args.tolerance,
            time_limit_s=args.time_limit,
        )
    except (ValueError, OSError, ImportError, OptimizationNotProven) as exc:
        parser.exit(2, f"heat-route: {exc}\n")
    print(json.dumps(asdict(result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
