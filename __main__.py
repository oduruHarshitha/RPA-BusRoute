"""Command line entry point:  python -m bus_allocation --buses ... --passengers ... --routes ... --out ..."""
from __future__ import annotations

import argparse

from .allocate import AllocationConfig
from .pipeline import run


def main() -> int:
    p = argparse.ArgumentParser(prog="bus_allocation", description="Allocate buses to routes")
    p.add_argument("--buses", default="data/BusData_30k.xlsx")
    p.add_argument("--passengers", default="data/PassengerData.xlsx")
    p.add_argument("--routes", default="data/Smart_Chennai_Bus_Routes_30000.csv")
    p.add_argument("--out", default="output/bus_allocation.xlsx")
    p.add_argument("--turnaround", type=int, default=20, help="minutes between two trips of one bus")
    p.add_argument("--load-factor", type=float, default=1.0)
    p.add_argument("--no-cross-zone", action="store_true", help="never use a bus from another zone")
    args = p.parse_args()

    config = AllocationConfig(args.turnaround, args.load_factor, not args.no_cross_zone)
    result = run(args.buses, args.passengers, args.routes, args.out, config)

    print("\n=== Data quality ===")
    print(result.quality.to_string(index=False))
    print("\n=== Allocation summary ===")
    print(result.summary.to_string(index=False))
    if result.problems:
        print("\nVALIDATION PROBLEMS:")
        for problem in result.problems:
            print(" -", problem)
        return 1
    print(f"\nValidation passed. Report written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
