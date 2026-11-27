"""Generate SYNTHETIC input datasets for the allocation system.

The files get the names used in the project (BusData_30k.xlsx, PassengerData.xlsx,
Smart_Chennai_Bus_Routes_30000.csv) but contain generated data - no real fleet or
passenger information. They are deliberately "dirty" (spelling variants, duplicates,
mixed time formats, missing values ...) so the standardisation step has real work to do.

    python -m bus_allocation.generate_data --out_dir data
    python -m bus_allocation.generate_data --out_dir sample_data --n_buses 150 --n_routes 400 \
        --n_passengers 800 --buses_name BusData_sample.xlsx ...
"""
from __future__ import annotations

import argparse
import zlib
from datetime import date, timedelta
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd

from .locations import CANONICAL_LOCATIONS, ZONES, zone_of

HUBS = {"T. Nagar": 5, "Chennai Central": 5, "Koyambedu": 5, "Tambaram": 4, "Anna Nagar": 4, "Velachery": 4,
        "Guindy": 4, "Adyar": 3, "Egmore": 3, "Porur": 3, "Sholinganallur": 3, "Broadway": 3,
        "Vadapalani": 3, "Perambur": 2, "Ambattur": 2, "Saidapet": 2, "Thiruvanmiyur": 2}
BUS_TYPES = {"Ordinary": (0.45, [50, 52, 55, 60]), "Deluxe": (0.15, [45, 48, 50]), "Express": (0.15, [50, 52, 54]),
             "AC": (0.10, [40, 42, 45]), "Electric": (0.10, [35, 38, 40]), "Mini": (0.05, [20, 22, 25])}
HOUR_WEIGHTS = {5: 1, 6: 3, 7: 6, 8: 9, 9: 9, 10: 6, 11: 4, 12: 4, 13: 4, 14: 4, 15: 5, 16: 6, 17: 9, 18: 9,
                19: 7, 20: 4, 21: 2, 22: 1}


# ----------------------------------------------------------------- noise helpers --
def _variant(rng: np.random.Generator, name: str) -> str:
    """A realistic mis-spelling / formatting variant of a locality name."""
    kind = rng.integers(0, 6)
    if kind == 0:
        return name.upper()
    if kind == 1:
        return name.lower()
    if kind == 2:
        return f" {name}  "
    if kind == 3:
        return name.replace(".", "").replace(" ", "")  # "T. Nagar" -> "TNagar"
    if kind == 4 and len(name) > 5:  # drop one inner letter -> typo
        i = int(rng.integers(2, len(name) - 2))
        return name[:i] + name[i + 1:]
    return name.replace(". ", " ")


def _dirty_locations(rng: np.random.Generator, names: List[str], rate: float) -> List[str]:
    return [_variant(rng, n) if rng.random() < rate else n for n in names]


def _pair_distance(origin: str, destination: str) -> float:
    """Stable pseudo-distance per origin/destination pair (same zone: shorter)."""
    seed = zlib.crc32(f"{origin}|{destination}".encode())
    r = np.random.default_rng(seed)
    return float(r.uniform(4, 12) if zone_of(origin) == zone_of(destination) else r.uniform(10, 32))


def _weights(names: List[str]) -> np.ndarray:
    w = np.array([HUBS.get(n, 1) for n in names], dtype=float)
    return w / w.sum()


def _od_pool(rng: np.random.Generator, size: int) -> pd.DataFrame:
    """Directed origin-destination pairs, popular hubs appearing more often."""
    w = _weights(CANONICAL_LOCATIONS)
    pairs = set()
    while len(pairs) < size:
        o, d = rng.choice(CANONICAL_LOCATIONS, 2, replace=False, p=w)
        pairs.add((str(o), str(d)))
    df = pd.DataFrame(sorted(pairs), columns=["origin", "destination"])
    df["weight"] = [HUBS.get(o, 1) * HUBS.get(d, 1) for o, d in zip(df["origin"], df["destination"])]
    return df


def _sample_pool(rng: np.random.Generator, pool: pd.DataFrame, n: int) -> pd.DataFrame:
    idx = rng.choice(len(pool), n, p=pool["weight"] / pool["weight"].sum())
    return pool.iloc[idx].reset_index(drop=True)


def _hours(rng: np.random.Generator, n: int) -> np.ndarray:
    hours = np.array(list(HOUR_WEIGHTS))
    w = np.array(list(HOUR_WEIGHTS.values()), dtype=float)
    return rng.choice(hours, n, p=w / w.sum())


# ------------------------------------------------------------------- generators --
def generate_buses(n: int, rng: np.random.Generator) -> pd.DataFrame:
    types = rng.choice(list(BUS_TYPES), n, p=[v[0] for v in BUS_TYPES.values()])
    capacity = np.array([rng.choice(BUS_TYPES[t][1]) for t in types], dtype=object)
    status = rng.choice(["Active", "Maintenance", "Out of Service"], n, p=[0.86, 0.09, 0.05]).astype(object)
    depot = rng.choice(CANONICAL_LOCATIONS, n).astype(object)

    df = pd.DataFrame({
        "bus_id": [f"MTC{i:05d}" for i in range(1, n + 1)],
        "registration_no": [f"TN {rng.integers(1, 99):02d} {chr(65 + rng.integers(0, 26))}{chr(65 + rng.integers(0, 26))} "
                            f"{rng.integers(1000, 9999)}" for _ in range(n)],
        "bus_type": types.astype(object),
        "capacity": capacity,
        "depot": depot,
        "fuel_type": np.where(types == "Electric", "Electric", rng.choice(["Diesel", "CNG"], n)),
        "year_of_manufacture": rng.integers(2008, 2026, n),
        "status": status,
    })

    # --- dirt ---
    m = rng.random(n)
    df.loc[m < 0.02, "capacity"] = [f"{c} seats" for c in df.loc[m < 0.02, "capacity"]]
    df.loc[(m >= 0.02) & (m < 0.035), "capacity"] = None
    df.loc[(m >= 0.035) & (m < 0.045), "capacity"] = 0  # impossible value
    dirty = rng.random(n) < 0.03
    df.loc[dirty, "status"] = [rng.choice(["ACTIVE ", "active", "in service", "Under Repair", "inactive"]) for _ in range(dirty.sum())]
    dd = rng.random(n) < 0.04
    df.loc[dd, "depot"] = [f"{_variant(rng, d)} Depot" for d in df.loc[dd, "depot"]]
    bt = rng.random(n) < 0.015
    df.loc[bt, "bus_type"] = [rng.choice(["A/C", "ordinary ", "Express Service", "EV"]) for _ in range(bt.sum())]
    dups = df.sample(max(1, int(n * 0.005)), random_state=int(rng.integers(0, 10_000)))
    return pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=1).reset_index(drop=True)


def generate_routes(n: int, rng: np.random.Generator, pool: pd.DataFrame) -> pd.DataFrame:
    od = _sample_pool(rng, pool, n)
    hour = _hours(rng, n)
    minute = rng.choice(range(0, 60, 5), n)
    base = np.array([_pair_distance(o, d) for o, d in zip(od["origin"], od["destination"])])
    distance = np.round(base * rng.uniform(0.95, 1.1, n), 1)
    duration = np.round(distance / rng.uniform(14, 22, n) * 60).astype(int)
    suffix = rng.choice(["", "", "A", "B", "C", "M", "X"], n)
    route_no = [f"{rng.integers(1, 600)}{s}" for s in suffix]

    df = pd.DataFrame({
        "route_id": [f"R{i:06d}" for i in range(1, n + 1)],
        "route_no": route_no,
        "origin": _dirty_locations(rng, list(od["origin"]), 0.06),
        "destination": _dirty_locations(rng, list(od["destination"]), 0.06),
        "distance_km": distance.astype(object),
        "scheduled_departure": [f"{h:02d}:{m:02d}" for h, m in zip(hour, minute)],
        "duration_min": duration.astype(object),
        "stops": rng.integers(8, 45, n),
    })

    # --- dirt ---
    fmt = rng.random(n)
    pm = fmt < 0.05
    df.loc[pm, "scheduled_departure"] = [f"{(h % 12) or 12}:{m:02d} {'PM' if h >= 12 else 'AM'}"
                                         for h, m in zip(hour[pm], minute[pm])]
    df.loc[(fmt >= 0.05) & (fmt < 0.055), "scheduled_departure"] = "25:99"
    df.loc[rng.random(n) < 0.02, "distance_km"] = None
    df.loc[rng.random(n) < 0.015, "duration_min"] = None
    same = rng.random(n) < 0.002
    df.loc[same, "destination"] = df.loc[same, "origin"]
    dups = df.sample(max(1, int(n * 0.005)), random_state=int(rng.integers(0, 10_000))).copy()
    dups["route_id"] = [f"R9{i:05d}" for i in range(len(dups))]  # same trip, new id
    return pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=2).reset_index(drop=True)


def generate_passengers(n: int, rng: np.random.Generator, pool: pd.DataFrame, n_days: int = 7) -> pd.DataFrame:
    od = _sample_pool(rng, pool, n)
    stray = rng.random(n) < 0.08  # a few journeys outside the scheduled network
    if stray.any():
        o = rng.choice(CANONICAL_LOCATIONS, stray.sum())
        d = rng.choice(CANONICAL_LOCATIONS, stray.sum())
        od.loc[stray, "origin"], od.loc[stray, "destination"] = o, d
    hour = _hours(rng, n)
    minute = rng.integers(0, 60, n)
    first = date(2026, 2, 2)
    days = [first + timedelta(days=int(k)) for k in rng.integers(0, n_days, n)]
    date_fmt = rng.integers(0, 3, n)
    dates = [d.isoformat() if f == 0 else d.strftime("%d/%m/%Y") if f == 1 else d.strftime("%d-%b-%Y")
             for d, f in zip(days, date_fmt)]
    boost = np.array([HUBS.get(o, 1) for o in od["origin"]])

    df = pd.DataFrame({
        "record_id": [f"P{i:06d}" for i in range(1, n + 1)],
        "travel_date": dates,
        "origin": _dirty_locations(rng, list(od["origin"]), 0.08),
        "destination": _dirty_locations(rng, list(od["destination"]), 0.08),
        "boarding_time": [f"{h:02d}:{m:02d}" for h, m in zip(hour, minute)],
        "passenger_count": (rng.integers(8, 50, n) + boost * rng.integers(0, 14, n)).astype(object),
        "category": rng.choice(["General", "Student", "Office", "Senior"], n, p=[0.4, 0.25, 0.3, 0.05]),
    })

    # --- dirt ---
    m = rng.random(n)
    df.loc[m < 0.01, "passenger_count"] = None
    df.loc[(m >= 0.01) & (m < 0.015), "passenger_count"] = -5
    ampm = rng.random(n) < 0.05
    df.loc[ampm, "boarding_time"] = [f"{(h % 12) or 12}:{mm:02d} {'PM' if h >= 12 else 'AM'}"
                                     for h, mm in zip(hour[ampm], minute[ampm])]
    dups = df.sample(max(1, int(n * 0.005)), random_state=int(rng.integers(0, 10_000))).copy()
    dups["record_id"] = [f"P9{i:05d}" for i in range(len(dups))]
    return pd.concat([df, dups], ignore_index=True).sample(frac=1, random_state=3).reset_index(drop=True)


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Generate synthetic (dirty) input files")
    p.add_argument("--out_dir", default="data")
    p.add_argument("--n_buses", type=int, default=30_000)
    p.add_argument("--n_routes", type=int, default=30_000)
    p.add_argument("--n_passengers", type=int, default=30_000)
    p.add_argument("--od_pairs", type=int, default=800, help="size of the pool of origin-destination pairs")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--buses_name", default="BusData_30k.xlsx")
    p.add_argument("--passengers_name", default="PassengerData.xlsx")
    p.add_argument("--routes_name", default="Smart_Chennai_Bus_Routes_30000.csv")
    args = p.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pool = _od_pool(rng, args.od_pairs)

    generate_buses(args.n_buses, rng).to_excel(out / args.buses_name, index=False)
    generate_passengers(args.n_passengers, rng, pool).to_excel(out / args.passengers_name, index=False)
    generate_routes(args.n_routes, rng, pool).to_csv(out / args.routes_name, index=False)
    print(f"Wrote {args.buses_name}, {args.passengers_name} and {args.routes_name} to {out}/")


if __name__ == "__main__":
    main()
