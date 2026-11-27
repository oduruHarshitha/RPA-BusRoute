"""Demand estimation and bus-to-trip allocation.

Model
-----
* Every row of the (cleaned) route data is one **scheduled trip** that needs one bus.
* Passenger records are grouped by (origin, destination, hour); their average daily
  total is split evenly over the trips scheduled in that slot -> ``expected_passengers``.
* Trips are processed in departure order. For each trip the allocator picks:
    1. the **smallest active bus whose capacity fits** the expected passengers
       (if none fits, the largest free bus is used and the trip is flagged OVERCROWDED);
    2. among those, a bus whose **depot is in the same zone** as the trip's origin
       (otherwise a bus from another zone is used and the trip is flagged ``cross_zone``);
    3. only buses that are **free**: a bus that finished a trip is available again after
       a turnaround time, so no bus is ever double-booked.
* Trips for which no bus is free are reported as NO_BUS.
"""
from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

SERVICE_WINDOW_MIN = 19 * 60  # 05:00-24:00, denominator for bus utilisation


@dataclass
class AllocationConfig:
    turnaround_min: int = 20        # minutes a bus needs after a trip before it can start the next
    load_factor: float = 1.0        # a bus "fits" if expected_passengers <= capacity * load_factor
    allow_cross_zone: bool = True   # may a bus from another zone serve the trip?


def fmt_time(minutes: float) -> str:
    minutes = int(minutes)
    return f"{(minutes // 60) % 24:02d}:{minutes % 60:02d}"


def compute_trip_demand(routes: pd.DataFrame, passengers: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Attach ``expected_passengers`` to every trip and find demand that has no trip at all."""
    slot = ["origin", "destination", "hour"]
    valid_dates = passengers["travel_date"].dropna()
    n_days = max(1, valid_dates.nunique())

    demand = passengers.groupby(slot, as_index=False)["passenger_count"].sum()
    demand["avg_daily_passengers"] = demand["passenger_count"] / n_days

    trips_per_slot = routes.groupby(slot).size().rename("trips_in_slot").reset_index()
    trips = routes.merge(trips_per_slot, on=slot, how="left").merge(
        demand[slot + ["avg_daily_passengers"]], on=slot, how="left"
    )
    trips["avg_daily_passengers"] = trips["avg_daily_passengers"].fillna(0.0)
    trips["expected_passengers"] = np.ceil(trips["avg_daily_passengers"] / trips["trips_in_slot"]).astype(int)

    unserved = demand.merge(trips_per_slot, on=slot, how="left")
    unserved = unserved[unserved["trips_in_slot"].isna()].drop(columns="trips_in_slot")
    unserved = unserved.rename(columns={"passenger_count": "total_passengers"})
    unserved = unserved.sort_values("avg_daily_passengers", ascending=False).reset_index(drop=True)
    unserved["avg_daily_passengers"] = unserved["avg_daily_passengers"].round(1)
    return trips, unserved


def allocate(buses: pd.DataFrame, trips: pd.DataFrame, config: AllocationConfig = AllocationConfig()) -> pd.DataFrame:
    """Assign one active bus to every trip it can; returns one row per trip."""
    active = buses[buses["status"] == "Active"]
    info = {r.bus_id: (r.bus_type, int(r.capacity), r.depot, r.zone) for r in active.itertuples()}

    heaps: Dict[Tuple[str, int], List[Tuple[int, str]]] = defaultdict(list)
    for bus_id, (_, capacity, _, zone) in info.items():
        heaps[(zone, capacity)].append((0, bus_id))
    for heap in heaps.values():
        heapq.heapify(heap)
    capacities = sorted({cap for _, cap in heaps})
    zones = sorted({zone for zone, _ in heaps})

    ordered = trips.sort_values(["departure_min", "expected_passengers"], ascending=[True, False], kind="stable")
    rows = []
    for t in ordered.itertuples():
        need = t.expected_passengers
        end = t.departure_min + t.duration_min
        fits = [c for c in capacities if c * config.load_factor >= need]
        too_small = [c for c in reversed(capacities) if c * config.load_factor < need]
        zone_order = [t.origin_zone] + ([z for z in zones if z != t.origin_zone] if config.allow_cross_zone else [])

        chosen = None
        for capacity in fits + too_small:
            for zone in zone_order:
                heap = heaps.get((zone, capacity))
                if heap and heap[0][0] <= t.departure_min:
                    _, bus_id = heapq.heappop(heap)
                    chosen = (bus_id, zone, capacity)
                    break
            if chosen:
                break

        row = {
            "route_id": t.route_id, "route_no": t.route_no, "origin": t.origin, "destination": t.destination,
            "origin_zone": t.origin_zone, "departure": fmt_time(t.departure_min), "arrival": fmt_time(end),
            "departure_min": t.departure_min, "duration_min": t.duration_min,
            "expected_passengers": need,
        }
        if chosen is None:
            row.update(bus_id=None, bus_type=None, bus_capacity=None, bus_depot=None, bus_zone=None,
                       cross_zone=False, load_factor=None, status="NO_BUS",
                       note="No active bus free at the departure time")
        else:
            bus_id, zone, capacity = chosen
            bus_type, _, depot, _ = info[bus_id]
            heapq.heappush(heaps[(zone, capacity)], (end + config.turnaround_min, bus_id))
            overcrowded = need > capacity * config.load_factor
            row.update(
                bus_id=bus_id, bus_type=bus_type, bus_capacity=capacity, bus_depot=depot, bus_zone=zone,
                cross_zone=zone != t.origin_zone, load_factor=round(need / capacity, 2),
                status="OVERCROWDED" if overcrowded else "OK",
                note=f"Expected {need} passengers exceed bus capacity {capacity}" if overcrowded else "",
            )
        rows.append(row)

    allocation = pd.DataFrame(rows)
    return allocation.sort_values(["departure_min", "route_no"], kind="stable").reset_index(drop=True)


def bus_utilisation(buses: pd.DataFrame, allocation: pd.DataFrame) -> pd.DataFrame:
    """Trips and busy minutes per active bus (buses with no trip are listed as idle)."""
    active = buses[buses["status"] == "Active"][["bus_id", "bus_type", "capacity", "depot", "zone"]]
    done = allocation[allocation["bus_id"].notna()]
    usage = done.groupby("bus_id").agg(trips=("route_id", "count"), busy_minutes=("duration_min", "sum"),
                                       first_departure=("departure_min", "min")).reset_index()
    usage = active.merge(usage, on="bus_id", how="left")
    usage[["trips", "busy_minutes"]] = usage[["trips", "busy_minutes"]].fillna(0).astype(int)
    usage["utilisation_pct"] = (usage["busy_minutes"] / SERVICE_WINDOW_MIN * 100).round(1)
    usage["first_departure"] = usage["first_departure"].map(lambda m: fmt_time(m) if pd.notna(m) else "")
    return usage.sort_values(["trips", "bus_id"], ascending=[False, True]).reset_index(drop=True)


def summarise(buses: pd.DataFrame, trips: pd.DataFrame, allocation: pd.DataFrame, usage: pd.DataFrame,
              unserved: pd.DataFrame) -> pd.DataFrame:
    n = len(allocation)
    allocated = allocation[allocation["bus_id"].notna()]
    active = int((buses["status"] == "Active").sum())
    used = int((usage["trips"] > 0).sum())
    with_demand = allocated[allocated["expected_passengers"] > 0]
    pct = lambda x: f"{x:.1%}"  # noqa: E731
    metrics = [
        ("Scheduled trips", n),
        ("Trips allocated a bus", len(allocated)),
        ("Trips with NO bus available", n - len(allocated)),
        ("Allocation rate", pct(len(allocated) / n) if n else "n/a"),
        ("Overcrowded trips (expected load > capacity)", int((allocation["status"] == "OVERCROWDED").sum())),
        ("Trips served by a bus from another zone", int(allocation["cross_zone"].sum())),
        ("Active buses in fleet", active),
        ("Buses used", used),
        ("Fleet usage", pct(used / active) if active else "n/a"),
        ("Average trips per used bus", round(allocated.shape[0] / used, 2) if used else 0),
        ("Average load factor on trips with demand", round(float(with_demand["load_factor"].mean()), 2)
         if len(with_demand) else "n/a"),
        ("Expected passengers per day (trips with a bus)", int(allocated["expected_passengers"].sum())),
        ("Passengers/day with no direct trip in their time slot", int(round(unserved["avg_daily_passengers"].sum()))),
        ("Origin-destination-hour slots with demand but no trip", len(unserved)),
    ]
    return pd.DataFrame(metrics, columns=["Metric", "Value"])


def validate_allocation(allocation: pd.DataFrame, buses: pd.DataFrame, turnaround_min: int) -> List[str]:
    """Independent consistency check. Returns a list of problems (empty = all good)."""
    problems = []
    done = allocation[allocation["bus_id"].notna()]
    inactive = set(buses.loc[buses["status"] != "Active", "bus_id"])
    bad = done[done["bus_id"].isin(inactive)]
    if len(bad):
        problems.append(f"{len(bad)} trips use a bus that is not Active")
    for bus_id, group in done.groupby("bus_id"):
        g = group.sort_values("departure_min")
        gap = g["departure_min"].to_numpy()[1:] - (g["departure_min"] + g["duration_min"]).to_numpy()[:-1]
        if (gap < turnaround_min).any():
            problems.append(f"bus {bus_id} is double-booked or has too little turnaround time")
    if allocation["route_id"].duplicated().any():
        problems.append("a trip appears more than once")
    return problems
