"""End-to-end run: read -> standardise -> estimate demand -> allocate -> report."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Union

import pandas as pd

from .allocate import (AllocationConfig, allocate, bus_utilisation, compute_trip_demand, summarise,
                       validate_allocation)
from .report import write_excel
from .standardize import clean_buses, clean_passengers, clean_routes, load_table


@dataclass
class Result:
    summary: pd.DataFrame
    allocation: pd.DataFrame
    unserved: pd.DataFrame
    usage: pd.DataFrame
    quality: pd.DataFrame
    problems: list


def run(buses_path: Union[str, Path], passengers_path: Union[str, Path], routes_path: Union[str, Path],
        out_path: Optional[Union[str, Path]] = None, config: AllocationConfig = AllocationConfig()) -> Result:
    buses, q_buses = clean_buses(load_table(buses_path))
    routes, q_routes = clean_routes(load_table(routes_path))
    passengers, q_pax = clean_passengers(load_table(passengers_path))

    trips, unserved = compute_trip_demand(routes, passengers)
    allocation = allocate(buses, trips, config)
    usage = bus_utilisation(buses, allocation)
    summary = summarise(buses, trips, allocation, usage, unserved)
    problems = validate_allocation(allocation, buses, config.turnaround_min)
    quality = pd.DataFrame(q_buses.rows() + q_routes.rows() + q_pax.rows())

    result = Result(summary, allocation, unserved, usage, quality, problems)
    if out_path:
        write_excel(out_path, {
            "Summary": summary,
            "Allocation": allocation.drop(columns=["departure_min"]),
            "Unallocated Trips": allocation[allocation["status"] == "NO_BUS"].drop(columns=["departure_min"]),
            "Unserved Demand": unserved,
            "Bus Utilisation": usage,
            "Data Quality": quality,
        })
    return result
