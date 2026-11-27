import pandas as pd

from bus_allocation.allocate import (AllocationConfig, allocate, bus_utilisation, compute_trip_demand,
                                     validate_allocation)


def buses(*rows):
    return pd.DataFrame(rows, columns=["bus_id", "bus_type", "capacity", "depot", "zone", "status"])


def bus(bus_id, capacity=50, zone="South", status="Active"):
    return (bus_id, "Ordinary", capacity, "Adyar", zone, status)


def trips(*rows):
    cols = ["route_id", "route_no", "origin", "destination", "origin_zone", "departure_min", "duration_min",
            "expected_passengers"]
    return pd.DataFrame(rows, columns=cols)


def trip(route_id, dep=480, dur=60, expected=10, zone="South"):
    return (route_id, "1", "Adyar", "Guindy", zone, dep, dur, expected)


def by_trip(allocation):
    return allocation.set_index("route_id")


def test_best_fit_capacity():
    fleet = buses(bus("B30", 30), bus("B50", 50), bus("B60", 60))
    out = by_trip(allocate(fleet, trips(trip("T1", expected=25), trip("T2", dep=481, expected=45),
                                        trip("T3", dep=482, expected=55))))
    assert out.loc["T1", "bus_id"] == "B30"
    assert out.loc["T2", "bus_id"] == "B50"
    assert out.loc["T3", "bus_id"] == "B60"
    assert (out["status"] == "OK").all()


def test_overcrowded_trip_gets_largest_bus_and_is_flagged():
    out = by_trip(allocate(buses(bus("B30", 30), bus("B50", 50)), trips(trip("T1", expected=120))))
    assert out.loc["T1", "bus_id"] == "B50" and out.loc["T1", "status"] == "OVERCROWDED"


def test_a_bus_is_never_double_booked():
    fleet = buses(bus("B1"))
    cfg = AllocationConfig(turnaround_min=20)
    # T1 runs 480-540, bus is free again at 560
    out = by_trip(allocate(fleet, trips(trip("T1", 480), trip("T2", 500), trip("T3", 559), trip("T4", 560)), cfg))
    assert out.loc["T1", "status"] == "OK"
    assert out.loc["T2", "status"] == "NO_BUS"
    assert out.loc["T3", "status"] == "NO_BUS"
    assert out.loc["T4", "bus_id"] == "B1"
    assert validate_allocation(out.reset_index(), fleet, cfg.turnaround_min) == []


def test_only_active_buses_are_used():
    fleet = buses(bus("B1", status="Maintenance"), bus("B2", status="Out of Service"))
    out = allocate(fleet, trips(trip("T1")))
    assert out.loc[0, "status"] == "NO_BUS" and pd.isna(out.loc[0, "bus_id"])


def test_same_zone_preferred_and_cross_zone_flagged():
    fleet = buses(bus("NORTH", zone="North"), bus("SOUTH", zone="South"))
    out = by_trip(allocate(fleet, trips(trip("T1", 480), trip("T2", 481))))
    assert out.loc["T1", "bus_id"] == "SOUTH" and not out.loc["T1", "cross_zone"]
    assert out.loc["T2", "bus_id"] == "NORTH" and out.loc["T2", "cross_zone"]


def test_cross_zone_can_be_disabled():
    out = allocate(buses(bus("NORTH", zone="North")), trips(trip("T1")), AllocationConfig(allow_cross_zone=False))
    assert out.loc[0, "status"] == "NO_BUS"


def test_trip_demand_is_split_over_trips_and_unserved_slots_are_found():
    routes = pd.DataFrame({
        "route_id": ["R1", "R2", "R3"], "route_no": ["1", "1", "2"],
        "origin": ["Adyar", "Adyar", "Guindy"], "destination": ["Guindy", "Guindy", "Egmore"],
        "origin_zone": ["South", "South", "South"], "departure_min": [480, 500, 480], "hour": [8, 8, 8],
        "duration_min": [30, 30, 30],
    })
    passengers = pd.DataFrame({
        "origin": ["Adyar", "Adyar", "Tambaram"], "destination": ["Guindy", "Guindy", "Egmore"],
        "hour": [8, 8, 9], "passenger_count": [30, 31, 12],
        "travel_date": pd.to_datetime(["2026-02-02", "2026-02-02", "2026-02-02"]),
    })
    t, unserved = compute_trip_demand(routes, passengers)
    t = t.set_index("route_id")
    assert t.loc["R1", "expected_passengers"] == 31 and t.loc["R2", "expected_passengers"] == 31  # ceil(61/2)
    assert t.loc["R3", "expected_passengers"] == 0                                                 # no demand recorded
    assert len(unserved) == 1 and unserved.loc[0, "origin"] == "Tambaram"


def test_utilisation_lists_idle_buses():
    fleet = buses(bus("B1"), bus("B2"))
    alloc = allocate(fleet, trips(trip("T1")))
    usage = bus_utilisation(fleet, alloc).set_index("bus_id")
    assert usage.loc["B1", "trips"] + usage.loc["B2", "trips"] == 1
    assert usage["trips"].min() == 0
