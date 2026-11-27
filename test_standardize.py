import datetime

import pandas as pd
import pytest

from bus_allocation.standardize import (clean_buses, clean_passengers, clean_routes, parse_time_minutes,
                                        rename_columns, BUS_ALIASES)


@pytest.mark.parametrize("value,expected", [
    ("07:30", 450), ("7:30", 450), ("7:30 PM", 19 * 60 + 30), ("12:05 AM", 5), ("12:00 PM", 720),
    ("19.30", 19 * 60 + 30), ("0730", 450), ("7", 420), ("07:30:00", 450),
    (datetime.time(8, 15), 495), (pd.Timestamp("2026-01-01 06:10"), 370),
])
def test_parse_time_valid(value, expected):
    assert parse_time_minutes(value) == expected


@pytest.mark.parametrize("value", [None, float("nan"), pd.NA, "", "25:99", "abc", "13:00 PM", "6:5"])
def test_parse_time_invalid(value):
    assert parse_time_minutes(value) is None


def test_column_names_are_matched_flexibly_and_missing_columns_reported():
    df = pd.DataFrame({"Bus No": ["a"], "Seats": [50], "Depot Name": ["Adyar"], "Bus Status": ["Active"]})
    out = rename_columns(df, BUS_ALIASES, ["bus_id", "capacity", "depot", "status"], "Bus data")
    assert {"bus_id", "capacity", "depot", "status"} <= set(out.columns)
    with pytest.raises(ValueError, match="required column"):
        rename_columns(pd.DataFrame({"x": [1]}), BUS_ALIASES, ["bus_id"], "Bus data")


def test_clean_buses():
    raw = pd.DataFrame({
        "bus_id": ["b1", "B1", "b2", "b3", "b4", None],
        "bus_type": ["A/C", "AC", "ordinary ", "EV", "Deluxe", "AC"],
        "capacity": ["45 seats", 45, None, 0, 999, 40],
        "depot": ["adyar Depot", "Adyar", "TAMBARAM", "Atlantis", "Guindi", "Adyar"],
        "status": ["ACTIVE ", "Active", "Under Repair", "inactive", "in service", "Active"],
    })
    df, report = clean_buses(raw)
    assert list(df["bus_id"]) == ["B1", "B2", "B3", "B4"]            # duplicate and id-less rows removed
    assert list(df["status"]) == ["Active", "Maintenance", "Out of Service", "Active"]
    assert list(df["bus_type"]) == ["AC", "Ordinary", "Electric", "Deluxe"]
    assert df.loc[0, "capacity"] == 45
    assert df["capacity"].between(10, 120).all()                       # 0 / 999 / missing were repaired
    assert list(df["depot"]) == ["Adyar", "Tambaram", "Unassigned", "Guindy"]
    assert df.loc[2, "zone"] == "Unassigned"
    assert report.rows_in == 6 and report.rows_out == 4


def test_clean_routes():
    raw = pd.DataFrame({
        "route_id": ["R1", "R2", "R3", "R4", "R5", "R6"],
        "route_no": ["27b", "27B", "5", "9", "12", "14"],
        "origin": ["t nagar", "T. Nagar", "Adyar", "Adyar", "Atlantis", "Guindy"],
        "destination": ["Tambaram", "Tambaram", "Adyar", "Velachery", "Adyar", "Egmore"],
        "distance_km": [20, 20, 5, None, 8, None],
        "scheduled_departure": ["6:05 AM", "06:05", "08:00", "25:99", "09:00", "10:00"],
        "duration_min": [60, 60, 20, 40, 30, None],
    })
    df, report = clean_routes(raw)
    assert list(df["route_id"]) == ["R1", "R6"]  # R2 duplicate trip, R3 same stop, R4 bad time, R5 unknown stop
    assert df.loc[0, "departure_min"] == 6 * 60 + 5
    assert df.loc[0, "origin"] == "T. Nagar" and df.loc[0, "origin_zone"] == "South"
    assert df["duration_min"].notna().all() and (df["duration_min"] >= 5).all()
    assert df["distance_km"].notna().all()


def test_clean_passengers():
    raw = pd.DataFrame({
        "origin": ["Adyar", "adyar", "Guindy", "Atlantis", "Adyar", "Adyar"],
        "destination": ["Guindy", "GUINDY", "Egmore", "Adyar", "Guindy", "Guindy"],
        "boarding_time": ["08:10", "8:40 AM", "17:00", "08:00", "9:00", "10:00"],
        "passenger_count": ["10", 20, "x", 5, -4, 15],
        "travel_date": ["2026-02-02", "03/02/2026", "02-Feb-2026", "2026-02-02", "2026-02-02", "2026-02-02"],
    })
    df, report = clean_passengers(raw)
    assert len(df) == 3                                           # unknown stop, bad count x, negative count dropped
    assert set(df["hour"]) == {8, 10}
    assert df["travel_date"].notna().all()
    assert df["passenger_count"].sum() == 10 + 20 + 15
