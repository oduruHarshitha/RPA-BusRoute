"""Load, clean and standardise the three input datasets.

This is the "data preparation" half of the system - the part a UiPath workflow
performs with Read Range / Filter Data Table / Remove Duplicate Rows / Assign
activities. Every fix is counted in a ``QualityReport`` so nothing is changed silently.

Expected inputs (column names are matched flexibly, see the ``*_ALIASES`` dictionaries):

* Bus data        - bus_id, bus_type, capacity, depot, status
* Route data      - route_id, route_no, origin, destination, distance_km, departure_time, duration_min
* Passenger data  - origin, destination, boarding_time, passenger_count, (travel_date, category)
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd

from .locations import canonical_location, zone_of, UNASSIGNED_ZONE

AVG_SPEED_KMPH = 18.0  # typical Chennai city-bus speed, used only to fill a missing distance/duration

BUS_ALIASES = {
    "bus_id": ["busid", "bus_no", "bus_number", "id", "fleet_no"],
    "bus_type": ["type", "category", "bus_category"],
    "capacity": ["seats", "seating_capacity", "bus_capacity"],
    "depot": ["depot_name", "home_depot", "garage"],
    "status": ["bus_status", "condition", "availability"],
}
ROUTE_ALIASES = {
    "route_id": ["routeid", "id", "trip_id"],
    "route_no": ["route_number", "route", "route_name"],
    "origin": ["source", "from", "start", "start_stop", "origin_stop"],
    "destination": ["dest", "to", "end", "end_stop", "destination_stop"],
    "distance_km": ["distance", "distance_kms", "length_km"],
    "departure_time": ["scheduled_departure", "departure", "start_time", "time"],
    "duration_min": ["duration", "trip_duration", "travel_time_min", "avg_trip_minutes"],
}
PASSENGER_ALIASES = {
    "origin": ["source", "from", "boarding_stop", "boarding_point", "origin_stop"],
    "destination": ["dest", "to", "alighting_stop", "drop_point", "destination_stop"],
    "boarding_time": ["time", "departure_time", "travel_time", "hour", "time_slot"],
    "passenger_count": ["passengers", "count", "pax", "no_of_passengers", "demand"],
    "travel_date": ["date", "journey_date"],
}


@dataclass
class QualityReport:
    """Counts of every cleaning action taken on one dataset."""

    dataset: str
    rows_in: int = 0
    rows_out: int = 0
    actions: List[Tuple[str, int]] = field(default_factory=list)

    def add(self, check: str, count: int) -> None:
        self.actions.append((check, int(count)))

    def rows(self) -> List[dict]:
        out = [{"dataset": self.dataset, "check": "rows read", "count": self.rows_in}]
        out += [{"dataset": self.dataset, "check": c, "count": n} for c, n in self.actions]
        out.append({"dataset": self.dataset, "check": "rows after cleaning", "count": self.rows_out})
        return out


# ------------------------------------------------------------------ helpers --
def load_table(path: Union[str, Path]) -> pd.DataFrame:
    """Read an .xlsx/.xls/.csv file keeping raw values as text-like objects (no early type guessing)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Input file not found: {path}")
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        return pd.read_excel(path, dtype=object)
    if path.suffix.lower() in (".csv", ".txt"):
        return pd.read_csv(path, dtype=str)
    raise ValueError(f"Unsupported file type: {path.suffix}")


def _snake(column: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(column).strip().lower()).strip("_")


def rename_columns(df: pd.DataFrame, aliases: Dict[str, List[str]], required: List[str], dataset: str) -> pd.DataFrame:
    df = df.copy()
    df.columns = [_snake(c) for c in df.columns]
    mapping = {}
    for canonical, names in aliases.items():
        if canonical in df.columns:
            continue
        for name in names:
            if name in df.columns:
                mapping[name] = canonical
                break
    df = df.rename(columns=mapping)
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{dataset}: required column(s) {missing} not found. Columns present: {list(df.columns)}")
    return df


_NULL_TOKENS = {"", "nan", "none", "null", "na", "n/a", "nil", "-", "--"}


def _text(series: pd.Series) -> pd.Series:
    """Trim, collapse whitespace and turn empty/'null'-like tokens into missing values."""
    s = series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True)
    return s.mask(s.str.lower().isin(_NULL_TOKENS))


def _number(series: pd.Series) -> pd.Series:
    """Extract the first number from text such as '52', '52 seats' or '1,200'."""
    cleaned = _text(series).str.replace(",", "", regex=False).str.extract(r"(-?\d+(?:\.\d+)?)")[0]
    return pd.to_numeric(cleaned, errors="coerce").astype("float64")


_TIME_RE = re.compile(r"^(\d{1,2})\s*[:.hH]\s*(\d{2})(?::\d{2})?\s*([AaPp][Mm])?$")


def parse_time_minutes(value: object) -> Optional[int]:
    """Convert '07:30', '7:30 PM', '19.30', '0730', '7' or an Excel time to minutes after midnight."""
    if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA:
        return None
    if hasattr(value, "hour") and hasattr(value, "minute"):  # datetime.time / datetime / Timestamp
        return int(value.hour) * 60 + int(value.minute)
    s = str(value).strip()
    m = _TIME_RE.match(s)
    if m:
        hh, mm, ap = int(m.group(1)), int(m.group(2)), m.group(3)
    elif re.fullmatch(r"\d{3,4}", s):  # 0730 / 730
        hh, mm, ap = int(s[:-2]), int(s[-2:]), None
    elif re.fullmatch(r"\d{1,2}", s):  # a bare hour
        hh, mm, ap = int(s), 0, None
    else:
        return None
    if ap:
        if not 1 <= hh <= 12:
            return None
        hh = hh % 12 + (12 if ap.lower() == "pm" else 0)
    return hh * 60 + mm if 0 <= hh < 24 and 0 <= mm < 60 else None


def _time_minutes(series: pd.Series) -> pd.Series:
    uniques = series.dropna().unique()
    lookup = {u: parse_time_minutes(u) for u in uniques}
    return series.map(lookup).astype("Float64")


def _standardise_locations(series: pd.Series, report: QualityReport, label: str) -> pd.Series:
    """Map every spelling to the official locality name; unresolved values become missing."""
    text = _text(series)
    lookup = {u: canonical_location(u) for u in text.dropna().unique()}
    result = text.map(lookup)
    changed = ((result != text) & result.notna() & text.notna()).sum()
    report.add(f"{label}: spelling variants standardised", changed)
    return result


# ------------------------------------------------------------------- buses --
_ACTIVE = {"active", "running", "in service", "operational", "available"}


def _status(value: object) -> str:
    if value is None or value is pd.NA:
        return "Out of Service"
    s = re.sub(r"[^a-z]+", " ", str(value).lower()).strip()
    if s in _ACTIVE:
        return "Active"
    if re.search(r"maint|repair|workshop|service due", s):
        return "Maintenance"
    return "Out of Service"


def _bus_type(value: object) -> str:
    if value is None or value is pd.NA:
        return "Ordinary"
    s = re.sub(r"[^a-z]+", "", str(value).lower())
    if s in ("ac", "airconditioned", "aircon"):
        return "AC"
    for needle, label in (("deluxe", "Deluxe"), ("exp", "Express"), ("elec", "Electric"), ("ev", "Electric"),
                          ("mini", "Mini")):
        if needle in s:
            return label
    return "Ordinary"


def clean_buses(raw: pd.DataFrame) -> Tuple[pd.DataFrame, QualityReport]:
    report = QualityReport("Bus data", rows_in=len(raw))
    df = rename_columns(raw, BUS_ALIASES, ["bus_id", "capacity", "depot", "status"], "Bus data")

    df["bus_id"] = _text(df["bus_id"]).str.upper()
    report.add("rows without bus_id removed", df["bus_id"].isna().sum())
    df = df.dropna(subset=["bus_id"])
    report.add("duplicate bus_id rows removed", df.duplicated("bus_id").sum())
    df = df.drop_duplicates("bus_id").copy()

    before = _text(df["bus_type"]) if "bus_type" in df else pd.Series(pd.NA, index=df.index, dtype="string")
    df["bus_type"] = before.map(_bus_type)
    report.add("bus_type values standardised", (before.fillna("") != df["bus_type"]).sum())

    capacity = _number(df["capacity"])
    invalid = capacity.isna() | (capacity < 10) | (capacity > 120)
    medians = capacity[~invalid].groupby(df.loc[~invalid, "bus_type"]).median()
    overall = capacity[~invalid].median() if (~invalid).any() else 50
    fill = df["bus_type"].map(medians).fillna(overall)
    df["capacity"] = capacity.where(~invalid, fill).round().astype(int)
    report.add("missing/invalid capacity filled with the bus-type median", invalid.sum())

    depot = _text(df["depot"]).str.replace(r"(?i)\b(bus\s*)?(depot|garage)\b", "", regex=True).str.strip()
    depot = depot.mask(depot == "")
    df["depot"] = _standardise_locations(depot, report, "depot")
    report.add("depot not recognised (zone 'Unassigned')", df["depot"].isna().sum())
    df["zone"] = df["depot"].map(zone_of)
    df["depot"] = df["depot"].fillna(UNASSIGNED_ZONE)

    raw_status = _text(df["status"])
    df["status"] = raw_status.map(_status)
    report.add("status values standardised", (raw_status.fillna("") != df["status"]).sum())

    df = df[["bus_id", "bus_type", "capacity", "depot", "zone", "status"]].reset_index(drop=True)
    report.rows_out = len(df)
    return df, report


# ------------------------------------------------------------------ routes --
def clean_routes(raw: pd.DataFrame) -> Tuple[pd.DataFrame, QualityReport]:
    report = QualityReport("Route data", rows_in=len(raw))
    df = rename_columns(raw, ROUTE_ALIASES, ["route_id", "origin", "destination", "departure_time"], "Route data")

    df["route_id"] = _text(df["route_id"]).str.upper()
    report.add("rows without route_id removed", df["route_id"].isna().sum())
    df = df.dropna(subset=["route_id"])
    report.add("duplicate route_id rows removed", df.duplicated("route_id").sum())
    df = df.drop_duplicates("route_id").copy()

    df["route_no"] = _text(df["route_no"]).str.upper().fillna(df["route_id"]) if "route_no" in df else df["route_id"]
    df["origin"] = _standardise_locations(df["origin"], report, "origin")
    df["destination"] = _standardise_locations(df["destination"], report, "destination")
    bad_place = df["origin"].isna() | df["destination"].isna() | (df["origin"] == df["destination"])
    report.add("rows with unknown or identical origin/destination removed", bad_place.sum())
    df = df[~bad_place].copy()

    df["departure_min"] = _time_minutes(df["departure_time"])
    bad_time = df["departure_min"].isna()
    report.add("rows with unreadable departure time removed", bad_time.sum())
    df = df[~bad_time].copy()
    df["departure_min"] = df["departure_min"].astype(int)

    distance = _number(df["distance_km"]) if "distance_km" in df else pd.Series(float("nan"), index=df.index)
    duration = _number(df["duration_min"]) if "duration_min" in df else pd.Series(float("nan"), index=df.index)
    distance = distance.where(distance > 0)
    duration = duration.where(duration > 0)
    missing_either = int((distance.isna() | duration.isna()).sum())
    duration = duration.fillna(distance / AVG_SPEED_KMPH * 60)
    distance = distance.fillna(duration / 60 * AVG_SPEED_KMPH)
    still = duration.isna()
    if still.any():  # neither value known: use the median of the same origin-destination pair, then overall
        pair_median = duration.groupby([df["origin"], df["destination"]]).transform("median")
        duration = duration.fillna(pair_median).fillna(duration.median() if duration.notna().any() else 45.0)
        distance = distance.fillna(duration / 60 * AVG_SPEED_KMPH)
    report.add("missing distance/duration filled", missing_either)
    df["duration_min"] = duration.round().clip(lower=5).astype(int)
    df["distance_km"] = distance.round(1)

    key = ["route_no", "origin", "destination", "departure_min"]
    report.add("duplicate trips (same route, stops and time) removed", df.duplicated(key).sum())
    df = df.drop_duplicates(key)

    df["origin_zone"] = df["origin"].map(zone_of)
    df["hour"] = df["departure_min"] // 60
    df = df[["route_id", "route_no", "origin", "destination", "origin_zone", "distance_km",
             "departure_min", "hour", "duration_min"]].reset_index(drop=True)
    report.rows_out = len(df)
    return df, report


# -------------------------------------------------------------- passengers --
def clean_passengers(raw: pd.DataFrame) -> Tuple[pd.DataFrame, QualityReport]:
    report = QualityReport("Passenger data", rows_in=len(raw))
    df = rename_columns(raw, PASSENGER_ALIASES, ["origin", "destination", "boarding_time", "passenger_count"],
                        "Passenger data")

    df["origin"] = _standardise_locations(df["origin"], report, "origin")
    df["destination"] = _standardise_locations(df["destination"], report, "destination")
    bad_place = df["origin"].isna() | df["destination"].isna() | (df["origin"] == df["destination"])
    report.add("rows with unknown or identical origin/destination removed", bad_place.sum())
    df = df[~bad_place].copy()

    minutes = _time_minutes(df["boarding_time"])
    bad_time = minutes.isna()
    report.add("rows with unreadable boarding time removed", bad_time.sum())
    df = df[~bad_time].copy()
    df["hour"] = (minutes[~bad_time] // 60).astype(int)

    count = _number(df["passenger_count"])
    bad_count = count.isna() | (count <= 0) | (count > 1000)
    report.add("rows with missing, non-positive or implausible passenger_count removed", bad_count.sum())
    df = df[~bad_count].copy()
    df["passenger_count"] = count[~bad_count].round().astype(int)

    if "travel_date" in df:
        text = _text(df["travel_date"])
        try:
            dates = pd.to_datetime(text, errors="coerce", dayfirst=True, format="mixed")
        except (TypeError, ValueError):
            dates = pd.to_datetime(text, errors="coerce", dayfirst=True)
        df["travel_date"] = dates.dt.normalize()
    else:
        df["travel_date"] = pd.NaT

    report.add("exact duplicate records removed", df.duplicated(["origin", "destination", "hour", "travel_date",
                                                              "passenger_count"]).sum())
    df = df.drop_duplicates(["origin", "destination", "hour", "travel_date", "passenger_count"])
    df = df[["origin", "destination", "hour", "passenger_count", "travel_date"]].reset_index(drop=True)
    report.rows_out = len(df)
    return df, report
