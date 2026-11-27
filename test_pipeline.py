import pandas as pd

from bus_allocation.generate_data import main as generate
from bus_allocation.pipeline import run


def test_end_to_end_on_generated_data(tmp_path):
    generate(["--out_dir", str(tmp_path), "--n_buses", "80", "--n_routes", "300", "--n_passengers", "600",
              "--od_pairs", "20"])
    out = tmp_path / "result.xlsx"
    result = run(tmp_path / "BusData_30k.xlsx", tmp_path / "PassengerData.xlsx",
                 tmp_path / "Smart_Chennai_Bus_Routes_30000.csv", out)

    assert result.problems == []                                   # independent validation passed
    assert out.exists()
    assert list(pd.ExcelFile(out).sheet_names) == ["Summary", "Allocation", "Unallocated Trips", "Unserved Demand",
                                                   "Bus Utilisation", "Data Quality"]
    allocation = result.allocation
    assert allocation["route_id"].is_unique
    assert set(allocation["status"]) <= {"OK", "OVERCROWDED", "NO_BUS"}
    assert allocation["bus_id"].notna().sum() + (allocation["status"] == "NO_BUS").sum() == len(allocation)

    summary = dict(zip(result.summary["Metric"], result.summary["Value"]))
    assert summary["Scheduled trips"] == len(allocation)
    quality = result.quality
    assert (quality["check"] == "rows after cleaning").sum() == 3  # one per dataset
