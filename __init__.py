"""RPA-based bus route allocation: standardise datasets, estimate demand, allocate buses."""

from .allocate import AllocationConfig, allocate, compute_trip_demand
from .pipeline import run
from .standardize import clean_buses, clean_passengers, clean_routes

__version__ = "1.0.0"
__all__ = ["AllocationConfig", "allocate", "compute_trip_demand", "run",
           "clean_buses", "clean_passengers", "clean_routes"]
