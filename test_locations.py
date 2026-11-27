import difflib
import itertools

import pytest

from bus_allocation.locations import CANONICAL_LOCATIONS, FUZZY_CUTOFF, _key, canonical_location, zone_of


@pytest.mark.parametrize("raw,expected", [
    ("T. Nagar", "T. Nagar"), ("t nagar", "T. Nagar"), ("TNAGAR", "T. Nagar"), ("  T.Nagar ", "T. Nagar"),
    ("Thyagaraya Nagar", "T. Nagar"), ("kk nagar", "K.K. Nagar"), ("CMBT", "Koyambedu"),
    ("Central", "Chennai Central"), ("Velacheri", "Velachery"),   # alias
    ("Sholinganalur", "Sholinganallur"),                           # alias
    ("Tambarm", "Tambaram"),                                       # typo -> fuzzy match
    ("Guindi", "Guindy"),
])
def test_spelling_variants_resolve(raw, expected):
    assert canonical_location(raw) == expected


@pytest.mark.parametrize("raw", [None, "", "   ", "Atlantis", "Mumbai"])
def test_unknown_places_are_not_guessed(raw):
    assert canonical_location(raw) is None


def test_no_two_official_names_are_confusable():
    """The fuzzy matcher must never map one real locality onto another."""
    for a, b in itertools.combinations(CANONICAL_LOCATIONS, 2):
        assert difflib.SequenceMatcher(None, _key(a), _key(b)).ratio() < FUZZY_CUTOFF, (a, b)


def test_zones():
    assert zone_of("Tambaram") == "South"
    assert zone_of("Anna Nagar") == "Central"
    assert zone_of(None) == "Unassigned"
