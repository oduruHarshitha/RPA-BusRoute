"""Chennai localities, their zones, and robust name standardisation.

Real-world data spells the same place many ways ("T Nagar", "T.Nagar", "t. nagar",
"Thyagaraya Nagar") and contains typos ("Velacheri"). ``canonical_location`` maps all
of these to one official name so the three datasets can be joined reliably.
"""
from __future__ import annotations

import difflib
import re
from functools import lru_cache
from typing import Dict, List, Optional

ZONES: Dict[str, List[str]] = {
    "North": ["Ambattur", "Avadi", "Madhavaram", "Perambur", "Mogappair", "Red Hills", "Manali",
              "Washermanpet", "Tondiarpet", "Ennore"],
    "Central": ["Egmore", "Chennai Central", "Kilpauk", "Anna Nagar", "Nungambakkam", "Triplicane",
                "Royapettah", "Mylapore", "Broadway"],
    "West": ["Koyambedu", "Porur", "Vadapalani", "Kodambakkam", "K.K. Nagar", "Ashok Nagar",
             "Poonamallee", "Thirumangalam"],
    "South": ["T. Nagar", "Saidapet", "Guindy", "Adyar", "Velachery", "Alandur", "St. Thomas Mount",
              "Pallavaram", "Chromepet", "Tambaram", "Medavakkam", "Pallikaranai", "Guduvanchery",
              "Mudichur"],
    "OMR": ["Thiruvanmiyur", "Besant Nagar", "Perungudi", "Thoraipakkam", "Sholinganallur", "Navalur",
            "Siruseri", "Kelambakkam"],
}

# Common alternative spellings (matching is on the normalised key, so case/spaces/dots don't matter).
ALIASES: Dict[str, List[str]] = {
    "T. Nagar": ["t nagar", "tnagar", "thyagaraya nagar", "theagaraya nagar"],
    "K.K. Nagar": ["kk nagar", "k k nagar", "kknagar"],
    "Chennai Central": ["central", "mgr central", "central station", "chennai central railway station"],
    "St. Thomas Mount": ["st thomas mount", "saint thomas mount", "thomas mount"],
    "Koyambedu": ["koyembedu", "cmbt", "cmbt koyambedu"],
    "Thiruvanmiyur": ["tiruvanmiyur", "thiruvanmiyoor"],
    "Tambaram": ["thambaram"],
    "Velachery": ["velacheri"],
    "Sholinganallur": ["shozhinganallur", "sholinganalur"],
    "Pallikaranai": ["pallikarani"],
    "Anna Nagar": ["annanagar"],
}

CANONICAL_LOCATIONS: List[str] = [loc for locs in ZONES.values() for loc in locs]
_ZONE_OF = {loc: zone for zone, locs in ZONES.items() for loc in locs}
UNASSIGNED_ZONE = "Unassigned"


def _key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


_KEY_TO_CANONICAL: Dict[str, str] = {_key(loc): loc for loc in CANONICAL_LOCATIONS}
for _canonical, _aliases in ALIASES.items():
    for _alias in _aliases:
        _KEY_TO_CANONICAL[_key(_alias)] = _canonical
_KEYS = list(_KEY_TO_CANONICAL)

# Similarity needed to accept a misspelling. It must stay above the similarity of the most alike
# pair of real places (Kodambakkam / Kelambakkam = 0.818); tests/test_locations.py enforces this.
FUZZY_CUTOFF = 0.83


@lru_cache(maxsize=None)
def canonical_location(raw: Optional[str]) -> Optional[str]:
    """Return the official locality name for ``raw`` or ``None`` if it cannot be resolved.

    Exact spellings and known aliases are matched first; otherwise a close misspelling is accepted
    only if it points to exactly one locality (an ambiguous typo is left unresolved, not guessed).
    """
    if raw is None:
        return None
    key = _key(str(raw))
    if not key:
        return None
    if key in _KEY_TO_CANONICAL:
        return _KEY_TO_CANONICAL[key]
    close = difflib.get_close_matches(key, _KEYS, n=3, cutoff=FUZZY_CUTOFF)
    places = {_KEY_TO_CANONICAL[c] for c in close}
    return places.pop() if len(places) == 1 else None


def zone_of(canonical: Optional[str]) -> str:
    return _ZONE_OF.get(canonical, UNASSIGNED_ZONE) if canonical else UNASSIGNED_ZONE
