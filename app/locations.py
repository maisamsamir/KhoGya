"""Campus places from the zoned location dataset, plus distance helpers.

A report's place is either one location ("C3") or a route between two
locations ("C3 to SINES"). A route is treated as the straight path between
the two buildings, so an item found anywhere close to that path still scores well.
"""
import json
import math
from dataclasses import dataclass
from functools import lru_cache

from .config import BASE_DIR


@dataclass(frozen=True)
class Location:
    id: int
    name: str
    aliases: tuple
    lat: float
    lon: float
    radius_m: int
    zone_id: int

    @property
    def short(self) -> str:
        return self.aliases[0] if self.aliases else self.name

    @property
    def label(self) -> str:
        if self.aliases and self.aliases[0].lower() not in self.name.lower():
            return f"{self.name} ({self.aliases[0]})"
        return self.name


@lru_cache
def _data():
    raw = json.loads((BASE_DIR / "data" / "locations.json").read_text())
    zones = {z["id"]: z["name"] for z in raw["zones"]}
    locs = {
        l["id"]: Location(l["id"], l["name"].strip(), tuple(l["aliases"]), l["lat"], l["lon"], l["radius_m"], l["zone_id"])
        for l in raw["locations"]
    }
    return zones, locs


def zones() -> dict:
    return _data()[0]


def all_locations() -> list:
    return sorted(_data()[1].values(), key=lambda l: (l.zone_id, l.name))


def get(loc_id) -> Location | None:
    if loc_id in (None, ""):
        return None
    try:
        return _data()[1].get(int(loc_id))
    except (TypeError, ValueError):
        return None


def find(text: str) -> Location | None:
    """Look a place up by name or alias, case-insensitive (used by import scripts)."""
    t = (text or "").strip().lower()
    if not t:
        return None
    if t.isdigit():
        return get(int(t))
    for l in _data()[1].values():
        if t == l.name.lower() or t in (a.lower() for a in l.aliases):
            return l
    for l in _data()[1].values():
        if t in l.name.lower():
            return l
    return None


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def _to_xy(lat, lon, lat0):
    # Local flat projection in metres, fine at campus scale
    return (math.radians(lon) * 6371000.0 * math.cos(math.radians(lat0)), math.radians(lat) * 6371000.0)


def _point_segment_m(p, a, b) -> float:
    lat0 = p[0]
    px, py = _to_xy(*p, lat0)
    ax, ay = _to_xy(*a, lat0)
    bx, by = _to_xy(*b, lat0)
    dx, dy = bx - ax, by - ay
    if dx == 0 and dy == 0:
        return math.hypot(px - ax, py - ay)
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy)))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def place_distance_m(a_from, a_to, b_from, b_to) -> float | None:
    """Distance in metres between two places, each a location or a route (from, to).

    Building radii are subtracted, so two reports inside the same building are 0 m apart.
    Returns None when either place is unknown.
    """
    A1, B1 = get(a_from), get(b_from)
    if not A1 or not B1:
        return None
    A2, B2 = get(a_to) or A1, get(b_to) or B1
    segA = ((A1.lat, A1.lon), (A2.lat, A2.lon))
    segB = ((B1.lat, B1.lon), (B2.lat, B2.lon))
    d = min(
        _point_segment_m(segA[0], *segB), _point_segment_m(segA[1], *segB),
        _point_segment_m(segB[0], *segA), _point_segment_m(segB[1], *segA),
    )
    if A1.id == A2.id and B1.id == B2.id:
        d -= A1.radius_m + B1.radius_m
    return max(0.0, d)


def zone_overlap(a_from, a_to, b_from, b_to) -> bool:
    za = {l.zone_id for l in (get(a_from), get(a_to)) if l}
    zb = {l.zone_id for l in (get(b_from), get(b_to)) if l}
    return bool(za & zb)


def describe(loc_from, loc_to=None) -> str:
    a, b = get(loc_from), get(loc_to)
    if not a:
        return "Not sure where"
    if b and b.id != a.id:
        return f"{a.short} to {b.short}"
    return a.label
