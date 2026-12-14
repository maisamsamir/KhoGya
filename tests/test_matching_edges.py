"""End-to-end checks that matching never crashes and its explanations stay consistent, on awkward reports."""
import json
import re
from datetime import timedelta

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config, locations
from app.ai.features import breakdown
from app.db import Match, Report, SessionLocal, now
from app.main import app
from tests.test_flow import csrf_of, login, png

fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M")
PLACE = lambda name: str(locations.find(name).id)


def _post(c, kind, title, desc="", loc_from="", loc_to="", start=-3, end=-2, photos=0, category="Glasses", note=""):
    t = now()
    files = [("photos", (f"p{i}.png", png((10 * i, 5, 5)), "image/png")) for i in range(photos)]
    r = c.post(f"/report/{kind}", data={
        "csrf": csrf_of(c), "category": category, "title": title, "description": desc, "loc_from": loc_from,
        "loc_to": loc_to, "place_note": note, "time_from": fmt(t + timedelta(hours=start)),
        "time_to": fmt(t + timedelta(hours=end))}, files=files or None, follow_redirects=True)
    assert r.status_code == 200, r.text[:300]
    m = re.search(r"/reports/(\d+)", str(r.url))
    return int(m.group(1)) if m else None, r


CASES = [
    # (name, lost kwargs, found kwargs)
    ("photo on found only", dict(desc="black glasses"), dict(desc="black glasses")),
    ("photo on lost only", dict(desc="black glasses", photos=1), dict(desc="black glasses")),
    ("photos both sides", dict(desc="black glasses", photos=2), dict(desc="black glasses", photos=1)),
    ("empty descriptions", dict(desc=""), dict(desc="")),
    ("one-word description", dict(desc="g"), dict(desc="glasses")),
    ("long unicode text", dict(desc="چشمہ 👓 " * 200), dict(desc="black glasses " * 100)),
    ("no place on lost", dict(desc="black glasses", loc_from=""), dict(desc="black glasses")),
    ("route on lost", dict(desc="black glasses", loc_from="C3", loc_to="SINES"), dict(desc="black glasses")),
    ("found a few hours before loss", dict(desc="black glasses", start=-2, end=-1), dict(desc="black glasses", start=-6, end=-5)),
    ("found two days before loss", dict(desc="black glasses", start=-2, end=-1), dict(desc="black glasses", start=-60, end=-59)),
    ("found 5 days after", dict(desc="black glasses", start=-130, end=-128), dict(desc="black glasses", start=-2, end=-1)),
    ("Other category", dict(desc="black glasses"), dict(desc="black glasses", category="Other")),
]


@pytest.mark.parametrize("name,lk,fk", CASES, ids=[c[0] for c in CASES])
def test_awkward_reports_match_without_errors(name, lk, fk):
    with TestClient(app) as c:
        uid = [c[0] for c in CASES].index(name)
        login(c, f"edge.owner{uid}@seecs.edu.pk")
        lk = dict(lk); lk.setdefault("loc_from", "C3")
        if lk["loc_from"] and not lk["loc_from"].isdigit():
            lk["loc_from"] = PLACE(lk["loc_from"])
        if lk.get("loc_to"):
            lk["loc_to"] = PLACE(lk["loc_to"])
        lost_id, _ = _post(c, "lost", f"Glasses {name}", **lk)
        assert lost_id
        login(c, f"edge.finder{uid}@seecs.edu.pk")
        fk = dict(fk); fk.setdefault("photos", 1)
        found_id, _ = _post(c, "found", f"Found glasses {name}", loc_from=PLACE("C3"), **fk)
        assert found_id
        login(c, f"edge.owner{uid}@seecs.edu.pk")
        assert c.get(f"/reports/{lost_id}").status_code == 200
        with SessionLocal() as db:
            ms = db.scalars(select(Match).where(Match.lost_id == lost_id, Match.found_id == found_id)).all()
            for m in ms:
                assert 0.0 <= m.score <= 1.0
                rows = breakdown(json.loads(m.features_json), json.loads(m.reasons_json))
                assert [r[0] for r in rows if r[0] != "Colour"][-3:] == ["Description", "Place", "Time"]
                assert all(v is None or 0.0 <= v <= 1.0 for _, v, _ in rows)
                assert c.get(f"/matches/{m.id}").status_code == 200
        if name == "found two days before loss":
            assert not ms  # dropped: can't be found 2 days before it was lost
        if name == "found a few hours before loss":
            with SessionLocal() as db:
                f = json.loads(ms[0].features_json) if ms else None
            assert f is None or f["early_h"] > 0


def test_explanation_matches_the_score_inputs():
    f = {"text_sim": 0.78, "keyword_overlap": 1.0, "image_sim": 0.65, "has_image_pair": 1.0, "cross_sim": 0.27,
         "has_cross": 1.0, "place_dist_m": 0.0, "place_known": 1.0, "same_zone": 1.0, "time_gap_h": 0.0}
    rows = dict((k, (v, n)) for k, v, n in breakdown(f, ["Both mention: black, glasses"]))
    assert round(rows["Description"][0] * 100) == 78  # same number the wording comparison gives
    assert "both say black, glasses" in rows["Description"][1]
    assert set(rows) == {"Photos", "Photo fit", "Description", "Place", "Time"}
    no_photo = dict((k, v) for k, v, _ in breakdown({**f, "has_image_pair": 0.0, "has_cross": 0.0}))
    assert no_photo["Photos"] is None and "Photo fit" not in no_photo
