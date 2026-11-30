import re
from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select

from app import config, locations, matching
from app.db import Report, SessionLocal, now
from app.main import app
from tests.test_flow import csrf_of, login, png

fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M")


def _lost(c, title, place="C3", hours=3, **extra):
    t = now()
    data = {"csrf": csrf_of(c), "category": "Phone", "title": title, "description": "black samsung phone clear case",
            "loc_from": str(locations.find(place).id), "time_from": fmt(t - timedelta(hours=hours)),
            "time_to": fmt(t - timedelta(hours=hours - 1))}
    data.update(extra)
    r = c.post("/report/lost", data=data, follow_redirects=True)
    return int(re.search(r"/reports/(\d+)", str(r.url)).group(1)), r


def _found(c, title, place="C3"):
    t = now()
    r = c.post("/report/found", data={
        "csrf": csrf_of(c), "category": "Phone", "title": title, "description": "black samsung, clear cover",
        "loc_from": str(locations.find(place).id), "time_from": fmt(t - timedelta(minutes=30)), "time_to": fmt(t)},
        files=[("photos", ("p.png", png((5, 5, 5)), "image/png"))], follow_redirects=True)
    return int(re.search(r"/reports/(\d+)", str(r.url)).group(1))


def test_my_reports_tabs_and_home():
    with TestClient(app) as owner, TestClient(app) as finder:
        login(owner, "tabs.owner@nust.edu.pk"); login(finder, "tabs.finder@nust.edu.pk")
        fid = _found(finder, "black Samsung phone")
        lid, page = _lost(owner, "black Samsung A54")
        mid = int(re.search(r"/matches/(\d+)", page.text).group(1))
        home = owner.get("/").text
        assert "Waiting on you" in home and f"/matches/{mid}" in home
        assert "I lost something" in home and "Latest updates" not in home
        assert "possible match" in owner.get("/my?tab=lost").text
        co, cf = csrf_of(owner), csrf_of(finder)
        owner.post(f"/matches/{mid}/claim", data={"csrf": co, "proof": "crack on the top left"})
        assert "claim(s) to check" in finder.get("/my?tab=found").text
        assert "Check their details" in finder.get("/").text
        finder.post(f"/matches/{mid}/confirm", data={"csrf": cf})
        owner.post(f"/matches/{mid}/handover", data={"csrf": co, "place": "C3 gate", "when": ""})
        finder.post(f"/matches/{mid}/handover", data={"csrf": cf, "place": "", "when": ""})
        retrieved = owner.get("/my?tab=retrieved").text
        assert "black Samsung A54" in retrieved and "Returned to you on" in retrieved and "C3 gate" in retrieved
        assert "black Samsung A54" not in owner.get("/my?tab=lost").text
        assert "Handed over on" in finder.get("/my?tab=handed").text


def test_expire_and_renew():
    with TestClient(app) as c:
        login(c, "old.reports@nust.edu.pk")
        lid, _ = _lost(c, "old umbrella phone")
        with SessionLocal() as db:
            r = db.get(Report, lid)
            r.created_at = now() - timedelta(days=40)
            db.commit()
            assert matching.expire_old(db) >= 1
            assert db.get(Report, lid).status == "expired"
        assert "old umbrella phone" in c.get("/my?tab=closed").text
        assert "Keep it open" in c.get(f"/reports/{lid}").text
        assert "expired after" in c.get("/notifications").text
        c.post(f"/reports/{lid}/renew", data={"csrf": csrf_of(c)})
        with SessionLocal() as db:
            r = db.get(Report, lid)
            assert r.status == "open" and r.renewed_at and matching.expire_old(db) == 0


def test_edit_report_rematches(monkeypatch):
    monkeypatch.setattr(config, "MAX_PLACE_DISTANCE_M", 900.0)  # the optional distance cut-off, off by default
    with TestClient(app) as owner, TestClient(app) as finder:
        login(owner, "edit.owner@nust.edu.pk"); login(finder, "edit.finder@nust.edu.pk")
        _found(finder, "grey Pixel phone", place="SMME")
        lid, page = _lost(owner, "grey Pixel phone", place="SCME", hours=2)
        assert "grey Pixel phone" not in page.text.split("Top matches")[1]  # too far away, filtered by the cut-off
        form = owner.get(f"/reports/{lid}/edit").text
        assert "Edit lost report" in form and 'value="grey Pixel phone"' in form
        t = now()
        r = owner.post(f"/reports/{lid}/edit", data={
            "csrf": csrf_of(owner), "category": "Phone", "title": "grey Pixel phone", "description": "google pixel grey",
            "loc_from": str(locations.find("SMME").id), "time_from": fmt(t - timedelta(hours=2)),
            "time_to": fmt(t - timedelta(hours=1))}, follow_redirects=True)
        assert "matches recalculated" in r.text
        assert "SMME" in r.text and "/matches/" in r.text


def test_admin_dashboard():
    with TestClient(app) as c:
        login(c, "admin@nust.edu.pk")
        page = c.get("/admin").text
        assert "Reports per day" in page and "Matching accuracy" in page and "Khogya Admin" in page
    with TestClient(app) as c:
        login(c, "notadmin@nust.edu.pk")
        assert c.get("/admin").status_code == 404


def test_migration_adds_columns(tmp_path):
    from sqlalchemy import create_engine, inspect, text
    import app.db as dbm
    eng = create_engine(f"sqlite:///{tmp_path}/old.db")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE reports (id INTEGER PRIMARY KEY, kind VARCHAR(10))"))
    old = dbm.engine
    dbm.engine = eng
    try:
        dbm._add_missing_columns()
    finally:
        dbm.engine = old
    cols = {c["name"] for c in inspect(eng).get_columns("reports")}
    assert {"renewed_at", "closed_at"} <= cols


def _pair(**kw):
    f = dict(text_sim=0.85, keyword_overlap=0.7, image_sim=0.0, has_image_pair=0.0, cross_sim=0.30, has_cross=1.0,
             place_dist_m=10.0, place_known=1.0, same_zone=1.0, time_gap_h=1.0, lost_window_h=4.0)
    f.update(kw)
    return f


def test_place_and_time_only_nudge_the_score():
    from app.ai import ranker
    near, far = ranker.score_many([_pair(), _pair(place_dist_m=2000.0, same_zone=0.0, time_gap_h=24 * 20)])
    assert far < near  # place and time still break ties between look-alikes
    assert far >= near * (1 - config.CONTEXT_WEIGHT) - 1e-9  # but can lower a score by at most CONTEXT_WEIGHT
    assert far >= config.MATCH_THRESHOLD  # a strong description match found far away and late is still shown
    weak = ranker.score_many([_pair(text_sim=0.3, keyword_overlap=0.0, cross_sim=0.2)])[0]
    assert weak < config.MATCH_THRESHOLD  # same place and time can't lift a weak description match


def test_more_similar_never_scores_lower():
    from app.ai import ranker
    sims = [0.3, 0.5, 0.7, 0.9]
    scores = ranker.score_many([_pair(text_sim=s) for s in sims])
    assert scores == sorted(scores)


def test_far_place_is_not_filtered_by_default():
    from app.ai.features import Item, passes_filters
    t = now()
    a = Item("Phone", "grey pixel", locations.find("SCME").id, None, t - timedelta(hours=3), t - timedelta(hours=2))
    b = Item("Phone", "grey pixel", locations.find("SMME").id, None, t - timedelta(hours=1), t)
    assert config.MAX_PLACE_DISTANCE_M == 0 and passes_filters(a, b)
