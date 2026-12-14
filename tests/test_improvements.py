import re
from datetime import timedelta

from fastapi.testclient import TestClient
from sqlalchemy import select

from app import locations, matching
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


def test_edit_report_rematches():
    with TestClient(app) as owner, TestClient(app) as finder:
        login(owner, "edit.owner@nust.edu.pk"); login(finder, "edit.finder@nust.edu.pk")
        _found(finder, "grey Pixel phone", place="SMME")
        lid, page = _lost(owner, "grey Pixel phone", place="SCME", hours=2)
        assert "grey Pixel phone" not in page.text.split("Top matches")[1]  # too far away, filtered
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
        assert "Reports per day" in page and "Matching accuracy" in page and "KhoGya Admin" in page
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


def test_clear_notifications():
    from fastapi.testclient import TestClient
    from app.main import app
    from app.db import Notification, SessionLocal, User
    from tests.test_flow import login, csrf_of
    with TestClient(app) as c:
        login(c, "clear.notes@seecs.edu.pk")
        with SessionLocal() as db:
            uid = db.query(User).filter_by(email="clear.notes@seecs.edu.pk").one().id
            db.add_all([Notification(user_id=uid, text="hello", link="/"), Notification(user_id=uid, text="again", link="/")]); db.commit()
        assert "Clear all" in c.get("/notifications").text
        r = c.post("/notifications/clear", data={"csrf": csrf_of(c)}, follow_redirects=True)
        assert "Notifications cleared." in r.text and "No notifications yet" in r.text
        with SessionLocal() as db:
            assert db.query(Notification).filter_by(user_id=uid).count() == 0


def test_footer_shows_khogya_contact_email():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        page = c.get("/").text
        assert "khogya.nust@gmail.com" in page and "Made by" not in page
