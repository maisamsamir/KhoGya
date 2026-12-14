import io
import re
from datetime import timedelta

from fastapi.testclient import TestClient
from PIL import Image
from sqlalchemy import select

from app import auth, locations
from app.db import now
from app.main import app


def png(color):
    b = io.BytesIO(); Image.new("RGB", (64, 64), color).save(b, "PNG"); return b.getvalue()


PASSWORD = "campus-pass-42"


def _free_cms_id():
    """A CMS ID no account uses yet. Random hash-based IDs collided now and then, so the profile wasn't saved."""
    from app.db import SessionLocal, User
    with SessionLocal() as db:
        used = {int(x) for x in db.scalars(select(User.cms_id)) if x and x.isdigit()}
    return str(max(used | {700000}) + 1)


def login(c, email, setup=True):
    """Sign up with an emailed code and (optionally) finish the profile setup."""
    page = c.get("/signup").text
    csrf = re.search(r'name="csrf" value="([^"]+)"', page).group(1)
    r = c.post("/login/code", data={"email": email, "csrf": csrf, "next": "/", "mode": "signup"}, follow_redirects=True)
    code = re.search(r"your code is (\d{6})", r.text).group(1)
    r = c.post("/login/verify", data={"code": code, "csrf": csrf}, follow_redirects=True)
    if setup and "Set up your profile" in r.text:
        c.post("/welcome", data={"csrf": csrf, "name": email.split("@")[0].replace(".", " ").title() + " Student",
                                 "phone": "0300 1234567", "school": "SEECS", "program": "BSCS", "batch": "2022",
                                 "cms_id": _free_cms_id(),
                                 "password": PASSWORD, "password2": PASSWORD})
    return csrf


def csrf_of(c):
    return re.search(r'name="csrf" value="([^"]+)"', c.get("/profile").text).group(1)


def test_email_domains():
    assert auth.email_allowed("a.bscs21seecs@seecs.edu.pk")
    assert auth.email_allowed("ali@student.nust.edu.pk")
    assert auth.email_allowed("x@nust.edu.pk")
    assert not auth.email_allowed("x@gmail.com")
    assert not auth.email_allowed("x@fakenust.edu.pk")


def test_routes_distance():
    c3, sines, seecs = locations.find("C3"), locations.find("SINES"), locations.find("SEECS")
    # NMC is roughly between C3 and SINES; should be close to that route
    nmc = locations.find("NMC")
    d_route = locations.place_distance_m(c3.id, sines.id, nmc.id, None)
    d_far = locations.place_distance_m(locations.find("SMME").id, None, nmc.id, None)
    assert d_route < 200 < d_far
    assert locations.place_distance_m(seecs.id, None, seecs.id, None) == 0


def test_full_flow():
    with TestClient(app) as owner, TestClient(app) as finder, TestClient(app) as other:
        login(owner, "owner.bscs@seecs.edu.pk")
        login(finder, "finder@nust.edu.pk")
        login(other, "other@sns.nust.edu.pk")
        t = now()
        fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M")
        # finder reports a found item
        cf = csrf_of(finder)
        r = finder.post("/report/found", data={
            "csrf": cf, "category": "Water bottle", "title": "blue Milton water bottle",
            "description": "blue steel bottle with a NUST sticker", "loc_from": str(locations.find("NMC").id),
            "time_from": fmt(t - timedelta(hours=1)), "time_to": fmt(t), "kept_at": "with me"},
            files=[("photos", ("a.png", png((20, 60, 200)), "image/png"))], follow_redirects=True)
        assert "saved privately" in r.text
        found_id = int(re.search(r"/reports/(\d+)", str(r.url)).group(1))
        # unrelated found item that must be filtered out (wrong category)
        finder.post("/report/found", data={
            "csrf": cf, "category": "Keys", "title": "car keys", "loc_from": str(locations.find("NMC").id),
            "time_from": fmt(t - timedelta(hours=1)), "time_to": fmt(t)},
            files=[("photos", ("b.png", png((200, 200, 0)), "image/png"))])
        photo_id = int(re.search(r"/photo/(\d+)", finder.get(f"/reports/{found_id}").text).group(1))
        # found items are not browsable by others
        assert other.get(f"/reports/{found_id}").status_code == 404
        assert other.get(f"/photo/{photo_id}").status_code == 404

        co = csrf_of(owner)
        r = owner.post("/report/lost", data={
            "csrf": co, "category": "Water bottle", "title": "blue water bottle Milton",
            "description": "steel bottle, blue, has a NUST sticker", "loc_from": str(locations.find("C3").id),
            "loc_to": str(locations.find("SINES").id),
            "time_from": fmt(t - timedelta(hours=4)), "time_to": fmt(t - timedelta(hours=2))},
            follow_redirects=True)
        assert "Top matches" in r.text and "blue Milton water bottle" in r.text and "car keys" not in r.text
        mid = int(re.search(r"/matches/(\d+)", r.text).group(1))
        assert owner.get(f"/photo/{photo_id}").status_code == 200
        # finder can't see a mere suggestion
        assert finder.get(f"/matches/{mid}").status_code == 404
        owner.post(f"/matches/{mid}/claim", data={"csrf": co, "proof": "scratch near the cap"})
        page = finder.get(f"/matches/{mid}").text
        assert "scratch near the cap" in page and "owner.bscs@seecs.edu.pk" not in page
        finder.post(f"/matches/{mid}/confirm", data={"csrf": cf})
        page = owner.get(f"/matches/{mid}").text
        assert "finder@nust.edu.pk" in page and "0300 1234567" in page and "BSCS" in page and "2022" in page and "SEECS" not in page.split("The finder")[1].split("</dl>")[0]
        assert "wa.me/923001234567" in page
        from app.db import SessionLocal, User
        from sqlalchemy import select
        with SessionLocal() as db:
            cms = db.scalars(select(User.cms_id).where(User.email == "finder@nust.edu.pk")).first()
        assert cms and cms not in page
        finder.post(f"/matches/{mid}/note", data={"csrf": cf, "note": "Free after 3 pm at the SEECS cafe"})
        assert "Free after 3 pm at the SEECS cafe" in owner.get(f"/matches/{mid}").text
        r = owner.post(f"/matches/{mid}/handover", data={"csrf": co, "place": "SEECS reception", "when": "2020-11-04T10:00"},
                       follow_redirects=True)
        assert "Enter when the handover happened" in r.text  # dates before the item went missing are refused
        owner.post(f"/matches/{mid}/handover", data={"csrf": co, "place": "SEECS reception", "when": ""})
        finder.post(f"/matches/{mid}/handover", data={"csrf": cf, "place": "", "when": ""})
        page = owner.get(f"/matches/{mid}").text
        assert "handed over" in page and "SEECS reception" in page
        # notifications got delivered
        assert "Handover" in finder.get("/notifications").text or "handover" in finder.get("/notifications").text


def test_no_confident_match():
    with TestClient(app) as c:
        login(c, "lonely@nust.edu.pk")
        co = csrf_of(c)
        t = now()
        r = c.post("/report/lost", data={
            "csrf": co, "category": "Umbrella", "title": "green umbrella", "loc_from": str(locations.find("SMME").id),
            "time_from": (t - timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M"), "time_to": t.strftime("%Y-%m-%dT%H:%M")},
            follow_redirects=True)
        assert "No confident match" in r.text


def test_non_nust_rejected():
    with TestClient(app) as c:
        csrf = re.search(r'name="csrf" value="([^"]+)"', c.get("/signup").text).group(1)
        r = c.post("/login/code", data={"email": "a@gmail.com", "csrf": csrf, "mode": "signup"}, follow_redirects=True)
        assert "Please use your NUST email" in r.text


def test_match_has_reasons():
    from sqlalchemy import select
    from app.db import Match, SessionLocal
    import json
    with SessionLocal() as db:
        ms = db.scalars(select(Match)).all()
        assert ms and all(json.loads(m.reasons_json) for m in ms)


def test_found_later_notifies_owner():
    with TestClient(app) as owner, TestClient(app) as finder:
        login(owner, "late.owner@nust.edu.pk"); login(finder, "late.finder@nust.edu.pk")
        t = now(); fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M")
        owner.post("/report/lost", data={
            "csrf": csrf_of(owner), "category": "Glasses", "title": "black frame glasses",
            "description": "black glasses in a blue case", "loc_from": str(locations.find("Jinnah Auditorium").id),
            "time_from": fmt(t - timedelta(hours=3)), "time_to": fmt(t - timedelta(hours=2))})
        finder.post("/report/found", data={
            "csrf": csrf_of(finder), "category": "Glasses", "title": "glasses in blue case",
            "description": "black frame glasses, blue case", "loc_from": str(locations.find("Jinnah Auditorium").id),
            "time_from": fmt(t - timedelta(hours=1)), "time_to": fmt(t)},
            files=[("photos", ("g.png", png((10, 10, 10)), "image/png"))])
        assert "might be your" in owner.get("/notifications").text


def test_not_mine_refills_top3_and_finder_quiet_until_claim():
    from app import config
    with TestClient(app) as owner, TestClient(app) as finder:
        login(owner, "refill.owner@seecs.edu.pk")
        login(finder, "refill.finder@seecs.edu.pk")
        t = now()
        fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M")
        cf = csrf_of(finder)
        place = str(locations.find("SMME").id)
        for i, col in enumerate(["red", "dark red", "maroon", "crimson"]):
            finder.post("/report/found", data={
                "csrf": cf, "category": "Umbrella", "title": f"{col} umbrella foldable",
                "description": f"{col} foldable umbrella with black handle", "loc_from": place,
                "time_from": fmt(t - timedelta(hours=2)), "time_to": fmt(t)},
                files=[("photos", ("u.png", png((200, 20 + i, 20)), "image/png"))])
        co = csrf_of(owner)
        r = owner.post("/report/lost", data={
            "csrf": co, "category": "Umbrella", "title": "red umbrella foldable",
            "description": "red foldable umbrella with black handle", "loc_from": place,
            "time_from": fmt(t - timedelta(hours=3)), "time_to": fmt(t)}, follow_redirects=True)
        lost_id = int(re.search(r"/reports/(\d+)", str(r.url)).group(1))
        mids = re.findall(r'href="/matches/(\d+)"', r.text)
        assert len(mids) == config.TOP_K
        # the finder hears nothing about mere suggestions
        assert "might be" not in finder.get("/notifications").text and "thinks" not in finder.get("/notifications").text
        # "Not mine" removes it and the 4th item takes its place
        r = owner.post(f"/matches/{mids[0]}/reject", data={"csrf": co}, follow_redirects=True)
        after = re.findall(r'href="/matches/(\d+)"', r.text)
        assert mids[0] not in after and len(after) == config.TOP_K
        assert "removed from your matches" in r.text
        # claim → finder is asked; confirm → both told
        owner.post(f"/matches/{after[0]}/claim", data={"csrf": co, "proof": "small tear near the clip"})
        assert "thinks" in finder.get("/notifications").text
        finder.post(f"/matches/{after[0]}/confirm", data={"csrf": cf})
        assert "Match confirmed" in finder.get("/notifications").text
        assert "confirmed your" in owner.get("/notifications").text
        assert owner.get(f"/reports/{lost_id}").status_code == 200


def test_found_item_takes_one_photo():
    with TestClient(app) as finder:
        login(finder, "one.photo@seecs.edu.pk")
        cf = csrf_of(finder)
        t = now(); fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M")
        data = {"csrf": cf, "category": "Keys", "title": "bunch of keys", "loc_from": str(locations.find("SMME").id),
                "time_from": fmt(t - timedelta(hours=1)), "time_to": fmt(t)}
        two = [("photos", ("a.png", png((1, 2, 3)), "image/png")), ("photos", ("b.png", png((4, 5, 6)), "image/png"))]
        r = finder.post("/report/found", data=data, files=two)
        assert r.status_code == 400 and "just one photo" in r.text
        r = finder.post("/report/found", data=data, files=two[:1], follow_redirects=True)
        rid = int(re.search(r"/reports/(\d+)", str(r.url)).group(1))
        # editing with a new photo replaces the old one
        r = finder.post(f"/reports/{rid}/edit", data=data, files=[("photos", ("c.png", png((7, 8, 9)), "image/png"))],
                        follow_redirects=True)
        assert len(re.findall(r'src="/photo/\d+"', finder.get(f"/reports/{rid}").text)) == 1


def test_place_must_come_from_the_list():
    with TestClient(app) as c:
        login(c, "place.check@seecs.edu.pk")
        cs = csrf_of(c)
        t = now(); fmt = lambda d: d.strftime("%Y-%m-%dT%H:%M")
        for bad in ("asdf", "99999"):
            r = c.post("/report/lost", data={"csrf": cs, "category": "Keys", "title": "house keys", "loc_from": bad,
                                             "time_from": fmt(t - timedelta(hours=1)), "time_to": fmt(t)})
            assert r.status_code == 400 and "Pick a place from the list" in r.text and 'value="house keys"' in r.text
