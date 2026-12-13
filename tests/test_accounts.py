import re

from fastapi.testclient import TestClient

from app import auth
from app.main import app
from tests.test_flow import PASSWORD, login


def _csrf(c, path="/login"):
    return re.search(r'name="csrf" value="([^"]+)"', c.get(path).text).group(1)


def test_password_hashing():
    h = auth.hash_password("correct horse 9")
    assert h.startswith("scrypt$") and auth.check_password("correct horse 9", h)
    assert not auth.check_password("wrong", h)
    assert auth.password_problem("short", "short")
    assert auth.password_problem("12345678", "12345678")
    assert auth.password_problem("abcd1234x", "abcd1234y")
    assert auth.password_problem("abcd1234x", "abcd1234x") is None


def test_phone_check():
    assert auth.clean_phone("0300 1234567") and auth.clean_phone("+92 300-1234567")
    assert not auth.clean_phone("12345") and not auth.clean_phone("call me")


def test_signup_requires_profile_then_password_login():
    with TestClient(app) as c:
        login(c, "new.student@seecs.edu.pk", setup=False)
        r = c.get("/my")
        assert "Set up your profile" in r.text  # can't use the app before finishing the profile
        csrf = _csrf(c, "/welcome")
        r = c.post("/welcome", data={"csrf": csrf, "name": "N", "phone": "0300 1234567", "school": "SEECS", "program": "BSCS", "batch": "2022", "cms_id": "512345",
                                     "password": PASSWORD, "password2": PASSWORD}, follow_redirects=True)
        assert r.status_code == 400 and "Enter your first name and surname" in r.text
        assert 'value="512345"' in r.text and 'data-err-field="first_name"' in r.text  # typed values kept
        r = c.post("/welcome", data={"csrf": csrf, "name": "New Student", "phone": "0300 1234567", "school": "SEECS", "program": "BSCS", "batch": "2022", "cms_id": "512345",
                                     "password": PASSWORD, "password2": PASSWORD}, follow_redirects=True)
        assert "all set" in r.text and "<h1>My reports" in r.text  # back to where they were going
        assert "Hey, New Student!" in c.get("/").text
        # sign-out asks first
        assert "Sign out?" in c.get("/logout").text
        c.post("/logout", data={"csrf": csrf})
        assert "Hey, New Student!" not in c.get("/").text
    with TestClient(app) as c:
        r = c.post("/login", data={"csrf": _csrf(c), "email": "new.student@seecs.edu.pk", "password": "nope-nope-1"},
                   follow_redirects=True)
        assert "Wrong email or password" in r.text
        r = c.post("/login", data={"csrf": _csrf(c), "email": "New.Student@seecs.edu.pk", "password": PASSWORD},
                   follow_redirects=True)
        assert "Hey, New Student!" in r.text


def test_three_wrong_passwords_then_code_only():
    with TestClient(app) as c:
        login(c, "locked.out@nust.edu.pk")
    with TestClient(app, follow_redirects=False) as c:
        for _ in range(2):
            assert c.post("/login", data={"csrf": _csrf(c), "email": "locked.out@nust.edu.pk", "password": "bad-password-0"}).status_code == 303
        r = c.post("/login", data={"csrf": _csrf(c), "email": "locked.out@nust.edu.pk", "password": "bad-password-0"})
        assert r.status_code == 429 and "sign in with a code" in r.text and 'action="/login/code"' in r.text
        assert 'value="locked.out@nust.edu.pk"' in r.text
        # the right password no longer works ...
        r = c.post("/login", data={"csrf": _csrf(c), "email": "locked.out@nust.edu.pk", "password": PASSWORD})
        assert r.status_code == 429
    # ... until they sign in with an emailed code
    with TestClient(app) as c:
        login(c, "locked.out@nust.edu.pk")
    with TestClient(app, follow_redirects=False) as c:
        r = c.post("/login", data={"csrf": _csrf(c), "email": "locked.out@nust.edu.pk", "password": PASSWORD})
        assert r.status_code == 303 and not r.headers["location"].startswith("/login")


def test_students_dont_see_global_numbers_and_admin_is_separate():
    with TestClient(app) as c:
        assert "returned so far" not in c.get("/").text
        login(c, "plain.student@nust.edu.pk")
        home = c.get("/").text
        assert "returned on campus" not in home and "Admin console" not in home
        assert c.get("/admin").status_code == 404 and c.get("/admin/users").status_code == 404
    with TestClient(app) as c:
        login(c, "admin@nust.edu.pk")
        assert "Admin console" in c.get("/").text
        dash = c.get("/admin").text
        assert "Khogya Admin" in dash and "Matches made" in dash and "Student site" in dash
        assert "plain.student@nust.edu.pk" in c.get("/admin/users").text
        assert c.get("/admin/reports").status_code == 200 and c.get("/admin/log").status_code == 200


def _welcome(c, **fields):
    data = {"csrf": _csrf(c, "/welcome"), "name": "Sara Ahmed", "phone": "0311 7654321", "school": "SMME",
            "program": "BEME", "batch": "2023", "cms_id": "498765", "password": PASSWORD, "password2": PASSWORD}
    data.update(fields)
    return c.post("/welcome", data=data, follow_redirects=True)


def test_profile_requires_cms_batch_programme_for_students():
    with TestClient(app) as c:
        login(c, "sara.ahmed@smme.nust.edu.pk", setup=False)
        assert "CMS ID" in c.get("/welcome").text and "Batch" in c.get("/welcome").text
        assert "Enter your CMS ID" in _welcome(c, cms_id="12ab").text
        assert "Choose your batch" in _welcome(c, batch="").text
        assert "programme" in _welcome(c, program="").text
        assert "all set" in _welcome(c).text
    with TestClient(app) as c:
        login(c, "copycat@nust.edu.pk", setup=False)
        assert "already used by another account" in _welcome(c, cms_id="498765").text


def test_staff_skip_student_fields():
    with TestClient(app) as c:
        login(c, "dr.staff@nust.edu.pk", setup=False)
        r = _welcome(c, name="Dr Staff Member", school="Staff / Faculty", program="", batch="", cms_id="")
        assert "all set" in r.text


def test_first_name_and_surname_boxes_and_kept_values():
    from tests.test_flow import login
    with TestClient(app) as c:
        login(c, "split.name@seecs.edu.pk")
        page = c.get("/profile").text
        csrf = re.search(r'name="csrf" value="([^"]+)"', page).group(1)
        cms = re.search(r'name="cms_id" value="(\d+)"', page).group(1)
        r = c.post("/profile", data={"csrf": csrf, "first_name": "Ayesha", "surname": "", "phone": "0300 1234567",
                                     "school": "SEECS", "program": "BSCS", "batch": "2022", "cms_id": cms})
        assert r.status_code == 400 and 'data-err-field="surname"' in r.text and 'value="Ayesha"' in r.text
        r = c.post("/profile", data={"csrf": csrf, "first_name": " Ayesha ", "surname": "Malik  Khan", "phone": "0300 1234567",
                                     "school": "SEECS", "program": "BSCS", "batch": "2022", "cms_id": cms},
                   follow_redirects=True)
        assert "Profile saved." in r.text and 'value="Malik Khan"' in r.text and "Ayesha Malik Khan" in r.text


def test_report_form_kept_after_server_error():
    from tests.test_flow import login
    with TestClient(app) as c:
        login(c, "keep.form@seecs.edu.pk")
        csrf = _csrf(c, "/report/lost")
        r = c.post("/report/lost", data={"csrf": csrf, "category": "Phone", "title": "black Samsung A54",
                                         "description": "cracked corner", "loc_from": "1", "time_from": "", "time_to": ""})
        assert r.status_code == 400 and 'data-err-field="time_from"' in r.text
        assert 'value="black Samsung A54"' in r.text and "cracked corner" in r.text and "<option selected>Phone</option>" in r.text
        assert '<option value="1" selected>' in r.text


def test_admin_search_by_field_and_full_report():
    from tests.test_flow import login
    with TestClient(app) as c:
        login(c, "searched.person@seecs.edu.pk")
        csrf = _csrf(c, "/report/lost")
        r = c.post("/report/lost", data={"csrf": csrf, "category": "Phone", "title": "silver iPhone 13", "loc_from": "1",
                                         "time_from": "2026-11-27T10:00", "time_to": "2026-11-27T12:00"}, follow_redirects=True)
        rid = int(re.search(r"/reports/(\d+)", str(r.url)).group(1))
    with TestClient(app) as c:
        login(c, "admin@nust.edu.pk")
        assert "silver iPhone 13" in c.get(f"/admin/reports?by=id&q=%23{rid}").text
        assert "silver iPhone 13" not in c.get(f"/admin/reports?by=id&q={rid + 999}").text
        assert "silver iPhone 13" in c.get("/admin/reports?by=email&q=searched.person").text
        assert "silver iPhone 13" not in c.get("/admin/reports?by=name&q=searched.person").text
        assert "Report # must be a number" in c.get("/admin/reports?by=id&q=abc").text
        page = c.get(f"/admin/reports/{rid}").text
        assert f"Report #{rid}" in page and "CMS ID" in page and "All reports by this person" in page


def test_help_page_and_support_requests():
    from tests.test_flow import login
    with TestClient(app) as c:
        page = c.get("/help").text
        assert "Help &amp; support" in page and 'id="faq-secret"' in page and 'id="how"' in page and 'id="contact"' in page
        assert c.get("/how-it-works", follow_redirects=False).headers["location"].endswith("/help#how")
        csrf = re.search(r'name="csrf" value="([^"]+)"', page).group(1)
        # signed out: needs an email; typed text is kept on error
        r = c.post("/help/contact", data={"csrf": csrf, "topic": "Can't sign in / no code email", "message": "No code arrives at all"})
        assert r.status_code == 400 and 'data-err-field="email"' in r.text and "No code arrives at all" in r.text
        r = c.post("/help/contact", data={"csrf": csrf, "email": "visitor@seecs.edu.pk", "topic": "Can't sign in / no code email",
                                          "message": "No code arrives at all"}, follow_redirects=True)
        assert "reached the Khogya team" in r.text
        # the honeypot drops bots silently
        c.post("/help/contact", data={"csrf": csrf, "email": "bot@x.com", "topic": "Other", "message": "spam spam spam", "website": "x"})
    with TestClient(app) as c:
        login(c, "admin@nust.edu.pk")
        page = c.get("/admin/support").text
        assert "visitor@seecs.edu.pk" in page and "bot@x.com" not in page
        tid = int(re.search(r"#(\d+) · Can't sign in", page.replace("&#39;", "'")).group(1))
        csrf = re.search(r'name="csrf" value="([^"]+)"', page).group(1)
        c.post(f"/admin/support/{tid}", data={"csrf": csrf, "status": "resolved", "admin_note": "sent a new code"})
        assert "visitor@seecs.edu.pk" in c.get("/admin/support?status=resolved").text
