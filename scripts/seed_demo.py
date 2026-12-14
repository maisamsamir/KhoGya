"""Fill the app with sample reports for a demo video, and remove them again afterwards.

    python -m scripts.seed_demo            # add 130 sample reports and 60 matches (50 handed back)
    python -m scripts.seed_demo --remove   # delete every sample user, report, match and notification

Runs against DATABASE_URL (your .env), so it writes to the live Supabase database when that is set.
Sample users have ordinary-looking student emails, but their CMS IDs start with 9990 (no real NUST ID does),
which is how --remove finds them and how the evaluation scripts leave them out. Sample reports have no photos or AI embeddings, and none
is left open, so they never show up as suggestions for real students.
"""
import argparse
import random
from datetime import timedelta

from sqlalchemy import delete, select

from app import locations
from app.db import LogEntry, Match, Notification, Report, SessionLocal, User, init_db, now

SEED_CMS_PREFIX = "9990"          # marks sample users; real CMS IDs don't start with it
OLD_SEED_DOMAIN = "@demo.seed"     # earlier sample users, still removed by --remove


def is_seed_user():
    """SQL condition for sample users."""
    return User.cms_id.like(f"{SEED_CMS_PREFIX}%") | User.email.like(f"%{OLD_SEED_DOMAIN}")

NAMES = ["Ayesha Khan", "Hamza Ali", "Fatima Noor", "Usman Tariq", "Zainab Ahmed", "Bilal Hussain", "Hira Malik",
         "Saad Qureshi", "Maryam Iqbal", "Omar Farooq", "Sana Javed", "Ahmed Raza"]
SCHOOLS = ["SEECS", "SMME", "SCME", "SINES", "S3H", "NBS", "SADA", "SNS"]
# (category, title, lost description, found description)
ITEMS = [
    ("Phone", "iPhone 13", "Blue iPhone 13 in a clear case, small crack on the back", "Blue iPhone with a clear cover, back glass slightly cracked"),
    ("Phone", "Samsung A54", "Black Samsung A54 with a grey silicone case", "Black Samsung phone in a grey case"),
    ("Wallet / Purse", "Brown leather wallet", "Brown leather bifold wallet with my CMS card inside", "Brown leather wallet, has a student card in it"),
    ("Wallet / Purse", "Black card holder", "Slim black card holder with two bank cards", "Small black card holder"),
    ("ID / Cards", "NUST student card", "Student card on a blue NUST lanyard", "NUST card on a blue lanyard"),
    ("Keys", "Room keys", "Two keys on a red keychain with a small torch", "Keys with a red keychain and mini torch"),
    ("Keys", "Car key", "Suzuki car key with a black cover", "Car key, black rubber cover"),
    ("Bag / Backpack", "Grey backpack", "Grey Nike backpack with a laptop sleeve and notebooks", "Grey Nike bag with books inside"),
    ("Laptop / Tablet", "iPad with pencil", "Silver iPad in a navy folio case with an Apple Pencil", "iPad in a dark blue case, pencil attached"),
    ("Earbuds / Headphones", "AirPods case", "White AirPods Pro case with a sticker on the lid", "White AirPods case with a sticker"),
    ("Earbuds / Headphones", "Black headphones", "Black Sony over-ear headphones", "Black Sony headphones"),
    ("Charger / Cable", "Laptop charger", "Dell 65W laptop charger, grey cable", "Dell laptop charger"),
    ("Water bottle", "Steel bottle", "Black steel water bottle with stickers", "Black metal bottle covered in stickers"),
    ("Water bottle", "Pink bottle", "Pink plastic bottle with a straw lid", "Pink water bottle, straw lid"),
    ("Glasses", "Reading glasses", "Black frame glasses in a brown case", "Glasses in a brown hard case"),
    ("Watch / Jewellery", "Silver watch", "Silver Casio watch with a metal strap", "Silver Casio wristwatch"),
    ("Clothing", "Navy hoodie", "Navy blue hoodie, size M, NUST logo", "Dark blue NUST hoodie"),
    ("Umbrella", "Black umbrella", "Black folding umbrella with a wooden handle", "Black umbrella, wooden handle"),
    ("Books / Notes", "Calculus notebook", "Green notebook with calculus notes, name on first page", "Green notebook full of maths notes"),
    ("Stationery / Calculator", "Casio calculator", "Casio fx-991ES Plus, grey, name scratched on the back", "Grey Casio scientific calculator"),
]
PAIRS = 60          # lost/found pairs of the same item (120 reports)
EXTRA_EACH = 5      # unmatched lost and unmatched found reports (10 reports)
# what happened to each pair: mostly returned
OUTCOMES = ["handed_over"] * 50 + ["confirmed"] * 4 + ["claimed"] * 3 + ["rejected"] * 3


def _users(db, rng):
    out = []
    for i, name in enumerate(NAMES):
        first, last = name.lower().split()
        school, batch = rng.choice(SCHOOLS), rng.choice(["2022", "2023", "2024", "2025"])
        email = f"{first[0]}{last}{rng.randint(10, 99)}.bscs{batch[2:]}{school.lower()}@student.nust.edu.pk"
        cms = f"{SEED_CMS_PREFIX}{i:03d}"
        u = db.scalar(select(User).where(User.cms_id == cms))
        if not u:
            u = User(email=email, name=name, phone=f"0300 {rng.randint(1000000, 9999999)}", school=school,
                     program="BSCS", batch=batch, cms_id=cms)
            db.add(u)
        out.append(u)
    db.flush()
    return out


def _report(kind, user, item, when, place, status, rng):
    cat, title, lost_text, found_text = item
    t = when if kind == "found" else when - timedelta(hours=rng.randint(1, 4))
    return Report(kind=kind, user_id=user.id, category=cat, title=title,
                  description=lost_text if kind == "lost" else found_text, loc_from=place,
                  time_from=t, time_to=t + timedelta(hours=1 if kind == "found" else rng.randint(1, 3)),
                  kept_at="Handed to the SEECS reception" if kind == "found" else "",
                  status=status, created_at=t + timedelta(hours=1), closed_at=None if status == "open" else t + timedelta(days=1))


def seed(seed_value=7):
    rng = random.Random(seed_value)
    places = [l.id for l in locations.all_locations()]
    init_db()
    with SessionLocal() as db:
        if db.scalar(select(Report.id).join(User, Report.user_id == User.id).where(is_seed_user()).limit(1)):
            raise SystemExit("Sample data is already there. Run with --remove first.")
        users = _users(db, rng)
        start = now() - timedelta(days=42)
        made = 0
        for k in range(PAIRS):
            item, outcome = ITEMS[k % len(ITEMS)], OUTCOMES[k % len(OUTCOMES)]
            owner, finder = rng.sample(users, 2)
            when = start + timedelta(days=rng.uniform(0, 40), hours=rng.uniform(8, 17))
            place = rng.choice(places)
            done = outcome == "handed_over"
            lost = _report("lost", owner, item, when - timedelta(hours=rng.uniform(0.5, 6)), place,
                           "resolved" if done else "withdrawn", rng)
            found = _report("found", finder, item, when, place, "resolved" if done else "expired", rng)
            db.add_all([lost, found]); db.flush()
            m = Match(lost_id=lost.id, found_id=found.id, score=rng.uniform(0.72, 0.97), status=outcome,
                      owner_confirmed=outcome in ("confirmed", "handed_over"), finder_confirmed=outcome in ("confirmed", "handed_over"),
                      handover_place="SEECS reception" if done else "", handover_at=when + timedelta(days=1) if done else None,
                      created_at=found.created_at, updated_at=when + timedelta(days=1))
            db.add(m); db.flush()
            steps = {"rejected": ["suggested", "rejected"], "claimed": ["suggested", "claimed"],
                     "confirmed": ["suggested", "claimed", "confirmed"],
                     "handed_over": ["suggested", "claimed", "confirmed", "handed_over"]}[outcome]
            for n, action in enumerate(steps):
                db.add(LogEntry(match_id=m.id, actor_id=(owner if action in ("claimed", "rejected") else finder).id if n else None,
                                action=action, note="", created_at=found.created_at + timedelta(hours=3 * n)))
            made += 2
        for k in range(EXTRA_EACH):
            for kind in ("lost", "found"):
                item = ITEMS[rng.randrange(len(ITEMS))]
                when = start + timedelta(days=rng.uniform(0, 40), hours=rng.uniform(8, 17))
                db.add(_report(kind, rng.choice(users), item, when, rng.choice(places),
                               rng.choice(["expired", "withdrawn"]), rng))
                made += 1
        db.commit()
    print(f"Added {made} sample reports and {PAIRS} matches from {len(NAMES)} sample users.")


def remove():
    with SessionLocal() as db:
        ids = db.scalars(select(User.id).where(is_seed_user())).all()
        if not ids:
            print("No sample data found.")
            return
        rids = db.scalars(select(Report.id).where(Report.user_id.in_(ids))).all()
        mids = db.scalars(select(Match.id).where(Match.lost_id.in_(rids) | Match.found_id.in_(rids))).all()
        db.execute(delete(LogEntry).where(LogEntry.match_id.in_(mids) | LogEntry.actor_id.in_(ids)))
        db.execute(delete(Match).where(Match.id.in_(mids)))
        db.execute(delete(Notification).where(Notification.user_id.in_(ids)))
        db.execute(delete(Report).where(Report.id.in_(rids)))
        db.execute(delete(User).where(User.id.in_(ids)))
        db.commit()
    print(f"Removed {len(rids)} sample reports, {len(mids)} matches and {len(ids)} sample users.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--remove", action="store_true", help="delete all sample data")
    a = ap.parse_args()
    remove() if a.remove else seed()
