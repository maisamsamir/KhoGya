"""Builds the Excel sheet the team fills in for the evaluation (eval/khogya-eval-template.xlsx).

    python -m scripts.make_template [--objects 60] [--out eval/khogya-eval-template.xlsx]

scripts/dataset.py reads the filled-in file directly (eval/real/reports.xlsx + eval/real/photos/).
"""
import argparse
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

from app import config, locations

COLUMNS = [  # (header, width, note shown in row 2)
    ("object_id", 10, "Same id on the lost and found row of one object. Don't change."),
    ("kind", 8, "lost / found. Don't change."),
    ("written_by", 14, "Who wrote this row. Lost and found rows of one object must be written by different people."),
    ("category", 22, "Pick from the list."),
    ("title", 28, "Short name, the way that person would type it in the app."),
    ("description", 46, "Colour, brand, marks... Write it in your own words, without looking at the other row."),
    ("place", 30, "Pick from the list. Lost: where you think you lost it (leave empty if you really don't know)."),
    ("to_place", 30, "Lost only, optional: end of a route, e.g. place = Concordia 3, to_place = SINES."),
    ("time_from", 18, "When it was lost / found: start. Format 2026-11-30 09:00"),
    ("time_to", 18, "End of that time window. Format 2026-11-30 12:00"),
    ("photos", 30, "Photo file name(s) in the photos folder. Found: exactly one. Lost: optional, up to 3, separated by ;"),
    ("look_alike_group", 18, "Optional: same label for items that look alike, e.g. black calculators"),
    ("notes", 30, "Optional, for yourselves. Not used by the scripts."),
]

GREEN, LOST_FILL, FOUND_FILL = "2B5748", "FFF4EC", "EEF3E8"


def build(n_objects: int, out: Path):
    wb = Workbook()
    ws = wb.active
    ws.title = "Reports"
    lists = wb.create_sheet("Lists")
    places = sorted(l.name for l in locations.all_locations())
    for i, c in enumerate(config.CATEGORIES, 1):
        lists.cell(i, 1, c)
    for i, p in enumerate(places, 1):
        lists.cell(i, 2, p)
    lists.cell(1, 3, "lost"); lists.cell(2, 3, "found")
    lists.sheet_state = "hidden"

    thin = Side(style="thin", color="D5DECF")
    head_font = Font(bold=True, color="FFFFFF")
    for col, (name, width, note) in enumerate(COLUMNS, 1):
        h = ws.cell(1, col, name)
        h.font, h.fill = head_font, PatternFill("solid", fgColor=GREEN)
        h.alignment = Alignment(vertical="center")
        n = ws.cell(2, col, note)
        n.font = Font(italic=True, size=9, color="5D6A60")
        n.alignment = Alignment(wrap_text=True, vertical="top")
        ws.column_dimensions[n.column_letter].width = width
    ws.row_dimensions[2].height = 62
    ws.freeze_panes = "C3"

    r = 3
    for k in range(1, n_objects + 1):
        oid = f"o{k:02d}"
        for kind in ("lost", "found"):
            ws.cell(r, 1, oid); ws.cell(r, 2, kind)
            if kind == "found":
                ws.cell(r, 11, f"{oid}_found.jpg")
            fill = PatternFill("solid", fgColor=LOST_FILL if kind == "lost" else FOUND_FILL)
            for col in range(1, len(COLUMNS) + 1):
                c = ws.cell(r, col)
                c.fill, c.border = fill, Border(bottom=thin)
                if col in (9, 10):
                    c.number_format = "yyyy-mm-dd hh:mm"
                if col in (6, 13):
                    c.alignment = Alignment(wrap_text=True, vertical="top")
            r += 1
    last = r - 1

    def dv(formula, cols, prompt, allow_blank=True, kind="list"):
        v = DataValidation(type=kind, formula1=formula, allow_blank=allow_blank, showErrorMessage=True,
                           errorTitle="Not on the list", error=prompt, showDropDown=False)
        if kind == "date":
            v = DataValidation(type="date", operator="greaterThan", formula1="DATE(2024,1,1)", allow_blank=True,
                               showErrorMessage=True, errorTitle="Date and time", error=prompt)
        ws.add_data_validation(v)
        for c in cols:
            v.add(f"{c}3:{c}{last}")

    dv(f"Lists!$C$1:$C$2", "B", "Use lost or found.")
    dv(f"Lists!$A$1:$A${len(config.CATEGORIES)}", "D", "Pick a category from the list (same as the app).")
    dv(f"Lists!$B$1:$B${len(places)}", "GH", "Pick a place from the list. Put extra detail in the description.")
    dv(None, "IJ", "Type a date and time like 2026-11-30 09:00", kind="date")
    ws.auto_filter.ref = f"A1:{ws.cell(1, len(COLUMNS)).column_letter}{last}"

    # Instructions
    ins = wb.create_sheet("Instructions", 0)
    ins.column_dimensions["A"].width = 110
    text = [
        ("Khogya training and evaluation data: how to fill this in", "h"),
        ("", ""),
        ("What we're measuring", "b"),
        ("This one file does two jobs: it TRAINS the matching AI, and it TESTS it. We test whether Khogya puts the right found item in its top 3 for each lost report, compared with plain keyword search.", ""),
        ("For that we need about 40–60 real objects, each reported twice: once as LOST by the owner and once as FOUND by someone else.", ""),
        ("", ""),
        ("Who writes which row", "b"),
        ("• Each object has two rows with the same object_id (o01, o02, ...). The orange row is the LOST report, the green row is the FOUND report.", ""),
        ("• The LOST row is written by the item's owner, from memory, the way they'd fill the app's lost form.", ""),
        ("• The FOUND row is written by a DIFFERENT teammate who 'finds' it. Don't copy the owner's words; describe what you see.", ""),
        ("• Put your name in written_by so we can check that.", ""),
        ("", ""),
        ("What to include (this is what makes the test meaningful)", "b"),
        ("• Look-alikes: several similar items, e.g. 3–4 black calculators, a few blue bottles, black phone cases, white earbud cases, black backpacks.", ""),
        ("  Give them the same look_alike_group label (e.g. 'black calculators').", ""),
        ("• Lost items nobody found (about 5–8): fill only the orange LOST row and leave the green FOUND row empty. The app should say 'no confident match'.", ""),
        ("• Found items nobody lost (about 5–8): fill only the green FOUND row and leave the LOST row empty.", ""),
        ("• Mix categories, places across campus, and times over a few days.", ""),
        ("• Rows you don't use can stay empty; they're skipped. Don't delete or reorder the object_id / kind columns.", ""),
        ("", ""),
        ("Places and times", "b"),
        ("• Pick places from the dropdown (the same 52 campus places as the app). For a route, put the start in place and the end in to_place (lost rows only).", ""),
        ("• If the owner really doesn't know where, leave place empty on the LOST row. FOUND rows always need a place.", ""),
        ("• Times: type like 2026-11-30 09:00. Lost: the window when it could have been lost (e.g. 09:00–12:00). Found: when it was picked up.", ""),
        ("  A found time must not be before the lost time window starts, just like in real life.", ""),
        ("", ""),
        ("Photos", "b"),
        ("• FOUND rows: exactly one photo, named as already filled in (o07_found.jpg for object o07).", ""),
        ("• LOST rows: optional, up to 3 (a photo the owner had on their phone), named o07_lost.jpg, or o07_lost1.jpg;o07_lost2.jpg. Type the name(s) in the photos column.", ""),
        ("• Take found photos fresh, like a finder would: item on a table or bench, whole item visible, normal light, no people or faces.", ""),
        ("• Save as JPG or PNG. On iPhone: Settings → Camera → Formats → Most Compatible (HEIC photos can't be read).", ""),
        ("• Put all photos in one folder called photos. If the extension differs (.jpeg, .png) that's fine; the name before the dot must match.", ""),
        ("", ""),
        ("How the AI learns from this file", "b"),
        ("• Every LOST row is paired with every FOUND row. A pair with the same object_id is a 'yes, same item' example; every other pair is a 'no' example.", ""),
        ("  So 50 objects give the AI about 50 'yes' examples and over 2,000 'no' examples. The look-alikes are the most useful 'no' examples.", ""),
        ("• The AI learns how much the description and photo similarity should count. Place and time only nudge the score, so it learns nothing wrong from them.", ""),
        ("• Be realistic, not tidy: real found items aren't always where they were lost (moved to a desk, handed to a guard), and owners misremember times.", ""),
        ("  Write what really happened. Put some look-alikes in the SAME place on the SAME day, so the AI must tell them apart by description and photo.", ""),
        ("• Write descriptions the way students really type: short, a bit vague, sometimes with spelling mistakes. Don't write both rows in the same words.", ""),
        ("", ""),
        ("When you're done", "b"),
        ("Send the filled-in file and the photos folder. They go in the repo as eval/real/reports.xlsx and eval/real/photos/, then:", ""),
        ("   python -m scripts.check_data --data eval/real       (lists any problems row by row)", "m"),
        ("   python -m scripts.evaluate --data eval/real          (results table: Khogya vs keyword search)", "m"),
        ("   python -m scripts.train_ranker --data eval/real --synthetic   (retrains the AI on your data)", "m"),
        ("Already filled in the older evaluation template? It has the same columns, so it works as it is.", ""),
        ("", ""),
        ("The 'Places & categories' sheet lists every place (with its short name and campus zone) and every category.", ""),
    ]
    for i, (t, style) in enumerate(text, 1):
        c = ins.cell(i, 1, t)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        if style == "h":
            c.font = Font(bold=True, size=15, color=GREEN)
        elif style == "b":
            c.font = Font(bold=True, size=12, color=GREEN)
        elif style == "m":
            c.font = Font(name="Consolas", size=10)

    ref = wb.create_sheet("Places & categories")
    for col, (h, w) in enumerate([("Place (use this name)", 46), ("Short name / also called", 26), ("Campus zone", 32), ("", 4), ("Categories", 26)], 1):
        c = ref.cell(1, col, h)
        if h:
            c.font, c.fill = head_font, PatternFill("solid", fgColor=GREEN)
        ref.column_dimensions[c.column_letter].width = w
    zones = locations.zones()
    for i, l in enumerate(sorted(locations.all_locations(), key=lambda l: (zones[l.zone_id], l.name)), 2):
        ref.cell(i, 1, l.name)
        ref.cell(i, 2, ", ".join(a for a in l.aliases if a.lower() != l.name.lower()))
        ref.cell(i, 3, zones[l.zone_id])
    for i, c in enumerate(config.CATEGORIES, 2):
        ref.cell(i, 5, c)
    ref.freeze_panes = "A2"

    wb.active = 0  # opens on the Instructions tab
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objects", type=int, default=60)
    ap.add_argument("--out", default="eval/khogya-eval-template.xlsx")
    a = ap.parse_args()
    print("saved", build(a.objects, Path(a.out)))


if __name__ == "__main__":
    main()
