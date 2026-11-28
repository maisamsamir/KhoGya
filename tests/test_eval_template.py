from datetime import datetime
from pathlib import Path

from openpyxl import load_workbook
from PIL import Image

from scripts.dataset import check, load
from scripts.make_template import build


def _img(path, color):
    Image.new("RGB", (64, 64), color).save(path)


def test_template_round_trip(tmp_path: Path):
    xlsx = build(6, tmp_path / "t.xlsx")
    wb = load_workbook(xlsx)
    assert wb.sheetnames[:2] == ["Instructions", "Reports"]
    ws = wb["Reports"]
    assert [c.value for c in ws[1]][:3] == ["object_id", "kind", "written_by"]
    assert ws["A3"].value == "o01" and ws["B4"].value == "found" and ws["K4"].value == "o01_found.jpg"
    data = tmp_path / "real"; (data / "photos").mkdir(parents=True)
    t = datetime(2026, 11, 20, 9, 0)
    def fill(r, who, cat, title, desc, place, t1, t2, photos="", to=""):
        for col, v in zip("CDEFGH", [who, cat, title, desc, place, to]):
            ws[f"{col}{r}"] = v
        ws[f"I{r}"], ws[f"J{r}"] = t1, t2
        ws[f"K{r}"] = photos
    # o01 lost + found, o02 lost only, o03 found only (rows: o01 lost=3, found=4, o02 lost=5, o03 found=8)
    fill(3, "Ali", "Water bottle", "blue Milton bottle", "steel, NUST sticker", "Concordia 3", t, t.replace(hour=12), to="SINES")
    fill(4, "Sara", "Water bottle", "blue metal bottle", "blue steel bottle", "NUST Medical Centre", t.replace(hour=13), t.replace(hour=13), "o01_found.jpg")
    fill(5, "Ali", "Keys", "house keys", "two keys on a red ring", "Central Library", t, t.replace(hour=11))
    fill(8, "Sara", "Umbrella", "black umbrella", "folding", "Central Library", t, t, "o03_found.JPEG")
    wb.save(data / "reports.xlsx")
    _img(data / "photos" / "o01_found.jpg", (20, 60, 200))
    _img(data / "photos" / "o03_found.jpeg", (0, 0, 0))
    problems, warnings = check(data)
    assert problems == [], problems
    lost, found = load(data)
    assert len(lost) == 2 and len(found) == 2
    assert lost[0].loc_to is not None  # route read from to_place
    # a found row with a missing photo and an unknown place is reported clearly
    ws["G6"], ws["C6"], ws["D6"], ws["E6"], ws["I6"], ws["J6"] = "Mars", "Bob", "Keys", "keys", t, t
    ws["K6"] = "o02_found.jpg"
    wb.save(data / "reports.xlsx")
    problems, _ = check(data)
    assert any("unknown place" in p for p in problems) and any("isn't in the photos folder" in p for p in problems)
