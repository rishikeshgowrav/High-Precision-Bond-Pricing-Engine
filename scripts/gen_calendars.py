"""Writes the sample holiday files (fixed-date holidays only).

Movable holidays are published yearly by each exchange; append them to the CSV.
"""
from datetime import date
from pathlib import Path

FIXED = {
    "IN": [(1, 26, "Republic Day"), (5, 1, "Maharashtra Day"), (8, 15, "Independence Day"),
           (10, 2, "Gandhi Jayanti"), (12, 25, "Christmas")],
    "US": [(1, 1, "New Year"), (6, 19, "Juneteenth"), (7, 4, "Independence Day"),
           (11, 11, "Veterans Day"), (12, 25, "Christmas")],
    "TARGET": [(1, 1, "New Year"), (5, 1, "Labour Day"), (12, 25, "Christmas"), (12, 26, "St Stephen")],
}

out = Path(__file__).resolve().parents[1] / "data" / "calendars"
out.mkdir(parents=True, exist_ok=True)
for name, days in FIXED.items():
    lines = [f"# {name}: fixed-date holidays only (sample data)", "date,name"]
    lines += [f"{date(y, m, d)},{label}" for y in range(2000, 2081) for m, d, label in days]
    (out / f"{name}.csv").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
