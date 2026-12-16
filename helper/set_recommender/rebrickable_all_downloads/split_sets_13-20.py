import csv
from pathlib import Path

input_file = Path("sets_sorted.csv")
output_dir = Path("seperate set csvs")
output_dir.mkdir(exist_ok=True)

with input_file.open(newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    fieldnames = reader.fieldnames
    rows = list(reader)

for num_parts in range(13, 21):
    output_file = output_dir / f"sets_{num_parts}.csv"

    matching_rows = [
        row for row in rows
        if row["num_parts"].strip().isdigit()
        and int(row["num_parts"]) == num_parts
    ]

    with output_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(matching_rows)
