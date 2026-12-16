import csv

input_file = "sets.csv"
output_file = "sets_sorted.csv"

with open(input_file, newline="", encoding="utf-8") as f:
    reader = csv.DictReader(f)
    rows = list(reader)

rows.sort(key=lambda row: int(row["num_parts"]))

with open(output_file, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=reader.fieldnames)
    writer.writeheader()
    writer.writerows(rows)
