"""Recommend complete LEGO sets using the downloaded Rebrickable CSV files."""

from __future__ import annotations

import csv
import os
import sqlite3
import tempfile
import threading
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[4]
DATA_DIR = ROOT / "helper" / "set_recommender" / "rebrickable_all_downloads"
SEPARATED_SETS_DIR = DATA_DIR / "seperate set csvs"
INVENTORIES_CSV = DATA_DIR / "inventories.csv"
INVENTORY_PARTS_CSV = DATA_DIR / "inventory_parts.csv"
INDEX_DB = DATA_DIR / ".set_recommender_index.sqlite3"

MAX_BUCKET_PARTS = 500
MAX_EXACT_BUCKET_PARTS = 60
MAX_RECOMMENDATIONS = 10
TEST_PARTS_PER_TYPE = 20
RANGE_BUCKETS = ((60, 100), (101, 200), (201, 300), (301, 400), (401, 500))
INDEX_SCHEMA_VERSION = "1"
_INDEX_LOCK = threading.Lock()


def _normalise_inventory(inventory: Mapping[str, int]) -> Counter[str]:
    if not isinstance(inventory, Mapping):
        raise ValueError("Inventory must map part numbers to quantities.")

    counts: Counter[str] = Counter()
    for part, quantity in inventory.items():
        if not isinstance(part, str) or not part.strip():
            raise ValueError("Inventory contains an empty or invalid part number.")
        if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 0:
            raise ValueError(
                f"Invalid quantity for part {part!r}: expected a non-negative integer."
            )
        if quantity:
            counts[part.strip()] += quantity
    return counts


def _source_fingerprint() -> str:
    sources = (INVENTORIES_CSV, INVENTORY_PARTS_CSV)
    stats: list[tuple[str, int, int]] = []
    for path in sources:
        try:
            stat = path.stat()
        except OSError as exc:
            raise RuntimeError(f"Required Rebrickable CSV is unavailable: {path}") from exc
        stats.append((path.name, stat.st_size, stat.st_mtime_ns))
    return repr((INDEX_SCHEMA_VERSION, stats))


def _has_current_index(fingerprint: str) -> bool:
    if not INDEX_DB.is_file():
        return False
    connection = sqlite3.connect(INDEX_DB)
    try:
        row = connection.execute(
            "SELECT value FROM metadata WHERE key = 'source_fingerprint'"
        ).fetchone()
    except sqlite3.Error:
        return False
    finally:
        connection.close()
    return row is not None and row[0] == fingerprint


def _required_columns(reader: csv.DictReader, required: set[str], path: Path) -> None:
    actual = set(reader.fieldnames or [])
    missing = required - actual
    if missing:
        raise RuntimeError(
            f"{path} is missing required columns: {', '.join(sorted(missing))}"
        )


def _parse_integer(value: str | None, field: str, path: Path, line: int) -> int:
    try:
        return int(value or "")
    except ValueError as exc:
        raise RuntimeError(
            f"Invalid {field} in {path} at row {line}: {value!r}"
        ) from exc


def _is_spare(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes"}


def _build_index(fingerprint: str) -> None:
    INDEX_DB.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=".set_recommender_index_",
            suffix=".sqlite3",
            dir=INDEX_DB.parent,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)

        connection = sqlite3.connect(temp_path)
        try:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA synchronous = OFF")
            connection.execute("PRAGMA temp_store = MEMORY")
            connection.executescript(
                """
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE inventories (
                    id INTEGER PRIMARY KEY,
                    set_num TEXT NOT NULL,
                    version INTEGER NOT NULL
                );
                CREATE INDEX inventories_by_set_version
                    ON inventories (set_num, version DESC, id DESC);
                CREATE TABLE raw_parts (
                    inventory_id INTEGER NOT NULL,
                    part_num TEXT NOT NULL,
                    quantity INTEGER NOT NULL
                );
                """
            )
            connection.execute(
                "INSERT INTO metadata (key, value) VALUES ('source_fingerprint', ?)",
                (fingerprint,),
            )

            with INVENTORIES_CSV.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                reader = csv.DictReader(source)
                _required_columns(reader, {"id", "set_num", "version"}, INVENTORIES_CSV)
                inventory_batch: list[tuple[int, str, int]] = []
                for line, row in enumerate(reader, start=2):
                    inventory_id = _parse_integer(row.get("id"), "id", INVENTORIES_CSV, line)
                    version = _parse_integer(
                        row.get("version"), "version", INVENTORIES_CSV, line
                    )
                    set_num = (row.get("set_num") or "").strip()
                    if not set_num:
                        raise RuntimeError(
                            f"Missing set_num in {INVENTORIES_CSV} at row {line}"
                        )
                    inventory_batch.append((inventory_id, set_num, version))
                    if len(inventory_batch) >= 10_000:
                        connection.executemany(
                            "INSERT INTO inventories (id, set_num, version) VALUES (?, ?, ?)",
                            inventory_batch,
                        )
                        inventory_batch.clear()
                if inventory_batch:
                    connection.executemany(
                        "INSERT INTO inventories (id, set_num, version) VALUES (?, ?, ?)",
                        inventory_batch,
                    )

            with INVENTORY_PARTS_CSV.open(
                "r", encoding="utf-8-sig", newline=""
            ) as source:
                reader = csv.DictReader(source)
                _required_columns(
                    reader,
                    {"inventory_id", "part_num", "quantity", "is_spare"},
                    INVENTORY_PARTS_CSV,
                )
                parts_batch: list[tuple[int, str, int]] = []
                for line, row in enumerate(reader, start=2):
                    if _is_spare(row.get("is_spare")):
                        continue
                    inventory_id = _parse_integer(
                        row.get("inventory_id"), "inventory_id", INVENTORY_PARTS_CSV, line
                    )
                    quantity = _parse_integer(
                        row.get("quantity"), "quantity", INVENTORY_PARTS_CSV, line
                    )
                    part_num = (row.get("part_num") or "").strip()
                    if not part_num or quantity <= 0:
                        raise RuntimeError(
                            f"Invalid part entry in {INVENTORY_PARTS_CSV} at row {line}"
                        )
                    parts_batch.append((inventory_id, part_num, quantity))
                    if len(parts_batch) >= 25_000:
                        connection.executemany(
                            "INSERT INTO raw_parts (inventory_id, part_num, quantity) "
                            "VALUES (?, ?, ?)",
                            parts_batch,
                        )
                        parts_batch.clear()
                if parts_batch:
                    connection.executemany(
                        "INSERT INTO raw_parts (inventory_id, part_num, quantity) "
                        "VALUES (?, ?, ?)",
                        parts_batch,
                    )

            connection.executescript(
                """
                CREATE TABLE part_counts (
                    inventory_id INTEGER NOT NULL,
                    part_num TEXT NOT NULL,
                    quantity INTEGER NOT NULL,
                    PRIMARY KEY (inventory_id, part_num)
                ) WITHOUT ROWID;
                INSERT INTO part_counts (inventory_id, part_num, quantity)
                SELECT inventory_id, part_num, SUM(quantity)
                FROM raw_parts
                GROUP BY inventory_id, part_num;
                DROP TABLE raw_parts;
                """
            )
            connection.commit()
        finally:
            connection.close()

        os.replace(temp_path, INDEX_DB)
    except (OSError, sqlite3.Error, csv.Error, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Could not build the local Rebrickable index: {exc}") from exc
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()


def _ensure_index() -> None:
    fingerprint = _source_fingerprint()
    with _INDEX_LOCK:
        if not _has_current_index(fingerprint):
            _build_index(fingerprint)


def _bucket_directory() -> Path:
    choices = (
        SEPARATED_SETS_DIR,
        DATA_DIR / "seperate_set_csvs",
        DATA_DIR / "separate_set_csvs",
    )
    for directory in choices:
        if (directory / "sets_1.csv").is_file():
            return directory
    expected = ", ".join(str(directory) for directory in choices)
    raise RuntimeError(f"Could not find the split set CSVs. Expected sets_1.csv in: {expected}")


def _read_bucket_file(
    directory: Path,
    filename: str,
    min_parts: int,
    max_parts: int,
) -> list[dict[str, str]]:
    path = directory / filename
    if not path.is_file():
        raise RuntimeError(f"Required set bucket is missing: {path}")
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.DictReader(source)
            _required_columns(reader, {"set_num", "name", "num_parts"}, path)
            rows: list[dict[str, str]] = []
            for line, row in enumerate(reader, start=2):
                set_num = (row.get("set_num") or "").strip()
                name = (row.get("name") or "").strip()
                declared_count = _parse_integer(row.get("num_parts"), "num_parts", path, line)
                if not set_num or not min_parts <= declared_count <= max_parts:
                    raise RuntimeError(
                        f"Invalid set row in {path} at row {line}: expected "
                        f"{min_parts}-{max_parts} parts"
                    )
                rows.append({"set_num": set_num, "name": name, "num_parts": str(declared_count)})
            return rows
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        raise RuntimeError(f"Could not read set bucket {path}: {exc}") from exc


def _read_bucket(directory: Path, part_count: int) -> list[dict[str, str]]:
    return _read_bucket_file(
        directory,
        f"sets_{part_count}.csv",
        part_count,
        part_count,
    )


def _read_range_bucket(
    directory: Path,
    min_parts: int,
    max_parts: int,
) -> list[dict[str, str]]:
    return _read_bucket_file(
        directory,
        f"sets_{min_parts}-{max_parts}.csv",
        min_parts,
        max_parts,
    )


def _candidate_sets(
    directory: Path,
    min_parts: int,
    max_parts: int,
    available_parts: int,
) -> list[tuple[int, dict[str, str]]]:
    candidate_max = min(max_parts, available_parts, MAX_BUCKET_PARTS)
    if candidate_max < min_parts:
        return []

    candidates: list[tuple[int, dict[str, str]]] = []
    exact_max = min(candidate_max, MAX_EXACT_BUCKET_PARTS)
    for part_count in range(exact_max, min_parts - 1, -1):
        candidates.extend(
            (part_count, row)
            for row in _read_bucket(directory, part_count)
        )

    for bucket_min, bucket_max in reversed(RANGE_BUCKETS):
        selected_min = max(min_parts, bucket_min)
        selected_max = min(candidate_max, bucket_max)
        if selected_min > selected_max:
            continue
        candidates.extend(
            (int(row["num_parts"]), row)
            for row in _read_range_bucket(directory, bucket_min, bucket_max)
            if selected_min <= int(row["num_parts"]) <= selected_max
        )

    candidates.sort(key=lambda item: item[0], reverse=True)
    return candidates


def add_test_parts(inventory: Mapping[str, int]) -> dict[str, int]:
    """Return a copy with 20 additional pieces for each detected part number."""
    available = _normalise_inventory(inventory)
    return {
        part_num: quantity + TEST_PARTS_PER_TYPE
        for part_num, quantity in available.items()
    }


def recommend_sets(
    inventory: Mapping[str, int],
    max_results: int = MAX_RECOMMENDATIONS,
    min_parts: int = 1,
    max_parts: int = MAX_BUCKET_PARTS,
) -> list[dict[str, Any]]:
    """Return up to ``max_results`` complete sets within the part-count range."""
    if (
        isinstance(max_results, bool)
        or not isinstance(max_results, int)
        or max_results < 1
    ):
        raise ValueError("max_results must be a positive integer.")
    if (
        isinstance(min_parts, bool)
        or not isinstance(min_parts, int)
        or min_parts < 1
    ):
        raise ValueError("min_parts must be a positive integer.")
    if (
        isinstance(max_parts, bool)
        or not isinstance(max_parts, int)
        or max_parts < min_parts
        or max_parts > MAX_BUCKET_PARTS
    ):
        raise ValueError(
            f"max_parts must be between min_parts and {MAX_BUCKET_PARTS}."
        )

    available = _normalise_inventory(inventory)
    total_parts = sum(available.values())
    if total_parts == 0 or min(total_parts, max_parts) < min_parts:
        return []

    directory = _bucket_directory()
    _ensure_index()
    connection = sqlite3.connect(INDEX_DB)
    try:
        recommendations: list[dict[str, Any]] = []
        seen_set_nums: set[str] = set()
        for part_count, candidate in _candidate_sets(
            directory,
            min_parts,
            max_parts,
            total_parts,
        ):
            set_num = candidate["set_num"]
            if set_num in seen_set_nums:
                continue
            seen_set_nums.add(set_num)
            inventory_row = connection.execute(
                "SELECT id, version FROM inventories "
                "WHERE set_num = ? ORDER BY version DESC, id DESC LIMIT 1",
                (set_num,),
            ).fetchone()
            if inventory_row is None:
                continue
            inventory_id, version = inventory_row
            required = dict(
                connection.execute(
                    "SELECT part_num, quantity FROM part_counts WHERE inventory_id = ?",
                    (inventory_id,),
                ).fetchall()
            )
            if required and all(
                available[part_num] >= quantity
                for part_num, quantity in required.items()
            ):
                recommendations.append({
                    "set_num": set_num,
                    "name": candidate["name"],
                    "num_parts": part_count,
                    "inventory_version": version,
                    "url": f"https://rebrickable.com/sets/{set_num}/1/",
                })
                if len(recommendations) >= max_results:
                    return recommendations
        return recommendations
    except sqlite3.Error as exc:
        raise RuntimeError(f"Could not query the local Rebrickable index: {exc}") from exc
    finally:
        connection.close()
