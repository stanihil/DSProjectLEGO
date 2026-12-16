from __future__ import annotations

import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from projectV1.UI.webapp.core import recommender


class InventoryValidationTests(unittest.TestCase):
    def test_normalises_part_numbers_and_rejects_invalid_quantities(self) -> None:
        self.assertEqual(
            recommender._normalise_inventory({" 3001 ": 2, "3002": 0}),
            {"3001": 2},
        )
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            recommender._normalise_inventory({"3001": -1})

    def test_boolean_is_not_a_valid_quantity(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative integer"):
            recommender._normalise_inventory({"3001": True})


class LocalRecommenderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.bucket_dir = self.data_dir / "seperate set csvs"
        self.bucket_dir.mkdir()
        self.inventories_csv = self.data_dir / "inventories.csv"
        self.inventory_parts_csv = self.data_dir / "inventory_parts.csv"
        self.index_db = self.data_dir / ".set_recommender_index.sqlite3"
        self.patcher = patch.multiple(
            recommender,
            DATA_DIR=self.data_dir,
            SEPARATED_SETS_DIR=self.bucket_dir,
            INVENTORIES_CSV=self.inventories_csv,
            INVENTORY_PARTS_CSV=self.inventory_parts_csv,
            INDEX_DB=self.index_db,
        )
        self.patcher.start()
        self._write_csv(
            self.inventories_csv,
            ["id", "version", "set_num"],
            [
                {"id": 10, "version": 1, "set_num": "COMPLETE-1"},
                {"id": 11, "version": 2, "set_num": "COMPLETE-1"},
                {"id": 20, "version": 1, "set_num": "INCOMPLETE-1"},
                {"id": 30, "version": 1, "set_num": "ONE-PART-1"},
            ],
        )
        self._write_csv(
            self.inventory_parts_csv,
            ["inventory_id", "part_num", "color_id", "quantity", "is_spare"],
            [
                {"inventory_id": 10, "part_num": "3001", "color_id": 4, "quantity": 1, "is_spare": "false"},
                {"inventory_id": 11, "part_num": "3001", "color_id": 4, "quantity": 1, "is_spare": "false"},
                {"inventory_id": 11, "part_num": "3001", "color_id": 14, "quantity": 1, "is_spare": "false"},
                {"inventory_id": 11, "part_num": "3002", "color_id": 4, "quantity": 3, "is_spare": "true"},
                {"inventory_id": 20, "part_num": "3002", "color_id": 4, "quantity": 2, "is_spare": "false"},
                {"inventory_id": 30, "part_num": "3002", "color_id": 14, "quantity": 1, "is_spare": "false"},
            ],
        )
        self._write_bucket(
            2,
            [
                {"set_num": "INCOMPLETE-1", "name": "Incomplete", "num_parts": 2},
                {"set_num": "COMPLETE-1", "name": "Complete Build", "num_parts": 2},
            ],
        )
        self._write_bucket(
            1,
            [{"set_num": "ONE-PART-1", "name": "One Part", "num_parts": 1}],
        )
        for part_count in range(3, recommender.MAX_BUCKET_PARTS + 1):
            self._write_bucket(part_count, [])

    def tearDown(self) -> None:
        self.patcher.stop()
        self.temp_dir.cleanup()

    @staticmethod
    def _write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)

    def _write_bucket(self, part_count: int, rows: list[dict]) -> None:
        self._write_csv(
            self.bucket_dir / f"sets_{part_count}.csv",
            ["set_num", "name", "year", "theme_id", "num_parts", "img_url"],
            rows,
        )

    def test_returns_largest_complete_build_using_latest_inventory_and_ignores_color(self) -> None:
        recommendation = recommender.recommend_set({"3001": 2})

        self.assertEqual(
            recommendation,
            {
                "set_num": "COMPLETE-1",
                "name": "Complete Build",
                "num_parts": 2,
                "inventory_version": 2,
                "url": "https://rebrickable.com/sets/COMPLETE-1/1/",
            },
        )
        self.assertTrue(self.index_db.is_file())

    def test_ignores_spare_parts_when_checking_availability(self) -> None:
        recommender.recommend_set({"3001": 2})
        connection = sqlite3.connect(self.index_db)
        try:
            parts = dict(
                connection.execute(
                    "SELECT part_num, quantity FROM part_counts WHERE inventory_id = 11"
                )
            )
        finally:
            connection.close()
        self.assertEqual(parts, {"3001": 2})

    def test_falls_back_to_smaller_complete_bucket(self) -> None:
        recommendation = recommender.recommend_set({"3001": 1, "3002": 1})

        self.assertEqual(recommendation["set_num"], "ONE-PART-1")

    def test_returns_none_when_no_candidate_is_buildable(self) -> None:
        self.assertIsNone(recommender.recommend_set({"9999": 2}))

    def test_does_not_read_candidate_buckets_larger_than_inventory(self) -> None:
        recommendation = recommender.recommend_set({"3002": 1})

        self.assertEqual(recommendation["set_num"], "ONE-PART-1")

    def test_cache_is_rebuilt_when_inventory_source_changes(self) -> None:
        self.assertEqual(
            recommender.recommend_set({"3001": 2})["set_num"], "COMPLETE-1"
        )
        with self.inventory_parts_csv.open("a", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow([11, "3001", 21, 1, "false"])

        recommendation = recommender.recommend_set({"3001": 2})

        self.assertIsNone(recommendation)

    def test_missing_bucket_reports_actionable_error(self) -> None:
        (self.bucket_dir / "sets_2.csv").unlink()
        with self.assertRaisesRegex(RuntimeError, "bucket is missing"):
            recommender.recommend_set({"3001": 2})


if __name__ == "__main__":
    unittest.main()
