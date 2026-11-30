from __future__ import annotations

import tempfile
from pathlib import Path
import unittest

import run_bird_dev as runner


class SpiderExportTest(unittest.TestCase):
    def test_spider_export_preserves_order_failures_and_sql_literals(self):
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / 'unused.json'
            batch = [{'db_id': 'db'}] * 3
            records = {2: {'pred': "SELECT 'two  spaces' || ' ' || 'x'"},
                       0: {'pred': 'SELECT 1\nFROM t'},
                       1: {'pred': 'SELECT 2', 'error': 'failure'}}
            runner.export_predictions(batch, records, destination, 'spider')
            lines = (Path(tmp) / 'pred_dev.sql').read_text().splitlines()
            self.assertEqual(lines[0], 'SELECT 1 FROM t')
            self.assertEqual(lines[1], 'SELECT * FROM __mag_failed_prediction__')
            self.assertEqual(lines[2], records[2]['pred'])
            self.assertFalse(destination.exists())
