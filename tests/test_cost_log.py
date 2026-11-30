"""Request usage survives failures; forked writers retain all records."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor

from main_scripts import cost_log, llm


def emit(path, idx):
    cost_log.append_record(Path(path), {'idx': idx})


class CostLogTests(unittest.TestCase):
    def tearDown(self):
        cost_log._directory = None

    def test_truncation_keeps_tokens_and_missing_usage_is_null(self):
        with tempfile.TemporaryDirectory() as directory:
            cost_log._directory = Path(directory)
            cost_log.begin_question(0, 'db')
            cost_log.begin_call({'send_to': 'Refiner'})
            response = SimpleNamespace(choices=[SimpleNamespace(finish_reason='length', message=SimpleNamespace(content=''))], usage=SimpleNamespace(prompt_tokens=4, completion_tokens=20))
            with patch.object(llm.openai, 'OpenAI') as client:
                client.return_value.__enter__.return_value.chat.completions.create.return_value = response
                self.assertEqual(llm.api_func('p'), ('', 4, 20))
            row = json.loads((Path(directory) / 'llm_attempts.jsonl').read_text())
            self.assertEqual(row['completion_tokens'], 20)
            self.assertEqual(row['stage'], 'Refiner')
            self.assertEqual(row['finish_reason'], 'length')
            response.usage = None
            response.choices[0].finish_reason = 'stop'
            response.choices[0].message.content = 'SELECT 1'
            with patch.object(llm.openai, 'OpenAI') as client:
                client.return_value.__enter__.return_value.chat.completions.create.return_value = response
                self.assertEqual(llm.api_func('p'), ('SELECT 1', None, None))

    def test_failed_request_accounting(self):
        with tempfile.TemporaryDirectory() as directory:
            cost_log._directory = Path(directory)
            cost_log.begin_question(1, 'db')
            cost_log.begin_call({'send_to': 'Selector'})
            def fail(**kwargs):
                raise RuntimeError('SECRET')
            with self.assertRaises(RuntimeError):
                cost_log.request(fail, model='m', messages=[])
            cost_log.request(lambda **kwargs: {}, model='m', messages=[])
            text = (Path(directory) / 'llm_attempts.jsonl').read_text()
            self.assertNotIn('SECRET', text)
            rows = list(map(json.loads, text.splitlines()))
            self.assertEqual([r['attempt'] for r in rows], [1, 2])
            self.assertEqual(rows[0]['call_id'], rows[1]['call_id'])
            self.assertIsNone(rows[0]['prompt_tokens'])

    def test_process_records_are_not_interleaved(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / 'events.jsonl')
            with ProcessPoolExecutor(max_workers=3) as pool:
                for f in [pool.submit(emit, path, i) for i in range(50)]:
                    f.result()
            rows = list(map(json.loads, Path(path).read_text().splitlines()))
            self.assertEqual({r['idx'] for r in rows}, set(range(50)))
