"""Offline failure policy and checkpoint regression tests."""
import fcntl
import json
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import httpx
import openai

import run_bird_dev as runner
from main_scripts import llm
import test_bird_runner as fixtures


class InterruptManager:
    def start(self, message):
        if message['idx'] == 0:
            time.sleep(0.02)
            raise llm.ServiceError('synthetic timeout')
        time.sleep(0.10)
        message['pred'] = 'SELECT 1'


class FailurePolicyTests(unittest.TestCase):
    def test_truncated_text_reaches_caller_on_first_attempt(self):
        for content in ('', ' SELECT '):
            response = SimpleNamespace(usage=None, choices=[SimpleNamespace(
                finish_reason='length', message=SimpleNamespace(content=content))])
            with patch.object(llm.openai, 'OpenAI') as client, patch.object(llm, 'log_path', None):
                create = client.return_value.__enter__.return_value.chat.completions.create
                create.return_value = response
                self.assertEqual(llm.safe_call_llm('prompt'), content.strip())
                create.assert_called_once()

    def test_service_retry_policy(self):
        request = httpx.Request('POST', 'http://localhost/v1')
        errors = [(openai.APITimeoutError(request=request), 5),
                  (openai.APIConnectionError(request=request), 5)]
        for status, count in ((429, 5), (500, 5), (401, 1), (400, 1)):
            response = httpx.Response(status, request=request)
            errors.append((openai.APIStatusError('synthetic', response=response, body=None), count))
        for error, count in errors:
            with self.subTest(error=type(error), count=count), patch.object(llm, 'api_func', side_effect=error) as api, patch.object(llm.time, 'sleep'), patch.object(llm, 'log_path', None):
                with self.assertRaises(llm.ServiceError):
                    llm.safe_call_llm('prompt')
                self.assertEqual(api.call_count, count)

    def test_empty_response_remains_question_failure(self):
        with patch.object(llm, 'api_func', side_effect=ValueError('Model returned empty content')) as api, patch.object(llm.time, 'sleep'), patch.object(llm, 'log_path', None):
            with self.assertRaisesRegex(ValueError, 'safe_call_llm'):
                llm.safe_call_llm('prompt')
            self.assertEqual(api.call_count, 5)

    def test_service_drain(self):
        batch = [{'question_id': i, 'db_id': 'sample', 'question': 'q', 'evidence': ''} for i in range(5)]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            (output / 'logs').mkdir()
            with patch.object(runner, '_MANAGER', InterruptManager()):
                with self.assertRaises(llm.ServiceError):
                    runner.collect_predictions(batch, output, 2)
            rows = [json.loads(line) for line in (output / 'output.jsonl').read_text().splitlines()]
            self.assertEqual([r['idx'] for r in rows], [1])
            self.assertFalse((output / 'logs/question_2.log').exists())
            self.assertEqual(len(json.loads((output / (output.name + '.json')).read_text())), 5)


class ResumeTests(unittest.TestCase):
    def test_legacy_duplicates_and_validation(self):
        batch = [{'db_id': 'sample'}] * 3
        legacy = {'idx': 0, 'db_id': 'sample', 'error': 'ValueError: safe_call_llm error!', 'summary_str': 'summary'}
        success = {'idx': 0, 'db_id': 'sample', 'pred': 'SELECT 1', 'summary_str': 'summary'}
        budget = {'idx': 1, 'db_id': 'sample', 'status': 'budget_exceeded', 'error': 'length'}
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            path = output / 'output.jsonl'
            def save(rows):
                path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
            normal_failure = {**legacy, "status": "failed"}
            save([normal_failure])
            self.assertEqual(set(runner.load_checkpoint(output, batch)[0]), {0})
            save([legacy, budget])
            records, summaries = runner.load_checkpoint(output, batch)
            self.assertEqual(set(records), {1})
            self.assertEqual(summaries, {'sample': 'summary'})
            save([legacy, success, budget, legacy])
            records, _ = runner.load_checkpoint(output, batch)
            self.assertEqual(set(records), {0, 1})
            for invalid in ({**success, 'idx': 9}, {**success, 'db_id': 'wrong'}, {**success, 'summary_str': 'different'}):
                save([success, invalid])
                with self.assertRaises(ValueError):
                    runner.load_checkpoint(output, batch)
            path.write_text('{"idx":')
            with self.assertRaises(ValueError):
                runner.load_checkpoint(output, batch)

    def test_legacy_resume_config_lock_and_complete_no_calls(self):
        with tempfile.TemporaryDirectory() as temp:
            root, output = Path(temp) / 'data', Path(temp) / 'run'
            fixtures.RunnerTests().make_inputs(root)
            output.mkdir()
            (output / 'cache').mkdir()
            batch = runner.load_inputs(root)
            runner.write_json(output / 'cache/questions.json', batch)
            runner.write_json(output / 'run_config.json', {
                'data_root': str(root), 'model': llm.MODEL_NAME, 'workers': 8,
                'max_tokens': 16384, 'without_selector': False, 'question_count': 5,
                'input_fingerprint': 'obsolete-hash-must-be-ignored'})
            rows = [{'idx': i, 'db_id': 'sample', 'pred': 'SELECT 1', 'summary_str': 'original'} for i in range(5)]
            rows[0]['error'] = 'ValueError: safe_call_llm error!'
            (output / 'output.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
            args = ['--data_root', str(root), '--output_dir', str(output), '--workers', '1', '--request_timeout', '240']
            # Avoid loading production schema dependencies; no API calls are made.
            from types import ModuleType
            fake_chat = ModuleType('main_scripts.chat_manager')
            fake_chat.ChatManager = fixtures.FakeManager
            fixtures.FakeManager.constructions = 0
            with patch.dict('sys.modules', {'main_scripts.chat_manager': fake_chat}):
                self.assertEqual(runner.main(args), 0)
                self.assertEqual(fixtures.FakeManager.constructions, 1)
                self.assertEqual(runner.main(args), 0)
                self.assertEqual(fixtures.FakeManager.constructions, 1)
            history = (output / 'output.jsonl').read_text().splitlines()
            self.assertEqual(len(history), 6)
            self.assertEqual(json.loads(history[-1])['idx'], 0)
            self.assertEqual(json.loads((output / 'cache/summaries.json').read_text()), {'sample': 'original'})
            self.assertEqual(runner.main(args + ['--max_tokens', '100']), 2)
            with (output / '.run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.assertEqual(runner.main(args), 2)
            (root / 'dev_tables.json').write_text('[{"db_id":"sample", "changed":true}]')
            self.assertEqual(runner.main(args), 0)
            data = json.loads((root / 'dev.json').read_text())
            data[0]['question'] = 'changed question'
            (root / 'dev.json').write_text(json.dumps(data))
            self.assertEqual(runner.main(args), 2)

    def test_summary_cache_skips_model_and_persists_missing(self):
        import ast
        source = Path('main_scripts/MAG.py').read_text()
        cls = next(n for n in ast.parse(source).body if isinstance(n, ast.ClassDef) and n.name == 'Soft_Schema_linker')
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == '_get_summary')
        import os
        namespace = {'os': os, 'json': json, 'load_json_file': lambda p: json.loads(Path(p).read_text()),
                     'parse_json': json.loads, 'summarizer_template': '{db_id} {desc_str}'}
        from unittest.mock import Mock
        api = Mock(return_value='{"table":"new summary"}')
        namespace['LLM_API_FUC'] = api
        exec(compile(ast.Module(body=[method], type_ignores=[]), 'summary', 'exec'), namespace)
        with tempfile.TemporaryDirectory() as temp:
            data, cache = Path(temp) / 'questions.json', Path(temp) / 'summaries.json'
            data.write_text('[{"db_id":"a"},{"db_id":"b"}]')
            cache.write_text('{"a":"original"}')
            fake = SimpleNamespace(dataset_path=str(data), _get_db_desc_str=lambda **kw: ('schema', '', '', {}, '', ''))
            with patch.dict(os.environ, {'MAG_SUMMARY_CACHE': str(cache)}):
                result = namespace['_get_summary'](fake)
                self.assertEqual(api.call_count, 1)
                self.assertEqual(result['a'], 'original')
                self.assertEqual(json.loads(cache.read_text()), result)
                namespace['_get_summary'](fake)
                self.assertEqual(api.call_count, 1)


if __name__ == '__main__':
    unittest.main()
