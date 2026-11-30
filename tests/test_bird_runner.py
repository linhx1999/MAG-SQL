"""Offline regression checks; no runtime dependencies or API server required."""

import ast
import json
import importlib.util
import os
from pathlib import Path
import re
import sqlite3
import tempfile
import time
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import run_bird_dev as runner


class FakeManager:
    constructions = 0

    def __init__(self, **kwargs):
        FakeManager.constructions += 1
        questions = json.loads(Path(kwargs["dataset_path"]).read_text())
        assert all(set(q) == {"question_id", "question", "db_id", "evidence"} for q in questions)
        self.chat_group = [SimpleNamespace(total_content_dict={})]

    def start(self, message):
        assert "ground_truth" not in message and "difficulty" not in message
        time.sleep(0.08 if message["idx"] == 0 else 0.01)
        message["pid"] = os.getpid()
        if message["idx"] == 1:
            message["sub_sql"] = "SELECT 'partial result must not escape'"
            raise ValueError("synthetic failure")
        message["pred"] = f"SELECT {message['idx']}, 'two  spaces'"


def fake_init_log(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).touch()


class RunnerTests(unittest.TestCase):
    def make_inputs(self, root):
        root.mkdir()
        db = root / "dev_databases" / "sample"
        db.mkdir(parents=True)
        with sqlite3.connect(db / "sample.sqlite") as conn:
            conn.execute("CREATE TABLE example (id INTEGER)")
        (root / "dev_tables.json").write_text(json.dumps([{"db_id": "sample"}]))
        # Nonsequential source IDs must not reorder the evaluator rows.
        (root / "dev.json").write_text(json.dumps([
            {"db_id": "sample", "question_id": 80 - i, "question": f"Q{i}",
             "SQL": "offline gold", "difficulty": "offline label"}
            for i in range(5)
        ]))

    def test_check_only_and_sanitized_input(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            self.make_inputs(root)
            output = Path(temp) / "result"
            self.assertEqual(runner.main([
                "--data_root", str(root), "--output_dir", str(output), "--check_only"
            ]), 0)
            self.assertFalse(output.exists())
            batch = runner.load_inputs(root)
            self.assertEqual([q["question_id"] for q in batch], list(range(5)))
            self.assertNotIn("SQL", batch[0])
            self.assertNotIn("difficulty", batch[0])

    def test_missing_database_fails_before_inference(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            self.make_inputs(root)
            (root / "dev_databases/sample/sample.sqlite").unlink()
            with self.assertRaises(FileNotFoundError):
                runner.load_inputs(root)

    def test_parallel_pipeline_order_failures_and_logs(self):
        import main_scripts

        fake_llm = ModuleType("main_scripts.llm")
        fake_llm.MODEL_NAME = "offline-test"
        from main_scripts.llm import ServiceError
        fake_llm.ServiceError = ServiceError
        fake_llm.init_log_path = fake_init_log
        fake_chat = ModuleType("main_scripts.chat_manager")
        fake_chat.ChatManager = FakeManager
        FakeManager.constructions = 0
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ):
            root = Path(temp) / "data"
            self.make_inputs(root)
            output = Path(temp) / "run"
            with patch.dict("sys.modules", {
                "main_scripts.llm": fake_llm, "main_scripts.chat_manager": fake_chat,
            }), patch.object(main_scripts, "llm", fake_llm, create=True):
                result = runner.main([
                    "--data_root", str(root), "--output_dir", str(output), "--workers", "2"
                ])
                self.assertEqual(result, 1)
                self.assertEqual(FakeManager.constructions, 1)
                self.assertEqual(runner.main(["--data_root", str(root), "--output_dir", str(output)]), 1)
                self.assertEqual(FakeManager.constructions, 1)
            predictions = json.loads((output / "run.json").read_text())
            self.assertEqual(list(predictions), [str(i) for i in range(5)])
            self.assertEqual(predictions["1"], runner._SEPARATOR + "sample")
            self.assertEqual(predictions["0"], "SELECT 0, 'two spaces'" + runner._SEPARATOR + "sample")
            records = [json.loads(line) for line in (output / "output.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 5)
            self.assertEqual(len({record["pid"] for record in records}), 2)
            self.assertNotEqual(records[0]["idx"], 0)
            self.assertEqual(len(list((output / "logs").glob("worker_*/llm.log"))), 2)
            self.assertEqual(len(list((output / "logs").glob("question_*.log"))), 5)

    def test_export_matches_original_run_postprocessing(self):
        from main_scripts.utils import replace_multiple_spaces

        source = Path(__file__).resolve().parents[1] / "run.py"
        tree = ast.parse(source.read_text())
        loop = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name) and node.target.id == "o"
            and any(isinstance(child, ast.Name) and child.id == "pred_sql"
                    for child in ast.walk(node))
        )
        # Execute the original prediction selection, concat replacement, and
        # whitespace normalization, independent of the new runner implementation.
        legacy_code = compile(
            ast.Module(body=loop.body[:3], type_ignores=[]), str(source), "exec"
        )
        records = [
            {"pred": "  SELECT first_name || ' ' || last_name FROM people  "},
            {"pred": "SELECT 'two  spaces'\nFROM people\tWHERE id = 1"},
            {"pred": None, "sub_sql": " SELECT a || ' ' || b || ' ' || c FROM t "},
            {"pred": "SELECT a||' '||b FROM t"},
        ]
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "predictions.json"
            runner.export_predictions(
                [{"db_id": "sample"}] * len(records), dict(enumerate(records)), path
            )
            exported = json.loads(path.read_text())
            for idx, record in enumerate(records):
                namespace = {"o": record, "replace_multiple_spaces": replace_multiple_spaces}
                exec(legacy_code, namespace)
                self.assertEqual(
                    exported[str(idx)], namespace["pred_sql"] + runner._SEPARATOR + "sample"
                )

    def test_export_missing_rows_and_sage_loader(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "result.json"
            batch = [{"db_id": "sample"}] * 3
            runner.export_predictions(batch, {2: {"sub_sql": "SELECT 2"}}, path)
            values = list(json.loads(path.read_text()).values())
            self.assertEqual(values, [runner._SEPARATOR + "sample"] * 2 + ["SELECT 2" + runner._SEPARATOR + "sample"])
            source = Path(__file__).resolve().parents[2] / "SAGE-SQL/evaluation/evaluation_utils.py"
            if not source.exists():
                self.skipTest("Sibling SAGE-SQL checkout not present")
            # Execute the actual evaluator loader without importing its unrelated dependencies.
            tree = ast.parse(source.read_text())
            function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "package_sqls")
            namespace = {"json": json, "re": re}
            exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
            with path.open() as stream, patch("builtins.open", return_value=stream):
                sqls, _ = namespace["package_sqls"](str(path), "unused/", "pred")
            self.assertEqual(sqls, ["", "", "SELECT 2"])

    def test_model_configuration_reaches_client_and_closes_it(self):
        calls = {}

        class FakeClient:
            def __init__(self, **kwargs):
                calls["client"] = kwargs
                self.chat = SimpleNamespace(completions=self)

            def __enter__(self):
                return self

            def __exit__(self, *args):
                calls["closed"] = True

            def create(self, **kwargs):
                calls["request"] = kwargs
                return SimpleNamespace(
                    choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(content=" SELECT 1 "))],
                    usage=None,
                )

        path = Path(__file__).resolve().parents[1] / "main_scripts/llm.py"
        spec = importlib.util.spec_from_file_location("offline_llm", path)
        module = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", {"openai": SimpleNamespace(OpenAI=FakeClient)}), patch.dict(
            os.environ, {"MODEL_NAME": "fake-model", "MAX_TOKENS": "1234",
                         "OPENAI_API_BASE": "http://localhost:1234/v1", "OPENAI_API_KEY": "EMPTY"}
        ):
            spec.loader.exec_module(module)
            self.assertEqual(module.api_func("test"), ("SELECT 1", None, None))
        self.assertEqual(calls["request"]["model"], "fake-model")
        self.assertEqual(calls["request"]["max_tokens"], 1234)
        self.assertEqual(calls["client"]["base_url"], "http://localhost:1234/v1")
        self.assertEqual(calls["client"]["timeout"], 120.0)
        self.assertEqual(calls["client"]["max_retries"], 0)
        self.assertTrue(calls["closed"])

    def test_refiner_cannot_write_shared_database(self):
        source = Path(__file__).resolve().parents[1] / "main_scripts/MAG.py"
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Refiner")
        method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "run_sql")
        namespace = {"sqlite3": sqlite3}
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), namespace)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "data"
            self.make_inputs(root)
            refiner = SimpleNamespace(data_path=str(root / "dev_databases"))
            execute = namespace["run_sql"]
            self.assertEqual(execute(refiner, "SELECT 1", "sample"), [(1,)])
            with self.assertRaises(sqlite3.OperationalError):
                execute(refiner, "DROP TABLE example", "sample")


if __name__ == "__main__":
    unittest.main()
