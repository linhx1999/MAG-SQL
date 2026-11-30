"""Concurrent BIRD/Spider dev inference with ordered evaluation export."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import redirect_stderr, redirect_stdout
import fcntl
import math
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time
from main_scripts import cost_log

_MANAGER = None
_SEPARATOR = "\t----- bird -----\t"


def load_inputs(data_root: Path, dataset: str = "bird") -> list:
    """Validate local inputs and allow only inference fields into agent state."""
    with (data_root / "dev.json").open(encoding="utf-8") as stream:
        raw = json.load(stream)
    with (data_root / ("tables.json" if dataset == "spider" else "dev_tables.json")).open(encoding="utf-8") as stream:
        tables = json.load(stream)
    schemas = {item["db_id"] for item in tables}
    if not isinstance(raw, list) or not raw:
        raise ValueError("dev.json must contain a nonempty list")
    batch = []
    for idx, item in enumerate(raw):
        db_id = item["db_id"]
        if not isinstance(db_id, str) or Path(db_id).name != db_id or db_id in (".", ".."):
            raise ValueError(f"Invalid db_id at row {idx}")
        if db_id not in schemas:
            raise ValueError(f"Missing schema for {db_id}")
        db_file = data_root / ("database" if dataset == "spider" else "dev_databases") / db_id / f"{db_id}.sqlite"
        if not db_file.is_file():
            raise FileNotFoundError(db_file)
        if not isinstance(item["question"], str):
            raise ValueError(f"Invalid question at row {idx}")
        batch.append({
            "question_id": idx,
            "db_id": db_id,
            "question": item["question"],
            "evidence": item.get("evidence") or "",
        })
    return batch


def write_json(path: Path, value) -> None:
    """Replace an export atomically so readers never see truncated JSON."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def prediction_sql(record: dict) -> str:
    if record.get("error"):
        return ""
    sql = record.get("pred")
    if sql is None:
        sql = record.get("sub_sql")
    return sql.strip() if isinstance(sql, str) else ""


def export_predictions(batch: list, records: dict, destination: Path, dataset: str = "bird") -> None:
    """Keep every dataset position, including missing or failed predictions."""
    if dataset == "spider":
        lines = []
        for idx in range(len(batch)):
            sql = prediction_sql(records.get(idx, {}))
            sql = sql.replace("\r", " ").replace("\n", " ").replace("\t", " ")
            lines.append(sql or "SELECT * FROM __mag_failed_prediction__")
        destination = destination.parent / "pred_dev.sql"
        temporary = destination.with_suffix(".sql.tmp")
        temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
        temporary.replace(destination)
        return

    from main_scripts.utils import replace_multiple_spaces

    result = {}
    for idx, item in enumerate(batch):
        # Match run.py's original BIRD export postprocessing exactly.
        sql = prediction_sql(records.get(idx, {}))
        sql = sql.replace(" || ' ' || ", ", ")
        sql = replace_multiple_spaces(sql)
        result[str(idx)] = sql + _SEPARATOR + item["db_id"]
    write_json(destination, result)


def _init_worker(output_dir: str) -> None:
    from main_scripts.llm import init_log_path

    worker_dir = Path(output_dir) / "logs" / f"worker_{os.getpid()}"
    worker_dir.mkdir(parents=True, exist_ok=True)
    init_log_path(str(worker_dir / "llm.log"))


def _run_one(item: dict, output_dir: str) -> dict:
    from main_scripts.const import SYSTEM_NAME
    from main_scripts.llm import ServiceError

    idx = item["question_id"]
    message = {
        "idx": idx,
        "db_id": item["db_id"],
        "query": item["question"],
        "evidence": item["evidence"],
        "extracted_schema": {},
        "send_to": SYSTEM_NAME,
    }
    started = time.monotonic()
    cost_record = cost_log.begin_question(idx, item['db_id'])
    cost_record['status'] = 'failed'
    log = Path(output_dir) / "logs" / f"question_{idx}.log"
    with log.open("a", encoding="utf-8") as stream, redirect_stdout(stream), redirect_stderr(stream):
        try:
            _MANAGER.start(message)
            if not prediction_sql(message):
                raise ValueError("No SQL returned by MAG-SQL")
            message["status"] = "success"
            cost_record["status"] = "success"
        except ServiceError as exc:
            cost_record.update(status='infrastructure_failure', exception_class=type(exc).__name__)
            print(type(exc).__name__)
            raise
        except Exception as exc:
            print(type(exc).__name__)
            message["status"] = "failed"
            message["error"] = type(exc).__name__
            cost_record.update(status=message['status'], exception_class=type(exc).__name__)
        finally:
            message['exec_time'] = time.monotonic() - started
            message['execution_id'] = cost_record['execution_id']
            cost_record['exec_time'] = message['exec_time']
            cost_log.append_record(Path(output_dir) / 'question_costs.jsonl', cost_record)
        message.pop("db_content_dict", None)
        message.pop("send_to", None)
    return message


def load_checkpoint(output: Path, batch: list):
    """Read append-only history; legacy infrastructure errors remain pending."""
    records, summaries = {}, {}
    path = output / "output.jsonl"
    if not path.exists():
        return records, summaries
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                if not line.endswith("\n"):
                    raise ValueError("unterminated checkpoint line")
                record = json.loads(line)
                idx = record["idx"]
                if type(idx) is not int or not 0 <= idx < len(batch):
                    raise ValueError("invalid index")
                if record["db_id"] != batch[idx]["db_id"]:
                    raise ValueError("database mismatch")
                status = record.get("status")
                if status not in (None, "success", "failed", "budget_exceeded"):
                    raise ValueError("unknown status")
                if status == "success" and not prediction_sql(record):
                    raise ValueError("success without SQL")
                if status in ("failed", "budget_exceeded") and not record.get("error"):
                    raise ValueError("failure without error")
                summary = record.get("summary_str")
                if summary:
                    if not isinstance(summary, str):
                        raise ValueError("invalid summary")
                    db = record["db_id"]
                    if db in summaries and summaries[db] != summary:
                        raise ValueError("conflicting database summaries")
                    summaries[db] = summary
                if status is None and record.get("error") == "ValueError: safe_call_llm error!":
                    continue
                if not record.get("error") and not prediction_sql(record):
                    raise ValueError("record without SQL or error")
                records[idx] = record
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid checkpoint {path}:{line_no}: {exc}") from exc
    return records, summaries


def collect_predictions(batch: list, output: Path, workers: int, records=None, dataset: str = "bird") -> int:
    """Bound submissions; drain in-flight work after an infrastructure failure."""
    from main_scripts.llm import ServiceError

    records = dict(records or {})
    pending = iter(item for item in batch if item["question_id"] not in records)
    destination = output / f"{output.name}.json"
    fatal = None
    try:
        with (output / "output.jsonl").open("a", encoding="utf-8") as stream:
            with ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("fork"),
                initializer=_init_worker, initargs=(str(output),),
            ) as executor:
                futures = {}

                def fill():
                    while len(futures) < workers:
                        item = next(pending, None)
                        if item is None:
                            break
                        futures[executor.submit(_run_one, item, str(output))] = item
                fill()
                while futures:
                    done, _ = wait(futures, return_when=FIRST_COMPLETED)
                    for future in done:
                        item = futures.pop(future)
                        try:
                            record = future.result()
                        except Exception as exc:
                            fatal = fatal or ServiceError(f"Question {item['question_id']}: {exc}")
                            print(f"Service/worker failure at question {item['question_id']}: {exc}", file=sys.stderr)
                            continue
                        stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                        stream.flush()
                        os.fsync(stream.fileno())
                        records[record["idx"]] = record
                        export_predictions(batch, records, destination, dataset)
                        print(f"Completed {len(records)}/{len(batch)}", flush=True)
                    if fatal is None:
                        fill()
    finally:
        export_predictions(batch, records, destination, dataset)
    if fatal:
        raise fatal
    failures = sum(not prediction_sql(record) for record in records.values())
    print(f"All questions completed. Predictions: {destination}\nFailed questions: {failures}")
    return failures


@cost_log.log_run
def run_locked(args, batch, data_root, output) -> int:
    from main_scripts import llm

    dataset = getattr(args, "dataset", "bird")
    llm.MAX_TOKENS = args.max_tokens
    llm.REQUEST_TIMEOUT = args.request_timeout
    config_path = output / "run_config.json"
    cache = output / "cache"
    inference_input = cache / "questions.json"
    config = {
        "data_root": str(data_root), "workers": args.workers,
        "model": llm.MODEL_NAME, "max_tokens": args.max_tokens,
        "without_selector": args.without_selector, "question_count": len(batch),
        "request_timeout": args.request_timeout,
        "dataset": dataset, "temperature": getattr(llm, "TEMPERATURE", 0.1),
    }
    if config_path.exists():
        previous = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("data_root", "model", "max_tokens", "without_selector", "question_count"):
            if previous.get(key) != config[key]:
                raise ValueError(f"Cannot resume: {key} changed; use a new output directory")
        if previous.get("dataset", "bird") != dataset or previous.get("temperature", 0.1) != config["temperature"]:
            raise ValueError("Cannot resume: dataset or temperature changed; use a new output directory")
        if json.loads(inference_input.read_text(encoding="utf-8")) != batch:
            raise ValueError("Cannot resume: cached questions differ")
    elif any(path.name != ".run.lock" for path in output.iterdir()):
        raise ValueError("Existing directory has no run_config.json")
    records, summaries = load_checkpoint(output, batch)
    cache.mkdir(exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    summary_path = cache / "summaries.json"
    if summary_path.exists():
        cached = json.loads(summary_path.read_text(encoding="utf-8"))
        if not isinstance(cached, dict) or any(not isinstance(v, str) or not v for v in cached.values()):
            raise ValueError("Invalid summary cache")
        for db, value in summaries.items():
            if db in cached and cached[db] != value:
                raise ValueError(f"Conflicting summary cache for {db}")
        summaries = {**cached, **summaries}
    write_json(inference_input, batch)
    write_json(config_path, config)
    write_json(summary_path, summaries)
    export_predictions(batch, records, output / f"{output.name}.json", dataset)
    if len(records) == len(batch):
        print("All questions already completed; no model calls required.")
        return int(any(not prediction_sql(r) for r in records.values()))
    os.environ["MAG_MATCH_CACHE"] = str(cache / "match_content.json")
    os.environ["MAG_SUMMARY_CACHE"] = str(summary_path)
    from main_scripts.chat_manager import ChatManager

    global _MANAGER
    print(f"Resuming with {len(records)}/{len(batch)} completed. Preparing schemas...", flush=True)
    with (output / "logs" / "preparation.log").open("a", encoding="utf-8") as stream:
        with redirect_stdout(stream), redirect_stderr(stream):
            _MANAGER = ChatManager(
                data_path=str(data_root / ("database" if dataset == "spider" else "dev_databases")),
                tables_json_path=str(data_root / ("tables.json" if dataset == "spider" else "dev_tables.json")),
                log_path=str(output / "logs" / "preparation" / "llm.log"),
                model_name=llm.MODEL_NAME, dataset_name=dataset,
                dataset_path=str(inference_input), lazy=True,
                without_selector=args.without_selector,
            )
    _MANAGER.chat_group[0].total_content_dict.clear()
    return int(bool(collect_predictions(batch, output, args.workers, records, dataset)))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("bird", "spider"), default="bird")
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--max_tokens", type=int, default=16384)
    parser.add_argument("--request_timeout", type=float, default=120.0)
    parser.add_argument("--without_selector", action="store_true")
    parser.add_argument("--check_only", action="store_true", help="Validate inputs without API calls or writes")
    args = parser.parse_args(argv)
    if args.workers < 1 or args.max_tokens < 1 or not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("workers, max_tokens and request_timeout must be positive and finite")
    if "fork" not in multiprocessing.get_all_start_methods():
        parser.error("This runner requires a platform supporting fork (Linux)")
    data_root = args.data_root.resolve()
    output = args.output_dir.resolve()
    batch = load_inputs(data_root, args.dataset)
    print(f"Validated {len(batch)} questions; workers={args.workers}")
    if args.check_only:
        print(f"Prediction path: {output / ('pred_dev.sql' if args.dataset == 'spider' else output.name + '.json')}")
        return 0

    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("Another process is using this output directory", file=sys.stderr)
            return 2
        try:
            return run_locked(args, batch, data_root, output)
        except Exception as exc:
            print(f"Run interrupted: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 2


if __name__ == "__main__":
    sys.exit(main())
