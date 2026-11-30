"""Process-safe request telemetry for the legacy LangChain/OpenAI client."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import uuid


def append_record(path: Path, record: dict) -> None:
    with path.open('a', encoding='utf-8') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.write(json.dumps(record, ensure_ascii=False) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def value(obj, key):
    return obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)


_directory = None
_session_id = None
_context = {}
_call_id = None
_attempt = 0
_stage = 'unknown'


def begin_question(idx, db_id):
    global _context
    _context = {'idx': idx, 'db_id': db_id, 'execution_id': uuid.uuid4().hex,
                'session_id': _session_id}
    return dict(_context)


def begin_call(metadata):
    global _call_id, _attempt, _stage
    _call_id, _attempt = uuid.uuid4().hex, 0
    _stage = metadata.get('send_to', metadata.get('stage', 'unknown'))


def request(create, **kwargs):
    global _attempt
    _attempt += 1
    record = dict(_context, session_id=_session_id, call_id=_call_id, attempt=_attempt,
                  stage=_stage, model=kwargs.get('model'), request_scope='sdk_invocation',
                  started_unix=time.time(), prompt_tokens=None, completion_tokens=None, reasoning_tokens=None)
    record['prompt_sha256'] = hashlib.sha256(json.dumps(kwargs.get('messages'), sort_keys=True).encode()).hexdigest()
    started = time.monotonic()
    try:
        response = create(**kwargs)
        usage = value(response, 'usage')
        choices = value(response, 'choices') or []
        record.update(status='success', response_received=True,
                      prompt_tokens=value(usage, 'prompt_tokens'), completion_tokens=value(usage, 'completion_tokens'),
                      reasoning_tokens=value(value(usage, 'completion_tokens_details'), 'reasoning_tokens'),
                      finish_reason=value(choices[0], 'finish_reason') if choices else None)
        return response
    except Exception as exc:
        record.update(status='failed', exception_class=type(exc).__name__)
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic() - started
        if _directory is not None:
            append_record(_directory / 'llm_attempts.jsonl', record)


def log_run(function):
    import functools
    @functools.wraps(function)
    def wrapped(args, batch, data_root, output):
        global _directory, _session_id, _context
        _directory, _session_id = output, uuid.uuid4().hex
        _context = {'scope': 'preparation'}
        started = time.monotonic()
        record = {'session_id': _session_id, 'started_unix': time.time(),
                  'status': 'interrupted_or_failed', 'sdk_max_retries': 0,
                  'workers': args.workers, 'request_timeout': args.request_timeout}
        source = Path(__file__).resolve().parents[1]
        record['code_sha256'] = {name: hashlib.sha256((source / name).read_bytes()).hexdigest()
                                 for name in ['run_bird_dev.py', 'main_scripts/llm.py', 'main_scripts/cost_log.py']}
        try:
            code = function(args, batch, data_root, output)
            record.update(status='completed', exit_code=code)
            return code
        finally:
            if (output / 'run_config.json').exists():
                record['config'] = json.loads((output / 'run_config.json').read_text())
                record['run_time'] = time.monotonic() - started
                record['scope'] = 'this invocation only; includes preparation and export'
                append_record(output / 'run_sessions.jsonl', record)
                tmp = output / 'run_time.json.tmp'
                tmp.write_text(json.dumps(record, ensure_ascii=False, indent=2))
                tmp.replace(output / 'run_time.json')
            _directory, _session_id, _context = None, None, {}
    return wrapped
