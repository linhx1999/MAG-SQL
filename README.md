
## 📖 Introduction

Thank you for your interest in our work: MAG-SQL: Multi-Agent Generative Approach with Soft Schema Linking and Iterative Sub-SQL Refinement for Text-to-SQL

You can find our paper [[here]](https://arxiv.org/abs/2408.07930). In this paper, we propose MAG-SQL, a multi-agent generative approach with soft schema linking and iterative Sub-SQL refinement. In our framework, an entity-based method with tables' summary is used to select the columns in database, and a novel targets-conditions decomposition method is introduced to decompose those complex questions. Additionally, we build a iterative generating module which includes a Sub-SQL Generator and Sub-SQL Refiner, introducing external oversight for each step of generation. The workflow is shown below: 

<img src="./assets/Workflow.png" align="middle" width="95%">

## 🌍 Environment

1. Config your local environment.

```bash
conda create -n magsql python=3.9 -y
conda activate magsql
cd MAG-SQL
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt')"
```

The runtime uses the OpenAI 1.x client with an OpenAI-compatible endpoint.
Configure `OPENAI_API_BASE`, `OPENAI_API_KEY`, and `MODEL_NAME` through environment
variables. `requirements.txt` constrains HTTPX to a version compatible with the
pinned OpenAI client.


## 📜 Data Preparation
The main dataset we used is BIRD(https://bird-bench.github.io/). 
The legacy runner expects **data/bird/dev**. The concurrent runner below uses
the sibling SAGE-SQL dataset configured in `run_bird_dev.sh`; edit `DATA_ROOT`
or pass `--data_root` to use another dataset.


## 🚀 Run BIRD dev with concurrent workers

```bash
# Validate data paths without importing model dependencies, making API calls,
# or creating output files.
bash run_bird_dev.sh --check_only

# After installing requirements.txt, run the full dev set.
bash run_bird_dev.sh
```

The wrapper works from any directory. Edit its explicit configuration block for
endpoint, model, token budget, worker count, request timeout, and output directory.
The request timeout defaults to 120 seconds and can be overridden with
`--request_timeout 240`; it is separate from SQL execution timeouts.
It uses `../SAGE-SQL/datasets/bird/dev` directly; no dataset copy is required.
That directory must contain `dev.json`, `dev_tables.json`, and
`dev_databases/<db_id>/<db_id>.sqlite` (plus the original database descriptions
when available).

Edit the configuration block in `run_bird_dev.sh` to select the endpoint, model,
token budget, dataset, run name, worker count, and Python executable. These
assignments are explicit and do not fall back to inherited environment values.
The `EMPTY` API key is for the local endpoint; keep real credentials out of the
script. Runner command-line options can override the corresponding arguments:

```bash
bash run_bird_dev.sh --workers 8 --max_tokens 16384 \
    --output_dir outputs/magsql_bird_dev_custom_run_2

bash run_bird_dev.sh --data_root /path/to/bird/dev \
    --output_dir /path/to/outputs/my_run --workers 4 --max_tokens 16384
```

`PYTHON` in the script selects the Python executable. `--without_selector` retains the existing
selector ablation. Run `bash run_bird_dev.sh --help` for all runner options.
Relative paths are resolved from the MAG-SQL project directory.

This entry point requires Linux/a platform with Python's `fork` start method.
It prepares value matches and LLM table summaries once in the parent process,
then processes questions concurrently in isolated worker processes. Preparation
is sequential and may take time before question progress appears. Each worker
has independent model logs and token counters; no counter aggregates the whole
run. Model-generated SQL is executed against read-only benchmark connections.
Gold SQL and difficulty labels are excluded from the new inference entry point.

The default output is:

```text
outputs/magsql_bird_dev_Ministral-3-14B-Reasoning-2512_run_1/
  magsql_bird_dev_Ministral-3-14B-Reasoning-2512_run_1.json
  output.jsonl
  run_config.json
  cache/
  logs/
```

The prediction filename always equals the output directory name plus `.json`,
including when `OUTPUT_DIR` is overridden. The JSON object contains one entry
per input row in the original `dev.json` order, with values of the form
`SQL\t----- bird -----\tdb_id`. Failed or missing predictions retain their row
with empty SQL. Successful predictions retain the original `run.py` export
postprocessing: replace ` || ' ' || ` with `, ` and collapse whitespace using
`replace_multiple_spaces`. This can change SQL semantics, but is preserved for
consistency with the original runner. Raw agent SQL remains in `output.jsonl`.
The parent atomically refreshes this file after each result;
`output.jsonl` records completion order and errors. A run with failed questions
returns a nonzero exit status. Check the logs before evaluating partial results.

Existing output directories resume automatically. Re-run the same command, optionally
adjusting `--workers` or `--request_timeout`. The model, token budget, Selector
setting, data root, and cached questions must match. File fingerprints are not
computed or checked; legacy fingerprint fields are ignored and omitted when the
configuration is next saved. Database/schema file changes are not detected by
resume validation. A directory lock prevents simultaneous writers. Malformed
checkpoints or inconsistent configuration fail before model calls.

Failure handling:

- When `finish_reason=length`, the agent receives the returned text with leading
  and trailing whitespace removed. The request log records the finish reason.
- API timeout, connection errors, HTTP 429 and 5xx get at most five attempts,
  with ten seconds between attempts. Authentication and invalid API requests fail
  immediately. Exhausted service errors stop new submissions; already submitted
  questions finish and their normal results are saved. The service-failed question
  is logged but never appended to `output.jsonl`, so resume retries it.
- Other generation/parse failures retain normal failed-question behavior. Empty
  model content without `finish_reason=length` retains the existing five attempts.
- Preparation failures abort without marking any question as failed.

New completed records have status `success` or `failed`. Resume also recognizes
historical `budget_exceeded` records as completed failures.
History remains append-only; later completed records take precedence. Legacy
`ValueError: safe_call_llm error!` records without a status are retried, preserving
original entries. New ordinary failures with that same text remain terminal.
The prediction export still includes empty placeholders for pending questions;
do not treat a partial export as a completed evaluation.

Exit status is 0 for all-success completion, 1 for completion containing question
failures, and 2 for service interruption or checkpoint/configuration errors.
A fully completed checkpoint requires no model calls.

Table summaries are cached in `cache/summaries.json`; legacy summaries are restored
from `summary_str` in existing records, generating only missing summaries. Conflicting
summaries fail validation. Preparation logs are appended under `logs/preparation.log`
and `logs/preparation/`; question logs are also appended on retries. Keep the entire
output directory for resume, including `run_config.json`, `output.jsonl`, and `cache/`.

The original `run.py` and `run.sh` remain legacy entry points and do not provide
this concurrent export workflow.

## 📑 Evaluate with SAGE-SQL

In `SAGE-SQL/eval_bird_dev.sh`, set `predicted_sql_path` to the absolute path of
the generated prediction JSON, for example:

```bash
predicted_sql_path='/path/to/MAG-SQL/outputs/magsql_bird_dev_Ministral-3-14B-Reasoning-2512_run_1/magsql_bird_dev_Ministral-3-14B-Reasoning-2512_run_1.json'
```

Then run the evaluator from the SAGE-SQL directory, using its evaluation
environment:

```bash
cd ../SAGE-SQL
mkdir -p eval_result
bash eval_bird_dev.sh
```

The existing `dev.jsonl`, `dev.sql`, and `dev_databases/` paths in that script
can be used unchanged when running against the default shared dataset. If
`DATA_ROOT` is changed, the evaluator's gold files and databases must describe
the same dataset in the same order. No prediction conversion is needed.

The project's original `evaluation_bird_ex_ves.sh` is also retained for its
legacy workflow.

## Offline validation

```bash
python -m unittest discover -s tests -v
python -m compileall -q run_bird_dev.py main_scripts tests
bash -n run_bird_dev.sh
bash run_bird_dev.sh --check_only
git diff --check
```

Tests use a fake manager with real worker processes, verify ordered exports,
failed-row placeholders, input sanitization, and read-only SQL execution. When
SAGE-SQL is present alongside this checkout, they also execute its actual
prediction loader. They do not invoke a model or measure SQL accuracy.

## 🎈 Useful Resources

Our project is built based on MAC-SQL: [[Repo]](https://github.com/wbbeyourself/MAC-SQL)

## 📰 Citation 
If you find our work is helpful, please cite as:
```text
@article{xie2024mag,
  title={MAG-SQL: Multi-Agent Generative Approach with Soft Schema Linking and Iterative Sub-SQL Refinement for Text-to-SQL},
  author={Xie, Wenxuan and Wu, Gaochen and Zhou, Bowen},
  journal={arXiv preprint arXiv:2408.07930},
  year={2024}
}
```
## Generation cost telemetry

The BIRD launcher now uses `RUN_ID=cost_run_1` in its output name. Select the
model and endpoint explicitly before running. A fresh output directory is needed
for complete cost coverage: resuming skips old completed questions and cannot
reconstruct their historical usage.

New files in the run directory:

- `llm_attempts.jsonl`: process-locked request records, including retries,
  failures and truncated responses. Records contain stage, model, question ID
  (when applicable), session/execution IDs, call ID, attempt, prompt hash,
  latency, finish reason and input/output/reasoning tokens. Preparation calls
  have `scope=preparation` and must not be dropped simply for lacking a question
  ID. Include their cost once when computing whole-run cost per question.
- `question_costs.jsonl`: elapsed time and outcome for every finished worker
  execution, including service failures that remain pending for resume.
  `output.jsonl` also adds `exec_time` and `execution_id`.
- `run_sessions.jsonl`: invocation configuration, code hashes, status and wall
  time. `run_time.json` contains only the latest invocation. Existing
  `run_config.json` retains its resume checks.

The existing SDK `max_retries=0`, outer retry rules, token limits, prompts and
summary caching remain unchanged. A successful request means a response was
received, not correct SQL. Missing usage is now null rather than zero; legacy
cumulative counters sum known usage only. Reasoning tokens must not be blindly
added to completion tokens. API exception text is replaced with the exception
class to avoid logging provider-echoed credentials.

Workers inherit the session context through the existing Linux fork executor.
Question duration includes agent execution and retry waiting, excludes queueing
and shared preparation; invocation duration includes preparation and export.
Neither measures GPU time. Keep all request records across resumes, including
executions without a final checkpoint. Cached summary reuse can lower later
invocation cost and must be documented in comparisons. Abrupt process termination
may leave a partial final log line or no finalized session record; audit these
before aggregating. Existing saved results are not retroactively instrumented.

### Spider dev

`bash run_spider_dev.sh --check_only` validates the local Spider dev layout
without model calls or output writes. `bash run_spider_dev.sh` runs inference
using the concurrent runner with `--dataset spider`. Configure model, endpoint,
temperature (default 0), output budget, worker count and run ID at the top.
Data defaults to `../SAGE-SQL/datasets/spider`. Each output directory contains
`pred_dev.sql` in dataset order, checkpoints and the same cost logs as BIRD.
Failed/missing predictions use a nonempty invalid SQL placeholder. Gold SQL
and difficulty labels are excluded from agent inputs. Re-running the same
configuration resumes existing checkpoints; use a new run ID for independent
repeats or changed temperature. No automatic evaluation is performed.
The BIRD dev launcher defaults to temperature 0. Override it with
`TEMPERATURE=0.2 bash run_bird_dev.sh`.
