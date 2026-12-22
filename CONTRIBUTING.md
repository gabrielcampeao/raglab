# Contributing

Contributions that sharpen retrieval accuracy, expand benchmark coverage, or clarify mathematical explanations are welcome.

## Environment setup

```bash
python -m venv .venv
pip install -e ".[dev]"
git config core.hooksPath .githooks
git config commit.template .gitmessage
```

Activate the virtual environment before running `pip`. The two `git config` commands enable the local commit message validator and commit template.

## Verification gate before opening a pull request

```bash
ruff format --check .
ruff check .
mypy --strict src/raglab
pytest --cov
python scripts/generate_charts.py
```

Continuous integration runs the same checks on every push and pull request: `ruff`, `mypy --strict`, a focused security suite, the full `pytest` suite on Python 3.10, 3.11, 3.12, and 3.13, and an integration job that runs the vector store adapters against live Qdrant, PostgreSQL with pgvector, and Chroma.

### Live backend tests

The tests in `tests/integration` skip unless their backend is configured. Start the stack in `deploy/compose.yaml`, then run:

```bash
pip install -e ".[dev,postgres,chroma]"
RAGLAB_QDRANT_URL=http://localhost:6333 \
RAGLAB_PG_DSN=postgresql://raglab:raglab_local_password@localhost:5432/raglab \
RAGLAB_CHROMA=1 \
pytest tests/integration -rs
```

Set `RAGLAB_REQUIRE_LIVE=1` to turn a missing backend into a failure instead of a skip, as CI does. Real model tests for the sentence-transformers and LettuceDetect adapters run with `RAGLAB_MODEL_TESTS=1`.

### Retrieval benchmarks

`scripts/benchmark_beir.py` measures the retrievers on public BEIR datasets. Rerun it when a change touches ranking and update `docs/benchmarks/` with the new numbers:

```bash
python scripts/benchmark_beir.py --dataset scifact --neural --json docs/benchmarks/beir_scifact.json
```

### Grounding benchmark

`scripts/benchmark_ragtruth.py` measures `verify_answer` on answers labeled by people. Tune on the train split and run the test split once, with the final code:

```bash
python scripts/benchmark_ragtruth.py --split train
python scripts/benchmark_ragtruth.py --neural --json docs/benchmarks/ragtruth_qa.json
```

## Engineering conventions

* **Docstrings on the public API, no comments anywhere:** Every module and every public class, function and method that users call gets a Google style docstring, and everything exported from `raglab` or `raglab.integrations` must have one. Private helpers carry no docstring and no code carries comments. Express intent through module boundaries, small functions, and explicit type annotations. `tests/test_code_style.py` enforces all three rules.
* **Zero runtime dependencies:** Keep `dependencies = []` in `pyproject.toml`. External model integrations belong behind optional adapters using the standard library or user supplied callables.
* **Test driven changes:** Every new feature or bug fix starts with a failing test in `tests/`. If benchmark numbers change, rerun `python scripts/generate_charts.py` so `benchmark_results.json` and `docs/assets/*.svg` stay synchronized.

## Commit message standard

Commits follow [Conventional Commits](https://www.conventionalcommits.org/):

```text
type(scope): concise lowercase summary
```

Allowed types: `build`, `chore`, `ci`, `docs`, `feat`, `fix`, `perf`, `refactor`, `revert`, `style`, `test`.

`.githooks/commit-msg` enforces four rules on every commit:

* Subject length of at most 72 characters with no trailing period.
* Lowercase type, optional lowercase alphanumeric scope, and summary starting with a lowercase letter or digit.
* No hyphens, en dashes, or em dashes in the subject line.
* A blank line separating the subject from an optional body explaining why the change was made.
