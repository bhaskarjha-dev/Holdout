# Engineering Process

## Development Workflow

1. **Specification & Contracts First:** Every public interface (`C2` datasets/results/gates, `C5` model aliases & `prices.yaml`, `C6` OTel attributes, `C8` evidence report) is pinned as strict Pydantic v2 models and Draft 2020-12 JSON Schemas under `contracts/` before downstream modules consume it.
2. **Test-First Verification:** Core parsers, normalisers, statistical tests, and gate verdicts ship with known-answer unit tests, `scipy`/`statsmodels` parity checks, Hypothesis property tests, and >= 30 meta-evaluation gate cases executed on every `make check`.
3. **Architecture Decision Records (`docs/adr/`):** Significant technical choices (statistical test selection, custom SDK router over official SDKs, pinned OTel GenAI module, epochs per suite) record explicit context, decision, and revisit triggers.
4. **Error Analysis & Grader Audits:** Failure taxonomies derive from coded execution traces (`taxonomy/codebook.md` + `taxonomy/codes.jsonl`) seeding golden cases via `metadata.source = "trace:<id>"`, while every grader defect is documented with a regression test in `docs/grader-bugs.md`.

## Unaided Core Modules & Verification Walkthrough

Two foundational modules are structured for independent manual authorship and line-by-line review without AI assistance prior to production release:

- **Deterministic Regulatory Grader:** `src/holdout/normalizers/rbi_sebi.py` and `src/holdout/scorers/deterministic.py`
- **Paired Bootstrap Engine:** `src/holdout/stats/bootstrap.py`

Both modules expose narrow, pure-Python/NumPy interfaces verified independently by:

```bash
uv run pytest tests/test_stats_parity.py tests/test_normalizers_and_scorers.py
```

## Standard Commands

- `make check`: formatting (`ruff`), strict static types (`pyrefly`), Actions audit (`zizmor`), secret/hygiene scan, and full offline test suite
- `make demo`: offline replay of `pass`, `block`, `incomparable`, `holdout online`, and `promptfoo` export
- `make power`: 10,000-trial Monte Carlo power and whole-gate false-alarm simulation
- `make evidence`: regenerate `evidence.json` and update `README.md` from committed `results/`
