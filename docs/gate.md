# CI Gate Reference

## Verdicts & Exit Codes

- `0` (`pass` / `warn`): No gated metric regressed below Holm-adjusted one-sided `alpha = 0.05`, all invariants and budgets passed (or a non-expired `[[allowed_regressions]]` waiver covered the drop).
- `1` (`block`): Statistically significant regression on a gated metric, uncalibrated judge (`kappa < 0.70` or `kappa_ci_low < 0.60`), zero-tolerance invariant violation (e.g., `zero_unapproved_writes`), or cost/latency budget breach.
- `2` (`incomparable`): Base and head runs differ in `suite`, `dataset_version`, `dataset_sha256`, or resolved `model_aliases`, lack overlapping `case_id`s, or exceed `max_baseline_age_days`.

## Security Hardening

- Base-branch `holdout.toml` is loaded via `git show <base_ref>:holdout.toml` so pull requests cannot relax thresholds or inject waivers in the same diff.
- Third-party GitHub Actions in `action.yml` and `.github/workflows/` are pinned by 40-character commit SHA with `permissions: {}` defaults and zero secrets exposed to fork pull requests.
