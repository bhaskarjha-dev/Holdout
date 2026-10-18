# ADR-0002: Paired Sign-Flip Permutation Gate, Bootstrap CIs, and Holm Control

- **Status:** Accepted (2026-10-18)

## Context

Unpaired mean comparisons conceal case-level variance and inflate false-negative rates, while naive BCa bootstrap intervals can become degenerate on sparse binary flips. Testing multiple gated metrics independently at `alpha = 0.05` inflates family-wise false alarms.

## Decision

1. Treat each evaluation case as the unit of resampling (averaging multi-epoch runs within each case and supporting `cluster` resampling when multiple items share a parent document).
2. Default the regression hypothesis test (`[gate].decision_test`) to a one-sided 5% paired sign-flip permutation test (`10,000` sign permutations or exact enumeration for `<= 12` discordant pairs) paired with case-level bootstrap 95% intervals for signed effect sizes.
3. Apply Holm-Bonferroni step-down adjustment at `family_alpha = 0.05` across at most `3` `role = "gated"` metrics; slice diagnostics use `role = "warn"`.
4. Report analytical `MDE80` at 80% power prior to or alongside deltas rather than post-hoc observed power.

## Revisit Trigger

Revisit default test choice if empirical multi-site A/A monitoring demonstrates tighter finite-sample calibration from BCa or stratified permutation blocks.
