# ADR-0004: Suite Epochs, Docker Sandboxes, and Windows Fallback

- **Status:** Accepted (2026-11-28)

## Context

Deterministic extraction tasks exhibit negligible run-to-run variance, whereas stochastic agent trajectories require multiple trials to measure `pass^k` (`all k trials succeed`) alongside `pass@1`. In addition, local developer workstations without a Docker daemon still need deterministic verification of C4 trajectory invariants.

## Decision

1. Run deterministic extraction suites at `1` epoch, judged RAG suites at `1-3` epochs depending on measured discordance, and agent suites at `5` epochs (`pass_at(1)` and `pass_k(5)` Inspect reducers).
2. Configure `suites/agent/compose.yaml` with `network_mode: none`, `read_only: true`, and memory limits for Inspect AI Docker sandboxes in CI and container-enabled hosts.
3. Expose a `local` / fixture solver fallback (`--model offline-fixture`) for fast offline CI smoke verification when Docker Engine or external API keys are absent.

## Revisit Trigger

Revisit RAG default epochs if live multi-day A/A monitoring shows single-epoch discordance exceeding 12%.
