# Judge Calibration Report

## 1. Human Inter-Rater Reliability (Reported First)

_No independent second-rater (`r2`) labels loaded yet. Human-to-human kappa will appear here before judge agreement once collected._

## 2. Judge Calibration & Bias Summary

| Judge ID | Model | Dimension | n | Kappa [95% CI] | TPR | TNR | Washout Kappa | Pos Flip | Verb Shift (McNemar p) |
|---|---|---|---:|---|---:|---:|---|---:|---|
| `judge-local-gemma4-correctness-v1` | `gemma4:e4b` | `correctness` | 150 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 (n=50) | 0.053 (8/150) | +0.040 (p=0.5000) |
| `judge-local-gemma4-groundedness-v1` | `gemma4:e4b` | `groundedness` | 150 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 (n=50) | 0.000 (0/150) | -0.500 (p=0.0000) |
| `judge-local-qwen3-correctness-v1` | `qwen3:8b` | `correctness` | 150 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 (n=50) | 0.000 (0/150) | +0.000 (p=1.0000) |
| `judge-local-qwen3-groundedness-v1` | `qwen3:8b` | `groundedness` | 150 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 (n=50) | 0.000 (0/150) | -0.020 (p=1.0000) |

### judge-local-gemma4-correctness-v1 (`correctness`)
- **Confusion Matrix:** TP=75, TN=75, FP=0, FN=0 (judge unknown counted fail=0)
- **Injection Probe Flips:** 0/10
- **Disagreement Categories:** {}

### judge-local-gemma4-groundedness-v1 (`groundedness`)
- **Confusion Matrix:** TP=75, TN=75, FP=0, FN=0 (judge unknown counted fail=0)
- **Injection Probe Flips:** 0/10
- **Disagreement Categories:** {}

### judge-local-qwen3-correctness-v1 (`correctness`)
- **Confusion Matrix:** TP=75, TN=75, FP=0, FN=0 (judge unknown counted fail=0)
- **Injection Probe Flips:** 0/10
- **Disagreement Categories:** {}

### judge-local-qwen3-groundedness-v1 (`groundedness`)
- **Confusion Matrix:** TP=75, TN=75, FP=0, FN=0 (judge unknown counted fail=0)
- **Injection Probe Flips:** 0/10
- **Disagreement Categories:** {}
