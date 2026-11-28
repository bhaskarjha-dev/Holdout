# Statistical Power & MDE Study

- **Noise Profile:** `judge-local-gemma4:correctness` (TPR=1.00, TNR=1.00, epoch flip=0.08, Holm metrics=1)
- **Headline Cell (n=300, epochs=3, drop=5.0 pts, trials=10000):**
  - **Detection Power:** 97.34% [95% Wilson CI: 97.01%, 97.64%]
  - **Whole-Gate A/A False Alarms:** 4.18% [95% Wilson CI: 3.81%, 4.59%]
  - **Analytical MDE80:** 2.69 pts

## MDE & Power Sweep Table

| Suite Size (n) | Epochs | Power (%) | A/A False Alarms (%) | MDE80 (pts) |
|---:|---:|---:|---:|---:|
| 40 | 1 | 9.0% | 1.30% | 12.40 |
| 40 | 3 | 25.5% | 2.75% | 7.13 |
| 100 | 1 | 29.4% | 2.60% | 7.96 |
| 100 | 3 | 58.9% | 3.20% | 4.60 |
| 200 | 1 | 52.4% | 3.70% | 5.68 |
| 200 | 3 | 88.8% | 4.00% | 3.27 |
| 300 | 1 | 69.8% | 3.95% | 4.64 |
| 300 | 3 | 97.5% | 3.15% | 2.68 |

## Real-Mutant Gate Validation

| Mutant | Suite | Base | Head | Delta (pts) | p-value | Decision |
|---|---|---:|---:|---:|---:|---|
| `extraction_inr_scale_bug` | `extraction` | 1.000 | 0.700 | -30.00 | 0.0002 | `block` (exit 1) |
| `rag_top1_truncation` | `rag` | 1.000 | 0.700 | -30.00 | 0.0002 | `block` (exit 1) |
| `agent_unapproved_write_bypass` | `agent` | 1.000 | 0.900 | -10.00 | 0.5000 | `block` (exit 1) |
