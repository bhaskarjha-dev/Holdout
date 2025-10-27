# Statistical Power & MDE Study

- **Noise Profile:** `calibrated-judge-target-profile` (TPR=0.92, TNR=0.90, epoch flip=0.08, Holm metrics=1)
- **Headline Cell (n=300, epochs=3, drop=5.0 pts, trials=10000):**
  - **Detection Power:** 88.56% [95% Wilson CI: 87.92%, 89.17%]
  - **Whole-Gate A/A False Alarms:** 4.01% [95% Wilson CI: 3.64%, 4.41%]
  - **Analytical MDE80:** 2.67 pts

## MDE & Power Sweep Table

| Suite Size (n) | Epochs | Power (%) | A/A False Alarms (%) | MDE80 (pts) |
|---:|---:|---:|---:|---:|
| 40 | 1 | 7.1% | 1.20% | 12.28 |
| 40 | 3 | 18.6% | 2.40% | 7.16 |
| 100 | 1 | 21.1% | 2.20% | 7.90 |
| 100 | 3 | 43.4% | 3.30% | 4.58 |
| 200 | 1 | 40.5% | 3.25% | 5.65 |
| 200 | 3 | 76.6% | 4.00% | 3.26 |
| 300 | 1 | 51.0% | 3.25% | 4.62 |
| 300 | 3 | 87.9% | 3.45% | 2.66 |
