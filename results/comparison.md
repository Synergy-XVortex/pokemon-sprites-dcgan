| Run | Latent dim | Flip | DiffAugment | Epochs | Train time (min) | NN dist. generated (median) | NN dist. test (median) | Suspected copies | Diversity generated / test |
|---|---|---|---|---|---|---|---|---|---|
| baseline | 100 | True | - | 500 | 1.85 | 0.202 | 0.195 | 5.9% | 0.281 / 0.286 |
| latent_16 | 16 | True | - | 500 | 1.79 | 0.199 | 0.195 | 8.0% | 0.290 / 0.286 |
| no_flip | 100 | False | - | 500 | 1.58 | 0.197 | 0.195 | 4.1% | 0.241 / 0.286 |
| diffaugment | 100 | True | color,translation,cutout | 500 | 2.15 | 0.204 | 0.195 | 2.8% | 0.284 / 0.286 |
