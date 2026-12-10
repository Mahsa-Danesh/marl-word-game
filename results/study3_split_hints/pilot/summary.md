## Test-set summary (mean over seeds, 95% bootstrap CI)

| reward   |   budget |   n_seeds |   success | success_ci     |   free_ride_rel |   min_q_share |   shares_per_ep |   cost_per_success |
|:---------|---------:|----------:|----------:|:---------------|----------------:|--------------:|----------------:|-------------------:|
| A        |        7 |         1 |     0.836 | [0.837, 0.837] |           0     |         0.47  |           4.961 |              0.954 |
| A        |       14 |         1 |     0.997 | [0.997, 0.997] |           0.986 |         0.072 |           1.508 |              0.619 |
| B        |        7 |         1 |     0.532 | [0.532, 0.532] |           0     |         0.479 |           1.438 |              1.602 |
| B        |       14 |         1 |     0.994 | [0.995, 0.995] |           0     |         0.486 |           0.007 |              1.107 |

## Paired differences on identical test episodes

|   budget | algo   | features   | share   |   kappa_q |   kappa_t | comparison   |   mean |   ci_lo |   ci_hi |   seeds |
|---------:|:-------|:-----------|:--------|----------:|----------:|:-------------|-------:|--------:|--------:|--------:|
|        7 | mappo  | llm        | True    |      0.05 |     0.002 | B-A success  | -0.304 |  -0.328 |  -0.282 |       1 |
|       14 | mappo  | llm        | True    |      0.05 |     0.002 | B-A success  | -0.002 |  -0.006 |   0.002 |       1 |