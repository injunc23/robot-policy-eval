# Evaluation: obstacle-avoider (dea80c9cc781)

1886 episodes. Excluded 162 that spawned already on the ground.

## Success by terrain

| terrain   |   episodes |   successes |   success_rate |   ci_lo |   ci_hi |
|:----------|-----------:|------------:|---------------:|--------:|--------:|
| bridge    |        469 |         457 |          0.974 |   0.956 |   0.985 |
| flat      |        472 |         462 |          0.979 |   0.961 |   0.988 |
| log       |        945 |         910 |          0.963 |   0.949 |   0.973 |

## Strict success by terrain

| terrain   |   episodes |   successes |   success_rate |   ci_lo |   ci_hi |
|:----------|-----------:|------------:|---------------:|--------:|--------:|
| bridge    |        469 |         457 |          0.974 |   0.956 |   0.985 |
| flat      |        472 |         462 |          0.979 |   0.961 |   0.988 |
| log       |        945 |           0 |          0.000 |   0.000 |   0.004 |

## Failures

| terrain   | outcome      | phase       |   failures |   share_of_terrain_failures |
|:----------|:-------------|:------------|-----------:|----------------------------:|
| bridge    | fall         | on_obstacle |          9 |                       0.750 |
| bridge    | fall         | approach    |          2 |                       0.167 |
| bridge    | fall         | beyond      |          1 |                       0.083 |
| flat      | timeout      | flat        |          8 |                       0.800 |
| flat      | fall         | flat        |          2 |                       0.200 |
| log       | fall         | beyond      |         16 |                       0.457 |
| log       | timeout      | beyond      |         11 |                       0.314 |
| log       | fall         | on_obstacle |          5 |                       0.143 |
| log       | fall         | approach    |          1 |                       0.029 |
| log       | outside_lane | beyond      |          1 |                       0.029 |
| log       | outside_lane | on_obstacle |          1 |                       0.029 |
