# Evaluation: log-step-on (1f62c7519c1c)

1900 episodes. Excluded 148 that spawned already on the ground.

## Success by terrain

| terrain   |   episodes |   successes |   success_rate |   ci_lo |   ci_hi |
|:----------|-----------:|------------:|---------------:|--------:|--------:|
| bridge    |        476 |         386 |          0.811 |   0.773 |   0.844 |
| flat      |        474 |         433 |          0.914 |   0.885 |   0.936 |
| log       |        950 |         733 |          0.772 |   0.744 |   0.797 |

## Strict success by terrain

| terrain   |   episodes |   successes |   success_rate |   ci_lo |   ci_hi |
|:----------|-----------:|------------:|---------------:|--------:|--------:|
| bridge    |        476 |         386 |          0.811 |   0.773 |   0.844 |
| flat      |        474 |         433 |          0.914 |   0.885 |   0.936 |
| log       |        950 |          11 |          0.012 |   0.006 |   0.021 |

## Failures

| terrain   | outcome      | phase       |   failures |   share_of_terrain_failures |
|:----------|:-------------|:------------|-----------:|----------------------------:|
| bridge    | outside_lane | beyond      |         47 |                       0.522 |
| bridge    | fall         | beyond      |         23 |                       0.256 |
| bridge    | timeout      | beyond      |          8 |                       0.089 |
| bridge    | fall         | on_obstacle |          6 |                       0.067 |
| bridge    | fall         | approach    |          3 |                       0.033 |
| bridge    | outside_lane | on_obstacle |          3 |                       0.033 |
| flat      | timeout      | flat        |         30 |                       0.732 |
| flat      | fall         | flat        |          6 |                       0.146 |
| flat      | outside_lane | flat        |          5 |                       0.122 |
| log       | outside_lane | beyond      |        107 |                       0.493 |
| log       | fall         | beyond      |         40 |                       0.184 |
| log       | timeout      | beyond      |         35 |                       0.161 |
| log       | fall         | on_obstacle |         26 |                       0.120 |
| log       | fall         | approach    |          7 |                       0.032 |
| log       | outside_lane | approach    |          2 |                       0.009 |

## Gate against obstacle-avoider (success, margin 5%)

| terrain   |   baseline |   candidate |   drop |   drop_lo |   drop_hi | verdict   |
|:----------|-----------:|------------:|-------:|----------:|----------:|:----------|
| bridge    |      0.974 |       0.811 |  0.163 |     0.126 |     0.203 | FAIL      |
| flat      |      0.979 |       0.914 |  0.065 |     0.037 |     0.096 | FAIL      |
| log       |      0.963 |       0.772 |  0.191 |     0.162 |     0.221 | FAIL      |
