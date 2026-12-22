# Results

Summary tables written by `python run.py export`. Column names state the interval level (95, 97.5 or 98.75%).

| File | Contents |
| --- | --- |
| `study1/stage0_reproduction.csv` | Reproduction of the published model, learning switched on |
| `study1/stage1_groups.csv`, `stage1_random_tuning.csv` | All groups: `dark` = compass only, `vis` = vision only, `gain` = following ratio, `t1`–`t10` = after silence |
| `study1/stage1_robustness_connected_from_start.csv` | 50 parameter sets, compass present from the start |
| `study1/connection_timing.csv` | Same sets, compass connected early or late. Re-run for this archive because the original output had not been saved |
| `study1/learning_and_forgetting_curve.csv` | Speed of learning and forgetting (exploratory) |
| `study1/balance_*.csv` | Inhibition-balance supplement. P0 is no balancing |
| `study1/stage2_*.csv` | Connection density, best possible weights, 50 parameter sets |
| `study2/gate_oracle_vs_random.csv` | Oracle against random wiring |
| `study2/rewiring_*.csv` | Rewiring rules, comparisons, 50 parameter sets (first run and confirmation run) |
| `study2/strength_matching_variants.csv` | Four strength-matched controls |
| `study2/compass_remap_cost.csv` | After the compass mapping jumps by 180 or 90 degrees |
| `study3/m0_*.csv` to `m3_*.csv` | Mushroom body benchmark, weights only, oracle wiring, rewiring rules |
| `reference_models.json` | Stored values of the first model of each main experiment, used by `python run.py verify` |
