# Smart home energy simulation

Code and results for the paper "Edge-intelligent demand response via federated and reinforcement learning in IoT-enabled smart homes".

Nine homes train a Bi-LSTM load forecaster and a PPO scheduling agent together without sharing raw data. The repository also holds the comparisons used in the paper: federated averaging, FedProx, local and pooled training, four rule-based controllers, a model predictive control benchmark, differential privacy, other tariffs and insulation levels, and short data records.

## Files

| File | Content |
|---|---|
| `convert.py` | Turns the raw UK-DALE, REDD and REFIT files into hourly means |
| `data.py` | Selects homes and appliances, adds weather |
| `fdll.py` | Forecaster, scheduling agent, aggregation rule, home model, rule-based controllers |
| `mpc.py` | Model predictive control benchmark |
| `privacy.py` | Privacy budget of repeated Gaussian noise |
| `run.py`, `main.py`, `run_all.sh` | Federated training and all experiments |
| `analyze.py` | Prints the numbers reported in the paper from the result files |
| `smoke_test.py` | Quick check with invented data; its numbers have no meaning |
| `results/` | One JSON file for every run, including all runs reported in the paper |

## How to use it

1. `pip install -r requirements.txt`, then `python smoke_test.py`.
2. To print the paper's numbers from the stored results: `python analyze.py results`.
3. To repeat the experiments, download the data (they are not included here):
   - REFIT, cleaned csv files: https://doi.org/10.5281/zenodo.5063428
   - UK-DALE and REDD, `ukdale.h5` and `redd.h5`: https://doi.org/10.5281/zenodo.13917372
   - hourly `temperature_2m` in UTC from the Open-Meteo archive (https://open-meteo.com) for London, Loughborough and Boston, saved as `london.json`, `loughborough.json` and `boston.json`
4. `python convert.py ukdale ukdale.h5 hourly`, `python convert.py redd redd.h5 hourly`, and `python convert.py refit <csv file> hourly` for each REFIT file.
5. `./run_all.sh my_results hourly weather`

## What is measured and what is assumed

Household load, chore demand and the hours in which chores really ran are measured. The tariff, heat pump, building model, occupancy signal, network delay and missed rounds are assumed or simulated. REFIT homes 3 and 11 are left out because of solar panels. UK-DALE homes 1 and 2 have two meters on the same supply, and only the first is used. Indoor temperature is carried from one test day to the next.

The code was generated with Claude (Anthropic) and reviewed by the authors.
