# Jet engine life predictor

Predicts how many flights a turbofan engine has left from its sensor readings, and works out what that prediction is worth to a maintenance team.

**[Try the live demo](https://baroncheong.github.io/jet-engine-life-predictor/)**

![An engine's predicted life against the truth](docs/screenshot.png)

**Main result.** On 100 simulated engines, overhauling when the model raises an alarm cost 36% less per flight than overhauling every engine at a fixed age. Engines flew 196 flights per overhaul instead of 136, with 1 failure instead of 3. This assumes a failure costs five planned overhauls and that an overhaul needs 10 flights' notice.

## Results

Test engines are NASA's own held-out set. Error is RMSE in flights.

| Dataset | Flight conditions | Fault types | Test engines | RMSE, capped at 125 | RMSE, uncapped | RMSE, last 50 flights | NASA score, capped |
|---|---|---|---|---|---|---|---|
| FD001 | 1 | 1 | 100 | 13.4 | 14.7 | 5.9 | 279 |
| FD002 | 6 | 1 | 259 | 14.4 | 26.6 | 8.4 | 898 |
| FD003 | 1 | 2 | 100 | 13.4 | 15.2 | 4.5 | 354 |
| FD004 | 6 | 2 | 248 | 15.4 | 27.3 | 11.7 | 1,379 |

- **Capped** counts any true life above 125 as 125, which is common practice on this data. **Uncapped** charges the model for not seeing further.
- **Last 50 flights** covers test engines that truly had 50 or fewer left. That is where a maintenance decision is made.
- The simplest linear model scores 20.6 capped on FD001.

For scale, [one paper](https://arxiv.org/pdf/2008.03961) lists deep learning models between 11.0 and 16.1 on FD001. It caps at 130 rather than 125, so this is a rough comparison, not a ranking.

### Which model, and why

Cross-validated RMSE on the FD001 training engines:

| Model | RMSE |
|---|---|
| Always guess the average | 41.7 |
| Linear, current flight only | 21.0 |
| Linear, with sensor history | 16.4 |
| Random forest, with history | 13.9 |
| Gradient boosting, with history | **13.5** |

Adding history helped more than changing the model. The winner is picked by cross-validation, never by test score. On FD004 a random forest won by less than 0.01.

### The mistake this project avoids

Shuffling all flights into training and test puts neighbouring flights of one engine on both sides. The same model then scores **10.6** instead of **13.5** on FD001. It looks 21% better and is no better at all. Here, whole engines stay on one side.

## How it works

1. **Remove the flight condition.** Each sensor is compared with its normal value at that altitude. Otherwise the jump from sea level to 42,000 ft hides the slow drift from wear.
2. **Describe the history.** For each sensor: the mean of the last 5 flights, the mean of the last 30, and the difference between them. Only past flights are used.
3. **Predict.** Gradient boosting maps those numbers and the engine's age to flights left, capped at 125 because a healthy engine shows no wear to measure.
4. **Give a range.** Two quantile models give a low and a high estimate, widened until they cover 80% of held-out flights.
5. **Decide.** `maintenance_study.py` replays three overhaul policies. Each policy is tuned on 80 engines and scored on the other 20, five times over.

| A failure costs | Model alarm | Best fixed age | Run to failure |
|---|---|---|---|
| 2× a planned overhaul | 5.2 | 7.1 | 9.7 |
| 5× | 5.3 | 8.2 | 24.2 |
| 10× | 5.6 | 8.5 | 48.5 |
| 20× | 6.1 | 9.3 | 96.9 |

Costs are per 1,000 flights, in units of one planned overhaul.

## Run it

Needs Python 3.11 or newer.

```bash
pip install -r requirements.txt
python download_data.py       # NASA's data into data/
python train.py               # a few minutes; add --subset FD001 for a quick run
python maintenance_study.py
python build_web.py
python -m http.server -d docs  # then open http://localhost:8000
pytest                        # does not need the data
```

## Limits

- The engines are simulated. Nothing here has been tested on a real one.
- The cost ratio and the 10 flights' notice are assumptions, not airline figures.
- On FD001 the 80% range covers 80% of flights overall, but 74% in the last 125 flights.
- It estimates when an engine will fail, not which part or why.

## Data

[C-MAPSS Jet Engine Simulated Data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data), NASA. The page states no licence, so the data is not included here.

A. Saxena, K. Goebel, D. Simon and N. Eklund, "Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation", PHM08, Denver, 2008.

This project is not affiliated with NASA.
