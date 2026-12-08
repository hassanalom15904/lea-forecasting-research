# Lea: sequential cycle forecasting under heterogeneous variability

I built this cycle-length predictor for Lea, a women's health start-up I co-founded. This repository contains the predictor and a simulation study of how well it forecasts when some people's cycles are much more irregular than others.

## The question

The predictor uses the same default variance settings for everyone. That raises two separate questions: are its point forecasts accurate, and are its nominal 95% intervals well calibrated across users? A model can produce accurate point forecasts while underestimating predictive uncertainty for people with more variable cycles, so the study measures accuracy and calibration separately.

## Running the code

You need Python 3.10 or later and nothing outside the standard library.

```bash
python lea_research.py            # full evaluation
python lea_research.py --example  # worked example for one user, including JSON save/load
```

The full evaluation should begin with:

```
Padding: 2 days each side
Mean interval length: 11.88 dates (15.88 after padding)
Group   N      Model  Fixed28 Running Coverage Padded
Overall 240000 2.5922 3.5247 2.6137 90.70% 96.50%
  MC coverage CI: 90.54% to 90.87%; paired gain CI: 0.0175 to 0.0255
```

It then reports results by noise quintile and coverage by observed variability.

## How the evaluation works

The predictor (`DynamicCyclePredictor`) treats a person's usual cycle length as a latent random walk and updates it using scalar Kalman-style equations (q = 1 and r = 4, both in days squared). A cycle more than three standard deviations from the forecast gets less weight, and three unusual cycles in a row let the estimate adapt faster.

To test it, the script simulates 20,000 people with 12 cycles each. Each simulated person has an observation-noise standard deviation drawn uniformly between 0.75 and 4.5 days, and their usual cycle length drifts slowly over time. Each forecast is made before the cycle it predicts and is compared with two simple benchmarks: a fixed 28-day rule and the running mean of the cycles seen so far.

A separate set of 5,000 histories, each contributing one forecast at a randomly selected horizon, determines how much to widen the nominal 95% intervals using split-conformal calibration. Monte Carlo confidence intervals are calculated using history-level averages rather than individual forecasts, because forecasts for the same person are not independent. The random seeds are 20261124 for the evaluation and 73109 for the calibration set.

## Results

| Metric | Result |
| --- | ---: |
| MAE in days (model / running mean / fixed 28 days) | 2.592 / 2.614 / 3.525 |
| Coverage of nominal 95% intervals (overall / noisiest quintile) | 90.70% / 77.47% |
| Coverage after two-day padding (overall / noisiest quintile) | 96.50% / 89.63% |
| Mean number of dates in each interval (original / padded) | 11.88 / 15.88 |

The predictor beats the fixed rule comfortably, but its advantage over the running mean is small, and in the two noisiest quintiles the running mean does slightly better. The intervals are the bigger issue: they are wider than needed for regular cycles and too narrow for irregular ones. Padding every interval by two days at each end lifts overall coverage above 95%, but the noisiest fifth of people are still under-covered. That points towards estimating uncertainty separately for each person rather than only improving the average forecast.

## Limitations and next steps

All of the data are simulated, with complete logs, independent histories and a simple drift process. No clinical or personal health data are used, and real-world performance has not been established.

A natural next step is to let the observation variance differ between people through hierarchical partial pooling, model missed logs explicitly, and compare both with the current predictor on held-out histories.
