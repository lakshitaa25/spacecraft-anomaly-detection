# Spacecraft Anomaly Detection on NASA Telemetry

An LSTM that learns to predict normal spacecraft telemetry and flags the moments when reality stops matching the prediction. Built on real NASA data from the SMAP satellite and the Curiosity (MSL) rover, and meant for mission teams who want fewer false alarms when monitoring telemetry.

![A catch: channel P-11](main_plot.png.png)
*Channel P-11 (a catch): the smoothed prediction error (bottom) rises above the alarm line (green dashed) inside the real anomalies (red). Chosen as a good example.*

![A miss: channel P-1](failure_plot.png)

*Channel P-1 (a miss): the model does not flag the real anomalies here. Shown on purpose, so the results are not cherry-picked.*

## Results (82 labeled rows, 81 unique channels, 105 expert-labeled anomalies)

| Method | Anomalies found | False alarms | Precision | Recall | F0.5 |
|---|---|---|---|---|---|
| Z-score baseline (3 std) | 58 / 105 | 1,099 | 0.05 | 0.55 | 0.06 |
| **LSTM (raw alarms)** | 60 / 105 | **33** | **0.65** | 0.57 | **0.63** |
| LSTM + pruning | 28 / 105 | 4 | 0.88 | 0.27 | 0.60 |

By spacecraft (LSTM raw): SMAP precision 0.68, recall 0.61. MSL precision 0.58, recall 0.50.

Takeaway: the LSTM finds slightly more anomalies than the baseline with about 33x fewer false alarms. Pruning removes almost all false alarms but also drops many real anomalies, so raw and pruned are a precision/recall trade-off (their F0.5 scores are close).

Scoring is at the event level: an anomaly counts as found if any flagged sequence overlaps it. F0.5 weights precision more than recall.

### Where the baseline does well
- On MSL, the baseline found more anomalies than the LSTM (22/36 vs 18/36), but with 123 false alarms versus 13.
- 14 channels have a flat training signal (standard deviation 0), so the baseline rule effectively flags any change. There it found 18/18 anomalies with 23 false alarms, while the LSTM found 11/18.
- On the other 68 channels the LSTM found 49/87 anomalies versus 40/87 for the baseline, with 32 versus 1,076 false alarms.

## Method
- **Data:** NASA SMAP and MSL telemetry (82 labeled rows, 81 unique channels), labels from `labeled_anomalies.csv`. Column 0 is the telemetry value, the other columns are commands sent to the spacecraft.
- **Model:** one LSTM per channel (2 layers, 80 units, 0.3 dropout). It sees the last 250 steps and predicts the next telemetry value. Trained only on normal (train) data, with the last 20% of train used for validation and early stopping (max 10 epochs).
- **Errors:** absolute prediction error, smoothed with an exponentially weighted moving average (span 30).
- **Threshold:** a dynamic threshold chosen offline from each channel's full test error curve (mean plus 2.5 to 10 standard deviations). It is not a live streaming system, and it never uses the labels.
- **Pruning:** alarms are ranked by peak error. The top alarms are kept up to the last gap where the peak error drops by 13% or more (compared with the next alarm, or with the highest non-alarm error). If no gap is that large, all alarms are dropped.
- **Baseline:** flag any value more than 3 standard deviations from the train mean (statistics from the train file only). It is scored on the same time steps as the LSTM (from step 250 onward).

## Limitations
- Results are lower than the NASA JPL paper (about 87.5% precision, 80% recall). My models were trained for at most 10 epochs, with a single seed and no tuning.
- All numbers come from a single run. Results can vary a little between runs, and I did not average over seeds.
- Raw versus pruned was compared after seeing the results, so treat it as a trade-off, not a tuned setting.
- The channel `P-2` appears as two rows in the labels file. Each row is scored with its own labels.
- Benchmark caveat: Wu & Keogh (IEEE TKDE, 2021) argue that popular anomaly benchmarks, including NASA's, have flaws such as unrealistic anomaly density, possible mislabeled ground truth and run-to-failure bias (anomalies bunched near the end of the data). Scores on SMAP and MSL should be read with that in mind.
- Only two missions (SMAP and MSL), and the labels come from expert anomaly reports.
- The plots show one favourable and one unfavourable channel, not an average one.

## Files
- `spacecraft-anomaly-detection.ipynb`: the full notebook
- `results_v2.csv`: per-channel results
- `main_plot.png`, `failure_plot.png`: example plots

## How to run
1. Open the notebook on Kaggle: https://www.kaggle.com/code/lakshitaa25/spacecraft-anomaly-detectionn
2. Add the dataset `patrickfleith/nasa-anomaly-detection-dataset-smap-msl`.
3. Run all cells (a GPU makes it faster, but it also runs on CPU).

## Acknowledgements
Data: NASA JPL SMAP and MSL telemetry, released with Hundman et al., "Detecting Spacecraft Anomalies Using LSTMs and Nonparametric Dynamic Thresholding" (KDD 2018). Dataset hosted on Kaggle by patrickfleith.
