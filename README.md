# Detecting server anomalies across 38 channels

How much normal activity gets flagged when a detector catches every incident? On machine-1-1 of the [Server Machine Dataset](https://github.com/NetManAIOps/OmniAnomaly/tree/master/ServerMachineDataset), three detectors hit all eight incidents. Their false positives differed substantially.

## Reference CPU run

| Detector | Average precision | Precision | Recall | F1 | Incidents hit | False-positive timestamps |
|---|---:|---:|---:|---:|---:|---:|
| PCA | .375 | .395 | .363 | .378 | 8/8 | 1,496 |
| Isolation Forest | .335 | .294 | .401 | .339 | 5/8 | 2,591 |
| LSTM autoencoder | .695 | .598 | .795 | .683 | 8/8 | 1,442 |
| Transformer autoencoder | .651 | .542 | .821 | .653 | 8/8 | 1,870 |

The Transformer recovered more anomalous timestamps. At this operating point the LSTM raised 428 fewer false positives and achieved the highest F1. Hitting one timestamp in a long incident counts as one detected incident. That explains why PCA can hit every incident while detecting only 36.3% of anomalous timestamps.

## Explore and reproduce

1. Open **server_anomaly_dashboard.html** locally in a browser. Select a detector, zoom into an orange band and hover over the score. A score above one crosses the detector's threshold.
2. For Colab upload **server_anomaly_detection.ipynb** alone and run all cells on CPU. It contains the implementation inline and downloads a ZIP of your results.
3. For a terminal run use Python 3.12 in the extracted directory. The validation step works on the included results without downloading the data.

~~~sh
python -m pip install -r requirements.txt
python validate_anomaly_results.py
~~~

To regenerate the supplied files, run the following in a fresh copy. The first command downloads the original three input files, checks their hashes and trains all four models.

~~~sh
python benchmark_anomaly_detectors.py
python validate_anomaly_results.py
python build_anomaly_dashboard.py
~~~

## Experiment design

- **Data.** server_telemetry.py verifies the original SMD files released by the OmniAnomaly authors. The first 80% of the 28,479 training rows fit the models. The remaining rows calibrate four separate 99th percentile cutoffs. Windows never cross split boundaries. No extra scaling is applied.
- **Baselines.** PCA with eight components scores mean squared reconstruction error. Isolation Forest uses 100 trees and negated sample scores. Both use current observations only.
- **Sequence models.** temporal_autoencoders.py encodes windows of 24 readings with an LSTM or a four-head Transformer with learned positions. Both use the final state, a 12-unit bottleneck and a dense decoder. The loss covers the entire window. Only its last reading contributes to the anomaly score. The current observation is visible, so this is detection, not forecasting.
- **Training.** Six epochs, Adam at 0.002, batch size 128, seed 42. The neural networks use every fourth fitting window to reduce CPU cost. Baselines use every fitting endpoint. All models use every calibration and test endpoint.
- **Evaluation.** incident_metrics.py evaluates 28,456 test endpoints after 23 warm-up steps. Point metrics use unmodified predictions. Average precision summarises score ranking. Delay is measured in steps among detected events. Each reconstruction model reports the one-based channel with the largest residual. This can guide inspection but cannot establish physical cause.
- **Limitations.** One server, eight test incidents and one seed. Adjacent windows overlap. Training coverage differs between model families. The calibration percentile does not guarantee a particular test false-positive rate. Results may vary with hardware and software versions
