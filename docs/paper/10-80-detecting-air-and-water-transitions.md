[← 10.79](10-79-sensitivity-to-rgb-noise.md) · [Contents](../../README.md#contents) · [10.81 →](10-81-prediction-intervals-under-shift.md)

### 10.80 Detecting air and water transitions

A 100-tree random forest predicts the water flag from eight preceding records of velocity, ground contact and buttons. It sees neither coordinates nor the water flag. The prefix ends at the 128th valid water example. The test begins after an eight-frame gap. Histories crossing the water boundary remain eligible for detection. Direct state supervision makes this a supervised regime classifier.

| Actual regime | Predicted air | Predicted water |
|---|---:|---:|
| Air | 652 | 56 |
| Water | 37 | 432 |

Balanced accuracy reached **92.10%** over 1,177 eligible test windows. Only 6 of 13 label changes between successive eligible observations were classified correctly on the first observation. Missing windows can separate observations. This estimate describes a later segment of one aquatic run. A new stage would be a stronger test.

The detector is scored separately from the frozen simulators. It never chooses actions. See [regime_transfer_metrics.json](../../results/regime_transfer_metrics.json).
