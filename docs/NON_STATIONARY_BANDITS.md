# Non-stationary bandits

The simulator can change arm means abruptly, drift them gradually, or delay rewards.

Sliding-window and discounted policies forget old data without waiting for a detector.

## Live drift alarms

Every reward that reaches the API also goes to a Page-Hinkley detector for its experiment. The first 50 rewards set a baseline, and later rewards are measured in baseline standard deviations, so clicks and profit use the same threshold. After an alarm the detector learns a new baseline from the new level.

Alarms carry a direction. A learning policy raises its own reward, so a `rise` is often good news. A `drop` is the case to act on.

Alarms are stored in `monitoring_events` and returned by `GET /api/v1/monitoring/alerts`. `GET /api/v1/monitoring/drift` returns the state of each experiment. The detector is rebuilt from stored rewards after a restart.

To watch it work, run `make dev`, then `make traffic`. The script loses 70% of sales halfway through. Alarm rates and delays are measured in [the drift report](../reports/DRIFT_DETECTION_REPORT.md).
