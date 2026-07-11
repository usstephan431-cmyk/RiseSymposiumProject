# Baseline Model Results Notes

## What the baseline model is doing

The baseline model estimates normal North Station gated entries for each 30-minute time bin on comparable non-event days. Event dates from `events.csv` are removed first, so Celtics/Bruins game days do not inflate the estimate of "normal" ridership.

The baseline is grouped by:

- `day_bucket`: `Mon-Thu`, `Friday`, `Saturday`, or `Sunday`
- `time_bin`: 30-minute interval, such as `21:30` or `22:00`

The main comparison later is:

```text
excess_entries = actual_entries - baseline_entries
```

## How the baseline accuracy was tested

To test whether the baseline is reasonable, the script uses a temporal 80/20 split on non-event dates:

1. Remove all event dates first.
2. Sort the remaining non-event dates by time.
3. Use the first 80% of non-event dates to train the baseline.
4. Use the last 20% of non-event dates to test it.
5. Compare predicted baseline entries against actual entries on those held-out non-event dates.

This matters because the test data is not used to build the baseline. That gives a more honest check of whether the baseline can predict normal ridership patterns on dates it has not already seen.

## Current test result

The current holdout test result is:

```text
MAE: 71.31 entries per 30-minute bin
RMSE: 177.71 entries per 30-minute bin
Mean actual entries in the test set: 260.17
```

The percent error is:

```text
71.31 / 260.17 = 0.274
```

So the baseline has about:

```text
27.4% mean absolute percent error
```

In plain English: on held-out non-event days, the baseline's prediction is off by about 71 entries per 30-minute bin on average.

## Why the 27% error sounds worse than it is

The percent error can make the model look weaker than it really is because it is measured at the 30-minute-bin level. North Station ridership is naturally noisy in individual half-hour windows. Even on non-event days, entries can shift because of weather, holidays, concerts, service disruptions, commuting variation, school schedules, tourism, and other downtown activity.

More samples make the estimate of the average more stable, but they do not remove day-to-day variation. For example, if the normal value for a time bin is around 260 entries, one normal day might still have 190 entries and another might have 340. The baseline can learn the typical level, but it cannot fully predict every exact 30-minute window without extra variables.

The baseline's job is not to perfectly forecast every normal time bin. Its job is to estimate normal ridership well enough that event-day surges stand out. If post-game excess entries are much larger than the typical baseline error, then the baseline is still useful for measuring the crowd surge and its decay.

## Why use all non-event dates for the final baseline

The 80/20 split is for validation only. It answers: "Is this baseline reasonable on held-out non-event days?"

For the final event analysis, the baseline should be rebuilt using 100% of the non-event dates. That gives the strongest estimate of normal ridership before comparing event days against it.

The workflow is:

```text
Validation:
80% non-event dates -> train
20% non-event dates -> test
Report MAE/RMSE/percent error

Final baseline:
100% non-event dates -> estimate normal ridership
Event dates -> calculate excess entries
```

## Disruption model first pass

The disruption model uses `entries_with_baseline.csv` and `events.csv` to measure post-event excess ridership. For each TD Garden event, it lines up North Station entries by minutes since estimated event end, then stacks all events into one composite decay curve.

Current important caveat: `events.csv` does not yet contain actual game end times. The script uses assumed end times by sport:

```text
Celtics: 22:00
Bruins: 21:45
```

Because of that, these disruption results should be treated as a first-pass model until actual or better-estimated end times are added.

The script compares three decay shapes:

- Exponential decay: crowd leaves at a rate proportional to the remaining excess crowd.
- Linear / constant drain: crowd drains at a roughly fixed number of entries per minute.
- Double exponential: a fast component plus a slow component.

Current model comparison:

```text
Best AIC: linear / constant drain
Linear RMSE: 33.30 excess entries
Exponential RMSE: 34.73 excess entries
Double exponential RMSE: 34.74 excess entries
```

The linear model is slightly better by AIC, but the exponential model is close:

```text
Linear delta AIC: 0.00
Exponential delta AIC: 1.09
Double exponential delta AIC: 5.10
```

That means the first pass does not strongly separate linear from exponential decay yet. The linear model is currently favored, but actual game end times are needed before making a stronger interpretation.

The fitted half-life-style estimates are:

```text
Linear half-life-style time: 24.0 minutes
Exponential half-life: 17.9 minutes
Double exponential half-life-style time: 18.0 minutes
```

In plain English: the composite post-event surge appears to drop very quickly, mostly within the first 30-60 minutes after the estimated event end.


## Real-world operations solution

The project is now framed around crowd clearance, not just whether TD Garden events create a surge. The operational question is:

```text
How long does North Station need extra post-event support, and what kind of bottleneck does the crowd pattern suggest?
```

The new operations model aligns each event by the observed North Station excess-entry peak. This is more useful than only using estimated game end time because station operators care about when the crowd actually reaches the station.

Current operational metrics:

```text
Median observed peak shock: 1,622 entries above baseline
Median observed half-life: 17.0 minutes after the station peak
Median return-to-normal time: 50.7 minutes after the station peak
75th percentile return-to-normal time: 56.8 minutes after the station peak
Return-to-normal threshold: within 71.3 entries of baseline
```

The return-to-normal threshold is based on the baseline model's held-out MAE. In other words, once excess entries are within about 71 entries of baseline, the remaining difference is about the size of normal baseline prediction error.

The model comparison favors a linear / constant-drain pattern:

```text
Linear / constant drain AIC: 30.65
Exponential AIC: 42.02
Delta AIC: 11.37 in favor of linear / constant drain
```

Operational interpretation:

```text
The first-pass evidence suggests the post-event crowd behaves more like a throughput-limited drain than a purely voluntary dispersal process.
```

That points to a practical recommendation:

```text
For major TD Garden events, keep extra North Station support active for roughly 55-60 minutes after the observed station peak, with emphasis on train capacity, platform flow, and post-event crowd management.
```

This makes the project less obvious because it is not just showing that games increase ridership. It estimates the clearance window and connects the shape of the decay to an operational decision.
