---
title: "Half the HAR windows from all 21 subjects beat all the windows from 10"
description: "Subject-count dose-response on UCI HAR from 21 training subjects down to 5, fifty paired splits, plus a volume-matched control: the same window count drawn from all 21 people beats 10 people's full recordings by +1.18."
seoTitle: "More Subjects or Longer Recordings? IMU Data Budget Measured"
seoDescription: "Subject-count dose-response from 21 people to 5, plus a volume-matched control: same windows from all 21 vs 10 people's full recordings, +1.18 points."
series: "imu-har"
slug: "har-subjects-vs-hours"
date: 2026-10-27
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "har", "data collection", "sensors", "statistics"]
---

The HAR posts keep hitting one fact: [subject identity is the hard axis](/posts/imu-har-subject-vs-random-split/). Split by subject and accuracy drops about two points; the worst subject in any split trails the average by fifteen; [every augmentation win](/posts/har-augmentation-fifty-splits/) and [every robustness trick](/posts/har-gyro-failure-insurance/) earns its keep mostly on the hardest person. Which raises a question that comes before any of that tuning: with a fixed data-collection budget, do you recruit more people or record more hours per person?

That's measurable with the [usual harness](/posts/har-augmentation-fifty-splits/). Fifty paired splits; in each one, 9 random test subjects held out and a pool of 21 to train from. The dose-response arms train on all windows from 21, 15, 10 or 5 randomly chosen pool subjects. Then the arm that decides the question, mix10: windows drawn from all 21 pool subjects but subsampled to exactly match the 10-subject arm's window count, split by split. Same volume, so whatever separates mix10 from s10 is purely the number of distinct people.

The control arm is four lines:

```python
# diversity control: same window count as s10, drawn from all 21 pool subjects
pool_idx = np.where(np.isin(S, pool))[0]
sub_idx = rng.choice(pool_idx, n10_count, replace=False)
a, preds = run(X[sub_idx], Y[sub_idx], X[te_mask], Y[te_mask], seed, {})
```

## The dose-response and the control

| training set | windows | accuracy | Δ vs full | t | worst subject Δ |
|---|---|---|---|---|---|
| 21 subjects, all windows | ~7,208 | 92.66 ±2.76 | — | — | — |
| 15 subjects | ~5,143 | 92.05 | −0.61 | −3.5 | −2.30 |
| 10 subjects | ~3,419 | 91.25 | −1.40 | −5.9 | −5.70 |
| 5 subjects | ~1,696 | 89.41 | **−3.24** | −7.0 | **−9.02** |
| **all 21 subjects, half the windows** | ~3,419 | **92.44** | **−0.22** | −1.5 | −0.49 |

Dose-response first. Dropping from 21 to 15 subjects costs a statistically solid but modest −0.61. Ten subjects costs −1.40. Five costs −3.24. As usual on this dataset, the worst-subject column degrades three times faster (−2.30, −5.70, −9.02): the fewer people the model has seen, the better the odds that someone in the test set moves like nobody in training. Each halving of recruitment costs more than the last.

Now the control arm, which is the whole post. mix10 trains on the same ~3,419 windows as the 10-subject arm, matched per split, but draws them from all 21 people. The paired comparison between those two arms is +1.18 points (t = 5.3), forty wins in fifty, and on the worst subject the gap widens to over five points (−0.49 vs −5.70 against baseline). Same storage, same GPU-minutes, same label count; the only difference is how many people contributed. Volume on its own barely registered: mix10, running on 47% of the data, lands within −0.22 of the full dataset, which the pairing can't distinguish from zero (t = −1.5). For this model and task, every hour of recording past a surprisingly early point was redundant with the hours already on disk. The people weren't.

![Two audition judges: one bored, listening to the same singer five times over; the other delighted, hearing five genuinely different performers](./figure-1.jpg)

## Why extra hours stop helping

The mechanism is the one the [sampling-rate post](/posts/imu-sampling-rate-measured/) found on the time axis, now on the dataset axis: human activity signal is highly redundant. Within one subject, the thousandth window of walking looks overwhelmingly like the hundredth (same gait frequency, same device placement, same quirks), so it mostly re-teaches what the model already knows about that person. A new subject is a new point in the space of bodies, speeds and wearing styles, which is the axis the test set probes when [a stranger puts on the device](/posts/har-loso-error-analysis/). The effective sample size of subject-correlated windows saturates fast; the effective sample size of subjects is just the headcount.

The budget translation is blunt. Recording sessions are the cheap part of a study and recruitment is the expensive part, so the temptation is always to stretch sessions and trim headcount. This table prices that: trading 11 people for longer recordings from 10 costs more accuracy than deleting half of all your data. If the choice is 10 people for two hours or 21 people for one, it isn't close. If you have to trim a dataset, cut hours per person, not people.

Caveats: one dataset (30 subjects, lab conditions, one device position), one small CNN, and a subject pool capped at 21. I can't tell you where the subject curve itself saturates, because UCI HAR ran out of people before the model did. Which is, I suppose, the finding restated.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
