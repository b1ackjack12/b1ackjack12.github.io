---
title: "Fifty subject splits reversed my five-split augmentation ranking"
description: "The same three IMU augmentations, now over fifty paired subject splits and 200 training runs. Jitter still hurts, scaling's worst-subject gain halves, and rotation, which five splits called null, is the best of the three."
seoTitle: "IMU Augmentation Over Fifty Subject Splits, 200 Runs"
seoDescription: "Five splits ranked the augmentations in the wrong order. Fifty paired splits and 200 training runs find the one that helps the hardest users."
series: "imu-har"
slug: "har-augmentation-fifty-splits"
date: 2026-09-09
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensors", "augmentation", "statistics", "activity recognition"]
---

An [earlier post](/posts/imu-augmentation-measured/) on IMU augmentation ended with a hedge: scaling augmentation seemed to lift the worst held-out subject by two points, but the gain leaned on one lucky split, so I filed it as "a hypothesis worth fifty splits, not a result." I now have a rule about sentences like that: [unverified claims get measured](/posts/batch-512-textbook-fixes-measured/), especially my own. A HAR training run takes three seconds. Fifty random subject splits, four configurations, 200 training runs, eight minutes of GPU.

## Fifty splits, paired

Same protocol as before (nine held-out subjects per split, each augmentation compared against baseline within the same split so the split-to-split luck cancels), now with enough splits to resolve half-point effects. The paired statistics at the end of the script are just:

```python
    print("\n--- paired vs baseline (n=50 splits) ---", flush=True)
    for name, _ in configs[1:]:
        r = results[name]
        for metric in ["acc", "worst", "bot3"]:
            d = np.array(r[metric]) - np.array(base[metric])
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            wins = (d > 0).sum()
            print(f"{name:<16} {metric:<6}: delta {d.mean():+6.2f} (sd {d.std(ddof=1):5.2f})  "
                  f"t = {t:+5.2f}  wins {wins}/{len(d)}", flush=True)
```

Paired deltas versus baseline, fifty splits:

| augmentation | overall accuracy | worst subject | wins (of 50) |
|---|---|---|---|
| jitter 0.1σ | **−0.38** (t = −4.9) | −0.49 (t = −2.1) | 11 |
| scaling ±10% | +0.15 (t = +2.8) | +1.00 (t = +3.2) | 33 |
| rotation ±15° | **+0.35** (t = +3.4) | **+1.55** (t = +4.6) | 34 |

Three results, in ascending order of how much they surprised me.

Jitter still hurts. Eleven wins out of fifty, t below −4.8, so the recommendation that leads every sensor-augmentation tutorial reliably subtracts a third of a point from this task. The reason is the one the earlier post argued: static postures are separated by small steady gravity offsets, and Gaussian noise erases those.

The scaling hypothesis, the reason this experiment exists, is confirmed at half strength. The worst-subject gain is real (+1.00, t = 3.2) but half the two-point hint; the lucky split was flattering it. The small sample saw a real effect and exaggerated it, which is the boring, healthy outcome.

Then the surprise. Rotation, which five splits filed under "null," is the best augmentation on every metric. Plus 0.35 overall, more than double scaling's gain, and +1.55 on the worst subject at t = 4.6, the strongest effect in the table. It also narrows the spread: worst-subject standard deviation drops from 8.6 to 7.9, overall from 2.75 to 2.42. Rotation specifically helps the people the model serves worst, which for a wearable product is the metric that decides returns and refunds.

![Fifty small scales weighing the same three objects, revealing a ranking that a single large scale got wrong](./figure-1.jpg)

## Small samples misrank, they don't just miss

The uncomfortable part isn't that five splits lacked power; I knew that and said so. It's that the five-split experiment produced a plausible wrong answer: scaling as the promising augmentation, rotation as noise, when the truth is the reverse. With a closer deadline, the production recipe would have shipped with the second-best augmentation and without the best one. Underpowered experiments don't return "insufficient data"; they return confident-looking rankings drawn from a lottery, a sharper version of what [the seed-noise post](/posts/seed-noise-vs-real-improvements/) found for single comparisons.

One more small embarrassment: the five-split baseline read 94.45%; the fifty-split baseline is 92.67%. The first five seeds happened to draw easy test subjects, so even the headline number of the earlier post was nearly two points of luck.

## The recipe

So the IMU augmentation policy I'm using now: rotation ±15° on, scaling optional, jitter off. The physical story is satisfying (rotation simulates the variation subject splits expose, differences in device mounting and body geometry), but it only earned belief after the statistics did.

At three seconds per training run, the fifty-split experiment costs less than a coffee break, and it reversed the practical conclusion of its five-split predecessor. For small models, and sensor models are almost all small, the barrier to real statistics isn't compute. It's remembering to run the bigger experiment, because the cheap one can be confidently wrong, not just imprecise.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
