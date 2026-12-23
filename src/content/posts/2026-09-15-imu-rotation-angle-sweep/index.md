---
title: "IMU rotation augmentation: ±30° beat my ±15° cap, and ±90° never hurt"
description: "Six rotation ranges from 0° to ±90°, fifty paired subject splits each, 300 training runs. ±30° beats ±15° on both overall and worst-subject accuracy, and even ±90° never goes negative."
seoTitle: "IMU Rotation Augmentation Angle Sweep: 30° Beats 15°"
seoDescription: "A 300-run dose-response sweep of rotation augmentation for activity recognition: 30 degrees beats 15 on every metric and 90 never hurts."
series: "imu-har"
slug: "imu-rotation-angle-sweep"
date: 2026-09-15
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensors", "augmentation", "activity recognition", "hyperparameters"]
---

When [rotation won the augmentation comparison](/posts/har-augmentation-fifty-splits/) over fifty subject splits, my implementation notes carried a warning written in the tone of physics: keep the angles small, ±15° or less, because total acceleration contains gravity, and rotating too far tells the model that lying down looks like standing. It has a mechanism, it sounds like domain expertise, and I never tested it, which after [the batch-512 episode](/posts/batch-512-textbook-fixes-measured/) and [the five-split reversal](/posts/har-augmentation-fifty-splits/) should have worried me. So, the dose-response curve: six rotation ranges from 0° to ±90°, fifty paired subject splits each, 300 training runs, seventeen minutes.

The sweep is the same harness as before with the angle as the only variable:

```python
    for seed in range(N_SPLITS):
        rng = np.random.RandomState(seed)
        test_subj = rng.choice(subjects, 9, replace=False)
        mask = np.isin(S, test_subj)
        for a in ANGLES:
            kw = dict(rot_deg=float(a)) if a > 0 else {}
            acc_i, preds = run(X[~mask], Y[~mask], X[mask], Y[mask], seed, kw)
            per = np.array([(preds[S[mask] == s] == Y[mask][S[mask] == s]).mean()
                            for s in test_subj])
            acc[a].append(acc_i * 100)
            worst[a].append(per.min() * 100)
```

## The curve

Paired deltas versus no augmentation, fifty splits per angle:

| rotation range | overall accuracy delta | worst-subject delta |
|---|---|---|
| ±5° | +0.09 (t = 2.2) | +0.33 (t = 1.4) |
| ±15° (last week's pick) | +0.36 (t = 3.4) | +1.53 (t = 4.5) |
| **±30°** | **+0.43 (t = 2.6)** | **+2.14 (t = 5.0)** |
| ±45° | +0.32 (t = 1.7) | +1.70 (t = 3.4) |
| ±90° | +0.18 (t = 0.8) | +2.09 (t = 3.5) |

Three things the table settles. First, ±5° does nothing. Second, the optimum isn't where I put the cap: ±30° beats ±15° on both metrics, with the worst-subject gain climbing to +2.14, the largest augmentation effect this dataset has produced. Third, the damage I predicted never shows up. At ±90°, rotations large enough to regularly swap which way is down, the overall gain fades toward nothing (+0.18, t = 0.8), but it never goes negative, and the worst-subject improvement persists at +2.09. The failure mode I warned about doesn't exist at any angle I tested.

## Why the physical argument missed

The argument wasn't wrong about gravity; it was wrong about what the model depends on. Two things soften big angles. Uniformly sampled rotations up to ±90° still spend most of their probability mass at moderate angles, so the training distribution is diluted rather than poisoned, which fits the curve: ±90° behaves like a weaker dose of ±30°. And the static-posture margin apparently leans on more cues than I gave it credit for; relative channel patterns and short-scale dynamics survive rotation even when the absolute gravity direction is scrambled. I haven't verified which cues those are, so that part is inference from the curve. Meanwhile the hardest held-out subjects, the ones who wear and move most unlike the training population, keep collecting the full benefit all the way out to 90°. The people the model serves worst are the ones for whom "down" was least reliable to begin with.

![A safety inspector's warning line painted far short of an actual cliff edge, with hikers happily picnicking in the forbidden zone](./figure-1.jpg)

The updated recipe: rotation ±30° for this class of task, with ±15°–45° all defensible and nothing catastrophic anywhere. If your deployment has wildly variable mounting, even extreme invariance costs little on average and keeps paying at the bottom of the per-subject distribution.

## The same mistake, third time

This is the third time I've caught the same thing in a different place: a rule with a plausible mechanism standing in for a measurement. The linear scaling rule had beautiful reasoning and lost 28 points; my seed-noise "law of nature" was [a configuration artifact](/posts/ema-weights-measured/); and now my own gravity argument, about my own domain, in a post explicitly about measuring things, turned out to be a boundary I invented. The more domain expertise the author has, the more convincing the untested claim sounds. The sweep that corrected it cost seventeen minutes. The usual limits: one dataset, clean lab mounting, one model family. Next time I write a confident physical argument in an implementation note, it comes with a t-statistic or it doesn't go in.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
