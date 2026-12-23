---
title: "Cropping HAR windows from 2.56 s to 0.64 s costs 0.87 points of accuracy"
description: "Center-cropping the standard 128-sample IMU window to 96, 64 and 32 samples across 50 paired subject splits. A quarter of the context costs 0.87 points on average and 1.98 on the worst-served subject."
seoTitle: "How Long a Window Does IMU Activity Recognition Need?"
seoDescription: "Center-cropping 2.56-second HAR windows across 50 paired subject splits: a quarter of the context costs 0.87 points, hardest on the worst subjects."
series: "imu-har"
slug: "har-window-length-measured"
date: 2026-09-28
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensors", "activity recognition", "latency", "deployment"]
---

Every experiment in [my HAR series](/posts/imu-har-subject-vs-random-split/) has used the dataset's native window: 128 samples at 50 Hz, 2.56 seconds of motion per prediction. I never chose that number any more than I chose [cosine annealing](/posts/lr-schedule-face-off/). It shipped with the benchmark, and it puts a floor under something users feel: a model that needs 2.56 seconds of signal cannot react to an activity change in less than 2.56 seconds. The window is also the compute, since a 1D CNN's cost scales linearly with input length, which [matters on the CPUs these models serve on](/posts/cpu-vs-gpu-serving-crossover/). So, how much of that context is the model using? I center-cropped the windows to 96, 64 and 32 samples, 50 paired subject splits per length, same protocol as [the augmentation tournament](/posts/har-augmentation-fifty-splits/).

Each split holds out nine subjects and trains all four lengths on the same split:

```python
    for seed in range(N_SPLITS):
        rng = np.random.RandomState(seed)
        test_subj = rng.choice(subjects, 9, replace=False)
        mask = np.isin(S, test_subj)
        for L in LENGTHS:
            Xc = crop(X, L)
            a, preds = run(Xc[~mask], Y[~mask], Xc[mask], Y[mask], seed, {})
            per = np.array([(preds[S[mask] == s] == Y[mask][S[mask] == s]).mean()
                            for s in test_subj])
            acc[L].append(a * 100)
            worst[L].append(per.min() * 100)
```

## A quarter of the signal, 99% of the accuracy

| window | duration | overall delta vs 128 | worst-subject delta |
|---|---|---|---|
| 128 samples | 2.56 s | — (92.66) | — (77.12) |
| 96 samples | 1.92 s | −0.11 (t = −2.8) | −0.24 |
| 64 samples | 1.28 s | −0.34 (t = −8.1) | −0.83 |
| 32 samples | 0.64 s | −0.87 (t = −10.8) | −1.98 |

Cutting the window to a quarter, 0.64 seconds, costs 0.87 points of accuracy, from 92.66 to 91.79. The model keeps 99% of its performance while its reaction latency and per-inference compute both drop 4x. Half a stride cycle is evidently enough to tell walking from sitting from stair-climbing almost as well as two full cycles. The 96-sample row is cheaper still, a 25% latency cut for a −0.11 nick that only 50 paired splits could separate from zero (14 of 50 splits actually improved; a three-run comparison would have called it "no difference").

The curve does have a shape, though. Each step down the table costs roughly triple the one before it (−0.11, −0.34, −0.87). That's an accelerating price, not a plateau, and one more halving to 16 samples (0.32 s) would probably bring a multi-point drop where the model starts missing the slow periodic structure of gait. And the pattern from [every experiment in this series](/posts/har-augmentation-fifty-splits/) shows up again: the average hides the tail. The worst-served subject loses −1.98 at 32 samples, more than double the average cost. The subjects the model already struggles with need more temporal evidence, so shortening the window hits them first. If your product has a per-user quality floor, run the sweep on the worst-subject metric, not the mean.

![A person recognizing a friend's walk from just a brief glimpse through a narrow window, versus needing a long viewing gallery to identify a stranger](./figure-1.jpg)

## The convention was never a requirement

Benchmark defaults encode someone's trade-off from years ago (2.56 seconds presumably balanced accuracy against the memory of 2012-era phones), and inheriting them means inheriting a latency budget nobody chose. The sweep cost eight minutes of GPU time on [the 50-split harness](/posts/har-augmentation-fifty-splits/) I already had, and it turns the window into a menu: 96 samples if accuracy is sacred, 64 as the sensible default (−0.34 for half the latency), 32 where responsiveness or battery rules, minus a worst-user cost the mean doesn't show.

Caveats: one dataset, lab-mounted waist sensors, six coarse activities, and center-crops of fixed windows rather than a true re-windowing of the raw stream. Finer-grained activities (gestures, sport technique) plausibly need every sample. But if your window length came from a benchmark README, the sweep is cheap and you're probably buying context the classifier never uses.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
