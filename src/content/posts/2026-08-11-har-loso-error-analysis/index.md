---
title: "Leave-one-subject-out on UCI HAR: 86% of the errors are sitting vs standing"
description: "Full leave-one-subject-out on UCI HAR, 30 models. 86% of all errors are sitting confused with standing, and per-subject normalization recovers about half the gap for the worst users."
seoTitle: "Leave-One-Subject-Out on UCI HAR: Where Errors Come From"
seoDescription: "Full LOSO on UCI HAR: the 94% model is 99.5% with one blind spot, 86% of errors are one activity pair, and calibration recovers half the gap."
series: "imu-har"
slug: "har-loso-error-analysis"
date: 2026-08-11
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensors", "deep-learning", "evaluation", "time-series"]
---

In an [earlier post](/posts/imu-har-subject-vs-random-split/) I compared random and subject-wise splits on UCI HAR and found that the aggregate accuracy hides a 26-point spread between people. It ended with a claim I hadn't tested: that full leave-one-subject-out (train 30 models, each tested on one person the model has never seen) is the right evaluation and cheap enough to run. It took a few minutes of GPU time. This post is what came out of it.

Setup: UCI HAR, 30 subjects, six activities from a waist-worn smartphone's accelerometer and gyroscope, the same three-layer 1D CNN as before. For each subject, train on the other 29 and test on that one. Normalization uses training-set statistics only.

## All thirty people

Mean LOSO accuracy: 94.31%, standard deviation 6.66 across subjects. Eight of the thirty score a perfect 100%. At the bottom: subject 16 at 77.0%, subject 14 at 77.7%, subject 10 at 81.3%. So the 26-point spread survives the full sweep. But with every subject evaluated I could ask what those bottom-tail errors are actually made of.

## 86% of all errors are one pair of activities

Pooling the confusion matrix across all 30 held-out subjects gives 567 misclassifications, and 485 of them (86%) are sitting confused with standing, in one direction or the other. Everything else barely registers. Lying down is recognized perfectly, all 1,944 windows, every subject. Stairs up and stairs down each clear 99.7%. The only other visible seam is walking occasionally read as stairs-up, 58 windows, about 10% of the errors, which drags walking recall to 96.6%.

So "94% accurate" was never the right summary: the model is nearly flawless at everything except telling sitting from standing, and for certain people it can barely tell them apart at all. The worst subjects aren't people the model generally misreads. They're people whose sitting posture, seen by a waist-mounted IMU, looks like other people's standing.

The mechanism is physical. Sitting and standing are both static postures, so the accelerometer signal is mostly the gravity vector filtered through wherever the device rests on your body. Distinguishing them means distinguishing hip and torso angle, which varies with how you sit, your build, and how the phone was mounted. The IMU preprocessing post [treated gravity as a design decision](/posts/preparing-imu-sensor-data-for-deep-learning/); here it decides 86% of the errors in a whole benchmark.

![A robot inspector confidently sorting a parade of moving figures, then squinting helplessly at two nearly identical mannequins, one seated and one standing](./figure-1.jpg)

## Per-subject normalization

That mechanism suggests its own countermeasure. If the failure is that a person's static posture geometry doesn't match the training population, normalizing each subject's signals by their own statistics, rather than by the global training statistics, should pull everyone into a shared frame. It's realistic for deployment too: per-device calibration from a short stretch of the user's own data, no labels needed.

The change in the harness is small:

```python
def norm_per_subject(x, s):
    out = np.empty_like(x)
    for u in np.unique(s):
        m = x[s == u]
        mean = m.mean(axis=(0, 2), keepdims=True); sd = m.std(axis=(0, 2), keepdims=True)
        out[s == u] = (m - mean) / sd
    return out
```

I reran the entire LOSO sweep with it, another 30 models, so 60 for the day:

| | global norm | per-subject norm |
|---|---|---|
| mean LOSO accuracy | 94.31% | 95.75% |
| std across subjects | 6.66 | 5.19 |
| worst subject | 77.0% | 82.7% |
| subjects at 100% | 9 | 12 |

The mean moves +1.4 points, which is nice but not the point. The point is the tail: subject 16 goes from 77.0% to 84.7%, subject 14 from 77.7% to 88.5%. The two worst users recover roughly half of their gap to the mean, and the sit/stand confusions drop from 485 to 368.

It wasn't free. Subject 9 dropped from 86.8% to 83.7%, and one of the previously perfect subjects slipped to 96%. Per-subject statistics computed over someone's full recording fold that person's activity mix into the normalization, and for a few people that shifts the frame the wrong way. On net the trade is clearly positive, but it reshuffles individuals, and if I shipped this I'd compute the calibration from a controlled still-posture snippet rather than from whatever the user happened to be doing.

## What I'd do differently next time

Run the per-class confusion before anything else. "94% accurate" turned out to mean "one binary distinction is broken for a minority of bodies", and no aggregate-level tuning would have found that. Then let the failure's physics propose the fix; the calibration idea fell straight out of the gravity mechanism. And keep reporting the distribution, because the mean moved 1.4 points under an intervention whose real effect was +7.7 for one person and −3.1 for another.

Sixty models, three minutes of GPU each way, and the benchmark's single number turned into a mechanism, a fix, and a known cost.

## References

- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
