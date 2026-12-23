---
title: "Removing gravity from the accelerometer cost my activity model 5 points"
description: "UCI HAR, the same small CNN, fifty paired subject splits, seven channel subsets. Raw accelerometer plus gyro scores 92.2; the gravity-removed version scores 87.4, and all of the loss is on sitting, standing and lying."
seoTitle: "Should You Remove Gravity From Accelerometer Data for HAR?"
seoDescription: "UCI HAR, same CNN, fifty paired subject splits: raw total_acc + gyro scores 92.2, gravity-removed body_acc + gyro 87.4. Gravity carries the posture."
series: "imu-har"
slug: "har-accelerometer-gravity-channels"
date: 2026-12-09
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "har", "sensors", "signal processing", "deep-learning"]
---

Back in July I wrote a [preprocessing checklist](/posts/preparing-imu-sensor-data-for-deep-learning/) for accelerometer data, and the gravity section listed three options: keep it, remove it with a low-pass filter, or split it into a gravity channel and a residual. I said keeping it is "simplest, and often fine", which was an opinion. I hadn't measured it. Since then every activity-recognition experiment here has quietly used all nine channels that UCI HAR ships, which is the split option, so I still didn't know what the other two would have cost.

This post measures it. UCI HAR provides three signal groups per 2.56-second window: `total_acc` (the raw accelerometer, gravity included), `body_acc` (the same signal after the dataset's 0.3 Hz low-pass filter removed the gravity estimate) and `body_gyro`. Subtracting body from total gives back the gravity estimate itself. So I can build every option from the files as shipped, train the same model on each, and compare them on the same held-out subjects.

## Setup

The model and harness are the ones from the [fifty-split post](/posts/har-augmentation-fifty-splits/): a three-layer 1-D CNN, Adam at 1e-3 with cosine decay, 15 epochs, batch 128, nine of the thirty subjects held out per split, fifty splits with fixed seeds so every arm sees the same splits. Per-channel standardisation uses training statistics only. Seven arms:

```python
BODY, GYRO, TOTAL, GRAV = [0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]
ARMS = [
    ("all9", BODY + GYRO + TOTAL),
    ("total+gyro", TOTAL + GYRO),
    ("body+gyro", BODY + GYRO),
    ("total3", TOTAL),
    ("body3", BODY),
    ("gravity3", GRAV),
    ("gyro3", GYRO),
]
```

with the gravity channels made once up front:

```python
grav = X[:, TOTAL, :] - X[:, BODY, :]           # the dataset's gravity estimate
X = np.concatenate([X, grav], axis=1).astype(np.float32)   # 12 channels
```

Besides overall accuracy I record the worst held-out subject and the accuracy on the three static classes (sitting, standing, lying) and the three dynamic ones (walking, upstairs, downstairs) separately, because I expected gravity to matter for one group and not the other. 350 training runs, 16 minutes.

## Results

| input | channels | accuracy | static | dynamic | worst subject | Δ vs all9 (t, wins) |
|---|---|---|---|---|---|---|
| all9 (body + gyro + total) | 9 | 92.64 | 88.80 | 97.29 | 77.20 | — |
| total + gyro (raw accel) | 6 | 92.17 | 88.52 | 96.60 | 75.61 | −0.47 (t = −3.6, 18/50) |
| body + gyro (gravity removed) | 6 | 87.35 | 78.91 | 97.57 | 77.21 | −5.28 (t = −14.5, 0/50) |
| total only | 3 | 91.34 | 87.81 | 95.62 | 74.69 | −1.30 (t = −9.4, 4/50) |
| body only | 3 | 83.45 | 72.70 | 96.42 | 69.86 | −9.19 (t = −25.8, 0/50) |
| gravity only | 3 | 59.77 | 77.72 | 38.22 | 44.58 | −32.87 (t = −70.1, 0/50) |
| gyro only | 3 | 76.69 | 64.14 | 91.91 | 64.77 | −15.95 (t = −42.1, 0/50) |

The head-to-head that answers the question is raw versus gravity-removed with the gyro present: total + gyro beats body + gyro by 4.81 points (sd 2.67, t = 12.7), fifty splits of fifty. On the static classes alone the gap is 9.61 points, again fifty of fifty. On the dynamic classes it goes the other way by a little, −0.97 (t = −4.8): the gravity-removed input is slightly better at telling walking from stairs. Without the gyro the picture is the same but larger: total only beats body only by 7.89 overall and by 15.10 on static postures.

![A sensor block on a dark platform with one raw accelerometer trace split into a slow gravity curve and a fast motion ripple, with a coin stack beside each](./thumbnail.jpg)

## Gravity is the posture channel

The gravity-only arm explains the rest of the table. Three channels of a 0.3 Hz signal, which is close to a constant vector per window, score 77.7 on sitting, standing and lying and 38.2 on the three walking classes, which is near chance for three classes. That is what the dataset's gravity estimate is: the orientation of the phone, and nothing about how it is moving. For the static postures the orientation is nearly the whole signal. A phone on the waist of someone standing points one way, on someone lying down another, and sitting is in between. The [leave-one-subject-out post](/posts/har-loso-error-analysis/) found that 86% of the model's errors were sitting versus standing, and this is the channel that distinction lives in.

So removing gravity removes the posture. The body-only model is still at 96.4 on the dynamic classes, within a point of the full input, and drops to 72.7 on the static ones. The 0.3 Hz filter doesn't take anything the model needed for walking; it takes the one thing the model needed for not walking.

The split option, all nine channels, is 0.47 points ahead of the raw six (t = −3.6 for the six-channel arm, 18 wins of 50), with most of that on the dynamic classes. I read that as the model saving a little capacity when the separation is done for it, but it is a small effect next to the five points and it costs three channels. On the worst held-out subject the gap is −1.59 with t = −2.3 and 18 wins of 50, which with a per-split spread of nearly five points I wouldn't lean on.

![Three phone outlines at the three static postures, each with a downward gravity arrow and its projection on the device axis, beside horizontal bars for the seven channel sets](./figure-1.jpg)

## What I'd do with this

If the task includes static postures, keep gravity in. Feeding the raw accelerometer costs nothing and is within half a point of the best input here. If you have a low-pass gravity estimate anyway, feeding it as extra channels next to the raw signal is the best arm in the table, but only by half a point. Removing gravity and feeding the residual is the one option that clearly hurts, and it hurts exactly where this task is already weakest.

The case for removing it is orientation invariance: a model that doesn't see gravity can't overfit to how a device was worn. That argument is real for tasks where the activities are all dynamic, or where devices are mounted in many orientations. On this dataset, with one waist mount and three static classes, it is worth about five points in the wrong direction. The gyro-only arm is a reminder of the same thing from the other side: 91.9 on walking classes, 64.1 on static ones, because a gyro at rest reads zero whatever the posture.

Caveats. One dataset with a single waist-mounted phone, one small CNN, one training budget, and the gravity estimate is the dataset's own filter rather than one I tuned. The dynamic-class advantage of the gravity-removed input is small and I haven't checked whether it survives a different filter cutoff. I also didn't test the thing people actually worry about, which is a model trained on one mounting orientation and tested on another; keeping gravity could lose there, and this table says nothing about it.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
