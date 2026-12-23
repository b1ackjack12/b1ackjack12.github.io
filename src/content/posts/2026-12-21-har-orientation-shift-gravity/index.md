---
title: "Keeping gravity costs orientation robustness; rotation augmentation buys most of it back"
description: "UCI HAR, fifty paired subject splits, test windows rotated 15 to 90 degrees. The raw-accelerometer model falls below the gravity-removed one at 30 degrees; training with random rotations up to 30 degrees moves that crossover out to 60."
seoTitle: "Does Keeping Gravity Break HAR Under Device Rotation?"
seoDescription: "UCI HAR, test windows rotated 15 to 90°: raw accelerometer input loses to gravity-removed input from 30°; ±30° rotation augmentation restores its lead to 60°."
series: "imu-har"
slug: "har-orientation-shift-gravity"
date: 2026-12-21
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "har", "sensors", "augmentation", "robustness"]
---

[Two weeks ago](/posts/har-accelerometer-gravity-channels/) I found that removing gravity from the accelerometer cost my activity-recognition model about five points, because the gravity vector is what separates sitting from standing from lying. The post ended with the obvious objection: the usual reason to remove gravity is orientation invariance. A model that reads the gravity vector is reading how the phone was mounted, and if the phone is mounted differently at test time, that advantage could turn into a liability. I hadn't measured it. This is the measurement.

## Setup

Same harness as before: UCI HAR, a three-layer 1-D CNN, 15 epochs, fifty paired subject splits with nine held-out subjects each. Three inputs: all nine channels, raw accelerometer plus gyro (gravity kept), and the dataset's gravity-removed accelerometer plus gyro. Each input is trained two ways, with no augmentation and with random rotations of up to 30 degrees about random axes, the setting the [rotation sweep](/posts/imu-rotation-angle-sweep/) picked in September. That is six models per split, 300 training runs, ten minutes.

The orientation shift is a rotation of the test windows: every window gets its own random axis and a fixed angle, 15, 30, 60 or 90 degrees, with the same rotations for all six models in a split. The rotation is applied to the raw signals before per-channel standardisation, and the same matrix is applied to every xyz triad in the window, so the gravity estimate rotates with the raw accelerometer and the gravity-removed channels stay equal to raw minus gravity. It is what you would see if the phone had been clipped on at a different angle.

```python
def rotate_triads(x, R):
    """x (B, 3k, T) raw channels in xyz triads, R (B, 3, 3): same rotation for every triad of a window."""
    B, C, T = x.shape
    xt = x.view(B, C // 3, 3, T)
    return torch.einsum("bij,btjl->btil", R, xt).reshape(B, C, T)
```

and at train time, for the augmented arms:

```python
if rot_deg > 0:
    xb = rotate_triads(xb, random_rotations(xb.shape[0], rot_deg, dev))
xb = (xb - mean) / std
```

## Accuracy against test rotation

| input | train aug | 0° | 15° | 30° | 60° | 90° |
|---|---|---|---|---|---|---|
| all9 | none | 92.69 | 87.46 | 77.87 | 56.42 | 41.42 |
| all9 | rot ±30° | **93.46** | **91.04** | **86.73** | **74.19** | 54.82 |
| raw accel + gyro | none | 92.21 | 86.15 | 73.47 | 49.91 | 36.77 |
| raw accel + gyro | rot ±30° | 92.99 | 90.49 | 86.29 | 71.99 | 50.79 |
| gravity removed + gyro | none | 87.62 | 86.03 | 81.83 | 65.28 | 50.20 |
| gravity removed + gyro | rot ±30° | 87.29 | 86.05 | 83.00 | 71.44 | **58.11** |

The first column reproduces the earlier post: raw beats gravity-removed by 4.59 points (t = 13.6, 48 of 50 splits). Then the phone tilts and the lead disappears fast. At 15 degrees the two are tied (+0.12, t = 0.4). At 30 degrees the raw model is 8.36 points behind (t = −18.3, zero wins in fifty), at 60 degrees 15.37 behind, at 90 degrees 13.43 behind. The objection was right. The gravity vector that carries the posture also carries the mounting, and a model trained on one mounting is lost once the vector moves far enough.

![Five sensor blocks on a dark platform tilting further from left to right, each with a gravity arrow pointing straight down, and two rows of coin stacks behind them that shrink with the tilt](./thumbnail.jpg)

Two things in the unaugmented rows are worth noticing before the fix. First, the gravity-removed model is not invariant either. It drops from 87.6 to 50.2 across the sweep, because rotation moves the gyro and the body-acceleration axes just as much as it moves gravity; removing gravity only removes the biggest single cue, not the dependence on axes. Second, at 90 degrees everything is in the 37 to 50 range. A quarter turn is a different sensor placement, and no choice of input survives it on its own.

## Rotation augmentation

Training with random rotations up to 30 degrees changes the picture for the raw input more than for any other arm. The gains over the unaugmented raw model are +0.78 at 0 degrees (t = 3.1, 34 of 50), then +4.34, +12.82, +22.09 and +14.02 at 15, 30, 60 and 90 degrees, every one of those fifty of fifty. The augmented raw model stays ahead of the augmented gravity-removed model out to 30 degrees (+3.28, t = 11.5, 48 of 50), ties it at 60 (+0.55, t = 1.8), and loses at 90 (−7.32, zero wins). The crossover moved from somewhere between 15 and 30 degrees to somewhere between 60 and 90.

The comparison I'd actually make in practice is "keep gravity and augment" against "remove gravity": the augmented raw model against the plain gravity-removed one. That is +5.36, +4.46, +4.46, +6.72 and +0.59 (t = 1.5) across the five angles. Keeping gravity and augmenting is never worse, and it is four to seven points better everywhere short of a quarter turn.

![Six accuracy-against-angle curves, three colours for the three inputs, solid lines for rotation-augmented models and dashed for unaugmented, all falling from left to right with the dashed raw-input lines falling fastest](./figure-1.jpg)

The gravity-removed input gains much less from the same augmentation: −0.33 at 0 degrees (t = −1.9), +1.17 at 30, +6.16 at 60, +7.91 at 90. It has less to learn from rotations because it already lacks the cue rotations disturb most. At 90 degrees it is the best model in the table at 58.1, which is also the only cell where it wins.

All nine channels with augmentation is the best arm at every angle except 90: 93.46, 91.04, 86.73, 74.19. Against the augmented raw six-channel input it is +0.47, +0.55, +0.44, +2.20 and +4.02, and the two bigger gaps are 47 and 48 wins of 50. Having the gravity estimate as its own channels seems to help the model separate what rotates together from what does not, but the effect is small until the tilt is large.

## What I'd do with this

If the device is mounted the same way in training and in use, keep gravity; that was the earlier result and it holds here at 0 degrees. If the mounting can vary by a few tens of degrees, still keep gravity, and train with random rotations at least as large as the variation you expect. Rotation augmentation at ±30 degrees cost nothing at 0 degrees in the raw arm (it gained 0.8 points there) and recovered 13 to 22 points at 30 to 60. Removing gravity is the wrong tool for this: it gives up five points at the nominal orientation to buy a robustness it doesn't fully deliver, and augmentation buys more of the robustness without giving up the five points.

If the mounting can be anything, including a quarter turn, this table says none of these models is good enough, and the honest answer is training data recorded at those orientations, or augmentation that covers the full range, which I haven't tested.

Caveats. One dataset with one waist-mounted phone, one small CNN, one budget. The test rotation uses a random axis per window, which is a stronger shift than a device that only tilts in one plane. I augmented at ±30 degrees only; a wider range would presumably move the 90-degree column and might cost something at 0 degrees, and that is the next thing to sweep. The rotation here is applied to the raw signals before standardisation, which differs from the September rotation post, where it was applied after, so the two posts' augmentation arms are not the same experiment.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
