---
title: "Gaussian jitter made my HAR model worse in five of five subject splits"
description: "Jitter, scaling and rotation measured on UCI HAR under a subject split, five splits each. Scaling and rotation were null; jitter lost 0.74 points on average and lost in every split."
seoTitle: "IMU Augmentation Measured: Jitter Hurt in Every Split"
seoDescription: "Noise, scaling and rotation measured on human activity recognition under a subject split. Gaussian jitter hurt in five of five splits."
series: "imu-har"
slug: "imu-augmentation-measured"
date: 2026-09-03
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensors", "augmentation", "activity recognition", "deep learning"]
---

When I [ranked training knobs](/posts/training-knob-effect-sizes/) on CIFAR, image augmentation landed in the heavyweight tier: turning it off cost 2.2 sigma. I work with inertial sensors, not photos, and wanted to know whether the sensor equivalent carries the same weight. The standard IMU augmentation menu has three items: jitter (add Gaussian noise), scaling (random per-channel amplitude), and rotation (random 3D rotation of the sensor frame). I've applied all three on faith. So: UCI HAR, the [subject-split protocol](/posts/imu-har-subject-vs-random-split/) where test subjects never appear in training, five splits per configuration.

One implementation detail matters for rotation. The nine HAR channels are three xyz-triads (body acceleration, gyroscope, total acceleration), and a physical change in sensor mounting rotates all three by the same matrix, so that's how I apply it: one random rotation per window, shared across triads. I kept the angles small (±15°, plus a ±30° variant) on the reasoning that total acceleration contains gravity, and rotating too far tells the model that lying down looks like standing. The augmentation is this:

```python
def augment(xb, jitter=0.0, scale=0.0, rot_deg=0.0):
    if rot_deg > 0:
        B = xb.shape[0]
        R = random_rotations(B, rot_deg, xb.device)          # same R for all triads
        x = xb.view(B, 3, 3, -1)                              # (B, triad, xyz, T)
        x = torch.einsum("bij,btjl->btil", R, x)
        xb = x.reshape(B, 9, -1)
    if scale > 0:
        xb = xb * (1 + scale * torch.randn(xb.shape[0], xb.shape[1], 1, device=xb.device))
    if jitter > 0:
        xb = xb + jitter * torch.randn_like(xb)
    return xb
```

## Round one: unpaired means

Mean accuracy over five random subject splits (nine held-out subjects each), with the split-to-split standard deviation:

| configuration | accuracy | worst held-out subject (mean) |
|---|---|---|
| no augmentation | 94.45 ±1.59 | 78.8% |
| jitter 0.1σ | 93.72 ±1.43 | 77.2% |
| scaling ±10% | 94.49 ±1.77 | 81.0% |
| rotation ±15° | 94.33 ±1.65 | 80.4% |
| rotation ±30° | 94.25 ±1.83 | 80.2% |
| all three combined | 94.54 ±1.62 | 80.4% |

Read naively, this is a wall of nothing. Every difference is well inside the ±1.6-point noise, which here is dominated by which subjects land in the test set (a lucky draw of easy walkers pushes any config to 97%). By [the seed-noise arithmetic](/posts/seed-noise-vs-real-improvements/) from August, resolving sub-point effects through this would take dozens of splits. On this reading the whole menu is a minor trick, nothing like the 2.2-sigma effect image augmentation has.

## Round two: paired within each split

But every configuration ran on the same five splits with the same seeds, so instead of comparing noisy means I can compare each config against baseline within each split: same test subjects, same initialization, the split-luck variance subtracted out.

Paired like that, scaling and both rotations stay null; the deltas scatter around zero and the sign flips from split to split. Jitter does not. It loses to baseline in five splits out of five, by 0.41, 1.07, 0.85, 0.95, and 0.40 points, a mean of −0.74 with a paired t-statistic of 5.2. Unpaired, that −0.74 was hidden inside the ±1.6 noise; paired, it's unambiguous. The most commonly recommended augmentation in the sensor literature made this model reliably worse.

I think the mechanism is one I've met before. [The LOSO error analysis](/posts/har-loso-error-analysis/) showed HAR's hard margin is sit-versus-stand: static postures whose entire signature is a small, constant difference in how gravity projects onto the sensor axes. Gaussian jitter at 0.1σ is a good way to bury small steady offsets. The image intuition that "noise teaches robustness" assumes the signal is big and the details are decoration. In low-amplitude sensor channels the details are the signal.

![A librarian shaking a shelf of books to make readers more robust, while the fine print in the books blurs away](./figure-1.jpg)

## One column worth a second look

The worst-held-out-subject column of the first table isn't quite null. Scaling lifts it from 78.8% to 81.0%, rotation to 80.4%: small gains at exactly the place subject generalization hurts most, consistent with the idea that these transforms mimic real person-to-person variation in body mechanics and device mounting. The caveat: the scaling gain comes substantially from one split, and five splits can't certify a two-point effect on a per-subject metric. I'd call it a hypothesis worth fifty splits, not a result.

So my advice for IMU work, as of this experiment: don't jitter by default. It's the one intervention here with solid evidence, and the evidence says harm. Scaling and small rotations look like cheap insurance against mounting and physiology variation that this clean lab dataset may not exercise; UCI HAR's harness is fixed to the waist and the subjects follow a script. On messier field data I'd still bet on rotation, but I'd measure first. And when the experiment structure allows pairing, pair: it found a five-sigma effect inside noise twice its size, for zero extra GPU time. The 30 training runs behind this post took 85 seconds total. Sensor models are small enough that there's no excuse for faith-based augmentation.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
