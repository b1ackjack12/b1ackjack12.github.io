---
title: "Label smoothing's accuracy gain is all there at 0.02; higher doses only hurt calibration"
description: "Five label-smoothing doses on the Adam recipe, five seeds each. Accuracy jumps +0.4 at 0.02 and stays flat to 0.2, while ECE goes 2.82 to 1.21 at 0.02 and then climbs to 14.69."
seoTitle: "Label Smoothing Dose-Response: Accuracy Saturates at 0.02"
seoDescription: "A five-point sweep: the accuracy gain arrives at the smallest dose, calibration gets monotonically worse after it, and 0.1 is the wrong default."
series: "training-knobs"
slug: "label-smoothing-dose-response"
date: 2026-09-30
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "label smoothing", "calibration", "hyperparameters", "training"]
---

In the [calibration post](/posts/label-smoothing-calibration-measured/) I found that label smoothing at the standard 0.1 bought +0.41 accuracy on my CIFAR-10 ResNet18 and paid for it by tripling calibration error, a 9-point confidence correction applied to a 2.4-point problem. The follow-up is the one that worked for [rotation augmentation](/posts/imu-rotation-angle-sweep/): stop arguing about the value and sweep it. Five doses on the Adam recipe, 0 and 0.1 from the earlier runs plus fresh five-seed arms at 0.02, 0.05 and 0.2, each measured for accuracy, mean confidence, 15-bin ECE and NLL.

The sweep reuses the calibration harness and only adds the three new doses:

```python
from calibration_bench import run

DOSES = [0.02, 0.05, 0.2]
SEEDS = range(5)
```

## Two curves that don't track each other

| dose | accuracy | mean confidence | ECE | NLL |
|---|---|---|---|---|
| 0.0 | 89.72 ±0.25 | 92.5 | 2.82 | 0.311 |
| **0.02** | **90.11 ±0.13** | 90.6 | **1.21** | **0.302** |
| 0.05 | 90.08 ±0.12 | 87.9 | 2.78 | 0.320 |
| 0.1 | 90.13 ±0.34 | 83.9 | 6.38 | 0.358 |
| 0.2 | 90.28 ±0.16 | 75.6 | 14.69 | 0.445 |

The accuracy column is a step function: one jump of ~+0.4 between dose 0 and dose 0.02, then flat across a 10x range of doses, 90.08 to 90.28, differences within seed noise. Whatever label smoothing does for top-1 accuracy is finished at the smallest dose I tried. The confidence column, meanwhile, never stops moving. Every increment takes another few points of confidence off the same model, roughly linearly, down to one that's right 90% of the time while claiming 76. The two effects bundled as "label smoothing" are separate things on separate curves, a saturating accuracy benefit and a non-saturating confidence deflation, and the standard dose of 0.1 sits where the first has long finished and the second is doing damage.

That does rescue the usual claim, at exactly one point. At 0.02 the deflation roughly matches the baseline's +2.8 overconfidence: ECE improves from 2.82 to 1.21, NLL hits its best value on the curve, and the confidence gap shrinks to half a point. "Label smoothing improves calibration" is true of the matched dose, not of the technique.

![A seasoning curve: one pinch transforms the dish, and every spoonful after that only makes it saltier without making it tastier](./figure-1.jpg)

## Where 0.1 came from

The 0.1 default is inherited from the Inception-v3 paper that introduced smoothing for 1000-class ImageNet, and class count is what doesn't survive the copy-paste. Smoothing 0.1 spreads its mass over the wrong classes, so on ImageNet each wrong class receives 0.0001 of target probability, while on my 10 classes each receives 0.01, a hundred times harder a squeeze on the true-class logit gap for the same number. Under that reading, my 0.02 on 10 classes and the canonical 0.1 on 1000 might be the same medicine at class-count-adjusted dosage. That's an interpretation, not a rule; this is one dataset, one model, one budget, and I haven't run the 1000-class version. The direction of the error is clear enough though: copying `label_smoothing=0.1` into a 10-class problem imports a dose tuned for a different regime.

Two housekeeping notes. The [stacking recipe](/posts/stacking-the-months-wins/) gets a patch: swapping its 0.1 for 0.02 keeps the accuracy (90.11 vs 90.17 there, same within noise) and gives it the best probability profile on the curve, so its TTA averaging and any confidence gates work on honest numbers. And consistent with that post's noise finding, the three new smoothed arms have roughly half the baseline's seed noise (±0.12–0.16 vs ±0.25), though the 0.1 arm sits at ±0.34. The knob was fine; the number in it was tuned for a problem with a hundred times more classes.

## References

- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
