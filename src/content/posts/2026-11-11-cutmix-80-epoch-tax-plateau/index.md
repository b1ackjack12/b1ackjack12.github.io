---
title: "At 80 epochs CutMix wins on accuracy but its ten-point confidence tax stays put"
description: "Baseline and always-on CutMix at 80 epochs on five paired seeds. CutMix beats the baseline by 0.75 (t = 7, 5/5), but the clean-image confidence gap went 16.8, 10.4, 9.6 across 10, 40 and 80 epochs and has stopped falling."
seoTitle: "CutMix at 80 Epochs: Accuracy Win, Confidence Tax Plateau"
seoDescription: "Doubling the budget to 80 epochs: CutMix beats the baseline by 0.75 (t = 7), but the clean-image confidence gap stalls at 9.6 points. A ceiling."
series: "cutmix-tax"
slug: "cutmix-80-epoch-tax-plateau"
date: 2026-11-11
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "cutmix", "augmentation", "calibration", "statistics"]
---

Two earlier posts left me with two predictions about always-on CutMix on CIFAR-10. From the [budget sweep](/posts/cutmix-budget-crossover/): the accuracy gap against the baseline, −3.1 at 10 epochs and +0.1 at 40, should become a point-sized win by 80. From the [obedience probe](/posts/cutmix-patch-obedience-probe/) and the [temperature post](/posts/cutmix-temperature-tax/): the model's roughly ten-point confidence shortfall, which I've been calling a uniform tax because it shows up on patched and clean inputs alike, was a residue of under-fitting and should keep falling as the budget grew. So I trained baseline and always-on CutMix at 80 epochs, five paired seeds, the same [tuned Adam recipe](/posts/sgd-vs-adam-fixed-budget/) with the cosine schedule stretched to fit, and ran each model through the clean test set and the fixed per-image patched copy the last two posts used. Ten models, about ten minutes each.

Terms, for anyone landing here first: the soft label on a patched image "requests" a confidence equal to the share of the image the dominant class owns; obedience error is the mean absolute gap between what the model delivers on that class and that request; the clean gap is the baseline's mean confidence on unpatched test images minus CutMix's.

## Three budgets, one table

| budget | accuracy baseline / CutMix (paired Δ) | clean conf baseline / CutMix (gap) | CutMix obedience error | CutMix slope | CutMix deficit at requested 55 / 65 / 75 / 85 / 95 | dominant-class hits CutMix / baseline |
|---|---|---|---|---|---|---|
| 10 | 90.02 / 86.71 (−3.31, t = −17.5, 0/5) | 92.6 / 75.8 (**16.8**) | 25.2 | 0.83 | −17.4 / −18.3 / −19.4 / −21.4 / −25.0 | 70.3 / 64.6 |
| 40 | 92.73 / 93.07 (+0.34, t = +4.2, 5/5) | 96.7 / 86.3 (**10.4**) | 18.5 | 0.95 | −10.4 / −9.8 / −8.8 / −10.4 / −13.6 | 77.6 / 66.9 |
| 80 | 93.04 / 93.80 (**+0.75**, t = +7.0, 5/5) | 97.2 / 87.7 (**9.6**) | 16.4 | 0.95 | −9.6 / −9.0 / −7.8 / −9.6 / −12.5 | 79.7 / 66.6 |

Paired by seed across the doubling from 40 to 80, CutMix: accuracy +0.73 (t = +8.3), obedience error −2.04 (t = −25.1), dominant-class hits +2.10 (t = +13.9), slope +0.002 (t = +0.4), clean confidence +1.38 (t = +3.7), every per-bin deficit about +0.9 (t ≈ 2). The clean-image gap shrank by 6.44 points from 10 to 40 epochs (t = −19.3) and by 0.82 from 40 to 80 (t = −2.7).

The gap deltas come from a small script that parses the probe logs and pairs by seed:

```python
def paired(label, d):
    print(f"{label:48s} {d.mean():+7.3f} (sd {d.std(ddof=1):.3f}) t = {t_of(d):+6.2f} wins {(d > 0).sum()}/{len(d)}")

print("\n=== clean conf gap delta across budgets (paired by seed) ===")
for lo, hi in ((10, 40), (40, 80)):
    g_lo = data[("baseline", lo)][:, 1] - data[("cutmix", lo)][:, 1]
    g_hi = data[("baseline", hi)][:, 1] - data[("cutmix", hi)][:, 1]
    paired(f"gap E{hi} - E{lo}", g_hi - g_lo)
```

![Three running tracks of growing length, each ending in a stack of coins; the stacks shrink from the first track to the second and then stop shrinking](./figure-1.jpg)

## The accuracy prediction came in

The gap walks from a three-point loss through a near-tie to a clear win: −3.31, +0.34, +0.75, with the 80-epoch win carried by all five seeds at t = 7. The baseline is saturating and the CutMix model is not (40-to-80 gains of +0.32 against +0.73), so the gap should keep opening a little. I had predicted a point-sized win at 80 and it came in at three quarters of a point, which I'll call confirmed in direction and roughly in size, given the usual [same-seed noise](/posts/pytorch-same-seed-different-model/) of a couple of tenths. The occlusion skill the probe measures, picking the class that owns more of a patched image, kept climbing alongside: 70 → 78 → 80 percent against a baseline stuck at 67.

## The confidence prediction didn't

The mechanism I had offered was a fit story: a model that can't yet match its area-proportional targets hedges globally, and as fit improves the residue decays toward zero. The support was one data point, the tax falling by about seven points between 10 and 40 epochs, which can't distinguish "decaying" from "falling to a floor". The second doubling settles it. Fit kept improving: obedience error down another two points at t = 25, dominant-class hits up two, accuracy up 0.7. The tax barely moved. The clean-image gap went 10.4 to 9.6, and the patched deficits went from about ten to about nine in every bin. Same doubling of budget, an eighth of the relief. If the tax were a function of fit it would have followed the fit. What I called a residue is a floor the model reached by 40 epochs and has not left.

The shape of the floor: at 80 epochs the CutMix model delivers a clean-image confidence of 87.7 on an accuracy of 93.8, six points under-confident, the same direction as the [label-smoothed models](/posts/temperature-scaling-measured/) from the calibration posts and probably for the same reason. On patched images with a dominant region of 90 percent or more, where the label asks for 95, it delivers 82.5. The baseline didn't move either: 97.2 confidence on 93.0 accuracy, ECE drifting up from 4.0 to 4.25, slope still past proportional.

## What sets a floor, if not fit

A floor that budget can't lower points at the one thing I haven't varied: the dose, meaning the probability that a training batch gets patched at all. Always-on CutMix trains on a patched image with a soft label every single step. It never sees an unpatched image paired with a hard label; the closest it comes is the few percent of boxes small enough to request a target above 95, and on exactly those images it delivers 82. A model whose every training target is a mixture has no example of what full certainty looks like. Ten more runs can check that. At CutMix probability 0.5, half the batches clean with hard labels and half patched, the clean-image gap at 40 epochs should collapse to a few points, and the per-bin deficit on patched inputs should narrow with it. If the gap stays near ten at half dose, I'll need a third story. Either way the ten-point number is not going to be trained away, and the [temperature post's](/posts/cutmix-temperature-tax/) advice stands: on clean inputs one temperature refunds it in full, on patched inputs nothing does.

What I didn't test: other datasets, other models, other doses, anything past 80 epochs, or a probe built from anything but CutMix's own box sampler. Five paired seeds. What I'd keep: budget buys CutMix its accuracy win and its per-example obedience, and it does not buy back the confidence, which plateaus around ten points under the baseline by 40 epochs and looks like a ceiling set by what the labels ever asked for.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
