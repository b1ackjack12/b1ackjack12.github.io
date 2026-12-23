---
title: "On IMU data CutMix passes through a third as much confidence tax as on CIFAR"
description: "Four CutMix doses on an IMU activity classifier, fifty paired subject splits. The confidence tax is still proportional to dose, but pass-through is 20 / 15 / 13 percent against 27 / 37 / 39 on CIFAR."
seoTitle: "1-D CutMix on IMU Data: A Third of the Image Model's Tax"
seoDescription: "Four CutMix doses on an IMU activity classifier, fifty paired subject splits: pass-through 13% vs 39% on CIFAR, and occlusion skill saturates at p=0.25."
series: "cutmix-tax"
slug: "cutmix-dose-imu-pass-through"
date: 2026-11-17
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "cutmix", "augmentation", "calibration", "statistics"]
---

In the [CIFAR-10 dose sweep](/posts/cutmix-dose-tax/) I found that the confidence tax CutMix carries, meaning the drop in a model's mean confidence on clean inputs relative to a baseline trained without it, is proportional to how often you apply it, about ten points per unit of dose. As a pass-through rate (that drop divided by how much the soft labels lowered their request on average) it sat near forty percent at every dose. Is forty percent a property of CutMix, or of the model and data? The cheapest place to ask is the [IMU activity classifier](/posts/har-augmentation-fifty-splits/), whose training runs take three seconds and whose protocol already comes with fifty paired subject splits.

So: the same four doses, 0 / 0.25 / 0.5 / 1, on UCI HAR with the usual recipe (the small 1-D CNN, Adam 1e-3, cosine, 15 epochs, batch 128, nine held-out subjects per split), fifty splits, 200 training runs, eight minutes of GPU. CutMix in one dimension splices a contiguous time segment from a random batch partner into each window, segment length `(1 − λ)·T` with `λ ~ Beta(1, 1)`, soft label by the actual spliced share, applied with probability `p` by the same gate as every [CutMix post](/posts/cutmix-measured/). The probe is the [patched-input probe](/posts/cutmix-patch-obedience-probe/) in 1-D: every held-out window gets its own segment from a fixed RNG, so all four doses in a split are scored on the identical spliced set. The sampler's mean requested confidence is 71.3, within two points of the image sampler's 73.1. The pass-through calculation:

```python
req_p1 = float(np.mean(req_means))
print(f"\n--- pass-through (probe-sampler request at p=1: {req_p1:.1f}) ---", flush=True)
for p in DOSES[1:]:
    gap = res[0.0][:, 1] - res[p][:, 1]
    deflation = 100.0 - ((1 - p) * 100.0 + p * req_p1)
    pt = gap / deflation
    t = pt.mean() / (pt.std(ddof=1) / np.sqrt(len(pt)))
    print(f"p={p:<4}: requested mean {100-deflation:.1f}, clean gap {gap.mean():.2f} (sd {gap.std(ddof=1):.2f}), "
          f"pass-through {100*pt.mean():.1f}% (sd {100*pt.std(ddof=1):.1f}, t = {t:.1f})", flush=True)
```

## Four doses, fifty splits

| dose p | accuracy (paired Δ vs baseline) | clean conf | conf − acc | clean gap vs baseline | pass-through | ECE | obedience error | slope | dominant-class hits |
|---|---|---|---|---|---|---|---|---|---|
| 0 | 92.65 | 95.2 | **+2.6** | 0 | — | 4.06 | 21.3 | 0.86 | 83.6 |
| 0.25 | 92.79 (+0.15, t = +2.5, 32/50) | 93.8 | +1.0 | **1.4** | **19.5%** | 3.39 | 16.4 | 0.95 | 85.4 |
| 0.5 | 92.79 (+0.14, t = +2.0, 28/50) | 93.0 | +0.3 | **2.2** | **15.3%** | 3.23 | 15.0 | 0.97 | 85.6 |
| 1.0 | 92.80 (+0.15, t = +1.6, 31/50) | 91.4 | −1.4 | **3.9** | **13.4%** | 3.78 | 13.4 | 0.98 | 85.7 |

Pass-through is the clean-confidence gap divided by the labels' average deflation at that dose, `(1 − p)·100 + p·71.3`, computed per split and then averaged. Obedience error is the mean absolute gap between the confidence the model gives the dominant class of a spliced window and the share of the window that class owns. Every confidence and obedience delta against the baseline is 0/50 or 50/50 with |t| above 25; the accuracy and ECE deltas are the small ones. Patched deficits at requested 55 / 65 / 75 / 85 / 95 for the full dose: −8.2 / −12.3 / −9.7 / −6.0 / −3.8.

![Four stacked sensor traces with zero, one, two and four spliced segments, each beside a small coin stack that grows only slowly](./figure-1.jpg)

## Still proportional to dose, at a third of the rate

The shape survives: 1.4 / 2.2 / 3.9 points of clean confidence at a quarter, half and full dose, a line through the origin again. The slope doesn't. It's about four points per unit of dose against ten on CIFAR, and as a pass-through rate 20 / 15 / 13 percent against 27 / 37 / 39. The IMU model absorbs roughly six-sevenths of what its labels withhold and leaks the rest onto clean windows; the image model leaked more than a third. So the number the CIFAR post was built around is not a constant of the augmentation. The difference is a factor of three.

One smaller thing fifty splits can resolve that five seeds couldn't: the rate isn't quite flat in dose. On HAR it falls as the dose rises, with the quarter dose passing through 6 points more than the full dose (t = +11.4, 49/50 splits), so the tax is mildly concave in `p`. On CIFAR it rose, 27 to 39, though with five seeds I wouldn't bet on that direction.

![Two platforms, one with a patched picture tile and a tall coin stack, the other with a spliced sensor trace, a small coin stack and a watch](./thumbnail.jpg)

## A tax on a model that was already over-confident

The two tasks part ways in a second direction. The CIFAR baseline at 40 epochs was honest to within half a point, so every point of tax was a point of under-confidence. The HAR baseline is over-confident by 2.6 points, 95.2 confidence on 92.7 accuracy, in 41 of 50 splits, the [subject-split story](/posts/har-subjects-vs-hours/) in miniature: a model that fits its training subjects and meets nine strangers at test time. A tax paid against that gap is calibration, not damage. The quarter dose takes the over-confidence to +1.0, the half dose to +0.3, and the full dose crosses the honest line (confidence equal to accuracy) to −1.4; ECE follows, 4.06 → 3.39 → 3.23 → 3.78. Both partial doses improve ECE on the baseline (t = −4.8 and −3.8, though with the wide split-to-split spread they win only 39 and 35 of 50), the full dose doesn't (t = −0.9, 27/50), and the half dose beats the full dose directly (t = −3.3). On this task the dial has an honest setting in the middle of its range.

Accuracy is a quarter of the image story. All three doses add 0.15 points, dose-independent again, but the evidence is thin: t = 2.5 at the quarter dose, 1.6 at the full, 28–32 wins of 50. That is exactly [scaling augmentation's](/posts/har-augmentation-fifty-splits/) +0.15 and well under [rotation's](/posts/imu-augmentation-measured/) +0.35. The worst-subject column reads +0.6 to +0.8 on the mean, but the median is +0.3 and the wins are 26 of 50 with six ties, a hint rather than a result. Rotation's +1.55 at t = 4.6 remains the tool for the hardest users.

## The occlusion skill saturates

The full dose earned its keep on CIFAR because obedience error and the dominant-class hit rate improved linearly in dose with no sign of saturation. On HAR the skill arrives early. The baseline already obeys fairly well, obedience error 21.3 against the image baseline's 32.2, and its response slope is under-steep, 0.86 against the image model's over-steep 1.22. The quarter dose takes obedience error to 16.4, which is 61% of the full-dose improvement; the half dose takes 80%. Dominant-class hits go 83.6 → 85.4 → 85.6 → 85.7: the quarter dose captures 86% of the full-dose gain, and the half dose is statistically indistinguishable from the full (t = −0.8). Meanwhile the tax keeps growing linearly. A saturating skill for a linear tax is a trade no setting of the dial above about a half can win, where on images `p = 1` bought linear skill for linear tax.

## Why the rate might differ, and how to check

This experiment changed the data and the architecture at once, so it can't say which one owns the factor of three. But the architecture is a good suspect. The 1-D CNN's three conv layers see 26 of the window's 128 samples, half a second of a [2.56-second window](/posts/har-window-length-measured/), and then average over time before the classifier. Its logit is an average of local verdicts, each from a fifth of the window, so a spliced segment contributes in proportion to its length whether or not anyone trained the model to count that way. That would explain why the untrained baseline is already under-steep and obeys patches better than a ResNet does, and a model that gets proportionality for free has little to learn from the soft labels that could spill onto clean inputs. ResNet-18 on a 32-pixel image covers the whole image several layers before its pooling; proportionality there has to be learned, and what it learns is a global discount that clean images pay too.

That's a hypothesis with a three-second test: the same four doses on the same data with the average pool replaced by a classifier that sees the whole window at once. If the pass-through climbs toward the image model's forty percent, the rate belongs to the receptive field. If it stays near fifteen, it belongs to the data. Caveats: one sensor dataset, one small model, one budget, three doses of a 1-D CutMix, fifty subject splits with the wide per-split spread this dataset always carries. What I'd keep: the tax is proportional to dose on a second task and modality, the pass-through rate is a third as large here, a partial dose against an over-confident baseline is a calibration rather than a cost, and the occlusion skill saturates on signals at a quarter dose.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
