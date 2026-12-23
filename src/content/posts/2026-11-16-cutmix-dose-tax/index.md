---
title: "CutMix's confidence tax is proportional to dose; a quarter dose keeps the accuracy"
description: "CutMix at p = 0.25, 0.5 and 1 for 40 epochs on five paired seeds. The clean-image confidence gap runs 1.8 / 5.0 / 10.4, all three doses gain about half a point of accuracy, and p = 0.25 lands at ECE 1.76 with no temperature."
seoTitle: "CutMix Dose-Response: Confidence Tax Scales With p"
seoDescription: "CutMix at p = 0.25, 0.5 and 1 for 40 epochs: the clean-image gap runs 1.8 / 5.0 / 10.4 points, half a dose keeps the accuracy, and p=0.25 has ECE 1.8."
series: "cutmix-tax"
slug: "cutmix-dose-tax"
date: 2026-11-16
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "cutmix", "augmentation", "calibration", "statistics"]
---

In the [80-epoch run](/posts/cutmix-80-epoch-tax-plateau/) always-on CutMix on CIFAR-10 was left with a confidence shortfall that training couldn't reach: about ten points under the baseline on clean images, and about ten under what its own soft labels asked for on patched ones, unchanged from 40 to 80 epochs while every measure of fit kept improving. I've been calling that shortfall the tax. A floor that budget can't lower must be set by something budget doesn't touch, and the one knob I hadn't varied is the dose, the probability `p` that a batch gets patched at all. A model trained at p = 1 never sees a clean image with a hard label. At p = 0.5 half its batches are ordinary one-hot training, so my prediction was that the clean-image gap should collapse to a few points, with the patched deficits narrowing alongside.

Ten more models test it: CutMix at p = 0.25 and p = 0.5, 40 epochs, the [usual recipe](/posts/sgd-vs-adam-fixed-budget/), five seeds paired with the 40-epoch baseline and p = 1 arms [already on disk](/posts/cutmix-patch-obedience-probe/), every model probed on the identical patched copy of the test set. The applied fraction was logged at 25.2% and 50.0% of batches, as configured. The dose gate:

```python
if np.random.rand() < p_apply:  # same draw as cutmix_bench
    n_cm += 1
    lam = float(np.random.beta(1.0, 1.0))
    idx = torch.randperm(x.size(0), device=device)
    H, W = x.size(2), x.size(3)
    x1, y1, x2, y2 = P.rand_bbox(H, W, lam)
    x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam_eff = 1.0 - (x2 - x1) * (y2 - y1) / (H * W)
    out = model(x)
    loss = lam_eff * crit(out, y) + (1.0 - lam_eff) * crit(out, y[idx])
else:
    loss = crit(model(x), y)
```

## Four doses

| dose p | accuracy (paired Δ vs baseline) | clean conf | mean requested conf | clean gap vs baseline | ECE | obedience error | slope | dominant-class hits |
|---|---|---|---|---|---|---|---|---|
| 0 | 92.73 | 96.7 | 100 | 0 | 4.00 | 32.2 | 1.22 | 66.9 |
| 0.25 | 93.20 (**+0.48**, t = +3.7, 5/5) | 94.9 | 93.3 | **1.8** | **1.76** | 28.0 | 1.12 | 71.9 |
| 0.5 | 93.22 (**+0.49**, t = +3.4, 5/5) | 91.7 | 86.6 | **5.0** | 2.07 | 24.1 | 1.06 | 74.4 |
| 1.0 | 93.07 (+0.34, t = +4.2, 5/5) | 86.3 | 73.1 | **10.4** | 6.82 | 18.5 | 0.95 | 77.6 |

Mean requested confidence is `(1 − p) · 100 + p · 73.1`, the average of what the labels asked for across training; 73.1 is the logged request of the always-on sampler from [the original CutMix post](/posts/cutmix-measured/). Obedience error is the mean absolute gap between what the model delivers on the dominant class of a patched image and that request. Paired against p = 1: p = 0.25 is +0.13 accuracy (t = +1.0), +8.6 clean confidence (t = +14.4), −5.1 ECE (t = −15.8), +9.5 obedience error (t = +25.9), −5.7 dominant-class hits (t = −16.7). Patched deficits at requested 55 / 65 / 75 / 85 / 95: p = 0.25 gives −9.4 / −6.6 / −2.0 / −2.8 / −6.3; p = 0.5 gives −9.0 / −6.5 / −3.3 / −4.4 / −8.1; p = 1 gives −10.4 / −9.8 / −8.8 / −10.4 / −13.6.

![Four rows of picture tiles with zero, one, two and four orange patches, each row with a glowing bar that falls further short of its marker as the patches multiply](./figure-1.jpg)

## Proportional, not collapsing

The prediction was right in direction and wrong in its adjective. The clean gap doesn't collapse at half dose, it halves: 10.4 at p = 1, 5.0 at p = 0.5, 1.8 at p = 0.25, a line through the origin with a slope of about ten points per unit of dose. Set against the requested column, the same line reads as a pass-through rate. The labels' average request falls 27 points from p = 0 to p = 1, the delivered clean confidence falls 10.4, so the model passes roughly forty percent of the label-side deflation through to images that carry no patch and absorbs the rest. The rate is roughly stable across doses, 27 percent at the quarter dose, 37 at the half, 39 at the full. That also explains the floor in the budget sweep: budget changes how well the model fits each soft target, the sixty percent it absorbs, and the forty percent that leaks onto clean images was never a fitting error. The [original CutMix post](/posts/cutmix-measured/) called `p` a linear dial on requested confidence at 10 epochs. At 40 it's still linear, with a smaller gear ratio.

One detail the means hide: the half-dose arm is the noisiest. Its five seeds deliver clean confidences from 89.6 to 93.6 and ECEs from 0.85 to 3.68, a spread three times the full-dose arm's, so the model nearest the honest line (confidence equal to accuracy) is also the one whose seed decides which side of it it lands on. The quarter dose is tight (94.4 to 95.5) and lands at ECE 1.76, the best native calibration of any 40-epoch model in this series, within half a point of the [label-smoothing optimum](/posts/label-smoothing-dose-response/) from the 10-epoch posts, and reached without the temperature [the full-dose model needs](/posts/cutmix-temperature-tax/).

## What the dose buys, and what it costs

The accuracy column is flat. All three doses beat the baseline at 40 epochs, by half a point at the two partial doses and a third of a point at the full one, and the partial-versus-full differences are inside the noise (t ≈ 1). A quarter of the batches does all of it. The obedience columns run the other way: obedience error on patched inputs falls monotonically with dose, 32 → 28 → 24 → 18.5, the response slope walks from the baseline's over-steep 1.22 down to proportional, and the dominant-class hit rate (can the model say which of two objects owns more of an occluded image) climbs 67 → 72 → 74 → 78. Those are the [occlusion skills](/posts/cutmix-patch-obedience-probe/) that budget bought the full-dose model, and every doubling of the dose buys roughly the same increment, with no sign of saturation at p = 1.

So the dial trades two things. The accuracy gain is cheap and saturates immediately. The occlusion robustness is linear in dose, and the confidence tax is linear in dose too, as the price of the robustness rather than the accuracy. If you want a model that is accurate and calibrated on clean inputs, train at p = 0.25: full accuracy win, native ECE under 2, no post-hoc repair. If you want a model that handles occluded inputs honestly, train at p = 1 and [temperature-scale it for clean use](/posts/cutmix-temperature-tax/). The shipping default of p = 0.5 is the compromise I'd pick from this table too, though its calibration is the least seed-stable of the four.

What I didn't test: other datasets, other models, budgets other than 40 epochs, box distributions other than the sampler's own. Three doses of one augmentation, five seeds. The confidence tax is proportional to dose at a pass-through near forty percent, the accuracy gain is not proportional to dose, and the occlusion skill is. Next I want to know whether the pass-through rate belongs to the architecture or to the data; the same four doses on the [IMU classifier](/posts/har-augmentation-fifty-splits/) would say which.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
