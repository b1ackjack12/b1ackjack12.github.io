---
title: "The CutMix model learns to see the patch but still hedges ten points everywhere"
description: "Twenty trained models fed a fixed patched copy of the CIFAR-10 test set. From 10 to 40 epochs CutMix's obedience error falls 25 to 18.5, but it still delivers about ten points under its label on patched and clean images alike."
seoTitle: "Does the CutMix Model See the Patch? A Patched-Input Probe"
seoDescription: "Every CutMix checkpoint fed a fixed patched test set: obedience error falls 25 → 18.5 from 10 to 40 epochs, but a uniform 10-point hedge stays."
series: "cutmix-tax"
slug: "cutmix-patch-obedience-probe"
date: 2026-11-10
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "cutmix", "augmentation", "calibration", "statistics"]
---

In the [budget sweep](/posts/cutmix-budget-crossover/) I found that CutMix's mean confidence on clean test images drifted from 76 to 86 as the schedule went from 10 to 40 epochs, while the confidence its soft labels requested (the probability the label puts on the dominant class, averaged over the sampler) stayed at 73 throughout. I explained the drift with a story I liked more than I had earned: given budget, the model learns to see the patch, and once it can see a test image has no patch nothing asks it to hedge. That makes two predictions I hadn't tested. On patched inputs the model should follow its area-proportional label more precisely as budget grows, slope toward 1 and per-example error toward 0. And the clean-image hedge should disappear faster than the patched-image shortfall. So I built a probe.

Every model (baseline and always-on CutMix, 10 and 40 epochs, five paired seeds each, same [tuned Adam recipe](/posts/sgd-vs-adam-fixed-budget/) and box sampler as the last three posts) is evaluated on a fixed patched copy of the CIFAR-10 test set. Each of the 10,000 images gets its own `lam ~ Beta(1,1)` box filled from another test image, with the probe's RNG seeded once so all twenty models see identical pixels. For each image I know what CutMix's label would have requested, `max(lam_eff, 1 − lam_eff)` on the class owning the larger region, and I compare it to what the model delivers, the probability it assigns to that dominant class. "Obedience" from here on means how closely delivered tracks requested, summarized as the least-squares slope of delivered on requested, the mean absolute obedience error, the delivered confidence per requested-confidence bin, and how often the argmax lands on the dominant class. Same-class pairs (about 10%) carry no information and are dropped, leaving 8,968 probes per model. A first version used one box per batch of 512 and gave bins too lumpy to read; everything below is per-image.

The per-image part of the probe looks like this:

```python
for i in range(B):
    lam = float(rng.beta(1.0, 1.0))
    x1, y1, x2, y2 = rand_bbox(H, W, lam, rng)
    mask[i, :, y1:y2, x1:x2] = True
    lam_eff[i] = 1.0 - (x2 - x1) * (y2 - y1) / (H * W)
xp = torch.where(mask, x[idx], x).to(device, non_blocking=True)
y = y.to(device); yg = y[idx.to(device)]
le = torch.tensor(lam_eff, device=device)
dom = torch.where(le >= 0.5, y, yg); guest = torch.where(le >= 0.5, yg, y)
keep = dom != guest  # same-class pairs carry no information; drop them
```

## The obedience panel

| model | slope (req → delivered) | obedience error | delivered conf at requested 55 / 65 / 75 / 85 / 95 | dominant-class hit rate | clean conf |
|---|---|---|---|---|---|
| baseline E10 | 1.16 | 31.7 | 39.5 / 49.7 / 64.1 / 74.8 / 83.8 | 64.6 | 92.6 |
| CutMix E10 | 0.83 | 25.2 | 37.6 / 46.7 / 55.6 / 63.6 / 70.0 | 70.3 | 75.8 |
| baseline E40 | 1.22 | 32.2 | 41.9 / 53.5 / 69.3 / 80.1 / 88.5 | 66.9 | 96.7 |
| CutMix E40 | **0.95** | **18.5** | 44.6 / 55.2 / 66.2 / 74.6 / 81.4 | **77.6** | 86.3 |

Paired across seeds, CutMix E40 − E10: slope +0.120 (t = +23.4), obedience error −6.68 (t = −48.0), dominant-class hits +7.34 (t = +34.4), all five of five. Baseline E40 − E10: slope +0.062, obedience error **+0.48** (t = +2.8), hits +2.30.

![Three quilt squares with a growing navy patch, each wired to a gauge whose needle follows the patch size](./figure-1.jpg)

## The half that held

The CutMix model does learn the patch. At 10 epochs its response to patch size is flatter than the label's (slope 0.83); at 40 it's within five percent of proportional (0.95), and the per-example obedience error dropped from 25 to 18.5 points. It also got better at saying which of two objects owns more of an image, landing on the dominant class 77.6% of the time against the baseline's 66.9%, a gap that widened from 5.7 points at E10 to 10.7 at E40. The baseline, which never saw a patch in training, learned none of this. Its obedience error went slightly up with budget, and its slope went further past proportional, from 1.16 to 1.22. Handed an image that is 55% frog and 45% truck, the baseline gives frog 41.9, so it flips to the intruder nearly half the time, while an image that's 95% frog gets 88.5, essentially its clean-image confidence. A patch is either invisible or a replacement, with little in between. CutMix's whole curriculum is the in-between, and by 40 epochs the model has it: 44.6 at 55, 81.4 at 95, a line of slope 0.95.

So budget buys per-example obedience, at a t-statistic in the twenties, and with it the occlusion skill that presumably [pays for CutMix's accuracy](/posts/cutmix-budget-crossover/) on long schedules.

## The half that failed

Now read the bins as deficits from the request. CutMix E10 delivers 17 to 25 points under what its label asked at every patch size. CutMix E40 delivers 10.4, 9.8, 8.8, 10.4, 13.6 under, call it ten points, nearly flat. And the clean-image gap between CutMix and the baseline is 16.8 points at E10 and **10.4 at E40**. That's the number the story said should shrink faster than the patched shortfall. It doesn't. The clean hedge is the same size as the patched hedge at both budgets, and the two shrank together, by about seven points each.

That kills the mechanism as I stated it. The model is not detecting "no patch here" and dropping its guard; if it were, clean inputs would sit near the baseline's 96.7 while patched inputs tracked their labels. What the numbers describe instead is a uniform confidence tax: CutMix training lowers the model's probability on its chosen class by a roughly constant amount whether or not the input is patched, and the rate falls as the model fits, about 17 to 20 points at 10 epochs, about 10 at 40. Underneath the tax the response becomes proportional (the slope going to 0.95); on top of it, the whole curve sits shifted down. The clean-image drift from 76 to 86 was the tax rate falling, not a targeting skill arriving.

Why would a soft-target model carry a flat tax at all? The [cross-entropy minimizer](/posts/mixup-measured/) for an area-proportional target is the target itself, per example, so an exact fit would mean zero tax. My guess is that a model which can't yet fit those targets reduces its loss by hedging globally, and the residual of that hedge is the tax. If so, at 80 or 160 epochs the tax should keep falling toward zero on patched and clean inputs together, and CutMix's clean-image confidence should approach, never exceed, the baseline's. I haven't checked. If instead the clean-image gap closes while the patched deficit stays, the original story was right and this probe caught it mid-transition.

## A replication, for free

Training the 40-epoch arms again also reran the [budget sweep's](/posts/cutmix-budget-crossover/) accuracy comparison on the same seeds. First run: CutMix − baseline **+0.12** (t = +1.4, 4/5). This run: **+0.34** (t = +4.2, 5/5), with the 10-epoch rerun at −3.31 against the earlier −3.08. Nothing in the code changed except the probe; `cudnn.benchmark` picks kernels nondeterministically, so same-seed runs [aren't bit-identical here](/posts/pytorch-same-seed-different-model/). I'd now put the 40-epoch CutMix effect between +0.1 and +0.3, small and probably real, and still short of the point-sized win the gain curves predict at 80.

Things this doesn't cover: one dataset, one small model, one augmentation at one dose, two budgets, and a probe built from CutMix's own sampler, so a different box distribution would shift every number in the bins. What I'd keep: per-example obedience is learnable with budget, and the clean-image drift I over-explained is a uniform hedge decaying with fit. If you need honest probabilities from a CutMix model, [one fitted temperature](/posts/temperature-scaling-measured/) should correct a flat tax almost perfectly.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [PyTorch documentation, Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
