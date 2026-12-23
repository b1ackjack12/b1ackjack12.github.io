---
title: "A fitted temperature fixes CutMix on clean images and hurts it on patched ones"
description: "Temperatures fitted on twenty CutMix and baseline checkpoints. The 40-epoch CutMix model goes from ECE 6.9 to 1.1 on clean images, but the same scalar makes its obedience on patched images worse by 2.8 points, and no scalar helps there."
seoTitle: "Temperature Scaling vs CutMix's Confidence Tax"
seoDescription: "One fitted temperature takes the 40-epoch CutMix model from ECE 6.9 to 1.1 on clean images and makes its obedience on patched images worse by 2.8."
series: "cutmix-tax"
slug: "cutmix-temperature-tax"
date: 2026-11-11
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "cutmix", "calibration", "temperature scaling", "statistics"]
---

In the [patched-input probe](/posts/cutmix-patch-obedience-probe/) I found that a CutMix model delivers about ten points under what its soft label requested (the share of the image the dominant class owns) on every patched image, regardless of patch size, and sits about ten points under the baseline on clean images too. I called that a uniform confidence tax, and closed with a line I hadn't measured: if you need honest probabilities from a CutMix model, [one fitted temperature](/posts/temperature-scaling-measured/) corrects a flat tax almost perfectly. That has a hidden assumption, and it's wrong in a way I should have caught at the keyboard. Temperature scaling divides every logit by a scalar, so it rescales log-odds. A deficit that is constant in probability, ten points off at 55, ten off at 75, ten off at 95, is close to the opposite of that: the same ten probability points are a small log-odds move near 50 and a large one near 95. Whether a temperature can still do most of the job is an empirical question, and all twenty trained models were [sitting on disk](/posts/cutmix-patch-obedience-probe/), so this post cost no training.

Baseline and always-on CutMix, 10 and 40 epochs, five paired seeds, the same checkpoints as the probe, each pushed once through the clean test set and once through the same fixed patched copy (same RNG, identical pixels). Those models were trained on all 50,000 training images, so there is no held-out validation set; I take a fixed 1,000-image slice of the test set as the fitting set and report everything on the other 9,000, which is why the raw numbers here sit a few tenths off the probe post's. Three temperatures per model. `T_clean` minimizes NLL on the clean fitting slice, the procedure the [calibration posts](/posts/temperature-scaling-measured/) settled on. `T_patch` minimizes CutMix's own soft cross-entropy on the patched fitting slice. `T_obey` minimizes the obedience error directly, the mean absolute gap between delivered and requested confidence, which is the best any temperature could do on that metric. Every metric from the probe is then recomputed on the evaluation slice under each temperature. Accuracy never moves, by construction.

The fits are one bounded scalar search each:

```python
def fit_t(fn):
    res = minimize_scalar(lambda lt: fn(math.exp(lt)), bounds=(math.log(0.2), math.log(5.0)), method="bounded",
                          options=dict(xatol=1e-4))
    return math.exp(res.x)
```

```python
t_clean = fit_t(lambda t: F.cross_entropy(d["clean"][fit_idx] / t, d["y"][fit_idx]).item())
t_patch = fit_t(lambda t: soft_ce(d["patch"][fk], d["dom"][fk], d["guest"][fk], d["req"][fk], t))
t_obey = fit_t(lambda t: patched_metrics(d["patch"][fk], d["dom"][fk], d["guest"][fk], d["req"][fk], t)["obey_err"])
```

## One temperature, two results

| model | T_clean | clean ECE raw → T_clean | clean conf raw → T_clean | obedience err raw → T_clean | deficit at requested 55 / 65 / 75 / 85 / 95 after T_clean | T_obey, obedience err at T_obey |
|---|---|---|---|---|---|---|
| baseline E10 | 1.28 | 2.75 → 0.87 | 92.6 → 89.9 | 31.7 → 30.7 | −17.3 / −17.2 / −13.6 / −12.0 / −13.3 | 1.73, 30.1 |
| CutMix E10 | 0.70 | 11.05 → 1.45 | 75.8 → 86.1 | 25.1 → **25.8** | −12.0 / −10.2 / −10.1 / −11.3 / −15.6 | 0.91, 24.8 |
| baseline E40 | 1.65 | 4.00 → 0.91 | 96.7 → 93.4 | 32.1 → 29.6 | −15.9 / −14.5 / −9.6 / −7.7 / −9.1 | 2.45, 28.3 |
| CutMix E40 | 0.74 | 6.88 → **1.08** | 86.3 → 93.1 | 18.4 → **21.2** | −6.5 / −3.1 / −0.9 / −2.2 / −6.5 | **1.07**, 18.2 |

Paired across seeds for CutMix E40: clean ECE under `T_clean` − raw = −5.79 (t = −15.0, 0/5 worse); obedience error under `T_clean` − raw = **+2.81** (t = +32.2, 5/5 worse); `T_patch` − `T_clean` = +0.45 (t = +51.9); obedience error under `T_obey` − raw = −0.14 (t = −2.1).

![A thermostat dial between two picture tiles; the clean tile's bar lands on its marker, the patched tile's bar overshoots and glows red](./figure-1.jpg)

## The half that was right

On clean images the repair works as the calibration posts said it would. The 40-epoch CutMix model is under-confident by about seven points with an ECE of 6.9; the fit picks T = 0.74, sharpens, and lands at ECE 1.08, statistically the same as the baseline's post-repair 0.91 and the same confidence to within a third of a point (93.1 vs 93.4). Both models, after each gets its own scalar, say 93 and are right 93 percent of the time, and the CutMix one is right 0.4 points more often. The 10-epoch CutMix model, which starts at ECE 11, comes down to 1.45 the same way. So the clean-image part of the tax is refundable in full, with 1,000 labels and a one-line fit, and for an in-distribution deployment CutMix plus a temperature is the best-calibrated and most accurate model I've trained in this series.

## The half that was wrong

Now apply that same T = 0.74 to the patched images, the inputs the model was actually trained to be calibrated on. Obedience gets worse, 18.4 to 21.2, on all five seeds at t = 32. The deficit row shows how. The sharpening fixed the middle of the range almost exactly (−0.9 at a requested 75) and missed both ends by six and a half points. A requested 55 is close to a coin flip, and sharpening pushes probability toward whichever class is currently winning, which on a 55/45 image is often the guest. A requested 95 wants the model at 95; it was at 81, and multiplying its log-odds by 1.36 gets it to 88.5, still short. A constant ten-point deficit became a U-shaped one.

The more decisive number is `T_obey`. Picking the scalar that minimizes obedience error on the patched images directly gives **1.07**, within noise of doing nothing, and buys 0.14 points. The raw CutMix model is already at its own temperature optimum on patched inputs. Fitting CutMix's own soft cross-entropy instead gives T = 1.19, a softening, which recovers a trivial 0.012 nats of soft-NLL while wrecking clean calibration (ECE 13). The two fits that look at patched data agree there is nothing for a temperature to collect. The ten-point patched deficit is not a scale error. It's a shape, a response of slope 0.95 that sits below the diagonal by an amount no single multiplier removes.

The baseline says the same thing from the other side. Its clean temperature (1.65 at 40 epochs, a big softening of a 96.7-confidence model) fixes clean ECE to 0.9 and only nudges obedience, 32.1 to 29.6; the obedience-optimal T of 2.45 gets it to 28.3 and no further, with clean ECE collapsing to 6 on the way. A model that never saw a patch can't be temperatured into one that did. CutMix at 40 epochs, untouched, delivers 18.4, ten points better than the baseline under any scalar, and that's the number to keep if your deployment sees occluded inputs.

## What I should have written

Temperature-scale a CutMix model for clean-distribution use and you get full calibration plus the accuracy gain. Don't temperature-scale it for occluded inputs, because the clean-fitted scalar over-sharpens there and no scalar helps. The tax is flat in probability, which is exactly the kind of distortion a temperature can't undo. The label-smoothing residual from [the calibration posts](/posts/temperature-scaling-measured/) was the first case of this I'd seen; this is the second, from the opposite direction. Smoothing's damage was two-thirds repairable, CutMix's patched deficit is zero percent repairable, and its clean deficit is one hundred percent. Three shapes of under-confidence, and the single-scalar tool only sees scale.

The open prediction from the probe post is unchanged: at 80 and 160 epochs the raw tax should keep falling toward zero on patched and clean inputs together. The 80-epoch arms were training as I wrote this. Caveats: one dataset, one small model, one augmentation at one dose, two budgets, temperatures fitted on 1,000 test images and judged on 9,000, and a patched set drawn from CutMix's own sampler, so the deficits are specific to that box distribution.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
