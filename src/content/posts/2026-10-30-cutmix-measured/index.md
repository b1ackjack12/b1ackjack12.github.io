---
title: "CutMix's confidence matched its soft labels to within a point; accuracy fell 3.08"
description: "CutMix at p=1.0 and p=0.5 on a 10-epoch CIFAR ResNet18, five paired seeds, with the realized mean soft-label confidence logged. Delivered confidence tracked the request within 0.8 at p=0.5; accuracy fell 3.08 at p=1.0."
seoTitle: "CutMix vs Mixup at 10 Epochs: Confidence Predicted Early"
seoDescription: "CutMix's mean confidence predicted from its soft labels before training, within one point at p=0.5. At a 10-epoch budget CutMix loses to mixup by a lot."
series: "cutmix-tax"
slug: "cutmix-measured"
date: 2026-10-30
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "cutmix", "calibration", "augmentation", "statistics"]
---

In the [mixup post](/posts/mixup-measured/) I made a prediction: a soft-target technique's mean confidence is decided by its targets, not discovered during training. Mixup's targets average 0.750 at α=1.0, and the trained model reported 72.9. If that's a real mechanism it should transfer to a technique with the same label arithmetic but different pixels, and one exists. CutMix draws the same `lam ~ Beta(α, α)`, but instead of blending two whole images it pastes a rectangular patch from one into the other, with the label blended by patch area. Locally every pixel is clean; only the label is soft. If confidence follows the targets, CutMix should land on its target average too, and ten runs can check that.

One wrinkle: CutMix's realized blend weight isn't quite Beta-distributed, because patches that straddle the image border get clipped smaller and the label weight is recomputed from the surviving area. So instead of trusting the closed-form 0.750, I logged the realized mean of `max(lam, 1−lam)` across every training step, the average confidence the loss actually requested. Two arms on the [usual recipe](/posts/sgd-vs-adam-fixed-budget/) (CIFAR-10, adapted ResNet18, Adam lr 1e-3, cosine, 10 epochs), five seeds, paired against the same-seed baseline runs from the mixup post: CutMix applied to every batch, and CutMix applied with probability 0.5, the duty cycle most real codebases (including timm) ship.

The augmentation and the logging are this:

```python
if np.random.rand() < p_apply:
    lam = float(np.random.beta(1.0, 1.0))
    perm = torch.randperm(x.size(0), device=device)
    H, W = x.size(2), x.size(3)
    x1, y1, x2, y2 = rand_bbox(H, W, lam)
    x[:, :, y1:y2, x1:x2] = x[perm][:, :, y1:y2, x1:x2]
    lam_adj = 1.0 - ((x2 - x1) * (y2 - y1) / (H * W))
    out = model(x)
    loss = lam_adj * crit(out, y) + (1 - lam_adj) * crit(out, y[perm])
    target_conf_sum += max(lam_adj, 1 - lam_adj)
else:
    loss = crit(model(x), y)
    target_conf_sum += 1.0
```

## The table, with the requested confidence alongside

| arm | requested conf (logged) | delivered conf | accuracy | Δ vs baseline (t) | ECE | NLL |
|---|---|---|---|---|---|---|
| baseline | 100 | 92.5 | 89.74 ±0.20 | — | 2.85 | 0.315 |
| mixup α=1.0 (mixup post) | 75.0 | 72.9 | 87.98 | −1.76 (t = −12.2) | 15.10 | 0.490 |
| cutmix p=1.0 | **73.1** | **76.2** | 86.65 ±0.26 | **−3.08 (t = −23.9), 0/5** | 10.49 | 0.473 |
| cutmix p=0.5 | **86.4** | **85.6** | 88.81 ±0.22 | −0.92 (t = −7.5), 0/5 | 3.31 | 0.353 |

The prediction held, twice. Always-on CutMix requested an average confidence of 73.1 (the border clipping shaved 1.9 points off the theoretical 75) and the model delivered 76.2. The p=0.5 arm is the cleaner hit: half the steps train on clean one-hot targets, half on patched ones, the logged request averages 86.4, and the model reports 85.6. Within 0.8 points, on a number computed from the augmentation's sampling distribution. Across mixup and CutMix that's four arms at four doses (requested 75.0 / 73.1 / 86.4 / 89.9, delivered 72.9 / 76.2 / 85.6 / 85.0), and confidence tracks the request everywhere, never off by more than five points while the arms span a seventeen-point range. So the mean confidence of a soft-target model is effectively a setting you choose when you pick α and p.

![A tailor sewing a square patch onto a quilt, with finished quilts showing patches of every size](./figure-1.jpg)

One small asymmetry: mixup delivered slightly under its request (72.9 vs 75.0) while CutMix delivered slightly over (76.2 vs 73.1). My guess is the pixels: every mixup pixel is a blend, so the model's own uncertainty discounts further, while a CutMix input is two regions of clean pixels and the network can stay a touch surer than the label asks. That's a guess, and the three-point residual is near the edge of what five seeds resolve.

## The accuracy column went the other way from what I expected

I expected CutMix to roughly repeat mixup's accuracy story. It did worse, by a lot. Always-on CutMix costs −3.08 points (t = −23.9, zero wins in five), nearly double mixup's −1.76 at the same α. Even at the shipping default of p=0.5 it's −0.92 with zero wins, where [mixup's conservative dose was a clean null](/posts/mixup-measured/). On long ImageNet-scale schedules the published ranking runs the other way. At a tenth of the schedule it inverts, and the direction makes sense. Mixup shows a dimmed version of both images everywhere; CutMix deletes a region outright and demands a classification from whatever survived. That's a harder curriculum, so a stronger regularizer, so ([as with mixup](/posts/mixup-measured/), [as with EMA](/posts/ema-weights-measured/)) a bigger loan against training time than 10 epochs can repay.

On calibration, the same overshoot logic from [the label smoothing series](/posts/label-smoothing-dose-response/) prices every row. My baseline is only +2.8 overconfident, so a requested confidence of 73 overshoots through honest into deeply underconfident (ECE 10.49), while the p=0.5 arm's gentler request of 86 lands close enough that ECE only drifts from 2.85 to 3.31. And `p` turned out to be a linear dial on requested confidence: 0.5 × 100 + 0.5 × 73 ≈ 86.5, logged 86.4. That's the same kind of dose control as label smoothing's ε, as a coin flip per batch instead of a constant per label.

Caveats: one dataset, one small model, one budget, and the long-schedule regime left unmeasured. What this adds to the mixup post: the confidence arithmetic survived different pixel mechanics, a different realized `lam` distribution, and a duty-cycle knob it predicted linearly. If you ship mixup or CutMix you can write down the model's approximate mean confidence before training, and if you were counting on that number for calibration, [one fitted scalar afterwards](/posts/temperature-scaling-measured/) is still the cheaper, better tool.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Zhang et al., mixup: Beyond Empirical Risk Minimization (2017)](https://arxiv.org/abs/1710.09412)
- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
