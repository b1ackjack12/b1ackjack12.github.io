---
title: "CutMix breaks even at 40 epochs and its confidence drifts above the label request"
description: "Baseline and always-on CutMix at 10, 20 and 40 epochs on the same five seeds. The accuracy gap went −3.08, −1.09, +0.12; CutMix's clean-image confidence climbed from 76 to 86 against a fixed label request of 73."
seoTitle: "CutMix vs Training Budget: 10, 20 and 40 Epochs on CIFAR-10"
seoDescription: "CutMix's gap went −3.08 → −1.09 → +0.12 from 10 to 40 epochs on the same five seeds, and its confidence drifted 13 points above the labels' request."
series: "cutmix-tax"
slug: "cutmix-budget-crossover"
date: 2026-11-09
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "cutmix", "augmentation", "calibration", "statistics"]
---

Every augmentation result I'd posted so far came with the same caveat: one budget, 10 epochs, against the 90 to 200 the techniques were published with. I wrote it under [mixup](/posts/mixup-measured/), [CutMix](/posts/cutmix-measured/) and [Cutout](/posts/cutout-cutmix-decomposition/), and each time explained the loss the same way: a strong regularizer is a loan against training time, and 10 epochs can't pay it back. If that's right, the deficit should shrink as the schedule gets longer and at some point flip sign. If it's wrong, CutMix just hurts on this setup and the loan story was an excuse.

So I ran the longer schedules. Same harness as the [CutMix measurement](/posts/cutmix-measured/): CIFAR-10, the adapted ResNet18, the [tuned Adam recipe](/posts/sgd-vs-adam-fixed-budget/) (lr 1e-3, weight decay 5e-4, cosine), five paired seeds. Two arms, a plain baseline and always-on CutMix with `lam ~ Beta(1,1)`, the same box sampler and RNG draw order as the p=1.0 arm from two weeks ago, trained at 20 and 40 epochs with the cosine schedule stretched to fill each budget. The 10-epoch rows are the same-seed runs from the earlier posts. I logged mean confidence of the predicted class, 15-bin ECE and NLL alongside accuracy.

The CutMix step is this:

```python
if cutmix:
    np.random.rand()  # mirror cutmix_bench's p_apply draw (p=1.0)
    lam = float(np.random.beta(1.0, 1.0))
    idx = torch.randperm(x.size(0), device=device)
    H, W = x.size(2), x.size(3)
    x1, y1, x2, y2 = rand_bbox(H, W, lam)
    x[:, :, y1:y2, x1:x2] = x[idx, :, y1:y2, x1:x2]
    lam_eff = 1.0 - (x2 - x1) * (y2 - y1) / (H * W)
    out = model(x)
    loss = lam_eff * crit(out, y) + (1.0 - lam_eff) * crit(out, y[idx])
```

## Accuracy: the deficit halves per doubling

| budget | baseline acc | CutMix acc | CutMix − baseline (t), wins | baseline gain vs E10 | CutMix gain vs E10 |
|---|---|---|---|---|---|
| 10 | 89.74 ±0.20 | 86.65 ±0.26 | **−3.08** (t = −23.9), 0/5 | — | — |
| 20 | 91.94 ±0.19 | 90.85 ±0.21 | **−1.09** (t = −9.2), 0/5 | +2.21 (t = +13.8) | +4.20 (t = +32.8) |
| 40 | 92.72 ±0.10 | 92.83 ±0.12 | **+0.12** (t = +1.4), 4/5 | +2.98 (t = +28.3) | +6.18 (t = +75.3) |

The loan story holds up. Doubling the budget cut the deficit from 3.08 to 1.09, and doubling again brought CutMix to +0.12, which the pairing can't separate from zero (t = 1.4) but which won four seeds of five. Parity at four times my standard budget, not yet a win. Both arms improve with budget, but CutMix improves roughly twice as fast (+4.20 vs +2.21 at 20, +6.18 vs +2.98 at 40), because it started underfit and the baseline started nearly done. The baseline's returns are flattening, +2.21 for the first doubling and +0.78 for the second, while CutMix still took +1.98 from the second. Extending those curves to 80 epochs puts CutMix ahead by something like a point. I haven't run that.

The seed spread also shrank with budget on both arms, baseline ±0.20 → ±0.19 → ±0.10 and CutMix ±0.26 → ±0.21 → ±0.12, the [same stabilizing effect](/posts/stacking-the-months-wins/) a longer cosine tail has shown before on this harness. At 40 epochs a 0.12-point difference comes with a 0.19 paired standard deviation. At 10 epochs it would have been invisible.

![Three quilt frames of increasing length on a cream background, each holding a patchwork with one missing square, with a growing stack of coins beside each frame](./figure-1.jpg)

## Confidence: the model stops doing what the labels say

This is the part I got wrong in advance. The [obedience theory](/posts/mixup-measured/) from the mixup post says a soft-target model's mean confidence converges on the average confidence its targets request, where the request is the probability the soft label puts on the dominant class. For this CutMix arm that is `E[max(lam_eff, 1 − lam_eff)]` under the clipped box sampler, logged at 73.1. It's a property of the sampler, not of training, so I expected CutMix's confidence to sit near 76 at every budget while the baseline's climbed. The theory had just [predicted four arms within five points](/posts/cutmix-measured/) and [predicted Cutout's mirror image](/posts/cutout-cutmix-decomposition/), and I was ready to collect a fifth.

| budget | baseline conf (conf − acc) | CutMix conf, requested 73.1 (conf − acc) | baseline ECE | CutMix ECE | baseline NLL | CutMix NLL |
|---|---|---|---|---|---|---|
| 10 | 92.5 (+2.8) | **76.2** (−10.4) | 2.85 | 10.49 | 0.315 | 0.473 |
| 20 | 95.5 (+3.6) | **80.5** (−10.4) | 3.64 | 10.34 | 0.266 | 0.359 |
| 40 | 96.7 (+4.0) | **86.1** (−6.7) | 3.96 | 6.74 | 0.274 | 0.277 |

The request never changed and the delivered confidence drifted: 76.2, 80.5, 86.1. By 40 epochs the model reports confidence thirteen points above what its labels asked for on average. So the obedience arithmetic was a 10-epoch phenomenon. In hindsight the reason is in what obedience requires. The cross-entropy against an area-proportional target has an exact minimizer, `lam_eff` on the dominant class and `1 − lam_eff` on the guest, for that specific patched image. A model that can't yet tell a patched image from a clean one can only honor that target on average, so its clean-image confidence lands at the target's mean. A model with budget to spare learns the distinction: a foreign rectangle is a visible feature, and so is its absence. Once it can see that a test image has no patch, nothing in the training signal asks it to hedge, and clean-input confidence climbs toward the baseline's.

If that's right the drift should accelerate rather than level off. It did: +4.3 points from the first doubling, +5.6 from the second. It also changes how I read the ECE column. At 10 and 20 epochs CutMix's ECE sat above 10 because the confidence haircut massively overshot a mildly overconfident baseline. At 40 the haircut has shrunk toward the 4-point overconfidence the baseline actually carries, so ECE fell to 6.74 and NLL converged on the baseline's (0.277 vs 0.274). CutMix's calibration didn't improve because the technique calibrates. It improved because the model stopped doing what the labels said.

So my [earlier framing](/posts/cutmix-measured/) needs a caveat. "You can write down your mean confidence before training" is true at budgets where the model is still underfitting the augmentation. Once CutMix starts paying for itself in accuracy, confidence is back to being a training outcome. If you need honest probabilities from a long-schedule CutMix model, [one fitted temperature](/posts/temperature-scaling-measured/) afterwards is still the tool, and it has less to undo at 40 epochs than at 10.

A few caveats. One dataset, one small model, one optimizer recipe, one augmentation at one dose, and three budgets that stop at 40. The sign flip is a 4/5 near-null, not a measured win, and the 80-epoch point where I'd expect a real one is unrun. The baseline's own confidence trend (92.5 → 95.5 → 96.7 on accuracy that moved three points) is a small finding of its own, consistent with the [label smoothing series](/posts/label-smoothing-dose-response/): the longer this recipe trains, the more overconfident it gets. What I'd defend: the deficit roughly halves per doubling of budget until parity, and the obedience theory is exact while the model underfits and erodes as it fits.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Zhang et al., mixup: Beyond Empirical Risk Minimization (2017)](https://arxiv.org/abs/1710.09412)
- [DeVries and Taylor, Improved Regularization of Convolutional Neural Networks with Cutout (2017)](https://arxiv.org/abs/1708.04552)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983)
