---
title: "Mixup's confidence drop is predictable from Beta(α, α), and it made ECE worse"
description: "Mixup at α=0.2 and 1.0 on a 10-epoch CIFAR ResNet18, five paired seeds. α=0.2 is an accuracy null that raises ECE from 2.85 to 4.70, α=1.0 costs 1.76 points, and mean confidence lands near the Beta expectation of the targets."
seoTitle: "Mixup Calibration Measured: Obedient, Not Miscalibrated"
seoDescription: "Mixup at a 10-epoch budget: α=0.2 raises ECE from 2.85 to 4.70, α=1.0 costs 1.76 points, and mean confidence is predictable from the Beta distribution."
series: "cutmix-tax"
slug: "mixup-measured"
date: 2026-10-28
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "mixup", "calibration", "augmentation", "statistics"]
---

Mixup was the most cited training trick I hadn't put on the bench yet: blend pairs of images with a random weight `lam ~ Beta(α, α)`, blend their labels with the same weight, and train on the result. The paper reports solid gains on schedules of 90 to 200 epochs. The usual follow-on claim is that mixup-trained models are better calibrated, with confidence that tracks accuracy instead of exceeding it. Both are measurable at my budget, and after [the label smoothing series](/posts/label-smoothing-calibration-measured/) I had a suspicion about the second one, since mixup is another technique that trains against soft targets.

Same harness as always: CIFAR-10, the adapted ResNet18, the [tuned Adam recipe](/posts/sgd-vs-adam-fixed-budget/) (lr 1e-3, weight decay 5e-4, cosine, 10 epochs), five paired seeds per arm. Three arms: no mixup, the conservative α=0.2 most codebases default to, and the paper's α=1.0 where `lam` is uniform on [0, 1]. The metrics are the ones from the [label smoothing post](/posts/label-smoothing-calibration-measured/): test accuracy, mean confidence of the predicted class, 15-bin expected calibration error, and NLL.

The augmentation is this:

```python
if alpha > 0:
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(x.size(0), device=device)
    xm = lam * x + (1 - lam) * x[perm]
    out = model(xm)
    loss = lam * crit(out, y) + (1 - lam) * crit(out, y[perm])
else:
    loss = crit(model(x), y)
```

## The table

| arm | accuracy | Δ vs baseline (t) | mean confidence | conf − acc gap | ECE | NLL |
|---|---|---|---|---|---|---|
| baseline | 89.74 ±0.20 | — | 92.5 | **+2.8** | 2.85 | 0.315 |
| mixup α=0.2 | 89.66 ±0.21 | −0.08 (t = −0.65), 2/5 wins | 85.0 | **−4.7** | 4.70 | 0.341 |
| mixup α=1.0 | 87.98 ±0.47 | **−1.76 (t = −12.18), 0/5 wins** | 72.9 | **−15.1** | 15.10 | 0.490 |

Accuracy first. At this budget α=0.2 is a clean null: a −0.08 mean delta the pairing can't distinguish from seed noise. α=1.0 is not a null. It costs −1.76 points, zero wins in five seeds. So the claim that mixup needs long schedules holds up. Mixup replaces every clean training image with a blend, so the model never sees an unmodified example; that's a strong regularizer, and at 10 epochs the model is still underfitting, so taming it harder just means it learns less by test day. Same budget logic that made [EMA a near-null here](/posts/ema-weights-measured/).

## The confidence column was decided before training

The calibration numbers look dramatic until you notice they were predictable, numerically.

Mixup's training targets are soft: with blend weight `lam`, the dominant class gets target probability `max(lam, 1−lam)`. So before training you can compute what confidence the loss asks for, on average. For α=1.0, `lam` is uniform and the expected dominant-class target is exactly 0.750 in closed form. For α=0.2, the Beta(0.2, 0.2) distribution is U-shaped, most blends are nearly pure, and the expectation is 0.899 instead. I checked both by simulation:

```python
import numpy as np
rng = np.random.default_rng(0)
for a in [0.2, 1.0]:
    lam = rng.beta(a, a, 10_000_000)
    print(f"alpha={a}: E[max(lam,1-lam)] = {np.maximum(lam, 1-lam).mean():.4f}")
```

Now reread the confidence column: the α=1.0 model reports mean confidence 72.9 against a predicted 75.0, and the α=0.2 model reports 85.0 against a predicted 89.9 for its dose. Each sits a few points below its target average, the same discount the [label smoothing post](/posts/label-smoothing-calibration-measured/) found. The models aren't confused about their probabilities; they're reporting roughly the confidence the training targets asked for, and the Beta distribution wrote the request.

![Two paint cans pouring into a mixing tray, the painter inspecting the blended swatches](./figure-1.jpg)

That's why "mixup improves calibration" inverted here, the same way "label smoothing improves calibration" did. My 10-epoch baseline is only mildly overconfident: 92.5 confidence on 89.7 accuracy, a +2.8 gap, ECE 2.85. The calibration literature's mixup results come from models with much more overconfidence to burn off, where a built-in confidence haircut lands near the truth. Mine didn't need a 7-point haircut (α=0.2), let alone a 17-point one (α=1.0), so the correction overshot through zero into underconfidence and ECE got worse at both doses: 2.85 → 4.70 → 15.10. That last number is the worst calibration error I've measured, from a technique with a calibration reputation. NLL agrees at every dose (0.315 → 0.341 → 0.490). Across three label-softening techniques on this setup, "X improves calibration" has meant "X deflates confidence by a fixed, dose-determined amount", which only helps when your model's overconfidence happens to match the dose. [Label smoothing's matched dose was 0.02](/posts/label-smoothing-dose-response/). Mixup's matched dose at this budget would be some tiny α I didn't bother to find, because there's a better tool.

## What I'd actually do

At a short budget, if you want honest probabilities: [temperature scaling](/posts/temperature-scaling-measured/) took the plain baseline to ECE ~1.0 with one scalar fitted on 500 images, accuracy untouched. Native label smoothing at the matched 0.02 dose got ECE 1.21. Mixup at either standard dose made both accuracy and calibration worse. If you use mixup anyway for its long-schedule gains, its deflated confidence is a systematic, dose-shaped distortion, which temperature scaling can mostly re-sharpen (it fitted T = 0.75 on my smoothing-deflated model and recovered most of the damage).

Caveats: one dataset, one small model, one optimizer recipe, and above all one budget, 10 epochs against the technique's native 90–200. I haven't measured the long-schedule regime, and nothing here contradicts mixup's accuracy gains there. What I'd defend anywhere is the mechanism: the targets have a computable average confidence, the trained model converges to it, and whether that reads as better calibration or the worst ECE on your bench depends on how overconfident you were before.

## References

- [Zhang et al., mixup: Beyond Empirical Risk Minimization (2017)](https://arxiv.org/abs/1710.09412)
- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
