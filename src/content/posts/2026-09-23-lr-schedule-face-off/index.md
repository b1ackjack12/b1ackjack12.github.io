---
title: "The LR schedule was worth 5.7 points; the shape of the curve was worth 0.3"
description: "Constant, step, linear and cosine schedules at a fixed 10-epoch budget, five seeds each. Any decay to zero recovers almost all of a 5.7-point gap, cosine over linear is 0.33, and constant LR has 8x the seed noise."
seoTitle: "LR Schedule Face-Off: Constant, Step, Linear, Cosine"
seoDescription: "Having any decay is the largest effect measured on this blog, 5.7 points; the specific curve is worth 0.3. The schedule also set the noise floor."
series: "training-knobs"
slug: "lr-schedule-face-off"
date: 2026-09-23
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "learning rate", "schedules", "hyperparameters", "training"]
---

In the [optimizer comparison](/posts/sgd-vs-adam-fixed-budget/) I found that the SGD I had never questioned was losing 0.71 points to Adam. That left the line below it unexamined: the `CosineAnnealingLR` in every script I've run. I never chose cosine either; it came from the same defaults I copied without testing. So, same treatment. SGD at lr 0.05, the fixed 10-epoch budget, five seeds per schedule: constant (no decay), the classic step drop (÷10 at epochs 5 and 8), linear decay to zero, and the incumbent cosine, whose numbers come from the [optimizer finals](/posts/sgd-vs-adam-fixed-budget/) on the same recipe and seeds.

The three new schedules are:

```python
def make_sched(opt, kind):
    if kind == "constant":
        return None
    if kind == "step":
        return torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[5, 8], gamma=0.1)
    if kind == "linear":
        return torch.optim.lr_scheduler.LambdaLR(opt, lambda ep: 1.0 - ep / EPOCHS)
    raise ValueError(kind)
```

## Decay matters, the curve barely does

| schedule | test accuracy (5 seeds) | seed std |
|---|---|---|
| constant lr 0.05 | 83.22 | ±1.85 |
| step ÷10 @ 5, 8 | 87.55 | ±0.22 |
| linear → 0 | 88.62 | ±0.16 |
| cosine (incumbent) | **88.95** | ±0.31 |

The spread from worst to best is 5.7 points, the largest effect I've measured in any of these experiments, well past the optimizer's +0.71, TTA's +0.56, everything. But look at where the points come from. Going from no decay to the crudest possible decay (two step drops) recovers +4.3 of it. Replacing the crude decay with a smooth one adds +1.1. Replacing the straight line with cosine adds +0.33, borderline even with paired statistics (t ≈ 2.1). So the default was right, but not for the reason I'd assumed: cosine isn't special, the decay to zero is. Step's remaining 1.4-point deficit needs an asterisk, because my milestones (5, 8) were picked by convention and better ones surely exist, which is itself an argument for cosine and linear: no milestones to mistune. Any smooth decay to zero captures about 99% of the value; linear versus cosine is three-tenths of a point.

![A grand ornate staircase and a plain straight ramp arriving at the same doorway, while far below a flat moving walkway circles endlessly, never reaching the door](./figure-1.jpg)

## The schedule was setting my noise floor

The std column matters more than the accuracy column. Constant LR doesn't just land 5.7 points lower; it lands with ±1.85 seed noise, six to twelve times the annealed schedules'. With the learning rate still at 0.05 on the final epoch, the weights never settle into a minimum; they keep moving around it, and where they are when the budget runs out is a per-seed lottery. Annealing to zero parks every run at the bottom of its basin and compresses the lottery to ±0.2.

This explains the result that [surprised me most in the EMA post](/posts/ema-weights-measured/): halving the learning rate cut seed noise 7x. I read that as an LR effect, but it was a convergence effect; the schedule is what settles the endpoint. Every paired t-test I've run, every ±0.15 noise floor that made +0.3 effects detectable, was subsidized by that one line of cosine. It also fits [the early-stopping post](/posts/early-stopping-checkpoint-selection-measured/): the last epoch was the best epoch in 15 of 15 runs because the schedule anneals. Under constant LR I'd expect checkpoint selection to matter again.

So the audit of my two unexamined defaults ends split. The optimizer reflex was wrong by 0.71 points. The schedule reflex was right, and now I know why: not the cosine shape (worth 0.3), but the decay it guarantees (worth 5.4) and the reproducibility that comes with it. Caveats: one model, one dataset, 10 epochs. Longer budgets should shrink the constant-LR gap, and warmup, which this sweep didn't need at batch 128, becomes its own variable at larger batch sizes.

## References

- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
