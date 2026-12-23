---
title: "LR warmup did nothing at the tuned rate and recovered all 2.9 points at 3x"
description: "A 2x2 on a 10-epoch CIFAR ResNet18: Adam at lr 1e-3 and 3e-3, with and without one epoch of linear warmup, five paired seeds. Warmup is a null at the tuned rate and recovers the 2.9 points the hot rate loses."
seoTitle: "Learning Rate Warmup Measured: Insurance, Not a Speedup"
seoDescription: "A 2x2 experiment at a 10-epoch CNN budget: warmup does nothing at the tuned LR and recovers all 2.9 lost points at triple the rate."
series: "training-knobs"
slug: "lr-warmup-measured"
date: 2026-10-19
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "warmup", "learning rate", "hyperparameters", "training"]
---

Learning-rate warmup is shipped everywhere and rarely justified. It earned its reputation in transformer training, where skipping it genuinely blows up runs, and from there it spread into every config file, including small-scale CNN recipes where I doubt anyone checked. My [schedule face-off](/posts/lr-schedule-face-off/) never tested it. After the [weight-decay sweep](/posts/adam-weight-decay-dose-response/) the question I wanted answered wasn't "is warmup good?" but "when does it do anything?". So, a 2x2: Adam at the tuned lr 1e-3 and at an overheated 3e-3, each with and without one epoch of linear warmup, cosine after, five paired seeds each.

The 3e-3 arm isn't arbitrary. In the [optimizer face-off's screening](/posts/sgd-vs-adam-fixed-budget/), Adam at 3e-3 was one of the single-seed losers, so it's a learning rate I know is wrong for this recipe. That makes it the right test subject, because the usual claim for warmup is "prevents early damage from a too-hot start", not "adds accuracy". If that's true, warmup should do nothing where the rate is right and real work where it's wrong.

The schedule is the only thing that changes between arms:

```python
steps_per_epoch = len(train_loader)
if warmup_epochs > 0:
    warm = torch.optim.lr_scheduler.LinearLR(
        opt, start_factor=0.01, end_factor=1.0,
        total_iters=warmup_epochs * steps_per_epoch)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=(EPOCHS - warmup_epochs) * steps_per_epoch)
    sched = torch.optim.lr_scheduler.SequentialLR(
        opt, [warm, cos], milestones=[warmup_epochs * steps_per_epoch])
else:
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS * steps_per_epoch)
```

## The table

| arm | accuracy (5 seeds) | paired comparison | Δ | t | wins |
|---|---|---|---|---|---|
| lr 1e-3 | 89.71 ±0.15 | — | — | — | — |
| lr 1e-3 + warmup | 89.83 ±0.28 | vs lr 1e-3 | +0.12 | +0.8 | 2/5 |
| lr 3e-3 | 86.78 ±0.61 | vs lr 1e-3 | **−2.94** | −12.3 | 0/5 |
| lr 3e-3 + warmup | 89.64 ±0.30 | vs lr 3e-3 | **+2.86** | **+12.0** | **5/5** |
| lr 3e-3 + warmup | — | vs lr 1e-3 | −0.08 | −0.5 | 2/5 |

The testable half of the claim comes out true. At the tuned learning rate, warmup is a statistical nothing: +0.12 with a t of 0.8 and two wins in five. At the overheated rate, warmup recovers +2.86 of the −2.94 the bad learning rate cost, five wins in five, t of twelve. The last row says what warmup is: the rescued 3e-3 run lands within eight hundredths of the tuned baseline, statistically indistinguishable from it. Warmup didn't push past the ceiling, it brought the run back to it.

The variance column says the same thing. The hot rate quadrupled the seed noise (±0.61 vs ±0.15), the [lr-variance coupling](/posts/ema-weights-measured/) I ran into in September showing up again, and warmup pulled that back too (±0.30). Part of the damage from a hot Adam start is a lottery, and warmup cancels the lottery along with the mean loss.

![One runner stretching calmly by a bench at sunrise while another sprints straight out their front door mid-stumble, slipper flying](./figure-1.jpg)

## What the mechanism has to look like

One epoch of linear ramp means the model spends ~10% of its budget below full learning rate, and the cosine tail is one epoch shorter, yet the tuned arm paid nothing for it (+0.12, if anything). So whatever warmup protects against happens in the first few hundred steps, when Adam's second-moment estimates are still garbage and a 3e-3 step through randomly initialised BatchNorm statistics can push weights somewhere the remaining nine epochs can't undo. Start slow and those steps are taken at harmless magnitudes while the optimizer's statistics settle. After that the two schedules are nearly identical. I haven't instrumented the early steps to confirm this; it's the explanation that fits the table.

For the config file, two branches. If you tune your learning rate, and [one knob's worth of tuning](/posts/training-knob-effect-sizes/) is the highest-paying thing I've measured, warmup is a no-op you can keep or drop. If you can't tune (new dataset, inherited recipe, budget for exactly one run), warmup is the cheapest robustness you can buy: it flattened a 3x learning-rate error into a rounding error for zero cost at the correct setting. I suspect that's also why transformers "need" it; their recipes run closer to the stability cliff by design.

Caveats: one CNN, one dataset, 10-epoch budget, Adam only. I measured warmup rescuing a hot rate, not enabling rates above the tuned optimum. It caught a falling model; I have no evidence it lifts a healthy one.

## References

- [Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)](https://arxiv.org/abs/1706.02677)
- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
