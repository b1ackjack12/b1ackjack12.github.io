---
title: "The weight decay that wrecks Adam by 24 points is AdamW's best setting"
description: "Adam and AdamW swept over weight decay on a 10-epoch CIFAR ResNet18, five seeds per arm. Same curve shape about two orders of magnitude apart: 0.05 costs Adam 24 points and is AdamW's optimum."
seoTitle: "Adam vs AdamW Weight Decay Dose-Response, 45 Runs"
seoDescription: "The same weight_decay is two different algorithms: 0.05 wrecks Adam by 24 points and is AdamW's optimum. Nine arms, forty-five runs."
series: "training-knobs"
slug: "adam-weight-decay-dose-response"
date: 2026-10-16
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "weight decay", "adamw", "hyperparameters", "training"]
---

Every recipe I've run since [the optimizer face-off](/posts/sgd-vs-adam-fixed-budget/) has carried `weight_decay=5e-4`. I picked it for SGD because every CIFAR repo uses it, then kept it when Adam won the face-off, without checking whether it belongs in Adam at all. So I swept it, the same way as the other [dose-response posts](/posts/label-smoothing-dose-response/): Adam at four doses spanning 2.5 orders of magnitude plus a zero control, AdamW at the matching doses, five seeds each on the usual 10-epoch CIFAR ResNet18. Forty-five runs, each optimizer's arms compared against its own wd=0 baseline on identical seeds.

The arms are just this:

```python
SEEDS = range(5)
ARMS = [
    ("adam", 0.0),
    ("adam", 1e-4),
    ("adam", 5e-4),
    ("adam", 5e-3),
    ("adam", 5e-2),
    ("adamw", 0.0),
    ("adamw", 5e-4),
    ("adamw", 5e-3),
    ("adamw", 5e-2),
]
LR = 1e-3
```

Both optimizers, because "weight decay" means two different things depending on which one you use. In Adam, the classic implementation adds `wd * w` to the gradient, which then gets divided by the running RMS of the gradients like everything else. In AdamW the decay is decoupled: subtracted directly from the weights, scaled only by the learning rate, never touching the adaptive denominator. I wanted to know whether that difference is pedantry or points.

## The two curves

| optimizer | wd | accuracy (5 seeds) | Δ vs own wd=0 | t |
|---|---|---|---|---|
| Adam | 0 | 89.32 ±0.29 | — | — |
| Adam | 1e-4 | **89.81 ±0.16** | **+0.49** | +3.8 |
| Adam | 5e-4 | 89.77 ±0.33 | +0.46 | +3.4 |
| Adam | 5e-3 | 87.33 ±0.35 | **−1.99** | −11.6 |
| Adam | 5e-2 | **64.97 ±5.39** | **−24.34** | −10.1 |
| AdamW | 0 | 89.32 ±0.14 | — | — |
| AdamW | 5e-4 | 89.29 ±0.26 | −0.03 | −0.3 |
| AdamW | 5e-3 | 89.32 ±0.21 | +0.00 | +0.0 |
| AdamW | 5e-2 | **89.66 ±0.15** | **+0.34** | +3.0 |

Adam's column first. It's the same shape as the [EMA-decay sweep](/posts/ema-decay-dose-response/): a shelf, a cliff, a crater. The benefit saturates at the smallest dose I tried (1e-4 already buys the full +0.49, and 5e-4 adds nothing more), 5e-3 falls off a cliff, and 5e-2 doesn't converge so much as thrash: 65% mean accuracy with a ±5.4 standard deviation, the largest variance I've seen from any arm. My inherited 5e-4 sits safely mid-shelf, so for once the audit acquits it.

AdamW's column is the same curve shifted right by roughly two orders of magnitude. At 5e-4 and 5e-3, where Adam does all its living and dying, AdamW registers nothing: deltas of −0.03 and +0.00. Its effect only starts at 5e-2, the dose that costs Adam twenty-four points. One number, catastrophe in one optimizer and optimum in the other. Copying a `weight_decay` from Adam to AdamW is the same mistake as [copying an EMA time constant between schedules](/posts/ema-weights-measured/), which I've now made in three different forms.

The ~100x shift even has a plausible size. Decoupled decay shrinks weights by `lr * wd` per step; at lr 1e-3 and wd 5e-2 that's 5e-5 of each weight. Coupled decay gets divided by the running gradient RMS along with the gradient, and if that RMS sits around 10⁻² the division inflates the decay's bite by roughly 100x, so Adam at wd 5e-4 lands at about the same effective shrinkage, 5e-5, as AdamW at 5e-2. Those are the two arms I measured as equally optimal. Consistency rather than proof, since the RMS varies per weight and per epoch, but I can't read the alignment any other way.

![Five identical plants watered with increasing doses: parched, healthy, thriving, drooping, and fully submerged](./figure-1.jpg)

## A correction to the September screening

One row above is a confession. The face-off chose AdamW's dose by single-seed screening, and the screening said 0.005 beat 0.05. Five seeds say the opposite: 0.05 is better by +0.34 (t = 3.0), and 0.005 is indistinguishable from no decay at all. The screening seed flipped a coin and I published the coin flip, which is exactly what the [seed-noise post](/posts/seed-noise-vs-real-improvements/) and the [nondeterminism post](/posts/pytorch-same-seed-different-model/) warned about. It doesn't change the face-off's result: AdamW at its real best dose reaches 89.66, which still only ties Adam's 89.77–89.81 at this budget. Adam stays as the house optimizer; it just should have had a fairer fight.

What I'd put in a config file. For Adam at lr 1e-3 on a run like mine, anything in 1e-4–5e-4 is on the shelf; 10x more is a cliff. For AdamW, the PyTorch default of 0.01 sits inside the active range (my 5e-2 arm is the measured good edge of the shelf), and anything at Adam-ish magnitudes is a silent no-op. Across optimizers, don't port the number. The units differ, and the config key being spelled the same is the trap.

A few caveats. One model, one dataset, one 10-epoch cosine budget, lr fixed at 1e-3. Weight decay and learning rate interact (decoupled decay scales with lr), so these shelf locations only travel as far as the recipe does. I'd bet on the shape; the x-axis I'd re-measure.

## References

- [Loshchilov and Hutter, Decoupled Weight Decay Regularization (2017)](https://arxiv.org/abs/1711.05101)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
