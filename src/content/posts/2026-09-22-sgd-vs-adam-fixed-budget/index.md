---
title: "Adam beat my tuned SGD by 0.71 at a fixed 10-epoch budget"
description: "SGD, Adam and AdamW each tuned on their own grid, then five seeds at 10 epochs on CIFAR-10. Adam wins by +0.71 with less than half the seed noise, and plain Adam beats a tuned AdamW."
seoTitle: "SGD vs Adam at a Fixed 10-Epoch Budget: Adam Wins by 0.7"
seoDescription: "A proper face-off with per-optimizer tuning: Adam beats tuned SGD by +0.71, runs quieter across seeds, and plain Adam beats a tuned AdamW."
series: "training-knobs"
slug: "sgd-vs-adam-fixed-budget"
date: 2026-09-22
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "optimizers", "adam", "sgd", "hyperparameters"]
---

When I ranked [training knobs by effect size](/posts/training-knob-effect-sizes/), I swept the learning rate, the weight decay, the batch size and the augmentation, and never questioned the `torch.optim.SGD` at the top of the file. That wasn't a decision. It was the usual advice (SGD generalizes better than Adam for convnets) applied without checking, and every baseline I've published since, the [seed-noise study](/posts/seed-noise-vs-real-improvements/), the [EMA sweep](/posts/ema-weights-measured/), the [early-stopping post](/posts/early-stopping-checkpoint-selection-measured/), sits on it.

So I ran a fair comparison at my standard budget: CIFAR-10, ResNet18, 10 epochs, cosine schedule. Each optimizer got a one-seed screening grid over its own learning rates and weight decays, and the winner of each grid went on to a five-seed final. Nobody had my SGD-tuned hyperparameters imposed on them, which is how these comparisons usually get rigged.

The three optimizers are built like this:

```python
def make_opt(model, kind, lr, wd):
    if kind == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=wd)
    if kind == "adam":
        return torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    if kind == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    raise ValueError(kind)
```

## The final

| optimizer (tuned) | test accuracy (5 seeds) | vs SGD |
|---|---|---|
| SGD, lr 0.05, wd 5e-4 | 88.95 ±0.31 | — |
| **Adam, lr 1e-3, wd 5e-4 (coupled L2)** | **89.66 ±0.14** | **+0.71** |
| AdamW, lr 1e-3, wd 0.005 | 89.18 ±0.16 | +0.23 |

Adam wins by +0.71. That is nearly five standard errors of the difference (t ≈ 4.7), larger than any training-side effect I measured this month, and it came with less than half the seed variance, ±0.14 against SGD's ±0.31. The optimizer I never swept was costing seven-tenths of a point the whole time.

I don't think the usual advice is wrong, just scoped. "SGD generalizes better" comes from the 100-to-200-epoch regime, where SGD's noisier trajectory has time to pay off. At 10 epochs the race is mostly about how fast you can descend, and adaptive step sizes descend faster. My result doesn't overturn the long-schedule claim; it bounds it. Optimizer advice without a schedule attached is as incomplete as [LR-scaling advice without one](/posts/batch-512-textbook-fixes-measured/).

![Two racers on a short track: a steady long-distance runner built for marathons losing to a sprinter perfectly geared for the distance actually being run](./figure-1.jpg)

## Two footnotes

Plain Adam beat AdamW. The current reflex says always use AdamW, since decoupled weight decay is the correct formulation and coupled L2 in Adam is a known wart. My tuned AdamW finals at 89.18 against plain Adam's 89.66, so the theoretically wrong one won by half a point. I screened AdamW at wd 0.05 and 0.005 (89.50 and 89.70 on the screening seed), so it wasn't an untuned decay. The coupled variant just worked better here, and I don't have an explanation. Also: Adam's learning-rate cliff is close. At lr 3e-3 it scored 87.67, worse than everything in the table, so its lead lives inside a narrower LR window than SGD's.

The screening flattered the winner. Adam's screening run scored 90.02; the identical config and seed in the finals scored 89.70. Same seed, same code, same GPU, a 0.32 gap, which is [the GPU non-determinism I measured in July](/posts/pytorch-same-seed-different-model/). One-seed screening numbers are for choosing configs, not for reporting them. Quoting the screen would have made a third of Adam's margin floating-point noise.

A few caveats. One dataset, one small model, one short budget; flip any of those and the ranking may flip with it. The optimizer is a hyperparameter, and I should have swept it like one.

## References

- [Loshchilov and Hutter, Decoupled Weight Decay Regularization (2017)](https://arxiv.org/abs/1711.05101)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [PyTorch documentation, Reproducibility](https://pytorch.org/docs/stable/notes/randomness.html)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
