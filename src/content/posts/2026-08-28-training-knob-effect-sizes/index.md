---
title: "Six training knobs ranked in units of seed noise; the biggest win was lr 0.05"
description: "Six common hyperparameter changes, three seeds each, measured against a 15-seed baseline with 1.17 points of seed noise. Batch 512 cost 3.9 sigma; halving the learning rate gained a full point."
seoTitle: "Six Training Hyperparameters Ranked by Effect Size"
seoDescription: "Six common hyperparameter changes measured in units of seed noise, three seeds each. The biggest free win was a knob I thought was already set."
series: "training-knobs"
slug: "training-knob-effect-sizes"
date: 2026-08-28
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "hyperparameters", "deep learning", "training", "evaluation"]
---

The [seed noise post](/posts/seed-noise-vs-real-improvements/) ended in an uncomfortable place: my pipeline's seed-to-seed noise is 1.17 percentage points of test accuracy, label smoothing's real +0.35%p improvement drowns in it, and effects that small need triple-digit seed counts to confirm. The practical follow-up is which knobs are big enough to rise above that noise.

Same setup (ResNet18 on CIFAR-10, 10 epochs), so the 15-seed baseline (87.86% ± 1.17) carries over, and six common perturbations, three seeds each. Every effect is reported in percentage points and in multiples of the seed-noise sigma.

The six changes, as the script lists them:

```python
    configs = [
        ("lr=0.02", dict(lr=0.02)),
        ("lr=0.05", dict(lr=0.05)),
        ("lr=0.2", dict(lr=0.2)),
        ("wd=0", dict(wd=0.0)),
        ("no augmentation", dict(augment=False)),
        ("batch=512 (lr kept 0.1)", dict(batch=512)),
    ]
```

## The ranking

Sorted by how hard each change hits, against baseline lr=0.1, weight decay 5e-4, standard crop+flip augmentation, batch 128:

| change | accuracy (3 seeds) | vs. baseline | in seed-noise units |
|---|---|---|---|
| batch 512, lr untouched | 83.32% | **−4.54%p** | **−3.9σ** |
| weight decay → 0 | 85.03% | −2.83%p | −2.4σ |
| augmentation off | 85.31% | −2.55%p | −2.2σ |
| lr 0.1 → 0.2 | 86.09% | −1.77%p | −1.5σ |
| **lr 0.1 → 0.05** | **88.90%** | **+1.04%p** | **+0.9σ** |
| lr 0.1 → 0.02 | 87.53% | −0.33%p | −0.3σ |
| *(label smoothing, earlier post)* | *88.21%* | *+0.35%p* | *+0.3σ*|

Two tiers are visible. The fundamentals (regularization, augmentation, the batch-size/learning-rate coupling) move accuracy by 1.5 to 4 sigma. By the rule from the last post (a gap must beat twice its standard error), every one of those clears the bar with only three seeds; weight decay's absence sits five and a half standard errors from baseline. Then there's the trick tier, label smoothing at +0.3σ and lr 0.02 at −0.3σ, which three seeds cannot distinguish from nothing.

![A mixing console where a few giant levers dwarf a row of tiny decorative knobs](./figure-1.jpg)

## The row I had wrong

Halving the learning rate to 0.05 gained +1.04%p, three times the effect of label smoothing, and it passes the significance test that label smoothing failed (2.6 standard errors above the 15-seed baseline). So in the previous post I burned fifty minutes of GPU on thirty models chasing a +0.35 trick while my baseline learning rate was leaving a full point on the table. I had filed lr=0.1 under "standard for ResNet-on-CIFAR", but that convention comes from 200-epoch schedules, and at 10 epochs the cosine decay spends much less time at low learning rates, so a gentler peak wins.

The other end of the table teaches the same lesson more violently. Quadrupling the batch to 512 without touching the learning rate didn't just lose 4.5 points, it got unstable: seeds landed at 84.48, 84.43 and 81.06, a spread three times the baseline's seed noise. I'd cut the number of gradient updates per epoch to a quarter without compensating the learning rate (the linear scaling rule says lr should have gone to 0.4), and the result is worse on average and wilder run to run.

## Order of operations

The table amounts to a debugging priority list. Check the multi-sigma knobs first: augmentation present, weight decay nonzero, learning rate sane for your schedule length and batch size. Any of those being wrong costs more than every trick in the trick tier can repay. Only then does it make sense to go into the sub-sigma tier, and the last post says what that costs: seeds, in bulk.

Caveats: 10-epoch schedule, one model, one dataset. At full convergence the rankings shift. Weight decay tends to matter even more, batch 512 becomes fixable with properly scaled LR and warmup, and lr=0.05's advantage over 0.1 may invert. I haven't tested any of that here. This table isn't a lookup of universal constants, just a demonstration that effect sizes are cheap to measure (eighteen runs, half an hour, thanks to [the 98-second training loop](/posts/dataloader-num-workers-windows/)) and wildly unequal. The expensive mistake is tuning tricks while a two-sigma fundamental sits wrong underneath them.

## References

- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [Loshchilov and Hutter, Decoupled Weight Decay Regularization (2017)](https://arxiv.org/abs/1711.05101)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
