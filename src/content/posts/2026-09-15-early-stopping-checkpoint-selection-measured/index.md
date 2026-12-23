---
title: "Best-validation checkpoint selection went 0 for 15 against the last epoch"
description: "Fifteen seeds of a 10-epoch cosine CIFAR run with per-epoch validation and test curves. The last epoch was the true best in every run, and the 5,000 held-out images cost 0.86 points of test accuracy."
seoTitle: "Early Stopping vs Last Epoch: 0 for 15 Across Seeds"
seoDescription: "Fifteen seeds with per-epoch validation and test curves: the last epoch was the best in every run, and the held-out set cost more than it saved."
series: "training-knobs"
slug: "early-stopping-checkpoint-selection-measured"
date: 2026-09-15
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "early stopping", "validation", "statistics", "training"]
---

Hold out a validation set, checkpoint every epoch, keep the checkpoint with the best validation accuracy. This is such settled procedure that it's built into every training framework, and I've typed it for years without asking what it buys. Finding that [my noise floor responds to tuning](/posts/ema-weights-measured/) made the question measurable: with seed noise at ±0.2, even small costs of standard practice become visible. So, fifteen seeds of the usual 10-epoch cosine CIFAR ResNet18, with 5,000 images held out for validation and both validation and test accuracy recorded every epoch. That gives three checkpoints per run to compare exactly: the last epoch, the one validation would pick, and the oracle (the true best test epoch, knowable only in hindsight).

The selection is just:

```python
        val_c, test_c = run(seed)
        bv_ep = int(np.argmax(val_c))
        bt_ep = int(np.argmax(test_c))
        last.append(test_c[-1])
        bestval.append(test_c[bv_ep])
        oracle.append(test_c[bt_ep])
        bestval_ep.append(bv_ep)
        pick_match.append(bv_ep == bt_ep)
```

## Selection couldn't win

The oracle result first, because it decides everything: in 15 runs out of 15, the true best test epoch was the last epoch. A cosine schedule annealing to zero improves steadily enough that "when should I stop?" has a degenerate answer, at the end. So checkpoint selection has zero upside by construction. The best it can do is agree with "take the last epoch", and every disagreement is a loss.

Which is how it played out:

| checkpoint strategy | test accuracy (15 seeds) | paired delta vs last epoch |
|---|---|---|
| last epoch | 88.00 ±0.22 | — |
| best-validation pick | 87.97 | −0.035 (t = −1.1) |
| oracle (best test epoch) | 88.00 | exactly 0.000 |

Thirteen times the validation set picked epoch 9 and matched the oracle. Twice it picked epoch 8, and both times it was wrong, once costing 0.47 points. The reason is arithmetic: a 5,000-sample validation set measures accuracy with a standard error around ±0.46 points, while the true test-accuracy difference between the last couple of cosine-annealed epochs is a few hundredths. The signal is ten times smaller than the noise of the instrument reading it. Seed 11 is the cleanest example: validation scored epoch 8 above epoch 9 by 0.02 points, pure noise, and test disagreed by half a point in the other direction. At the tail of an annealed schedule, best-val selection is a random pick with a bias toward "slightly early".

![A judge with a blurry telescope trying to call a photo finish between runners who crossed together, occasionally awarding the medal to the wrong one](./figure-1.jpg)

## The validation set itself

The selection's −0.035 is a rounding error. The real cost is one comparison away: these 45k-image runs average 88.00, while [the identical recipe](/posts/ema-weights-measured/) trained on all 50k images averaged 88.86 in the EMA post. The 5,000 images I set aside to enable checkpoint selection cost 0.86 points of test accuracy, roughly 25 times the largest loss the selection ever prevented, paid up front, every run, for a procedure that then went 0 for 15 against doing nothing. On a 50k dataset, 10% of the data is the most expensive line item in this experiment.

## Where early stopping still makes sense

A few caveats, because early stopping isn't a bad idea in general. It earns its keep when the test curve actually turns: long trainings that overfit, noisy labels, small datasets with big models, constant learning rates, fine-tuning runs that degrade after epoch two. It also has a second job this experiment didn't price: stopping saves compute when the curve plateaus early. And at 10 epochs there was never much room to stop early in the first place; the regime where val-based stopping shines is exactly the regime my schedule avoids.

The thing to remember is that the procedure and the schedule have to match. A cosine schedule annealed to zero already encodes "train exactly this long, end at the bottom of the curve". Adding best-val selection on top buys nothing, risks a noise-driven wrong pick (2 of my 15 runs), and if you fund the validation set out of training data, charges close to a full point for the privilege. I've retired the 45k/5k split for short annealed runs. The whole 50k trains, the last checkpoint ships, and the noise floor from the [EMA post](/posts/ema-weights-measured/) says what that decision is worth: +0.86, every time, for free.

## References

- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
