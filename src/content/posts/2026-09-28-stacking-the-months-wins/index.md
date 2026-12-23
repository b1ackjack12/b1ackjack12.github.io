---
title: "Adam, label smoothing, EMA and flip-TTA stacked to +1.02; the parts predicted +0.78"
description: "Three arms, five seeds, flip-TTA on top of each: the individually measured wins add almost exactly, label smoothing pays 3x more on Adam than it did on SGD, and the full stack is 90.77."
seoTitle: "Stacking Adam, Label Smoothing, EMA and TTA: Do Wins Add?"
seoDescription: "Three arms, five seeds, TTA on top. Nearly perfect additivity, one super-additive surprise, and a baseline up 1.9 points with no architecture change."
series: "training-knobs"
slug: "stacking-the-months-wins"
date: 2026-09-28
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "training", "statistics", "label smoothing", "test-time augmentation"]
---

Every effect I've verified on this CIFAR-10 ResNet18 setup was measured alone, against a clean baseline. That was deliberate, but it's also a liability. Improvements found in isolation routinely fail to stack: two tricks that each add +0.3 by smoothing the same rough edge add +0.3 together, not +0.6, and you pay twice for one gain. After a month of small verified wins, [Adam over SGD](/posts/sgd-vs-adam-fixed-budget/) (+0.71), [label smoothing](/posts/seed-noise-vs-real-improvements/) (+0.14), [EMA at decay 0.99](/posts/ema-weights-measured/) (+0.08), [horizontal-flip TTA](/posts/test-time-augmentation-measured/) (+0.56), I owed the recipe a compatibility test. Three arms, five seeds each: Adam baseline, Adam + label smoothing, Adam + label smoothing + EMA, with every trained model evaluated both plain and with flip-TTA.

The evaluation with and without TTA is just:

```python
@torch.no_grad()
def evaluate(model, loader, tta):
    model.eval()
    correct, n = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        probs = F.softmax(model(x), dim=1)
        if tta:
            probs = probs + F.softmax(model(torch.flip(x, dims=[3])), dim=1)
        correct += (probs.argmax(1) == y).sum().item()
        n += len(y)
    return 100.0 * correct / n
```

## The wins add up

| recipe | plain | + flip TTA |
|---|---|---|
| Adam baseline | 89.75 ±0.23 | 90.36 |
| + label smoothing 0.1 | 90.17 (+0.41) | 90.68 |
| + EMA 0.99 | 90.25 (+0.49) | **90.77 (+1.02)** |

The prediction from the individual measurements was +0.78 on top of Adam; the stack delivered +1.02. Two components reproduced their solo numbers almost exactly. EMA added +0.08 on top of label smoothing, the same figure as in [its own post](/posts/ema-weights-measured/), and TTA added +0.52 to +0.60 across all three arms, right on its solo +0.56. Whatever each of those two corrects is evidently separate from everything else in the recipe. TTA in particular averages over mirrored inputs, which doesn't care what optimizer or loss produced the weights.

The extra came from label smoothing: +0.41 on Adam, three times the +0.14 it earned on SGD. An effect I'd filed as "real but marginal" turned out to depend on context, in the profitable direction. My guess is that Adam's faster convergence produces the overconfident logits that smoothing exists to penalize, while 10-epoch SGD never gets confident enough for it to matter much. I won't push the mechanism without a dedicated experiment, but the practical lesson stands either way: an effect size measured in one context is an estimate, not a constant, and it can move 3x when the surrounding recipe changes. I got the pleasant direction; the other one is why stacking tests exist.

![A carefully balanced tower of differently-shaped blocks that all fit together perfectly, each block clicking into a different face of the structure rather than competing for the same slot](./figure-1.jpg)

## What a month of measuring bought

One more column worth reading: the seed noise shrank as the stack grew, ±0.23 for the baseline, ±0.18 with smoothing, ±0.12 with EMA on top. Each addition made runs more repeatable, not just better, on top of what the [schedule already does for noise](/posts/lr-schedule-face-off/). And zooming out: this recipe's ancestor, the untuned SGD baseline that started the [seed-noise investigation](/posts/seed-noise-vs-real-improvements/), scored 87.86. The full stack scores 90.77. That's +2.9 points on the identical architecture, data and epoch budget, assembled from effects small enough that most would have been invisible without paired statistics, and none of it needed a new model, a longer schedule, or more data.

Caveats: one dataset, one small model, one short budget, and additivity verified only for this combination. A different set of tricks could interfere where these cooperated. If you're assembling a recipe from published effect sizes, budget for the stacking test; mine cost 26 minutes.

## References

- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
