---
title: "Temperature scaling cut ECE from 3.13 to 1.01 and needed only 500 validation labels"
description: "One fitted scalar on an overconfident Adam model and a label-smoothed one, five seeds each. Full repair for the first, two-thirds for the second, accuracy untouched, and T fitted on 500 samples matches T fitted on 5,000."
seoTitle: "Temperature Scaling Measured: One Scalar, 500 Labels"
seoDescription: "Temperature scaling fitted on an overconfident model and a label-smoothed one: ECE cut to a third, accuracy untouched, 500 validation samples suffice."
series: "training-knobs"
slug: "temperature-scaling-measured"
date: 2026-10-06
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "calibration", "temperature scaling", "statistics", "deployment"]
---

So far in these calibration posts: [my 10-epoch CIFAR-10 models are mildly overconfident](/posts/label-smoothing-calibration-measured/), label smoothing at the standard dose [overcorrects into underconfidence](/posts/label-smoothing-calibration-measured/), and the right dose [fixes both](/posts/label-smoothing-dose-response/), but only if you pick it before training. What's been missing is the post-hoc tool for a model you already have: temperature scaling. Divide every logit by a single fitted scalar T. T > 1 softens an overconfident model, T < 1 sharpens an underconfident one, and since the division never changes which logit is largest, accuracy is untouched by construction. The measurement: five seeds each of my two broken models, plain Adam (overconfident by ~3) and Adam with smoothing 0.1 (underconfident by ~6), with T fitted by NLL on a held-out validation set at three validation sizes.

The fit is a grid search over T on the validation logits:

```python
def fit_T(logits, y):
    Ts = np.exp(np.linspace(-1.0, 1.0, 401))
    nlls = [F.cross_entropy(logits / float(t), y).item() for t in Ts]
    return float(Ts[int(np.argmin(nlls))])
```

## What one scalar repairs

| model | ECE before | fitted T | ECE after | accuracy |
|---|---|---|---|---|
| Adam (overconfident) | 3.13 | 1.25 ±0.06 | **1.01** | 89.31 → 89.31, bit-identical |
| Adam + LS 0.1 (underconfident) | 6.21 | 0.75 ±0.03 | 2.03 | 89.80 → 89.80 |

One scalar, fitted in seconds, cuts ECE to a third, improves NLL, and the confidence gap drops from +3.0 to half a point, with accuracy bit-identical. It works in the other direction too: on the smoothing-deflated model the fit chose T = 0.75 and sharpened, recovering most of the NLL damage.

But not all of it. The smoothed model's post-repair ECE settles at ~2.0, double the plain model's, because label smoothing's distortion isn't a pure temperature change; it reshapes the whole logit distribution in a way one scalar can't invert. So the [dose post's](/posts/label-smoothing-dose-response/) conclusion holds: training at the wrong smoothing dose does damage that post-hoc calibration only two-thirds undoes. Fix the dose, or skip smoothing and scale afterwards: the two cleanest probability profiles I've measured are LS 0.02 natively (ECE 1.21) and LS 0 plus temperature (ECE 1.01), and both beat smoothing-then-repairing.

![A thermostat with one simple dial perfectly cooling an overheated room, while in a warped room the same dial helps but cannot un-bend the furniture](./figure-1.jpg)

## Five hundred labels, not five thousand

The objection comes from [my own early-stopping post](/posts/early-stopping-checkpoint-selection-measured/): validation sets are expensive. There, 5,000 images held out of training cost 0.86 points of accuracy, and here the 45k-trained arms score ~0.4 below their 50k siblings. If temperature scaling needed a big validation set, its free calibration would carry the same cost. So I fitted T on 500, 1,000 and 5,000 validation samples. T@500 matches T@5000 within noise (fitted values 1.25 vs 1.24, post-fit ECE 1.01 vs 1.09; same story on the underconfident arm). A one-parameter model doesn't overfit 500 points; what makes checkpoint selection need a big validation set (choosing among many similar candidates) doesn't apply to one scalar. Hold out 500 images, a 1% tax on training data costing maybe a twentieth of a point, or reuse any small labeled batch you have, and the repair is effectively free.

The decision table is short. Shipping an argmax API: do nothing. Training from scratch with probability consumers downstream: smoothing 0.02. A trained model you can't retrain: temperature on 500 held-out labels, a full repair if it's merely over- or underconfident, partial if it was trained at smoothing 0.1.

Caveats: one dataset, 10 classes, 10-epoch budgets, in-distribution test data. Temperature is known to drift when the test distribution shifts, and nothing here measures that. Within its lane, though: a hundred training runs to understand the problem, one scalar to fix it.

## References

- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
