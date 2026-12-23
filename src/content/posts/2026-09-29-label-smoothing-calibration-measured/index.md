---
title: "Label smoothing 0.1 raised accuracy and tripled my calibration error"
description: "SGD and Adam with and without label smoothing 0.1, five seeds each, measured for mean confidence, 15-bin ECE and NLL. Smoothing adds +0.2 to +0.4 accuracy and turns a +2.4 overconfidence into −7 underconfidence."
seoTitle: "Label Smoothing and Calibration: Better Accuracy, Worse ECE"
seoDescription: "Label smoothing 0.1 tripled calibration error, trading mild overconfidence for severe underconfidence while improving accuracy. ECE and NLL measured."
series: "training-knobs"
slug: "label-smoothing-calibration-measured"
date: 2026-09-29
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "label smoothing", "calibration", "statistics", "training"]
---

The [stacking test](/posts/stacking-the-months-wins/) left a loose end: label smoothing earned +0.41 on Adam but only ~+0.14–0.20 on SGD. I floated a mechanism, that Adam converges further and produces more overconfident logits so smoothing has more to correct, and said it needed its own experiment. This is that experiment, and the mechanism didn't survive it. Four arms (SGD and Adam, each with and without smoothing 0.1), five seeds each, CIFAR-10 ResNet18 at 10 epochs. This time the evaluation captures what accuracy alone hides: mean confidence (average max softmax probability), 15-bin expected calibration error, and negative log-likelihood.

The ECE computation is the standard binned one:

```python
    # 15-bin ECE
    bins = np.linspace(0, 1, 16)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += m.mean() * abs(corr[m].mean() - conf[m].mean())
    return acc, 100.0 * conf.mean(), 100.0 * ece, nll
```

## The hypothesis fails in one row

| arm | accuracy | mean confidence | conf − acc gap | ECE | NLL |
|---|---|---|---|---|---|
| SGD | 88.95 | 91.4 | **+2.4** | 2.56 | 0.332 |
| Adam | 89.72 | 92.5 | **+2.8** | 2.82 | 0.311 |
| SGD + LS 0.1 | 89.15 (+0.20) | 82.1 | −7.1 | 7.06 | 0.384 |
| Adam + LS 0.1 | 90.13 (+0.41) | 83.9 | −6.3 | 6.38 | 0.358 |

First, the asymmetry replicated: smoothing pays +0.41 on Adam and +0.20 on SGD, so the earlier observation wasn't a seed fluke. But my mechanism needed Adam's overconfidence gap to be much larger than SGD's, and it isn't: +2.8 versus +2.4. A 0.3-point difference in overconfidence can't explain a 2x difference in smoothing's payoff. The hypothesis was plausible and wrong, same as [the rotation warning](/posts/imu-rotation-angle-sweep/) and [the batch-512 rule](/posts/batch-512-textbook-fixes-measured/) before it. Why smoothing helps Adam more is still open; whatever it is, it isn't visible in the confidence statistics.

A smaller surprise in the same rows: the unsmoothed models were never the calibration disasters the literature warns about. Those stories come from big networks trained hundreds of epochs into memorization. My 10-epoch models claim 91–92% and deliver 89–90, a gap of two and a half points, ECE around 2.6.

## What smoothing did to the probabilities

Confidence dropped from 91.4 to 82.1 on models that are 89% accurate. Smoothing didn't correct the +2.4 overconfidence, it overshot into −7 underconfidence, tripling ECE (2.56 → 7.06) and worsening NLL (0.332 → 0.384) while improving top-1 accuracy. That is what training toward soft targets does: with smoothing 0.1, the loss is minimized by predicting ~0.91 for the true class before the model's own uncertainty discounts it further, so the outputs are deflated regardless of the evidence. "Label smoothing improves calibration" isn't a law. It holds when the starting overconfidence happens to be about the size of the smoothing dose. Mine was +2.4 points overconfident and I applied a ~9-point correction.

![A doctor prescribing a strong corrective lens to a patient with nearly perfect vision, leaving them squinting worse than before](./figure-1.jpg)

Whether that trade is good depends on what consumes the outputs. If your model feeds an argmax, smoothing is pure profit here: +0.2 to +0.4 accuracy, and the mangled probabilities cost nothing. But the moment anything downstream reads the numbers (confidence thresholds that route uncertain cases to humans, risk-weighted decisions, [probability-averaging ensembles like TTA](/posts/test-time-augmentation-measured/), alarms on confidence drift), you've swapped a well-calibrated 89% model for an 89 that reports 82, and every threshold downstream is off by seven points in the conservative direction. A confidence gate at 0.9 that used to pass most correct predictions would now reject most of them.

Caveats: one dataset, one smoothing dose (0.1; a smaller dose should overshoot less, and a dose sweep is the obvious next step), 10-epoch budgets where baseline overconfidence is mild. The accuracy gain is advertised and the probability deflation is not, so temperature scaling on a validation set, or at least knowing your model now lowballs itself, belongs in the same commit that adds `label_smoothing=0.1`.

## References

- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
