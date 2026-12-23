---
title: "EMA at decay 0.999 lost 3 points on a 3,900-step run; 0.99 gained 0.08"
description: "Two EMA copies kept inside the same 10-epoch CIFAR run, compared against the raw weights over fifteen seeds. Decay 0.999 lost 3.08 points in 15 of 15 runs; 0.99 gained 0.08. Seed noise fell to ±0.17 at lr 0.05."
seoTitle: "EMA Weights Measured: The Default Decay Lost 3 Points"
seoDescription: "Two EMA copies inside the same run against the raw weights, seed noise cancelled. Decay 0.999 lost 3 points in 15 of 15 runs; tuned earned +0.08."
series: "training-knobs"
slug: "ema-weights-measured"
date: 2026-09-10
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "ema", "training", "hyperparameters", "statistics"]
---

Exponential moving averages of model weights have about the best reputation of any training trick: keep a smoothed copy of the parameters, evaluate that instead of the raw endpoint, collect "free accuracy". Every big vision and diffusion codebase ships it. It's also unusually cheap to audit, because the EMA copy lives inside the training run. One run yields both the raw weights and their shadow, trained on identical batches from identical initialization, a paired comparison with [the seed luck subtracted exactly](/posts/har-augmentation-fifty-splits/). I ran fifteen seeds of my usual 10-epoch CIFAR ResNet18 (at lr 0.05, [the measured optimum](/posts/training-knob-effect-sizes/)), each maintaining two EMA copies: decay 0.99 and the widely copied default of 0.999.

The EMA itself is a few lines:

```python
class Ema:
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {k: v.detach().clone().float() for k, v in model.state_dict().items()
                       if v.dtype.is_floating_point}
        self.ints = {k: v for k, v in model.state_dict().items()
                     if not v.dtype.is_floating_point}

    @torch.no_grad()
    def update(self, model):
        for k, v in model.state_dict().items():
            if k in self.shadow:
                self.shadow[k].mul_(self.decay).add_(v.detach().float(), alpha=1 - self.decay)
            else:
                self.ints[k] = v
```

## Both directions

| weights evaluated | accuracy (15 seeds) | paired delta vs raw | wins |
|---|---|---|---|
| raw final weights | 88.86 ±0.17 | — | — |
| EMA, decay 0.99 | 88.94 ±0.14 | **+0.08** (t = +2.7) | 10/15 |
| EMA, decay 0.999 | 85.78 ±0.60 | **−3.08** (t = −23) | **0/15** |

The default decay didn't underperform subtly. It lost three full points, in fifteen runs out of fifteen, with a t-statistic of minus twenty-three. The arithmetic explains it: a decay of 0.999 averages over an effective window of roughly 1/(1−0.999) = 1,000 optimizer steps. My whole training run is 3,900 steps. That shadow blends the final model with weights from a quarter of the schedule ago, when the cosine learning rate was still high and the model was measurably worse. The codebases the default comes from train ImageNet for 450,000 steps, where a 1,000-step window is 0.2% of the run and only touches converged weights. It's the same lesson [the batch-512 scaling rule taught me](/posts/batch-512-textbook-fixes-measured/): defaults ship with an invisible schedule attached, and EMA's decay is a time constant. Copy it without the timescale and you've copied a different algorithm.

Tuned to my schedule (decay 0.99, a ~100-step window that stays inside the low-LR tail), EMA does deliver, technically: +0.08 of a point, statistically real thanks to pairing (the within-run delta has a standard deviation of just 0.11), practically a rounding error. My guess for why so small: a cosine schedule annealing to zero already smooths. The final epochs barely move the weights, so the endpoint arrives pre-averaged. EMA earns its keep on constant-LR schedules, mid-training checkpoints and long runs; here there's almost nothing left for it to smooth. Free accuracy, measured: eight hundredths of a point.

![A runner dragging a long heavy chain of ghostly past versions of themselves across the finish line](./figure-1.jpg)

## What the control column showed

The most consequential number in the table isn't an EMA row. It's the baseline's ±0.17.

[Back in August](/posts/seed-noise-vs-real-improvements/) I measured this same pipeline's seed noise at ±1.17 and built a lot of advice on it: single-seed comparisons are coin flips, detecting label smoothing needs 140 seeds, and so on. That measurement was taken at lr 0.1. These runs differ in exactly one knob, the [measured-optimal lr 0.05](/posts/training-knob-effect-sizes/), and the seed noise fell sevenfold. A mistuned learning rate wasn't just costing a point of mean accuracy; it was the main source of the variance I'd spent a week treating as a law of nature. At ±0.17 the August arithmetic inverts: label smoothing's +0.35 would be a two-sigma effect visible with a handful of seeds, not 140. The noise floor is a property of the configuration, and it responds to tuning like everything else.

This is the real finding of the week, and I found it by accident in a control column. It also explains August's worst rows: high learning rates don't just lower the mean, they widen the spread ([batch 512 at lr 0.1: ±1.96](/posts/training-knob-effect-sizes/); at lr 0.05: ±0.14). Stability and accuracy peaked at the same setting.

## What to put in the config

For EMA: set the decay so the averaging window 1/(1−d) is a small fraction of your total steps and sits inside the annealed tail. For my 3,900-step runs that's 0.99; for a 450k-step ImageNet run 0.999 or slower is right. On a short cosine schedule, expect the payoff to be cosmetic; on constant LR, or if you evaluate mid-training, EMA is doing real work. And if you copy a decay out of a famous repo, look up how many steps that repo trains for first.

For experiments: within-run pairing generalizes and it's very powerful. Detecting this +0.08 effect unpaired, even against the good noise floor, would need roughly seventy seeds per arm; paired, fifteen runs were enough, and they were runs I was already doing. The usual limits apply: one model, one dataset, 10-epoch schedules, and EMA's reputation was earned on runs a hundred times longer, which is exactly the point.

## References

- [Müller et al., When Does Label Smoothing Help? (2019)](https://arxiv.org/abs/1906.02629)
- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
