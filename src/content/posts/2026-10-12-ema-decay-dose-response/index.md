---
title: "EMA decay on a 10-epoch run: a flat shelf up to 0.995, then a cliff at 0.999"
description: "Six EMA decay values tracked as parallel shadows inside the same ten Adam runs. Every decay from 0.9 to 0.995 pays the same +0.05 to +0.11; 0.999 costs 4.75 points and 0.9999 evaluates at 11.55%."
seoTitle: "EMA Decay Dose-Response: A Plateau, a Cliff and a Crater"
seoDescription: "Six EMA decay values tracked as parallel shadows in the same ten runs: a flat shelf worth +0.1, a cliff between 0.995 and 0.999, then coin-flip accuracy."
series: "training-knobs"
slug: "ema-decay-dose-response"
date: 2026-10-12
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "ema", "hyperparameters", "training", "statistics"]
---

[My first EMA experiment](/posts/ema-weights-measured/) measured exactly two decay values on the SGD recipe and left a gap: 0.999 was catastrophically bad, 0.99 was cosmetically good, with nothing in between and nothing beyond. Then the [stacking post](/posts/stacking-the-months-wins/) carried decay 0.99 onto the Adam recipe without re-measuring it, the kind of inherited number I keep catching in other people's configs. The fix is the same one that worked for [label smoothing](/posts/label-smoothing-dose-response/): stop defending a point and sweep the curve. Six decays, 0.9, 0.97, 0.99, 0.995, 0.999, 0.9999, on the tuned Adam recipe (CIFAR-10 ResNet18, 10 epochs, cosine), ten seeds.

All six shadows ride inside the same training run, updated from the same weight trajectory after every optimizer step:

```python
            sd = model.state_dict()
            for e in emas.values():
                for k, v in sd.items():
                    if k in e.shadow:
                        e.shadow[k].mul_(e.decay).add_(v.detach().float(), alpha=1 - e.decay)
                    else:
                        e.ints[k] = v
```

One run yields seven evaluations, raw plus six decays, so every comparison below is paired as tightly as possible: same seed, same batches, same trajectory, different averaging window. The whole sweep cost ten training runs, about twenty-five minutes.

## A shelf, then a cliff

Each decay's effective averaging window is roughly 1/(1−d) optimizer steps, against a total budget of 3,900 steps, and that turns out to be the only thing on the table that matters.

| decay | window | accuracy (10 seeds) | paired delta vs raw | t | wins |
|---|---|---|---|---|---|
| raw weights | — | 89.75 ±0.18 | — | — | — |
| 0.9 | ~10 steps | 89.80 | +0.050 | +2.7 | 8/10 |
| 0.97 | ~33 | 89.86 | **+0.109** | **+3.6** | 8/10 |
| 0.99 | ~100 | 89.85 | +0.104 | +2.0 | 8/10 |
| 0.995 | ~200 | 89.83 | +0.080 | +1.4 | 6/10 |
| 0.999 | ~1,000 | 85.00 | **−4.75** | −18.4 | 0/10 |
| 0.9999 | ~10,000 | **11.55** | −78.2 | −159 | 0/10 |

Read the top four rows first. Across a 20x range of window sizes, 10 steps to 200, the paired deltas are +0.05 to +0.11, all within a whisker of each other. There is no optimum up here, just a shelf. The "0.97 or 0.99 or 0.995?" question is, on this recipe, worth at most six hundredths of a point, and the pairing is tight enough to say so: the best row (0.97, t = 3.6) is real, but its advantage over its neighbours isn't. Any window that fits inside the cosine schedule's annealed tail buys the same small, real, cosmetic improvement, which fits my earlier guess that a schedule annealing to zero already delivers the endpoint pre-smoothed and leaves EMA little to do.

Then the window crosses out of the tail. At 1,000 steps, a quarter of the whole run, the shadow blends in weights from epochs where the learning rate was still high and the model measurably worse: −4.75, ten losses in ten. That's steeper than the −3.08 the same decay cost on [the SGD recipe](/posts/sgd-vs-adam-fixed-budget/), so the cliff isn't an SGD quirk; if anything Adam's early trajectory is worse to remember. At 10,000 steps the window is 2.5x longer than the entire training run, so the shadow is roughly a uniform average over the whole trajectory, random initialization included. That model scores 11.55 ±1.55 percent on a 10-class problem, indistinguishable from guessing. The same run that earns +0.1 at decay 0.97 hands you a coin-flipper at 0.9999.

One more diagnostic in the deltas: their seed-to-seed standard deviation grows with the window, 0.06 at decay 0.9, 0.16 at 0.99, 0.18 at 0.995, 0.82 at 0.999. The longer the window, the more of the run's noisy history ends up in the final weights, so even before the cliff the shelf gets riskier toward its edge.

![A dog walker with six leashes of wildly different lengths: the short-leash dogs trot in step at the heel, while the dog on the longest leash is still far back down the path](./figure-1.jpg)

## The knob is close to binary

EMA's decay doesn't trade off more-versus-less smoothing benefit. The benefit is a constant, about +0.1 on this recipe, and the decay only decides whether you get it or walk off the cliff, which comes down to whether the averaging window fits inside the schedule's converged tail. Every value that fits pays the same; every value that doesn't is somewhere on the slope between −4.75 and −78.

That makes the config advice simple. Compute 1/(1−d), compare it to your total step count, and keep it in the low single-digit percents. For my 3,900-step runs anything from 0.9 to 0.995 is on the shelf, and I'll keep writing 0.99, since the [stacking recipe's](/posts/stacking-the-months-wins/) choice turns out to have been safely mid-shelf all along. Don't copy a decay out of a repo that trains 100x longer; the number doesn't carry, and that's now measured twice, on two optimizers, the second steeper than the first.

Caveats: one model, one dataset, one 10-epoch budget, and the shelf's height (+0.1) is specific to short cosine schedules. On constant LR or longer runs EMA has real work to do and the left half of the curve will look different. The cliff's location is arithmetic, though, and should travel.

## References

- [Loshchilov and Hutter, SGDR: Stochastic Gradient Descent with Warm Restarts (2016)](https://arxiv.org/abs/1608.03983)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
