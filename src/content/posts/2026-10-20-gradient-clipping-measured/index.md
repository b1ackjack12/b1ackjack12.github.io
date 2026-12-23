---
title: "Gradient clipping engaged on every step and quietly multiplied my weight decay"
description: "Same 2x2 as the warmup post, with clip_grad_norm_ instead. Clipping cost 0.62 at the tuned rate and 13.85 at clip 0.3; it engaged on 100% of steps and rescaled Adam's coupled weight decay."
seoTitle: "Gradient Clipping Measured: It Multiplied My Weight Decay"
seoDescription: "Clipping taxed the tuned recipe and detonated 14 points at an aggressive threshold. It engaged on 100% of steps and rescaled Adam's coupled decay."
series: "training-knobs"
slug: "gradient-clipping-measured"
date: 2026-10-20
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "gradient clipping", "weight decay", "hyperparameters", "training"]
---

In the [warmup post](/posts/lr-warmup-measured/) I found that LR warmup works like insurance: free at the tuned learning rate, a full payout at an overheated one. Gradient clipping has the same job description, and every training-loop template includes it with `max_norm=1.0` and no comment. If both are insurance against early-training damage, they should produce the same 2x2 table. So, same harness, same seeds: Adam at lr 1e-3 and 3e-3, with and without `clip_grad_norm_(1.0)`, plus an aggressive 0.3 arm, five paired seeds each.

The training step is the standard one with the clip call between backward and step:

```python
for x, y in train_loader:
    x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
    opt.zero_grad(set_to_none=True)
    crit(model(x), y).backward()
    if clip is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    opt.step()
    sched.step()
```

## The table

| arm | accuracy (5 seeds) | paired Δ | t | wins |
|---|---|---|---|---|
| lr 1e-3 | 89.64 ±0.12 | — | — | — |
| lr 1e-3 + clip 1.0 | 89.01 ±0.21 | **−0.62** | −6.4 | 0/5 |
| lr 3e-3 | 86.98 ±0.34 | — | — | — |
| lr 3e-3 + clip 1.0 | 83.55 ±1.05 | **−3.43** | −10.6 | 0/5 |
| lr 3e-3 + clip 0.3 | **73.13 ±1.04** | **−13.85** | −24.5 | 0/5 |

It's the warmup table inverted on every row. At the tuned rate, where warmup was a harmless no-op, clipping charges a real tax: −0.62, zero wins in five, t of −6.4. At the hot rate, where warmup recovered +2.86, clipping deepens the hole by another −3.43. Tightening the threshold, which should mean more protection if this is insurance, blows up: −13.85, fourteen points below where this model lands with no stability aids at all.

## There was nothing to clip

So I instrumented it: a full unclipped run at each learning rate, logging the global gradient norm at every one of the 3,900 steps. At lr 1e-3 the median norm is 2.01, the 10th percentile is 1.61, and the all-run maximum is 6.74. The norms are boringly stable from epoch 0 (median 2.73) to epoch 9 (median 1.97). No heavy tail, nothing like the RNN loss cliffs this technique was invented for. So a threshold of 1.0 sits below the signal, not above the noise: clip 1.0 engaged on 100.0% of steps, and clip 0.3 also on 100%. A fuse that is always blown is just a resistor. On this CNN, `clip_grad_norm_` is a permanent gradient attenuator that rescales every update, roughly halving them at threshold 1.0 and shrinking them ~7x at 0.3.

![A storm rages outside the window while the fuse box absorbs the surge and the lamp burns steady over a sleeping cat](./figure-1.jpg)

That alone doesn't explain the damage, because Adam is supposed to be insensitive to uniformly rescaled gradients; the second-moment normalisation divides the scale back out. A constant 7x attenuation should cost little. Fourteen points is not little.

## The decay term doesn't get clipped

The thing that isn't rescaled is weight decay. From the [weight-decay sweep](/posts/adam-weight-decay-dose-response/): in Adam's coupled decay, `wd * w` is added to the gradient inside the optimizer, after my clipping call has already shrunk the loss gradient. Clip the gradient to a seventh of its natural size and the decay term keeps its full magnitude, so the ratio of regularisation to learning signal multiplies by ~7. My wd of 5e-4 effectively becomes ~3.5e-3, and the sweep's table says 5e-3 is a cliff worth −2 points on its own, with the adaptive machinery amplifying from there. So the clipping arms were really measuring an accidental weight-decay overdose.

Cheap to test: rerun the catastrophe arm (lr 3e-3, clip 0.3) with weight decay removed. Result: 87.91 versus 73.13. Removing the regulariser recovered 14.8 points, essentially the whole crater. The clipped-and-undecayed model even edges out the unclipped-but-decayed baseline (86.98) (near-unit-norm gradients into Adam approach sign-SGD, apparently not a bad place at a hot rate), but that's two seeds and I'm leaving it there. So clipping's damage on this recipe routes mostly through coupled weight decay, the third case of two knobs sharing one mechanism after [EMA decay vs schedule](/posts/ema-decay-dose-response/) and [Adam vs AdamW decay](/posts/adam-weight-decay-dose-response/).

Before shipping `clip_grad_norm_`, log `total_norm` for an epoch; the clipping call returns it, so it's free. If your threshold sits above a heavy tail that engages on 0.1% of steps, you have a fuse; keep it. If it sits below your median norm, you have a global gradient rescaler that quietly re-doses any coupled regulariser. (AdamW's decoupled decay never rides the gradient, so it's immune.) And if what you wanted was protection against a hot learning rate, warmup does that job and charges nothing.

Caveats: one CNN with BatchNorm, 10-epoch budget, Adam. On architectures whose gradients genuinely spike, clipping has earned its reputation. The problem is the default: a threshold copied from a world with spikes into a model that never produces one.

## References

- [Goyal et al., Accurate, Large Minibatch SGD: Training ImageNet in 1 Hour (2017)](https://arxiv.org/abs/1706.02677)
- [Loshchilov and Hutter, Decoupled Weight Decay Regularization (2017)](https://arxiv.org/abs/1711.05101)
- [Kingma and Ba, Adam: A Method for Stochastic Optimization (2014)](https://arxiv.org/abs/1412.6980)
- [PyTorch documentation, torch.nn.utils.clip_grad_norm_](https://pytorch.org/docs/stable/generated/torch.nn.utils.clip_grad_norm_.html)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
