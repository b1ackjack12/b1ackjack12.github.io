---
title: "Shorter IMU windows leak more of CutMix's confidence tax"
description: "Same model, same fifty subject splits, windows cropped from 128 samples down to 32. The share of the soft-label deflation that shows up on clean windows goes from 13% to 25%."
seoTitle: "CutMix Pass-Through vs IMU Window Length: 13% to 25%"
seoDescription: "Windows center-cropped from 128 to 32 samples, CutMix at half and full dose, fifty paired splits: pass-through climbs 13 / 16 / 19 / 25 percent."
series: "cutmix-tax"
slug: "cutmix-pass-through-window-length"
date: 2026-11-24
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "cutmix", "augmentation", "calibration", "statistics"]
---

In an [earlier post](/posts/cutmix-dose-imu-pass-through/) I found that CutMix costs the IMU activity classifier much less clean-input confidence than it costs a ResNet on CIFAR-10. The soft labels ask the model to be less sure on patched inputs, and some of that carries over to inputs with no patch at all. On CIFAR about 39% of the deflation carried over. On the sensor model it was about 13%. [Last week](/posts/cutmix-pass-through-receptive-field/) I tried to pin that on the architecture (small receptive field, average pooling over time) by swapping both out, and the number didn't move. So the remaining suspect was the data.

The cheapest way to change the data without touching the model is window length. The [window-length post](/posts/har-window-length-measured/) from September already has a harness that centre-crops the standard 2.56-second windows (128 samples at 50 Hz) to 96, 64 and 32 samples, and found that the shortest one costs under a point of accuracy. So I reused it: the same avgpool model, the same fifty paired subject splits, four window lengths, CutMix at p = 0, 0.5 and 1 on each. That is 600 training runs, about 23 minutes on the 4080.

A quick recap of the setup for anyone who hasn't read the other posts. The 1-D CutMix splices a time segment from another window into this one and mixes the labels in proportion to the segment length:

```python
def rand_segment(T, lam, rng=np.random):
    cut = int(T * (1.0 - lam))
    c = rng.randint(T)
    t1, t2 = np.clip(c - cut // 2, 0, T), np.clip(c + cut // 2, 0, T)
    return t1, t2
```

The crop just keeps the middle of each window:

```python
def crop(x, L):
    if L == x.shape[2]:
        return x
    start = (x.shape[2] - L) // 2
    return np.ascontiguousarray(x[:, :, start:start + L])
```

"Pass-through" is the number I keep coming back to. It is how much the model's mean confidence on clean test windows drops relative to the baseline, divided by how much the soft labels asked it to drop on average. The segment is a fraction of whatever window it lands in, so the labels ask for the same thing at every length, a mean confidence of about 71 to 72. The only thing that changes is how much signal a window holds.

## Four lengths, three doses

| window | duration | baseline acc (Δ vs 128) | baseline obedience err | clean gap at p = 0.5 / 1 | pass-through at p = 0.5 / 1 | Δ vs 128 at p = 1 |
|---|---|---|---|---|---|---|
| 128 | 2.56 s | 92.62 | 21.3 | 2.20 / 3.85 | 15.3 / **13.4%** | — |
| 96 | 1.92 s | 92.56 (−0.06) | 21.6 | 2.29 / 4.58 | 15.8 / **15.9%** | +2.5 (t = +12.9, 48/50) |
| 64 | 1.28 s | 92.30 (−0.32) | 22.1 | 2.54 / 5.33 | 17.8 / **18.6%** | +5.2 (t = +18.9, 50/50) |
| 32 | 0.64 s | 91.80 (−0.81) | 24.4 | 3.26 / 6.87 | 23.4 / **24.6%** | +11.2 (t = +35.6, 50/50) |

The baseline accuracy deltas match [September's](/posts/har-window-length-measured/) −0.11 / −0.34 / −0.87 to within a tenth of a point, which is a useful check that the harness is doing the same thing it did then. Every clean-confidence gap is 0 of 50 splits with |t| above 34. CutMix's accuracy effect is +0.15 to +0.20 at every length (t between 1.5 and 2.0), same as before: not much.

![Four sensor-trace strips of decreasing length, each with a spliced segment, beside coin stacks that grow as the strips shorten](./thumbnail.jpg)

## The rate moves this time

Going from 2.56 to 0.64 seconds takes the full-dose pass-through from 13.4% to 24.6%. The tax nearly doubles (3.85 to 6.87 points of confidence) while the labels ask for the same deflation and the baseline gives up only 0.8 points of accuracy. The climb is monotonic and every step is clear: +2.5 at 96 samples, +5.2 at 64, +11.2 at 32, the last two in fifty of fifty splits. The half dose follows the same curve within two points, so the tax is still proportional to dose at every length and only the slope changes. After two posts where nothing I changed moved this number, the first change to the input itself nearly doubled it.

What didn't change: the request, the model, and (mostly) how the untrained model behaves on patched inputs. The baseline's obedience error drifts from 21.3 to 24.4 across the four lengths. That is three points against an eleven-point change in pass-through, and last week's post already showed those two quantities aren't tied together.

My reading is that it comes down to how much of each window is spare. A 2.56-second window at 50 Hz holds two or three gait cycles. If a model has learned to discount a patched region, it can afford to, because a clean window carries the same evidence two or three times over. At 0.64 seconds a window holds less than one cycle. There is no second copy of the evidence, so whatever discounting the soft labels taught has nowhere to hide and shows up on clean inputs as lower confidence. I can't prove that from this table alone, but it fits all three IMU posts, and it makes two predictions I can test, which I'll get to at the end.

![Four waveform strips, each a shorter crop of the one above, with a spliced segment in each and coin stacks that grow down the page](./figure-1.jpg)

It would also explain why the image model leaks three times as much. A 32-by-32 CIFAR image isn't redundant in this sense: the object fills it, every patch carries evidence nothing else in the image duplicates, and the CutMix box takes about thirty percent of it. On this scale the image model sits past the short end of the IMU curve (24.6% at a window that is already a fraction of a gait cycle, 39% on an input with no spare evidence), and the ordering is what the redundancy story predicts.

## What it costs at the short end

The practical column is calibration, and it runs the same direction. The baseline's over-confidence grows slightly as the window shrinks (+2.6 to +3.0 points), but the full-dose tax grows faster, so the full dose overshoots past honest by more at each step: −1.4 at 128 samples, −2.1 at 96, −2.7 at 64, −4.0 at 32, with ECE going from 3.7 to 5.2. The half dose stays near the honest line at every length (ECE 3.2 to 3.4 against baselines of 4.1 to 4.5) and is the only setting in the table that improves calibration everywhere.

So if you run [short windows](/posts/har-window-length-measured/) to cut latency, turn CutMix down with them. At 0.64 seconds the full dose is four points under-confident on clean input in exchange for a two-point gain in dominant-class hits on patched input. The occlusion skill does scale the other way (the full dose buys 3.8 points of dominant-class hits at 32 samples against 2.1 at 128), so short windows are where CutMix teaches the most and charges the most.

Caveats: one sensor dataset, one small model, one training budget, two doses of one augmentation, four centre crops of one window, fifty subject splits with their usual spread. I didn't try other crop positions or other sampling rates, and the gait-cycle explanation is an interpretation, not something this table proves.

Two things I want to check next. On the signal side, a 16-sample window (0.32 seconds) should pass through more than thirty percent if the redundancy story is right. On the image side, tiling a CIFAR image 2×2 into a 64×64 mosaic gives the ResNet a duplicate of every patch, and its pass-through should fall from 39% toward the IMU model's range. The first is a three-second run per model; the second is an afternoon of GPU.

## References

- [Yun et al., CutMix: Regularization Strategy to Train Strong Classifiers with Localizable Features (2019)](https://arxiv.org/abs/1905.04899)
- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
