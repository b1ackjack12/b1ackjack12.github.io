---
title: "Flip TTA gained +0.56 points, seven times what EMA earned"
description: "Ten paired seeds of the tuned CIFAR ResNet18, evaluated plain and with flip, shift and shift-plus-flip views. Averaging with the mirror image gained +0.56 points for 2.0x inference cost; one flip beat four shifts combined."
seoTitle: "Test-Time Augmentation Measured: One Flip Beat Every Trick"
seoDescription: "Ten paired seeds, four view sets, clean GPU timings. Averaging with the mirror image gained +0.56 points, seven times what EMA earned."
series: "training-knobs"
slug: "test-time-augmentation-measured"
date: 2026-09-16
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "test-time augmentation", "inference", "statistics", "deployment"]
---

Test-time augmentation has a reputation problem. It's the trick Kaggle winners confess to in the last paragraph, and the thing production engineers wave off as leaderboard cosmetics. The idea is simple: run inference on several transformed copies of the input and average the probabilities. Because it multiplies serving cost, most advice online rounds it down to "not worth it" without a number attached. After a month of measuring training tricks whose true effects turned out to be [+0.08](/posts/ema-weights-measured/), [+0.14](/posts/seed-noise-vs-real-improvements/), or [zero](/posts/har-augmentation-fifty-splits/), I wanted TTA on the same scale. Ten seeds of the usual tuned CIFAR ResNet18 recipe, each model evaluated four ways (plain, mirror-flip averaging, five 2-pixel shifts, and shifts plus flips), every comparison paired within run, plus warmed-up GPU timings for the price.

> **Update (2026-10-22):** the cost column below is the worst case. These timings run each view as a separate forward pass at a saturating batch size. A good question about batching the views together prompted [a full repricing](/posts/tta-serving-price-measured/): with views concatenated into one batch, flip TTA costs ~1.0–1.4x at small serving batches, and the full 10-view set drops to 1.08x at batch 1. The accuracy numbers here are unaffected.

The views are built like this:

```python
def make_views(x, mode):
    """Return list of views of x (B,3,32,32) for a TTA mode."""
    if mode == "plain":
        return [x]
    if mode == "hflip":
        return [x, torch.flip(x, dims=[3])]
    # shift views: center + 4 shifts of 2px via reflect pad
    p = F.pad(x, (2, 2, 2, 2), mode="reflect")  # (B,3,36,36)
    shifts = [p[:, :, 2:34, 2:34],   # center (== x)
              p[:, :, 0:32, 2:34],   # up
              p[:, :, 4:36, 2:34],   # down
              p[:, :, 2:34, 0:32],   # left
              p[:, :, 2:34, 4:36]]   # right
    if mode == "shift5":
        return shifts
    if mode == "shift5+flip":
        return shifts + [torch.flip(v, dims=[3]) for v in shifts]
    raise ValueError(mode)
```

## The table

| view set | views | paired delta vs plain | wins | inference cost (512 imgs) |
|---|---|---|---|---|
| plain | 1 | — | — | 24.8 ms (1.0x) |
| **+ horizontal flip** | 2 | **+0.56 (t = 11.5)** | 10/10 | 49.5 ms (2.0x) |
| 5 shifts | 5 | +0.27 (t = 7.3) | 10/10 | 123.9 ms (5.0x) |
| 5 shifts × flips | 10 | +0.71 (t = 19.9) | 10/10 | 247.6 ms (10.0x) |

Baseline 89.00 ±0.15 across seeds. For scale: the training-side tricks in these posts (EMA, label smoothing, augmentation comparisons) have been fighting over effects between +0.08 and +0.36, most of them needing ten-plus seeds and paired statistics just to be visible. Averaging each prediction with its mirror image gained +0.56, won in ten runs out of ten, and required changing nothing about training. No schedule, no optimizer, no data pipeline, four lines in the eval loop. It is, by a factor of roughly seven over EMA, the largest reliable accuracy gain this hardware has produced, and with a paired standard deviation of 0.15 it isn't anywhere near the noise floor.

## The views are not equal

The naive model of TTA, more views more better, dies in row three. Four extra translation views bought +0.27 in total; one extra flip view bought +0.56. A single flip is worth more than four shifts combined, per view a difference of nearly an order of magnitude. The reason is visible from the training config: the model trained with `RandomHorizontalFlip`, so left-right mirroring is a symmetry the data genuinely has and the model was taught to respect, and averaging over it cancels the model's residual asymmetry almost for free. Two-pixel translations are a weaker, blurrier invariance; the views mostly agree with the original and contribute mostly redundancy. Going from 2 views to 10 quintuples the compute and adds just +0.15 on top of the flip. TTA is not a volume business. Pick the transformations that match your data's true symmetries, which in practice means the ones in your training augmentation, and stop.

![A hall of mirrors where one true mirror reveals a clear second view of a figure, while a row of slightly-shifted funhouse mirrors just show blurry near-duplicates](./figure-1.jpg)

## Why it doesn't get shipped

Because of where the bill arrives. A training trick costs once, on your GPU, before deployment. TTA costs at serving time, on every request, forever. The 2.0x in the table is exactly the throughput cut a serving fleet takes, with none of the muddiness of [the batching curves](/posts/gpu-inference-batching-measured/) to hide behind (the timing scaled exactly with view count, 2.0x/5.0x/10.0x, no fixed overhead to amortize). Whether that trade is good depends on which side of the meter you live on. If your model serves millions of requests a day at tight latency, +0.56 for double the fleet is probably a bad deal. If you run batch evaluation, offline scoring, or medical or safety-critical inference where accuracy is the whole point, half-price throughput for the biggest single gain I've measured is a bargain.

Caveats: one dataset, one small model, 32×32 images where a 2-pixel shift is proportionally large. Flip TTA only makes sense for data with genuine mirror symmetry (photos yes, digits and text no; a mirrored "3" is not a "3"). But the lesson travels: the cheapest accuracy on the menu wasn't in the training loop, where I'd spent a month digging for scraps with paired t-tests. It was in the eval loop, dismissed as a competition hack.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [PyTorch documentation, torch.optim (weight averaging: SWA and EMA)](https://pytorch.org/docs/stable/optim.html)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
