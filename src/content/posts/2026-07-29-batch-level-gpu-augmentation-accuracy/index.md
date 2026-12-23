---
title: "Per-batch augmentation: 0.07 points lost over ten seeds, 6x faster training"
description: "25 CIFAR-10 models trained with per-sample, per-batch and no augmentation. Per-batch parameter sharing cost 0.07 points over ten seeds, within noise, while the first five seeds had pointed the other way."
seoTitle: "Does Batch-Level GPU Augmentation Hurt Accuracy? 25 Models"
seoDescription: "What shared per-batch augmentation parameters cost on CIFAR-10, measured over 25 trained models, and how five seeds nearly gave the wrong answer."
series: "pytorch-performance"
slug: "batch-level-gpu-augmentation-accuracy"
date: 2026-07-29
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "data augmentation", "deep-learning", "experiments", "torchvision"]
---

In [an earlier post](/posts/gpu-image-augmentation-torchvision-v2/) I found that batched GPU augmentation was 13x faster than CPU workers, with one catch: every image in a batch gets the same random crop, jitter and blur. I didn't know whether that mattered for accuracy, and said I'd rather measure it than guess. This is the measurement.

The setup is small on purpose so I could afford repetition: CIFAR-10 cut down to 10,000 training images (a smaller training set amplifies augmentation effects, which is what's under test), a compact 6-conv-layer network with batch norm, 20 epochs of SGD with cosine decay, batch size 128, RTX 4080 Super. The augmentation is the standard CIFAR trio, `RandomCrop(32, padding=4)`, horizontal flip and color jitter, applied three ways:

- **no-aug**: nothing, the control.
- **per-sample**: transforms inside `__getitem__`, one parameter draw per image. The textbook way.
- **per-batch**: raw batches to the GPU, transforms applied to the whole batch, one parameter draw per 128 images. The fast way, with the caveat under test.

Everything else (model init, data order, learning rate schedule) is identical, and each configuration ran with several seeds. The per-batch training loop is two lines away from the normal one:

```python
for x, y in loader:              # raw uint8 batches
    x, y = x.cuda(), y.cuda()
    x = aug(x)                   # one dice roll per batch
    x = normalize(x)
    ...
```

One Windows footnote. My first run died with `RuntimeError: "nll_loss_forward_reduce_cuda_kernel_2d_index" not implemented for 'Int'`. CIFAR-10's labels come as a Python list; `np.array` on Windows defaults to int32, and `cross_entropy` wants int64. On Linux the same line defaults to int64 and never crashes. If your loss complains about `'Int'` on Windows, append `.long()`.

## Five seeds, wrong answer

The first five seeds:

| Config (seeds 0–4) | test accuracy |
|---|---|
| no-aug | 76.84% ± 0.21 |
| per-sample | 78.37% ± 0.28 |
| per-batch | 78.03% ± 0.59 |

Two solid findings and one trap. Augmentation works (+1.5 points over the control, which is why the training set is small), and per-batch clearly keeps most of the benefit. The trap: per-batch trails per-sample by 0.34 points, and I very nearly wrote that down as the cost of sharing parameters. It's small, plausible, and confirms the worry behind the experiment.

But 0.34 points with those standard deviations and five runs per side isn't a result. So I ran five more seeds of each augmented configuration:

| Config (seeds 5–9 only) | test accuracy |
|---|---|
| per-sample | 78.18% ± 0.33 |
| per-batch | 78.37% ± 0.30 |

The ordering reversed. The second batch of seeds says per-batch is better, by about the margin the first batch said it was worse. Pooling all ten seeds per configuration:

| Config (10 seeds) | test accuracy | wall-clock per run |
|---|---|---|
| per-sample | 78.27% ± 0.32 | 53–71 s |
| per-batch | 78.20% ± 0.50 | **10 s** |

The difference is 0.07 percentage points. Seed-to-seed noise is 0.3 to 0.5 points. On this task, at this batch size, the penalty I set out to quantify is zero as far as ten seeds can tell.

![Two archery targets with nearly identical arrow clusters, one shot by a fast archer and one by a slow careful archer](./figure-1.jpg)

## The wall-clock column

Meanwhile, per-batch runs finished in 10 seconds, identical to training with no augmentation at all, while per-sample runs took 53 to 71 seconds. The augmentation pipeline disappeared from the budget. That's the [earlier 13x microbenchmark](/posts/gpu-image-augmentation-torchvision-v2/) holding up inside a real training loop: end to end, the fast path trained six times faster and matched the textbook path within noise.

For experiment-heavy work that adds up. Twenty-five training runs went into this post; on the per-sample pipeline they'd have taken about half an hour, on the per-batch pipeline under five minutes. The 25-model experiment you run beats the cleaner one you don't.

## What this does and doesn't show

The claim is narrow: for a standard crop/flip/jitter recipe on a 10k-image CIFAR-10 subset at batch size 128, per-batch parameter sharing cost nothing detectable across ten seeds. It doesn't say the caveat never bites. Three regimes where I'd re-measure first: much larger batches (batch 1024 means one draw per 1024 images, 8x coarser than I tested), aggressive policies like RandAugment whose whole value is per-image diversity, and long schedules where augmentation is the main regularizer. The per-batch variance also ran higher in my data (±0.50 vs. ±0.32). That could be a real effect of coarser randomness, but ten seeds can't separate it from luck.

![A single die being rolled over a whole tray of items versus individual dice on each item, both trays ending up looking similar](./figure-2.jpg)

The other lesson is the one from the middle of the post: my first five seeds produced a clean, publishable, wrong ordering. Nothing about the setup was sloppy, and it still misled me, because a 0.3-point effect can't be resolved with five samples of 0.3-to-0.6-point noise. If a blog post, mine included, reports a small accuracy difference from a handful of runs without spreads, treat it as an anecdote. The cheap fix is the one this speedup happens to buy: when a run costs 10 seconds, there's no excuse not to run ten of them.

So the [catch from the earlier post](/posts/gpu-image-augmentation-torchvision-v2/) gets its answer, at least for my workloads: real mechanism, no measurable damage, and the fast path is now my default for image experiments. Measure it on the augmentation policy you actually use before taking my word for it.

## References

- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
