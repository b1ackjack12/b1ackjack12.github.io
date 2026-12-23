---
title: "Concatenated TTA costs 8% at batch 1; the sequential loop always pays 10x"
description: "Sequential TTA pays 2x for a flip and 10x for ten views at every batch size. Stacking the views into one batch rides the GPU's fixed-overhead floor: at batch 1 ten views cost 1.08x, at batch 512 the discount is gone."
seoTitle: "TTA Serving Cost: Ten Views for 8% With Concatenated Batches"
seoDescription: "Sequential TTA pays 2x for a flip and 10x for ten views at every batch size. Concatenated TTA rides the GPU overhead floor: ten views cost 8%."
series: "deployment"
slug: "tta-serving-price-measured"
date: 2026-10-22
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["tta", "inference", "gpu", "deployment", "performance"]
---

My [test-time augmentation post](/posts/test-time-augmentation-measured/) ended with a price list: +0.56 accuracy for 2.0x inference cost, +0.71 for 10.0x, scaling exactly with view count. Then a reader asked a question my benchmark had dodged. Those timings ran the flipped copies as a second forward pass. What happens if you concatenate them into the same batch? Does the overhead stay linear, or does something nonlinear happen when the batch doubles?

Two rows answered it, and they implied the original price list was only the worst case, so I ran the full table. The sweep: five batch sizes, the usual CIFAR ResNet18, warmed-up CUDA-event timings, median of up to 100 reps. "Sequential" launches one forward pass per view (how my original benchmark and most tutorial code do it); "concat" stacks all views into a single batch and launches once.

The four implementations are small closures:

```python
plain = lambda: model(x)

def seq2():
    model(x)
    model(torch.flip(x, dims=[3]))

def cat2():
    model(torch.cat([x, torch.flip(x, dims=[3])], dim=0))

def seq10():
    for v in make_views10(x):
        model(v)

def cat10():
    model(torch.cat(make_views10(x), dim=0))
```

## The price depends on how you ask

| batch | plain latency | flip, sequential | flip, concat | 10-view, sequential | 10-view, concat |
|---|---|---|---|---|---|
| 1 | 1.98 ms | 2.01x | **1.07x** | 10.26x | **1.08x** |
| 8 | 1.95 ms | 2.01x | **0.97x** | 10.30x | 1.55x |
| 32 | 1.85 ms | 2.02x | 1.45x | 10.20x | 7.88x |
| 128 | 4.95 ms | 2.00x | 2.38x | 9.95x | 12.45x |
| 512 | 24.7 ms | 2.00x | 1.99x | 9.99x | 10.03x |

The sequential columns first: 2.0x and 10x at every batch size. Each extra forward pass pays the full launch-and-sync cost no matter how empty the GPU is. Now look at the plain-latency column: from batch 1 to batch 32, latency barely moves, 1.98, 1.95, 1.85 ms. That's the fixed-overhead floor the [serving-crossover post](/posts/cpu-vs-gpu-serving-crossover/) kept running into. At small batches the GPU is mostly waiting on launches, so a 32-image batch finishes in the same time as a single image.

Concat uses exactly that slack. At batch 1, stacking ten views makes a batch of ten, still far below the floor's capacity, so the full view set rides along at 1.08x. The ensemble that won +0.71 in the accuracy post, the largest reliable gain I've measured on any knob, costs eight percent of latency at the batch size most online services actually serve. The flip-only version measures 0.97x–1.07x down there, which is free; the sub-1.0 reading is timing noise. Even at batch 32, concat charges 1.45x for the flip against sequential's 2.02x.

![Two elevators making the same trip: one carrying a single rider, the other comfortably carrying ten](./figure-1.jpg)

## Where the discount ends, and a wrinkle at batch 128

The discount comes from idle capacity, so it goes away as the batch fills the machine. By batch 512 the two implementations converge to the same price (1.99x vs 2.00x; 10.03x vs 9.99x). A saturated GPU has no slack to hide views in. That's the regime my original benchmark measured, which is why it saw clean multiples.

The wrinkle is batch 128, where concat is worse than sequential: 2.38x vs 2.00x for the flip, 12.45x vs 9.95x for ten views. It isn't a scheduling spike; the per-image efficiency curve is just non-monotonic. On this GPU batch 128 happens to be an unusually efficient shape (4.95 ms ≈ 38.7 µs/image, better than batch 512's 48.3 µs/image), so concatenating out of that sweet spot into batch 256 or 1280 means paying the neighbouring, worse per-image rate, while sequential gets to run the sweet-spot shape repeatedly. Batch-shape performance has local terrain, and a one-line change that doubles your shape can land anywhere on it. If your serving batch sits mid-range, measure both; it's a five-minute benchmark.

So the decision rule: compute `batch × views`. If that product stays inside your GPU's flat region (here, up to roughly 64–100 images), TTA via concat is nearly free and you should take the accuracy. If it lands beyond saturation, TTA costs its full multiplier no matter the implementation. In between, measure. And don't ship the sequential loop from tutorial code without checking; at small batches it pays double for nothing.

Housekeeping: this revises the [TTA post's](/posts/test-time-augmentation-measured/) cost column from "2.0x/10.0x" to "up to 2.0x/10.0x, as low as ~1.0x/1.1x at small batches with concatenated views". The accuracy numbers stand. And this post exists because someone asked a sharper question about my benchmark than I had; I hope that keeps happening.

Caveats: one GPU (RTX 4080 SUPER), fp32, one small model with tiny images. Bigger inputs fill the floor faster, which shrinks the free region.

---

**P.S. (2026-10-27).** Two more questions came in after this went up: does anything change past batch 512, and does the picture hold for other layer configs? I ran both. Past 512 it's boring. Per-image cost pins at ~49 µs from 512 all the way through 4096, with sequential and concat both sitting at exactly 2.0x. The layer configs were the interesting part. Stock ResNet-18 (7×7 stride-2 stem plus maxpool, which shrinks activations much earlier than my CIFAR stem) keeps its discount much longer: at batch 512 concat was still only 1.65x against sequential's 2.2x, and full price didn't arrive until around 1024. ResNet-50 went the other way, discount mostly gone by 512, though batch 32 still rode at 1.17x. So what matters is where your card saturates; the architecture just moves that line, heavier activations left and lighter ones right.

## References

- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
