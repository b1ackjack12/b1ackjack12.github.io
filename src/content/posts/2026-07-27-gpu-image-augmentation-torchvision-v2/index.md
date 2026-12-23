---
title: "GPU batch augmentation: 13x faster, one random crop shared by the whole batch"
description: "torchvision transforms v2 applied to whole batches on the GPU ran an epoch in 0.16 s against 2.2 s for the best CPU worker setup. Every image in a batch gets the same random parameters, and the per-sample fix is 42x slower."
seoTitle: "GPU Image Augmentation With torchvision v2: 13x Faster"
seoDescription: "Batched GPU augmentation beat the best CPU worker setup 13x, but every image in a batch silently gets the same random crop, jitter and blur."
series: "pytorch-performance"
slug: "gpu-image-augmentation-torchvision-v2"
date: 2026-07-27
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "torchvision", "performance", "data augmentation", "deep-learning"]
---

In [an earlier benchmark](/posts/pytorch-dataloader-num-workers-windows/) the best data-loading setup I found on Windows was CPU workers: 8 persistent workers turned a 17-second epoch into 4 seconds. My [pipelines post](/posts/optimizing-pytorch-deep-learning-pipelines/) had listed one more lever I'd never measured, moving the transforms themselves onto the GPU. torchvision's `transforms.v2` API accepts plain tensors, works on whole batches and runs on CUDA, so the experiment is easy to set up. Same machine (16-core CPU, RTX 4080 Super), same method, one new contender.

The test data is 4,096 synthetic 224×224 uint8 images held in RAM. That's deliberate: no JPEG decoding and no disk I/O, so the numbers isolate augmentation cost. Real pipelines pay a decode cost that stays on the CPU either way. The augmentation stack is an ordinary ImageNet-style recipe, built once and used by both pipelines:

```python
from torchvision.transforms import v2

tfm = v2.Compose([
    v2.RandomResizedCrop(224, antialias=True),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    v2.GaussianBlur(5),
    v2.ToDtype(torch.float32, scale=True),
    v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])
```

The CPU pipeline applies `tfm` per sample inside `__getitem__`, the way every tutorial does. The GPU pipeline loads raw uint8 batches with zero workers, ships them to CUDA and applies the same `tfm` to the whole batch:

```python
for x in loader:          # raw uint8 batches, num_workers=0
    x = x.to("cuda", non_blocking=True)
    x = tfm(x)            # batched augmentation on the GPU
```

One admission first. My first run crashed with the most Windows error there is: `An attempt has been made to start a new process before the current process has finished its bootstrapping phase.` I had built the dataset at module level without an `if __name__ == "__main__":` guard, so each of the 8 spawned workers re-executed the whole script on import, rebuilt the ~600 MB dataset and started benchmarking inside the worker. Right after writing a whole post about `spawn` semantics. Guard your entry point.

## The results

Epoch times over 4,096 images, augmentation plus transfer to GPU, two epochs each:

| Pipeline | epoch 1 | epoch 2 |
|---|---|---|
| CPU transforms, num_workers=0 | 7.9 s | 8.1 s |
| CPU transforms, nw=8 + persistent | 9.9 s | 2.2 s |
| GPU batched transforms, nw=0 | 0.5 s | **0.16 s** |

The GPU pipeline is 13.5x faster than the best CPU configuration from the earlier post, and 50x faster than the single-process baseline. It also has no spawn cost, no worker RAM duplication (the 9.9-second first epoch on the worker row is eight processes each receiving a pickled copy of the dataset) and no cross-process batch serialization. Per batch of 64, the whole augmentation stack costs about 1.5 ms of GPU time, small enough to hide behind most models' forward passes, though it does share the device with training.

![A factory conveyor where one giant stamping press marks an entire tray of parts in a single stroke](./figure-1.jpg)

I expected the GPU to win. I did not expect 50x.

## The catch: one random draw per batch

A v2 random transform samples its parameters once per call. Called on a single image, that's one crop rectangle per image. Called on a batch of 64, it's one crop rectangle, the same one, for all 64 images. Same jitter factors, same blur sigma, same flip decision for the whole batch.

I checked this directly rather than trusting my reading of the source: eight identical images with a white stripe, through `v2.RandomRotation(degrees=30)` as a batch, and all eight outputs came out bit-identical with one shared angle. The same eight images through the transform one at a time gave seven out of seven rotated differently from the first:

```python
rot = v2.RandomRotation(degrees=30)
out = rot(batch)   # (8, 3, 64, 64) -> every image rotated by the SAME angle
outs = torch.stack([rot(batch[i]) for i in range(8)])  # independent angles
```

So batched GPU augmentation quietly changes what "random augmentation" means: at batch size 64 you get 64x fewer distinct parameter draws per epoch. Nothing warns you; you'd only notice by comparing images within a batch, which nobody does.

## The obvious fix is 42x slower

My first instinct was the loop above: keep the GPU, apply per sample. Measured: 1.5 ms per batch batched, 62.5 ms per batch looping. The 42x penalty comes from launching every kernel 64 times on tiny tensors, which is exactly the workload GPUs are bad at. At 62.5 ms per batch, the per-sample GPU loop costs 4 seconds per epoch, slower than the CPU worker pipeline it was supposed to replace.

![A wall of tiny individual rubber stamps versus one large stamp, the tiny stamps surrounded by clutter and a long clock shadow](./figure-2.jpg)

That leaves a few options. You can accept per-batch parameters; across an epoch you still see many draws, just batch-granular, and whether that costs accuracy is task-dependent and I haven't measured it yet (it's the obvious follow-up). You can split the stack: keep the cheap spatial randomness (crop, flip) per-sample on the CPU where it costs microseconds, and move only the expensive photometric ops to the GPU, losing per-sample blur and jitter diversity but keeping per-sample geometry. Or you can use a library built for this: Kornia's augmentation module samples parameters per sample while still running batched on the GPU. I haven't benchmarked it, so it gets a mention rather than a number.

## What I do with this

For my own work the decision splits by workload. The [windowed IMU datasets](/posts/preparing-imu-sensor-data-for-deep-learning/) don't touch any of this; their `__getitem__` is a slice and zero workers is still the answer. For image training on this Windows box, batched GPU augmentation is now my default for any experiment where augmentation diversity isn't the thing being studied. At 0.16 seconds an epoch the data pipeline has stopped being a line item. For accuracy-critical runs I either pay the CPU worker cost knowingly or accept batch-granular randomness knowingly. The 13x speedup was advertised; the shared random draw was not. Three posts measuring the same pipeline, and each time the headline number was real and the catch wasn't in the documentation.

## References

- [PyTorch documentation, torch.utils.data (DataLoader, num_workers, persistent_workers)](https://pytorch.org/docs/stable/data.html)
- [torchvision documentation, Transforming and augmenting images](https://pytorch.org/vision/stable/transforms.html)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
