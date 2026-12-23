---
title: "num_workers=4 made training 47% slower on Windows until persistent_workers"
description: "On Windows, 4 DataLoader workers made each epoch 47% slower than none and 8 workers 2.4x slower, because workers are respawned every epoch. persistent_workers=True turned the same 4 workers into a 2x speedup."
seoTitle: "DataLoader num_workers=4 Made Training 47% Slower on Windows"
seoDescription: "On Windows, 4 DataLoader workers made each epoch 47% slower and 8 workers 2.4x slower. The fix is one flag Linux tutorials never mention."
series: "pytorch-performance"
slug: "dataloader-num-workers-windows"
date: 2026-08-26
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "dataloader", "windows", "performance", "training"]
---

The standard advice for a slow PyTorch input pipeline is one line long: set `num_workers` to something bigger than zero and let subprocesses prepare batches while the GPU trains. This week I finally measured it on my own machine (Windows, RTX 4080 SUPER, ResNet18 on CIFAR-10 with standard augmentation), and it made training slower, by an amount that grew with how many workers I added.

It joins earlier Windows-specific findings ([torch.compile needed version pinning and a MAX_PATH workaround](/posts/torch-compile-on-windows/), [the driver silently spills VRAM to system memory](/posts/training-past-gpu-memory-limits/)), and this one has the simplest fix: one keyword argument. An [earlier benchmark](/posts/pytorch-dataloader-num-workers-windows/) timed the loader by itself on FashionMNIST with a light and a heavy transform stack. This one times whole training epochs, where the GPU's own work sets the floor.

## The measurement

ResNet18 adapted for CIFAR-10, batch 128, RandomCrop + flip + normalize on the CPU side, three epochs per configuration, wall-clock time per epoch. The `first batch` column is how long the loader took to yield its first batch after the epoch started. The timing loop records both:

```python
    for ep in range(epochs):
        t0 = time.perf_counter()
        first = None
        for x, y in loader:
            if first is None:
                first = time.perf_counter() - t0
            if train:
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                loss = crit(model(x), y)
                loss.backward()
                opt.step()
        if train:
            torch.cuda.synchronize()
        epoch_times.append(time.perf_counter() - t0)
        first_batch_times.append(first)
```

| configuration | epoch 1 | epochs 2–3 | first batch, each epoch |
|---|---|---|---|
| workers=0 | 16.9 s | **15.2 s** | 0.03 s |
| workers=2 | 16.8 s | 15.8 s | **7.7 s** |
| workers=4 | 22.9 s | **22.4 s** | **14.6 s** |
| workers=8 | 36.5 s | **36.3 s** | **28.2 s** |
| workers=2 + persistent | 15.3 s | 7.5 s | 0.03 s after ep. 1 |
| workers=4 + persistent | 22.0 s | **7.4 s** | 0.03 s after ep. 1 |
| workers=8 + persistent | 35.3 s | 7.4 s | 0.03 s after ep. 1 |

Top half: more workers, monotonically worse. Four workers is 47% slower than none; eight workers is 2.4x slower. The first-batch column says where the time goes: with 8 workers, the loader spends the first 28 seconds of every epoch yielding nothing.

That 28 seconds is process startup. Windows has no `fork()`, so every DataLoader worker is a fresh Python interpreter that re-imports torch and torchvision and unpickles its own copy of the dataset, about 3.5 seconds per worker on my machine. By default the DataLoader tears all of them down at the end of each epoch and spawns them again. On Linux, `fork()` makes a worker cost milliseconds, which is why the tutorials never mention this. The advice is implicitly Linux advice.

`persistent_workers=True` is the entire fix. Workers are spawned once and survive across epochs, so the spawn cost is paid only on epoch 1. The same four workers that were 47% slower become 2x faster than single-process, 7.4 seconds per epoch. Over a 100-epoch run, the difference between `num_workers=8` with and without that flag is 60 minutes versus 13.

![A relay race where the runners are dismissed and re-hired between every lap, versus a team that stays on the track](./figure-1.jpg)

## Where it plateaus, and a flag that did nothing

Steady-state training time bottoms out at 7.4 s/epoch for 2, 4 and 8 workers alike, so I measured the pipeline alone, same loader with no model:

| loader only | steady epoch |
|---|---|
| workers=0 | 11.2 s |
| workers=4 + persistent | 3.3 s |
| workers=8 + persistent | 1.7 s |

Data preparation scales fine: 8 workers produce batches 6.6x faster than the main process. But once the loader (3.3 s) is faster than the GPU's compute for the epoch (~7.4 s), it hides behind training and extra workers change nothing. So the right worker count is the smallest one that gets the pipeline under the GPU time. For this workload, two.

The comparison also puts a number on what `num_workers=0` costs: the main process spends 11.2 of its 15.2 seconds doing augmentation, serialized with training, and the GPU sits idle for most of the epoch on a machine where the GPU costs ten times what the CPU does.

One null result: `pin_memory`, the other flag tutorials hand out for free speed, measured 7.4 s/epoch on versus 7.4 s/epoch off. It presumably matters somewhere, with larger images or tighter loops, but here it did nothing I could measure.

## What I changed

My loaders now read `num_workers=4, persistent_workers=True`. Performance advice ships with an invisible environment attached, and `num_workers` turns out to be a Linux idiom that Windows punishes at three and a half seconds per worker per epoch. The loop that told me so, time per epoch and time to first batch side by side, takes ten lines, and the first-batch column identified the problem before I'd formed a theory. Caveats: one machine, torch 2.6.0+cu126, CIFAR-sized samples. Your plateau will sit wherever your GPU-to-augmentation ratio puts it.

## References

- [PyTorch documentation, torch.utils.data (DataLoader, num_workers, persistent_workers)](https://pytorch.org/docs/stable/data.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
- [Krizhevsky, The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html)
