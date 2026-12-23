---
title: "On Windows, persistent_workers=True mattered more than any num_workers value"
description: "DataLoader worker counts timed on a 16-core Windows machine with a light and a heavy transform stack. Two workers were slower than none; persistent_workers cut epoch 2 from 5.9 s to 2.2 s."
seoTitle: "PyTorch DataLoader num_workers on Windows, Benchmarked"
seoDescription: "num_workers measured on a 16-core Windows machine: workers made light pipelines slower, and one overlooked flag mattered more than any count."
series: "pytorch-performance"
slug: "pytorch-dataloader-num-workers-windows"
date: 2026-07-24
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "deep-learning", "performance", "windows", "data loading"]
---

In [an earlier post on CPU-GPU bottlenecks](/posts/optimizing-pytorch-deep-learning-pipelines/) I passed along the standard advice for `DataLoader` tuning: raise `num_workers`, start near your core count, tune downward. It's what every tutorial repeats, and I had never benchmarked it on the OS I develop on every day. So I did. Windows, 16-core CPU, PyTorch 2.6.0, FashionMNIST with two transform pipelines, one trivial (`ToTensor` + `Normalize`) and one deliberately expensive (random rotation, elastic deformation, Gaussian blur, roughly what a real augmentation stack costs). Batches of 256, two full epochs per configuration, tensors moved to the GPU as they arrive. The timing loop is nothing clever:

```python
dl = DataLoader(ds, batch_size=256, shuffle=True, num_workers=nw,
                persistent_workers=persistent, pin_memory=pin)
for ep in range(2):
    t = time.perf_counter()
    for x, y in dl:
        x = x.to("cuda", non_blocking=True)
    torch.cuda.synchronize()
    print(f"epoch {ep}: {time.perf_counter() - t:.2f}s")
```

I timed each epoch separately and also the wait for the first batch. That second number turned out to be where the Windows-specific cost shows up.

This post times the data loader by itself, with no model behind it. The same question measured inside a real training loop (ResNet18 on CIFAR-10, where the GPU sets the floor) is in [a later post](/posts/dataloader-num-workers-windows/).

## Light pipeline: no worker count beat zero workers

Trivial transforms, 60,000 samples, 235 batches per epoch:

| num_workers | first batch | epoch 1 | epoch 2 |
|---|---|---|---|
| 0 | 0.04 s | 6.3 s | 5.8 s |
| 2 | 2.8 s | 7.6 s | 7.7 s |
| 4 | 3.4 s | 6.1 s | 5.9 s |
| 8 | 4.5 s | 6.2 s | 6.3 s |

Two workers were consistently slower than none, and four or eight only tied the single-process baseline.

Two things are working against you. The first is in the "first batch" column: on Windows, worker processes are created with `spawn`, not `fork`. Each worker starts a fresh Python interpreter, re-imports your modules and receives a pickled copy of the dataset object. My workers took around 3 to 4.5 seconds just to come up. And because a `DataLoader` tears its workers down when an iterator is exhausted, that cost is paid again every epoch by default.

The second is less visible. Batches come back from a worker through inter-process communication, and for a transform this cheap, serializing them costs about as much as doing the work in-process. A `ToTensor` on a 28×28 image is too small a job to amortize the overhead.

![A relay race where the baton handoff between runners takes longer than the running itself](./figure-1.jpg)

## The flag that made the difference

`persistent_workers=True` keeps the worker pool alive across epochs instead of respawning it. Same light pipeline, four workers:

| Configuration | epoch 1 | epoch 2 |
|---|---|---|
| nw=4 | 6.1 s | 5.9 s |
| nw=4, persistent_workers=True | 5.3 s | **2.2 s** |

Epoch 1 still pays the spawn cost. From epoch 2 on, the workers are already alive and prefetching, and the epoch drops to 2.2 seconds, 2.7x faster than the zero-worker baseline that plain `num_workers=4` couldn't beat at all. Over a 50-epoch run the gap between those two rows is minutes, from a flag most examples never set because on Linux, where forking is cheap, it matters much less. On Windows the question is less "how many workers" than "do the workers survive between epochs".

## Heavy pipeline: workers help, but less than I expected

With the expensive augmentation stack (12,800 samples to keep runtimes sane), parallelism finally has real work to do:

| num_workers | epoch 1 | epoch 2 |
|---|---|---|
| 0 | 17.4 s | 17.5 s |
| 2 | 17.3 s | 17.3 s |
| 4 | 11.0 s | 10.9 s |
| 8 | 9.1 s | 9.1 s |
| 8, persistent_workers=True | 8.4 s | **4.1 s** |

Workers help here. Two still couldn't beat the main process (their combined throughput roughly matched one in-process loop, minus IPC overhead). Eight workers on a 16-core machine gave 1.9x, nowhere near eight. And again the biggest single jump came from persistence: 17.5 seconds down to 4.1, a 4.3x improvement, more than half of it from the flag rather than the worker count.

If I had followed my own earlier advice and started at the core count, I'd have spent sixteen processes' worth of RAM (each holding a pickled copy of the dataset) on a curve that flattens hard after eight.

## pin_memory did nothing measurable

I also ran the light pipeline with `pin_memory=True`, since the two flags usually get recommended together: 6.5 s vs. 6.3 s at zero workers, 2.3 s vs. 2.2 s with four persistent workers. No measurable difference, if anything noise in the wrong direction. Pinned memory speeds up the CPU-to-GPU copy itself, and my batches (256×1×28×28, under a megabyte) are far too small for the PCIe transfer to be the bottleneck. It should pay off with large batches of full-resolution images, but I'd now want to check that on the actual workload rather than repeat it.

![A wide highway with a single small car on it, tollbooth waving it through, bandwidth that isn't the bottleneck](./figure-2.jpg)

## What I configure now

For Windows machines my defaults changed after this afternoon. If the transform stack is trivial, like the [windowed IMU datasets I wrote about](/posts/preparing-imu-sensor-data-for-deep-learning/) where `__getitem__` is a slice, I start at `num_workers=0` and often stay there. If transforms are genuinely expensive, I use 4–8 workers, never the core count. In every configuration with workers, `persistent_workers=True`; it was worth more than any worker-count decision in every test I ran. Short experiment scripts that run an epoch or two never reach the steady state where workers pay off.

None of these numbers transfer directly to another machine. The benchmark script is thirty lines and runs in a few minutes, cheaper than one training run that spends a third of its wall-clock time respawning worker processes without you knowing. I repeated the standard advice for years before spending the afternoon that showed me where it breaks.

## References

- [PyTorch documentation, torch.utils.data (DataLoader, num_workers, persistent_workers)](https://pytorch.org/docs/stable/data.html)
