---
title: "Checking whether the GPU is waiting on the DataLoader with torch.profiler"
description: "How I use the PyTorch profiler to tell CPU-bound data loading from GPU-bound compute, the num_workers and pin_memory knobs that usually fix it, and a Windows bug that eats trace files."
seoTitle: "Diagnosing CPU-GPU Bottlenecks in PyTorch Training"
seoDescription: "Training pipelines stall on data loading more often than on compute. How to prove it with the PyTorch profiler instead of guessing."
series: "pytorch-performance"
slug: "optimizing-pytorch-deep-learning-pipelines"
date: 2026-07-14
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "deep-learning", "performance", "optimization"]
---

In image processing work the preprocessing step is rarely trivial. Decoding, resizing, normalization and augmentation can easily cost more CPU time than the model costs GPU time. The first time I profiled one of my own training runs, the GPU I'd been worrying about "not being fast enough" turned out to spend a large share of each epoch waiting for the CPU to hand it the next batch.

So when training slows down, the problem is usually not the model architecture but the handoff between CPU-side data preparation and the GPU's asynchronous execution. Before refactoring any layers, profile and see where the pipeline actually stalls.

## CPU versus GPU in the training loop

A PyTorch training loop is a producer-consumer pattern. The CPU loads data, applies augmentations and moves tensors to the device; the GPU runs the forward and backward passes. If the CPU can't feed the GPU fast enough the GPU sits idle, which people call being "data-starved". If the model is too heavy for the hardware, the GPU is the bottleneck instead.

Total execution time doesn't tell you which. You need the timeline of operations, so you can see whether the GPU is waiting on the next batch.

## Using the PyTorch profiler

PyTorch's built-in profiler hooks into the autograd engine. Timing blocks by hand with Python's `time` module adds overhead and can't see GPU events, so I use the `torch.profiler` context manager instead, with three settings:

* `record_shapes=True`, so you can see the memory footprint of individual operations.
* CUDA activity enabled, so kernel execution times are captured and CPU-side overhead can be separated from actual GPU kernel time.
* Trace export in Chrome Trace format, which opens in `chrome://tracing` or the Perfetto UI, where you can zoom into single iterations and check whether autograd work like `backward` is eating CPU cycles.

A minimal setup that does all three:

```python
import torch
from torch.profiler import profile, schedule, ProfilerActivity

with profile(
    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
    schedule=schedule(wait=1, warmup=1, active=3),
    record_shapes=True,
    on_trace_ready=torch.profiler.tensorboard_trace_handler("./log"),
) as prof:
    for step, (data, target) in enumerate(loader):
        train_step(model, data, target)
        prof.step()
        if step >= 5:
            break
```

The `schedule` matters more than it looks. Profiling every step distorts the timings you're trying to measure, so skipping the first iterations (CUDA context setup, worker spin-up) and sampling a few steady-state steps gives a much more honest picture. Data starvation shows up in the trace as a repeating GPU idle gap at the start of every iteration, right before the forward-pass kernels launch.

One Windows-specific problem I hit while testing this exact snippet: the run finished without an exception, but no trace file ever appeared, just an easy-to-miss `Failed to open ... .pt.trace.json` line buried in the log. The cause was non-ASCII characters in my machine's hostname, which the profiler embeds in the trace filename by default and then fails to write. The fix is one argument: `tensorboard_trace_handler("./log", worker_name="worker0")`. If your traces silently go missing on Windows, check that before you suspect your code.

## Fixing data loading

If the profile points at the `DataLoader`, the fix is usually in `num_workers` and `pin_memory`.

With `num_workers` at 0, loading happens in the main process and blocks model execution. Raising it turns on multi-process loading, but setting it very high adds context-switching overhead. The usual advice from the docs is to start at the number of CPU cores and tune downward for your particular augmentation pipeline.

Other things that help:
* `pin_memory=True` uses page-locked memory for CPU-to-GPU transfers, which is what you need to get full PCIe bandwidth.
* Store data in a format that allows fast random access, memory-mapped files or sharded binary formats, rather than thousands of small files.
* Move heavy augmentations or tensor conversions onto the GPU where possible, instead of CPU libraries that serialize everything.

## Autograd and memory

Sometimes the bottleneck isn't data but how autograd tracks operations. Every tensor op adds a node to the graph, and ops that aren't needed for the gradient still cost cycles.

`torch.autograd.profiler` shows which operations contribute most to the memory footprint. If the backward pass is expensive, look for unnecessary tensor cloning or large intermediates being kept around. `torch.utils.checkpoint` trades extra computation for lower memory, which is worth it when the real bottleneck is memory-induced page swapping.

## Conclusion

Profiling is part of the normal development loop rather than a one-off. The profiler lets you separate CPU-bound data loading from GPU-bound compute instead of guessing. Look at the timeline first, fix the `DataLoader` settings, check memory, and only then think about scaling the model.

## References

- [PyTorch documentation, torch.utils.data (DataLoader, num_workers, persistent_workers)](https://pytorch.org/docs/stable/data.html)
- [PyTorch documentation, torch.utils.checkpoint](https://pytorch.org/docs/stable/checkpoint.html)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
