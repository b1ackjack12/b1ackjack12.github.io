---
title: "torch.compile on Windows: 1.15x at best, after a version pin and a MAX_PATH fix"
description: "Inductor has no official Windows Triton wheels. With triton-windows pinned below 3.3 and a short cache path, a ResNet18 step compiled and ran 1.10 to 1.15x faster for 44 to 225 seconds of compile time."
seoTitle: "torch.compile on Windows GPU: Getting It to Run"
seoDescription: "No official Triton wheels for Windows. With a community wheel, a version pin and a MAX_PATH workaround, torch.compile ran, and I timed what it is worth."
series: "pytorch-performance"
slug: "torch-compile-on-windows"
date: 2026-08-05
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "torch.compile", "windows", "performance", "deep-learning"]
---

Over the last few posts I've taken a ResNet18 training step from 21.4 ms down to 9.1 ms with [TF32 and cuDNN flags](/posts/tf32-cudnn-benchmark-measured/), [autocast](/posts/mixed-precision-autocast-in-practice/) and [channels_last](/posts/channels-last-memory-format-measured/). The remaining item on the checklist is `torch.compile`, PyTorch's whole-graph compiler and the headline feature of the 2.x era. For me it has always ended the same way, because I develop on Windows:

```text
BackendCompilerFailed: backend='inductor' raised:
RuntimeError: Cannot find a working triton installation.
```

Inductor, the default backend, generates GPU kernels through Triton, and Triton ships no official Windows wheels. That's the documented state of things, and it's why my [framework comparison post](/posts/pytorch-vs-jax-2026-framework-guide/) waved the feature off. But "unsupported" and "impossible" aren't the same claim.

## The backends that work out of the box don't help

`torch.compile` accepts other backends, and two of them run on a stock Windows install. `backend="aot_eager"` traces the graph and replays it without generating kernels; `backend="cudagraphs"` adds CUDA graph capture on top. Both ran, and `aot_eager` came out at 17.4 ms against eager's 9.5 ms, nearly twice as slow. That's expected: it's a debugging backend for separating tracer problems from codegen problems, not an optimization. If Inductor is off the table, skip compilation rather than switch backend flags.

The real path runs through an unofficial project, [triton-windows](https://github.com/woct0rdho/triton-windows), a community fork that publishes Windows wheels for Triton. Installing it is one `pip install`, followed by two traps I hit within ten minutes.

## Trap one: pip gives you the wrong version

A bare `pip install triton-windows` gave me Triton 3.7, and Inductor died with `ImportError: cannot import name 'AttrsDescriptor'`, an internal API that newer Tritons removed. Each PyTorch release is tied to a narrow Triton version band, and pip has no way to know that. For PyTorch 2.6 the working pin is:

```bash
pip install "triton-windows<3.3"
```

With 3.2.0 in place, a toy model compiled and ran. Then I pointed it at the actual ResNet18 training step and it failed somewhere stranger.

## Trap two: the 260-character wall

Every compile attempt on the real model died with a `FileNotFoundError` on a temp file Triton had just tried to write. The path in the error message is the explanation: `C:\Users\VC\AppData\Local\Temp\torchinductor_VC\triton\0\` plus a 43-character hash directory, plus a UUID-stamped temp directory, plus the kernel's filename. The failing one was `triton_red_fused__native_batch_norm_legit_functional_div_native_batch_norm_backward_threshold_backward_2.ttir`, 110 characters of filename on its own. The total is past 260 characters, Windows' default `MAX_PATH`. The file wasn't missing; it was never allowed to exist.

So the fix for one of the more cryptic errors I've seen this year is to give the caches a short home:

```powershell
$env:TORCHINDUCTOR_CACHE_DIR = "C:\tic"
$env:TRITON_CACHE_DIR = "C:\tic\triton"
```

Fused kernels get longer names because fusion is working, so the feature's success is what pushes the path over the limit.

## What it's worth

With both traps cleared, everything compiled. Baseline is my current best configuration (bf16 autocast + channels_last), batch 32, same measurement protocol as the rest of the series. The script times the first step separately from the steady state:

```python
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    step()
    torch.cuda.synchronize()
    first = time.perf_counter() - t0

    for _ in range(n_warm):
        step()
    torch.cuda.synchronize()
    ts = []
    for _ in range(n_runs):
        t1 = time.perf_counter()
        step()
        torch.cuda.synchronize()
        ts.append((time.perf_counter() - t1) * 1000)
    med = float(np.median(ts))
```

| configuration | first step | steady state | vs. eager |
|---|---|---|---|
| eager | 0.4 s | 9.46 ms | — |
| compile, default | 43.8 s | 8.63 ms | 1.10x |
| compile, reduce-overhead | 9.4 s* | 8.28 ms | 1.14x |
| compile, max-autotune | 225 s* | 8.21 ms | 1.15x |

The starred compile times ran after the default mode in the same process and partially reused cached compilation. The 43.8 s and the 225 s are the real cold numbers.

At batch 128 the default mode gave the same shape of result: 35.6 ms to 31.1 ms, 1.14x. So: 10–15% steady-state, for 44 to 225 seconds of upfront compilation. Saving 0.8 ms per step, the default mode needs roughly fifty thousand steps to repay its compile time; a real training run clears that, a debugging session never does. And this is a CNN whose eager path already runs on hand-tuned cuDNN kernels. Compilation earns its reputation on models with more fusible pointwise work and Python overhead, transformers above all. On an already-optimized ResNet, 1.15x is the ceiling I found.

![A mountain climber reaching a summit marker that adds a small extra height to an already tall mountain, with a long winding trail behind](./figure-1.jpg)

## Would I recommend it, and the tally so far

With qualifications. It's an unofficial wheel, so pin the version, expect each PyTorch upgrade to need a matching Triton bump, and know that `pip uninstall triton-windows` returns you to eager mode if anything misbehaves. For long training runs on a Windows box the trade looks worth it. For everyday iteration, eager mode with the previous three posts' flags remains the default; a compiler you wait 44 seconds for is a tool for runs measured in hours.

The tally at batch 32, all on the same GPU: 21.4 ms with nothing enabled, 17.6 ms with the flags, 11.1 ms with autocast, 9.1 ms with channels_last, 8.2 ms compiled. 2.6x end to end, with no change of hardware or OS. The most effective single change was autocast; the most work per millisecond was this one. Cheap wins first, compiler last, is the one piece of this series I'd expect to hold on anyone else's machine.

## References

- [PyTorch documentation, torch.compile](https://pytorch.org/docs/stable/generated/torch.compile.html)
- [PyTorch documentation, Automatic Mixed Precision (torch.amp)](https://pytorch.org/docs/stable/amp.html)
- [PyTorch tutorial, Channels Last Memory Format](https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html)
- [PyTorch documentation, CUDA semantics (TF32, cuDNN settings)](https://pytorch.org/docs/stable/notes/cuda.html)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
