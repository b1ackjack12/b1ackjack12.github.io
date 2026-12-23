---
title: "PyTorch training speed on Windows: what each setting actually did on one RTX 4080 SUPER"
description: "A reference page for slow PyTorch training on Windows. It collects my measurements of DataLoader workers, GPU augmentation, TF32, autocast, channels_last, torch.compile and memory limits on one machine."
seoTitle: "Slow PyTorch Training on Windows: Each Setting Measured"
seoDescription: "persistent_workers, GPU augmentation, TF32, autocast, channels_last, torch.compile and VRAM limits, each timed on one Windows RTX 4080 SUPER machine."
slug: "pytorch-training-speed-windows-guide"
date: 2026-12-23
author: "B1ack"
series: "pytorch-performance"
tags: ["guide", "pytorch", "windows", "performance", "training"]
draft: false
---

If your `DataLoader` uses `num_workers` above zero on Windows, add `persistent_workers=True` first: on my machine that took four workers from 47% slower than no workers to about 2x faster. After that, turn on bf16 autocast, which made a ResNet18 training step 1.5 to 1.7x faster (bf16 and fp16 together) and cut peak memory by 38 to 42%.

The rest of this page collects what I measured for each of the usual speed settings between July and September, on one Windows workstation with a 16-core CPU and a 16 GB RTX 4080 SUPER. Every number is copied from the post it links to, with the model and batch size it was measured on. Nothing here was re-run for this page.

## Summary

| setting | what it did here | when it applies | source post |
|---|---|---|---|
| `persistent_workers=True` | 4 workers: 22.4 s per epoch without it, 7.4 s with it (15.2 s at 0 workers), ResNet18 on CIFAR-10, batch 128 | any loader with workers that runs more than one epoch | [47% slower with num_workers=4](/posts/dataloader-num-workers-windows/) |
| `pin_memory=True` | 7.4 s per epoch on, 7.4 s off | not with these small batches | [same post](/posts/dataloader-num-workers-windows/) |
| batched GPU augmentation | 0.16 s per epoch against 2.2 s for 8 persistent CPU workers, 4,096 synthetic 224×224 images | when one random draw per batch is acceptable | [GPU batch augmentation](/posts/gpu-image-augmentation-torchvision-v2/) |
| `cudnn.benchmark = True` | 21.40 ms to 20.87 ms, ResNet18 step, batch 32 | fixed input shapes only | [cudnn.benchmark and TF32](/posts/tf32-cudnn-benchmark-measured/) |
| conv TF32 (on by default) | 21.40 ms to 17.61 ms, same step | conv models, already enabled | [same post](/posts/tf32-cudnn-benchmark-measured/) |
| bf16 or fp16 autocast | batch 128: 75.8 ms / 2831 MB to 47.5 ms / 1638 MB (bf16) | most GPU training | [autocast in practice](/posts/mixed-precision-autocast-in-practice/) |
| `channels_last` | bf16, batch 128: 47.2 ms to 34.8 ms. fp16: 42.5 ms to 172.5 ms | with bf16 only, on this stack | [channels_last measured](/posts/channels-last-memory-format-measured/) |
| `torch.compile` | 9.46 ms to 8.63 ms after a 43.8 s first step, batch 32 | long runs | [torch.compile on Windows](/posts/torch-compile-on-windows/) |
| sysmem fallback off, accumulation | ResNet50 at batch 448: 24 img/s with no error. 4 × 64 accumulation: 1221 img/s against 1094 direct | batches near the VRAM limit | [training past GPU memory](/posts/training-past-gpu-memory-limits/) |
| dropping `loss.item()` | +1.4% on 5.5 ms steps, 0% on 121 ms steps | rarely worth it | [the loss.item() sync tax](/posts/loss-item-logging-tax-measured/) |

For the ResNet18 step at batch 32, the compile post tallies the whole chain: 21.4 ms with nothing enabled, 17.6 ms with the flags, 11.1 ms with autocast, 9.1 ms with channels_last, 8.2 ms compiled, which it gives as 2.6x end to end.

## DataLoader workers and persistent_workers

Windows starts each worker with `spawn`, so every worker is a new Python interpreter that re-imports torch and gets its own pickled copy of the dataset. By default the loader tears the workers down after every epoch and starts them again. In the [CIFAR-10 measurement](/posts/dataloader-num-workers-windows/) (ResNet18, batch 128, torch 2.6.0+cu126), epochs 2 and 3 took 15.2 s with no workers, 22.4 s with four and 36.3 s with eight, and with eight workers the first batch of every epoch arrived after 28.2 s. With `persistent_workers=True` the same loaders ran at 7.4 s per epoch for 2, 4 and 8 workers alike. `pin_memory` made no difference: 7.4 s on, 7.4 s off.

```python
dl = DataLoader(ds, batch_size=256, shuffle=True, num_workers=nw,
                persistent_workers=persistent, pin_memory=pin)
```

That line is from the [earlier FashionMNIST benchmark](/posts/pytorch-dataloader-num-workers-windows/) (batch 256, PyTorch 2.6.0), and the two posts do not agree on how bad plain workers are. There, four non-persistent workers tied zero workers (5.9 s against 5.8 s for epoch 2) and the first batch took 3.4 s. In the CIFAR-10 post four workers were 47% slower and the first batch took 14.6 s. The older post says the workers "took around 3 to 4.5 seconds just to come up"; the newer one puts startup at about 3.5 seconds per worker. I never reconciled these. Both agree on the fix: persistence took epoch 2 from 5.9 s to 2.2 s on FashionMNIST, and from 9.1 s to 4.1 s with eight workers on a heavy transform stack.

This would not carry over to Linux, where workers are forked (the posts say the flag matters much less there, and I did not measure it), or to scripts that run one or two epochs, since epoch 1 still pays the startup. If `__getitem__` is trivial, zero workers may still be the right answer.

## Augmentation on the GPU

With 4,096 synthetic 224×224 images already in RAM, [applying torchvision v2 transforms to whole batches on the GPU](/posts/gpu-image-augmentation-torchvision-v2/) took 0.16 s per epoch. The best CPU setup (8 persistent workers) took 2.2 s and a single process took 8.1 s.

```python
for x in loader:          # raw uint8 batches, num_workers=0
    x = x.to("cuda", non_blocking=True)
    x = tfm(x)            # batched augmentation on the GPU
```

Every image in a batch gets the same crop, flip and jitter, because a v2 transform samples its parameters once per call. Looping per sample on the GPU costs 62.5 ms per batch against 1.5 ms. I then checked [whether the shared draw hurts accuracy](/posts/batch-level-gpu-augmentation-accuracy/) on a 10,000-image CIFAR-10 subset with a 6-conv network at batch 128: over ten seeds, per-sample augmentation scored 78.27% ± 0.32 in 53 to 71 s per run and per-batch scored 78.20% ± 0.50 in 10 s.

I would re-measure before relying on this with much larger batches, with policies like RandAugment, or on long schedules. The synthetic benchmark also has no JPEG decoding, which stays on the CPU in a real pipeline.

## TF32 and cudnn.benchmark

```python
torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")   # allow TF32
```

On a ResNet18 training step (batch 32 at 224×224, PyTorch 2.6.0), [cudnn.benchmark took 21.40 ms to 20.87 ms](/posts/tf32-cudnn-benchmark-measured/), which is 1.03x. With it on, the first forward pass at each new input size cost 103 to 137 ms against 5.2 ms steady state. The larger effect came from `torch.backends.cudnn.allow_tf32`, which is on by default: 21.40 ms with it off, 17.61 ms with it on. The matmul flag did nothing for this model. On a bare 8192×8192 matmul it gave 31.9 ms to 21.7 ms, and on a 2048×2048 matmul the max absolute error against float64 went from 2.1e-4 to 7.1e-2.

The source post describes TF32 as Ampere-and-later hardware, so none of this applies to older cards. With variable input shapes, `cudnn.benchmark` can cost more than it returns.

## Mixed precision with autocast

On the same ResNet18 step, with TF32 already on, [autocast](/posts/mixed-precision-autocast-in-practice/) gave these timings and peak memory:

| batch | fp32 (TF32 on) | bf16 autocast | fp16 autocast |
|---|---|---|---|
| 32 | 17.4 ms / 776 MB | 11.6 ms / 485 MB | 10.8 ms / 485 MB |
| 128 | 75.8 ms / 2831 MB | 47.5 ms / 1638 MB | 43.8 ms / 1640 MB |

```python
scaler = torch.amp.GradScaler("cuda")

with torch.autocast("cuda", dtype=torch.float16):
    loss = F.cross_entropy(model(x), y)
scaler.scale(loss).backward()
scaler.step(opt)
scaler.update()
```

For bf16 the dtype becomes `torch.bfloat16` and the scaler lines go away. The scaler matters for fp16: on a trained FashionMNIST CNN, 0.35% of nonzero gradients were below the fp16 floor, and 0.0004% with the default loss scale applied. I use bf16 by default. The post only recommends it for Ampere and later, and I have not tried it on anything else.

## channels_last

```python
model = model.to(memory_format=torch.channels_last)
x = x.to(memory_format=torch.channels_last)
```

[This one depends on the dtype](/posts/channels-last-memory-format-measured/). In bf16 it helped: 11.1 ms to 9.1 ms at batch 32 and 47.2 ms to 34.8 ms at batch 128. In fp32 it took 17.2 ms to 50.8 ms. In fp16 it took 10.9 ms to 40.3 ms at batch 32 and 42.5 ms to 172.5 ms at batch 128, although fp16 inference got faster (2.46 ms against 3.00 ms). I did not find the cause. The post covers one build (2.6.0+cu126) and one architecture, so time both layouts on your own stack before keeping the line. Code that flattens with `.view()` can raise a `RuntimeError` on a channels-last tensor; `reshape()` or `flatten()` work.

The baselines drift a little between these posts. The NCHW bf16 step at batch 32 is 11.6 ms in the autocast post and 11.1 ms here, and the fp32 step is 17.61 ms, 17.4 ms and 17.2 ms across the three posts.

## torch.compile

Inductor needs Triton, and Triton has no official Windows wheels. [I got it running](/posts/torch-compile-on-windows/) with the community triton-windows package, a version pin for PyTorch 2.6, and short cache paths to stay under the 260-character `MAX_PATH` limit:

```bash
pip install "triton-windows<3.3"
```

```powershell
$env:TORCHINDUCTOR_CACHE_DIR = "C:\tic"
$env:TRITON_CACHE_DIR = "C:\tic\triton"
```

Against the bf16 plus channels_last baseline at batch 32 (9.46 ms eager in that post, 9.1 ms in the channels_last post), the default mode ran at 8.63 ms after a 43.8 s first step, and `max-autotune` ran at 8.21 ms after 225 s. At batch 128 the default mode took 35.6 ms to 31.1 ms. The post estimates roughly fifty thousand steps to repay the default compile time. The pin is specific to PyTorch 2.6, and the wheel is unofficial. I only measured a CNN, so I can't say what a transformer gains.

## Batches near the VRAM limit

On Windows, recent GeForce drivers spill into system RAM when VRAM runs out, so there is no OOM error. With ResNet50 (bf16, channels_last), [throughput was 1065 img/s at batch 320, 157 img/s at batch 384 and 24 img/s at batch 448](/posts/training-past-gpu-memory-limits/), where PyTorch reported an 18.9 GB peak on a 16 GB card. The setting that brings the error back is in NVIDIA Control Panel, Manage 3D Settings, "CUDA - Sysmem Fallback Policy", set to "Prefer No Sysmem Fallback".

When a batch does not fit, accumulation was the cheaper option:

```python
opt.zero_grad(set_to_none=True)
for micro_x, micro_y in micro_batches:      # e.g. 4 chunks of 64
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(micro_x), micro_y) / accum_steps
    loss.backward()
opt.step()
```

An effective batch of 256 as 4 × 64 took 210 ms and 2.9 GB against 234 ms and 10.9 GB direct. Gradient checkpointing saved 35 to 41% of memory for 23 to 32% less throughput. With batch norm, accumulation computes statistics per micro-batch, and I did not measure what that does to accuracy.

## loss.item() every step

I expected this to matter and it mostly didn't. [Calling `loss.item()` every step](/posts/loss-item-logging-tax-measured/) cost +1.4% on a small ResNet with 5.5 ms steps and nothing measurable on ResNet50 with 121 ms steps. It cost +3.8% on an MLP at 0.71 ms per step, and the worst case was +7.4% under `torch.compile`. A tqdm `set_postfix` every step cost +5.2% on the small model. Accumulating on the GPU with `loss_sum += loss.detach()` and one `.item()` per epoch measured +0.1%. I did not test distributed training or XLA, where the source post expects the cost to be higher.

## What I would do first on a new Windows machine

1. Time one epoch and the wait for the first batch. If the first batch takes seconds every epoch, set `persistent_workers=True` and use the smallest worker count that keeps the loader ahead of the GPU (two, for the CIFAR-10 workload above).
2. Log `torch.cuda.max_memory_allocated()` next to throughput and set the sysmem fallback policy to "Prefer No Sysmem Fallback".
3. Turn on bf16 autocast.
4. Add `channels_last` with bf16, then time the step with and without it.
5. If CPU augmentation still dominates the epoch, move it to the GPU as a batched transform.
6. Set `torch.set_float32_matmul_precision("high")`, and add `cudnn.benchmark` only when input shapes are fixed.
7. If the batch does not fit, use accumulation before checkpointing.
8. Try `torch.compile` last, and only for runs long enough to repay the compile time.

A few caveats. All of this is one machine, one GPU and small models: ResNet18, ResNet50, a 6-conv network, a FashionMNIST CNN and a four-layer MLP, on CIFAR-10, FashionMNIST and synthetic data. The source posts that name a version used PyTorch 2.6.0 (2.6.0+cu126 where the build is given); the GPU augmentation, memory and `loss.item()` posts do not state one. Apart from the augmentation accuracy test, the timings are reported without a spread, and the two DataLoader posts disagree on the size of the worker penalty, so treat the direction as more reliable than the size. I have not repeated any of it on Linux or on another card.

## References

- [PyTorch documentation, torch.utils.data](https://pytorch.org/docs/stable/data.html)
- [PyTorch documentation, Automatic Mixed Precision (torch.amp)](https://pytorch.org/docs/stable/amp.html)
- [PyTorch documentation, torch.compile](https://pytorch.org/docs/stable/generated/torch.compile.html)
- [PyTorch tutorial, Channels Last Memory Format](https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html)
- [PyTorch documentation, CUDA semantics (TF32, cuDNN settings)](https://pytorch.org/docs/stable/notes/cuda.html)
