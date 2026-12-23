---
title: "Past 16 GB my RTX 4080 didn't OOM, it silently ran 45x slower"
description: "ResNet50 batches pushed past the 16 GB card hit Windows' sysmem fallback instead of an OOM: 24 img/s at batch 448. Gradient checkpointing cost 23 to 32% throughput for 40% memory; 4x64 accumulation beat batch 256 on both axes."
seoTitle: "Training Past GPU Memory: Windows Sysmem Fallback Measured"
seoDescription: "ResNet50 batches pushed past 16 GB got a silent 45x slowdown instead of OOM. Real numbers for gradient checkpointing and accumulation."
series: "pytorch-performance"
slug: "training-past-gpu-memory-limits"
date: 2026-08-07
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "gpu", "memory", "performance", "deep-learning"]
---

After [several posts on making a training step faster](/posts/torch-compile-on-windows/), this one is about the other budget: memory. The question was supposed to be simple. On my 16 GB RTX 4080 Super, how large a ResNet50 batch fits, and what do gradient checkpointing and gradient accumulation cost when it doesn't? I expected it to end with `CUDA out of memory` and a stack trace. The stack trace never came.

## Where the error should have been

Baseline configuration from the previous posts (bf16 autocast, channels_last, each batch size timed over 8–25 steps), scaling the batch up:

| batch | step time | peak memory | throughput |
|---|---|---|---|
| 256 | 234 ms | 10.9 GB | 1094 img/s |
| 320 | 301 ms | 13.5 GB | 1065 img/s |
| 384 | **2453 ms** | 16.2 GB | **157 img/s** |
| 448 | **18613 ms** | 18.9 GB | **24 img/s** |

Look at the memory column: 18.9 GB peak, on a card with 16 GB. No error, no warning. PyTorch reports the allocation as if nothing happened, because from its point of view nothing did. Recent GeForce drivers on Windows ship with a sysmem fallback policy: when VRAM runs out, the driver spills GPU allocations into system RAM over PCIe. The training loop keeps running, with every step shuttling activations across a link with a fraction of VRAM's bandwidth. At batch 384 that costs 7x the throughput; at 448, 45x. A run that should have died at launch instead trains at 24 images per second, slow enough to waste a weekend.

Two habits changed for me on the spot. First, log `torch.cuda.max_memory_allocated()` next to throughput at the start of every run; a peak close to physical VRAM plus a throughput collapse is this problem's signature. Second, on Windows you can turn the fallback off (NVIDIA Control Panel, Manage 3D Settings, "CUDA - Sysmem Fallback Policy", set to "Prefer No Sysmem Fallback") and get a loud, immediate, debuggable OOM back. A crash at step 0 is what you want here.

![A tightrope walker stepping off the end of a rope onto an invisible glass bridge that sags dramatically, walking on at a crawl instead of falling](./figure-1.jpg)

## Lever one: gradient checkpointing

Checkpointing trades compute for memory: activations are discarded during the forward pass and recomputed during backward. In PyTorch it's a few lines, wrapping the memory-heavy trunk with `checkpoint_sequential`:

```python
from torch.utils.checkpoint import checkpoint_sequential

body = nn.Sequential(model.layer1, model.layer2, model.layer3, model.layer4)

def forward_ckpt(x):
    x = model.maxpool(model.relu(model.bn1(model.conv1(x))))
    x = checkpoint_sequential(body, 4, x, use_reentrant=False)
    return model.fc(torch.flatten(model.avgpool(x), 1))
```

Measured at fixed batch sizes:

| batch | baseline | checkpointed | memory saved | throughput cost |
|---|---|---|---|---|
| 32 | 24.9 ms / 1.50 GB | 36.4 ms / 0.97 GB | −35% | −32% |
| 64 | 52.4 ms / 2.84 GB | 68.3 ms / 1.71 GB | −40% | −23% |
| 128 | 112.6 ms / 5.51 GB | 146.1 ms / 3.23 GB | −41% | −23% |

So the going rate on this model is roughly 40% less memory for 23–32% less throughput. Recomputing the forward pass isn't free. Where it pays off is the ceiling: the largest batch that stayed on the fast side of the sysmem cliff went from 320 to 512 (12.3 GB peak, 792 img/s). Two things the docs bury: pass `use_reentrant=False`, the newer implementation with fewer sharp edges, and mind batch norm, because the recomputed forward means BN layers see each batch's statistics twice per step. That mostly washes out, but it can explain a checkpointed run that doesn't quite reproduce a baseline.

## Lever two: accumulation, which won on both axes

Gradient accumulation splits a large effective batch into micro-batches, summing gradients across several backwards before one optimizer step:

```python
opt.zero_grad(set_to_none=True)
for micro_x, micro_y in micro_batches:      # e.g. 4 chunks of 64
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = F.cross_entropy(model(micro_x), micro_y) / accum_steps
    loss.backward()
opt.step()
```

I benchmarked an effective batch of 256 three ways, and this is the table that surprised me:

| strategy | time per effective batch | peak memory | throughput |
|---|---|---|---|
| direct, batch 256 | 234 ms | 10.9 GB | 1094 img/s |
| 2 × 128 | 224 ms | 5.6 GB | 1143 img/s |
| 4 × 64 | **210 ms** | **2.9 GB** | **1221 img/s** |

Accumulation is usually described as a compromise: same effective batch, less memory, a bit slower. On this GPU it wasn't one. 4×64 used 73% less memory and ran 12% faster than the direct batch 256. The earlier tables explain it: throughput on this card is highest at small batches (1221 img/s at batch 64, 1285 at batch 32) and drifts down as batches grow and memory pressure mounts, so four efficient micro-steps beat one big one.

One caveat, again about batch norm: with accumulation, BN computes statistics per micro-batch of 64, not per 256, so this isn't bit-for-bit equivalent to the direct run for BN models (norm-free and layer-norm architectures don't care). Whether that matters for final accuracy I haven't measured; what I measured is speed and memory. And remember to divide the loss by the accumulation count, or you've silently multiplied your learning rate.

## The order I'd pull these levers

Watch peak memory against physical VRAM; on Windows, consider disabling sysmem fallback so failure stays loud. When a batch doesn't fit, reach for accumulation first: it's five lines, and here it cost nothing. Reach for checkpointing when even the micro-batch is too big, and budget its real price, about a quarter of your throughput for 40% of your memory. And treat "bigger batch = better utilization" as a claim about someone else's GPU until your own throughput table says so. Mine says the sweet spot is batch 64 or below, and I'd have kept scaling past it on faith.

## References

- [PyTorch documentation, Automatic Mixed Precision (torch.amp)](https://pytorch.org/docs/stable/amp.html)
- [PyTorch documentation, torch.utils.checkpoint](https://pytorch.org/docs/stable/checkpoint.html)
- [PyTorch, Start Locally (install matrix for CUDA builds)](https://pytorch.org/get-started/locally/)
