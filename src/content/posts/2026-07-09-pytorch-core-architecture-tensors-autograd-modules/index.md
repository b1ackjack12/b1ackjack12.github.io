---
title: "PyTorch from the Ground Up: Tensors, Autograd, and Modules"
description: "How tensors, autograd and nn.Module fit together in PyTorch, the four habits that cut my debugging time the most, and the deployment routes I use."
seoTitle: "PyTorch Tensors, Autograd and nn.Module Explained"
seoDescription: "How PyTorch's tensors, autograd and nn.Module fit together, with the debugging habits that save the most time."
slug: "pytorch-core-architecture-tensors-autograd-modules"
date: 2026-07-09
author: "B1ack"
noindex: true
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "autograd", "tensors", "nn", "machine-learning"]
---

## Introduction

I work on image processing and sensor algorithms, and PyTorch is what I reach for when a classical pipeline stops being enough and a learned model has to take over. What tripped me up early on wasn't the math. It was not understanding how the pieces fit together: why a tensor suddenly complains about being on the wrong device, why memory doubles during inference, why a saved model won't load after a refactor.

PyTorch runs eagerly, so the code reads like ordinary Python and debugs with ordinary tools, and you still get GPU acceleration and distributed training. This post lays out the three core layers the way I wish someone had laid them out for me, plus the habits that have saved me the most debugging time.

![Diagram of a Python script feeding data into a PyTorch model and training loop](./figure-1.jpg)

## Core concepts and API

I think of the API as three layers:

1. Tensors hold all the data. Unlike a NumPy `array`, a `torch.Tensor` carries metadata such as which device it lives on and whether it needs a gradient.
2. Autograd is a dynamic graph that records the operations applied to tensors so that `loss.backward()` can compute gradients on demand.
3. Modules (`nn.Linear`, `nn.Conv2d`, and your own `nn.Module` subclasses) wrap layers, register their parameters automatically, and expose a `forward` method.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(784, 512)
        self.fc2 = nn.Linear(512, 10)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.log_softmax(self.fc2(x), dim=1)

model = Net().to('cuda')
criterion = nn.NLLLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
```

Three things to keep in mind:
- When you write `x * y`, both tensors have to be on the same device.
- Gradients are optional. Set `requires_grad=True` only on tensors that will actually be updated.
- `model.parameters()` returns an iterator you can hand straight to an optimizer, because the module already collected them.

### The habits I apply to every project

Four things, each learned the hard way:

- Pin GPU memory. `pin_memory=True` in the `DataLoader` speeds up host-to-device copies.
- Use `torch.no_grad()` for inference. Without it autograd keeps building a graph and holding onto intermediates, which is the usual answer to "why does my evaluation loop run out of memory when training was fine?"
- Save `model.state_dict()`, not the whole model object. Pickling the full object embeds the module's import path, so a file rename or refactor later makes old checkpoints unloadable. A `state_dict` survives refactors.
- Profile early, with `torch.profiler`. My guesses about what is slow are wrong more often than they are right.

## Mixed precision training

Mixed precision runs most operations in `float16` (FP16) and keeps `float32` (FP32) for the updates that need it. That roughly doubles the batch size you can fit and speeds up training on NVIDIA Tensor Cores.

The `torch.amp` version I use:

```python
import torch
from torch.amp import autocast, GradScaler

# Initialize the scaler (modern torch.amp API)
scaler = GradScaler("cuda")

for data, target in loader:
    data, target = data.to("cuda"), target.to("cuda")
    optimizer.zero_grad()

    # Enable Mixed Precision
    with autocast("cuda"):
        output = model(data)
        loss = criterion(output, target)

    # Scale the loss to prevent underflow of small gradients
    scaler.scale(loss).backward()
    
    # Step the optimizer
    scaler.step(optimizer)
    scaler.update()
```

`autocast` handles the forward pass, and `GradScaler` scales the loss so small gradients don't underflow to zero in FP16's limited range. That's the whole trick.

![Side-by-side comparison of memory usage and time per epoch with mixed precision](./figure-2.jpg)

## Profiling

Once a pipeline gets bigger, my intuition about where the time goes stops working, so I look with `torch.profiler`.

```python
with torch.profiler.profile(
    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    record_shapes=True
) as prof:
    # Run a few training steps
    train_step(model, data)

print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))
```

The table shows the hot spots, whether that's a `cudaMemcpy` or a particular layer, and from there you can decide what to fix to keep the GPU busy.

## Deployment routes

The routes I'd pick for different targets:

| Target | Tool | Usage |
|--------|------|-------|
| **CPU inference on a server** | TorchScript | Convert the model to a serializable graph that runs independently of Python. |
| **GPU inference in the cloud** | TorchServe | Deploy microservices with autoscaling and multi‑model support. |
| **Edge devices** | TensorRT | Convert PyTorch to ONNX, then to TensorRT for maximum throughput and low latency. |
| **Dynamic Graph Compilation** | `torch.compile` | On PyTorch 2.x, wrap the model with `torch.compile(model)` for JIT compilation that can rival custom C++ implementations. |

For the embedded vision work I do, ONNX and then TensorRT has been the most reliable path. The catch is that it forces you to keep the model inside the ONNX-exportable subset of operations, which is worth checking before you build an architecture around some exotic custom op, not after.

## Conclusion

Tensors carry the data and its device placement, autograd records what you did to them, and `nn.Module` packages parameters so optimizers and serialization can find them. Once that picture is in your head, most day-to-day errors (device mismatches, memory blow-ups, unloadable checkpoints) become mechanical. Get the fundamentals right in the notebook, profile before you optimize, and deployment is shorter than it looks.
