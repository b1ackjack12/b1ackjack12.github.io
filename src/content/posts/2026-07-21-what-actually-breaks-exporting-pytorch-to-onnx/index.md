---
title: "What Actually Breaks When You Export PyTorch Models to ONNX"
description: "Four ONNX export failures reproduced on PyTorch 2.6.0 and onnxruntime 1.20: frozen batch sizes, silently baked-in branches, an unsupported FFT that dynamo=True handled, and a Windows locale crash."
seoTitle: "What Breaks When Exporting PyTorch Models to ONNX"
seoDescription: "Four ONNX export failures reproduced on a real machine: fixed batch sizes, baked-in branches, unsupported ops and a Windows crash, with fixes."
series: "deployment"
slug: "what-actually-breaks-exporting-pytorch-to-onnx"
date: 2026-07-21
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["pytorch", "onnx", "deployment", "edge computing", "deep-learning"]
---

In my line of work a model that only runs inside Python is half a deliverable. The vision models I build end up in a C++ pipeline or on an embedded runtime, and ONNX is usually the bridge. Some exports fail loudly, some fail silently, and the silent ones reach production.

Everything below was reproduced on my machine while writing this (PyTorch 2.6.0, onnxruntime 1.20, Windows), and every error message is pasted from a real run. These are the four failures I find most instructive, roughly in the order you'll meet them.

## 1. The batch size is frozen and nobody told you

The classic. `torch.onnx.export` traces the model with the example input you give it, and unless you say otherwise every input dimension becomes a hard constraint, including the batch dimension.

```python
torch.onnx.export(model, torch.randn(1, 3, 32, 32), "model.onnx", opset_version=17)
```

Export succeeds. The test with batch size 1 passes. Then serving sends a batch of 8:

```text
[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : Got invalid dimensions for input: input.1
 for the following indices
 index: 0 Got: 8 Expected: 1
```

The fix is `dynamic_axes`, which marks specific dimensions as symbolic:

```python
torch.onnx.export(
    model, torch.randn(1, 3, 32, 32), "model.onnx", opset_version=17,
    input_names=["input"], output_names=["logits"],
    dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
)
```

After this the declared input shape is `['batch', 3, 32, 32]` and a batch of 8 runs fine; I checked both shapes with `session.get_inputs()`. Decide at export time which dimensions vary in deployment (batch, sequence length, image size) and name all of them. Adding that after the model is in someone else's runtime is much more painful.

![A tensor shape row with the batch dimension padlocked, and the same shape after export with the lock opened by dynamic_axes](./figure-1.jpg)

## 2. Python `if` statements get baked in, and the export won't stop you

This is the dangerous one, because nothing errors. You just ship a model that computes the wrong thing on part of its input space.

```python
class Branchy(nn.Module):
    def forward(self, x):
        if x.mean() > 0:
            return x * 2
        return x - 100
```

The tracer runs `forward` once with the example input and records which operations ran. A Python `if` on tensor values is invisible to it, so whichever branch the example input took becomes the model. I exported with a positive example input, then fed a negative input to both:

```text
torch (negative input): [-101. -101. -101. -101.]
onnx  (negative input): [  -2.   -2.   -2.   -2.]
```

The ONNX model took the `x * 2` branch, permanently. PyTorch does emit a `TracerWarning` ("Converting a tensor to a Python boolean might cause the trace to be incorrect... this value will be treated as a constant"), but it's one line in a wall of export logs, and the exported file is valid ONNX.

![A flowchart with two branches, and the exported version where the decision node is gone and one branch is permanently removed](./figure-2.jpg)

I had expected the newer `dynamo=True` exporter to reject this model. It doesn't. It exports successfully and bakes the same branch (negative input still returns `-2`). With data-dependent control flow, the options are rewriting it as tensor ops (`torch.where(x.mean() > 0, x * 2, x - 100)`) or accepting that the exported file implements one branch only.

## 3. Unsupported operators: try the new exporter before rewriting

My models sometimes contain an FFT. The legacy exporter refuses:

```text
UnsupportedOperatorError: Exporting the operator 'aten::fft_rfft' to ONNX opset
version 17 is not supported. Please feel free to request support or submit a
pull request on PyTorch GitHub.
```

Same result at opset 13. The traditional answer is to rewrite the operation by hand or split the model at the FFT boundary. Before that, try the newer exporter once:

```python
torch.onnx.export(model, (example,), "model.onnx", dynamo=True)
```

On the same module, the `dynamo=True` path exported successfully (it decomposes to ONNX opset 18) and onnxruntime matched PyTorch to within `2.9e-06`. The two exporters have different coverage, so "unsupported operator" means "unsupported by this exporter" until proven otherwise.

Two practical notes on `dynamo=True`. It needs the `onnxscript` package (you get a plain `ModuleNotFoundError` otherwise). And on Windows I hit something sillier: the export crashed with `UnicodeEncodeError: 'cp949' codec can't encode character '✅'`, because the exporter prints ✅/❌ progress emoji that a Korean-locale console can't encode. Setting `PYTHONUTF8=1` fixed it.

## 4. "Export succeeded" is not the finish line

A conversion that runs without errors tells you the graph translated, not that the math survived. The check is five lines and I run it on every export:

```python
import numpy as np
import onnxruntime as ort

x = np.random.randn(8, 3, 32, 32).astype(np.float32)
with torch.no_grad():
    ref = model(torch.from_numpy(x)).numpy()

sess = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
out = sess.run(None, {"input": x})[0]
print("max abs diff:", np.abs(ref - out).max())
```

For my small CNN the difference was `3.0e-08`, floating-point noise. For the FFT model via the dynamo path it was `2.9e-06`, three orders larger, because the operator goes through a decomposition. Still fine for my purposes, but that's a judgment call you can only make after measuring. Compare on real preprocessed samples rather than only `randn` (the data distribution can hit different code paths, as section 2 shows), and record the tolerance you accepted next to the artifact.

## The checklist I use

Before an exported model leaves my machine: every varying dimension is in `dynamic_axes`; the export log is checked for `TracerWarning`s and each one explained or eliminated; the model has no data-dependent Python branching, or its fixed branch is documented; output parity against PyTorch is measured on real samples at more than one batch size. If the legacy exporter rejects an operator, one try with `dynamo=True` before any rewrite.

All of it came from exports that "succeeded". The conversion step deserves the same testing as the model itself, especially when the next stop is [quantization for an edge target](/posts/optimizing-deep-learning-models-for-edge-via-quantization/), where you'll want a verified fp32 ONNX baseline to compare against.

## References

- [PyTorch documentation, torch.onnx](https://pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
