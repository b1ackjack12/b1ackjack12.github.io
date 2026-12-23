---
title: "Quantizing an ONNX CNN: 3.9x smaller, and dynamic int8 ran 3x slower"
description: "A FashionMNIST CNN and ResNet18 quantized with onnxruntime and measured for size, latency and accuracy. Dynamic int8 was 2.6 to 3.8x slower than fp32; static int8 matched accuracy and ResNet18 got no speedup."
seoTitle: "ONNX Quantization Measured: Size, Latency, Accuracy"
seoDescription: "A real model quantized with onnxruntime and measured on file size, latency and accuracy. Dynamic quantization made the CNN 3x slower."
series: "deployment"
slug: "quantizing-onnx-models-in-practice"
date: 2026-07-22
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["quantization", "onnx", "deployment", "edge computing", "deep-learning"]
---

In an [earlier post](/posts/optimizing-deep-learning-models-for-edge-via-quantization/) I went through quantization from the deployment side: PTQ versus QAT, hardware constraints, calibration data. It had no numbers in it, which bothered me while I was writing it. Every quantization article says "roughly 4x smaller, significantly faster, minimal accuracy loss" and almost none show a measurement.

So I did the whole thing on my machine and wrote down what happened. The model is a small CNN trained on FashionMNIST to 88.1% test accuracy, exported to ONNX with the checks from [my export post](/posts/what-actually-breaks-exporting-pytorch-to-onnx/) (dynamic batch axis, output parity `7.6e-06` against PyTorch). PyTorch 2.6.0, onnxruntime 1.20, a desktop Zen 4 CPU. Two of the three usual claims held up. The third didn't.

## Dynamic quantization, the one-liner that wouldn't load

The `onnxruntime.quantization` docs start you off with dynamic quantization: weights stored as int8, activation scales computed on the fly at inference time. It really is one call:

```python
from onnxruntime.quantization import quantize_dynamic, QuantType

quantize_dynamic("model_fp32.onnx", "model_int8.onnx", weight_type=QuantType.QInt8)
```

That runs without complaint and writes a file 3.9x smaller. Then you try to load it:

```text
[ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : Could not find an implementation
for ConvInteger(10) node with name '/conv1/Conv_quant'
```

The quantizer emitted a `ConvInteger` node with signed int8 inputs, and onnxruntime's CPU execution provider only has a kernel for the unsigned variant. Switching to `weight_type=QuantType.QUInt8` gave me a model that loads and runs.

Same lesson as the export post, one layer up: a conversion step finishing without error tells you nothing until you've loaded and run the result. My quantization scripts now build an `InferenceSession` right after writing the file.

## Static quantization needs two extra things

Static quantization computes activation scales from calibration data ahead of time, so the graph carries fixed quantize/dequantize parameters. It wants a preprocessing pass first (shape inference and graph cleanup; skip it and you get warnings and possibly a worse quantization):

```python
from onnxruntime.quantization.shape_inference import quant_pre_process

quant_pre_process("model_fp32.onnx", "model_pre.onnx")
```

And it wants calibration data, through a small class you write yourself:

```python
from onnxruntime.quantization import CalibrationDataReader, quantize_static, QuantType

class MyCalibReader(CalibrationDataReader):
    def __init__(self, dataset, n_samples=200, batch=20):
        idx = np.random.RandomState(0).choice(len(dataset), n_samples, replace=False)
        xs = torch.stack([dataset[i][0] for i in idx])
        self.batches = [xs[i:i+batch].numpy() for i in range(0, n_samples, batch)]
        self.it = iter(self.batches)

    def get_next(self):
        b = next(self.it, None)
        return None if b is None else {"input": b}

quantize_static("model_pre.onnx", "model_static_int8.onnx",
                MyCalibReader(train_ds), weight_type=QuantType.QInt8)
```

Two hundred samples was enough for this model, and the calibration pass took a couple of seconds. The samples have to go through the same normalization as inference; the reader feeds preprocessed tensors, not raw images. Feed it unnormalized data and you get garbage scales with no error.

## The numbers

Everything measured with onnxruntime on CPU, median of 200 runs after warmup:

| Model | Size | Test acc | Latency b=1 | Latency b=32 |
|---|---|---|---|---|
| fp32 ONNX | 1527 KB | 88.14% | 0.072 ms | 0.89 ms |
| dynamic int8 | 390 KB | 88.14% | **0.190 ms** | **3.38 ms** |
| static int8 | 392 KB | 88.40% | 0.042 ms | 0.61 ms |

![Bar chart comparing fp32, dynamic int8, and static int8 on size and latency, with dynamic int8 latency towering above the others](./figure-1.jpg)

Size came out as advertised: 3.9x smaller, both methods. Weights dominate the file and int8 weights are a quarter of the bytes.

Dynamic quantization made the model 2.6–3.8x slower, and worse at the larger batch. The graph explains it. The dynamic model inserts `DynamicQuantizeLinear` nodes that scan the activations and compute scales on every inference, then runs `ConvInteger` plus cast/multiply chains to dequantize. For convolutions on a modern desktop CPU, that overhead swamps whatever the integer math saves. Dynamic quantization is meant for models dominated by large matrix multiplies (transformers, RNNs), which is what the onnxruntime docs recommend it for, in a sentence that is easy to skim past.

Static quantization gained accuracy: 88.40% against 88.14%, so the int8 model classified 26 more test images correctly than the fp32 model it came from. That's noise. Quantization perturbs the decision boundary and near-boundary samples land on either side by luck; a different calibration seed could just as well land slightly below. The right reading is "unchanged within noise", which for an ordinary conv net at int8 is still worth knowing.

## The logit diff that looked broken and wasn't

Out of habit from the export post I also compared raw logits between the fp32 model and the quantized ones. The static int8 model's worst-case logit deviation was 2.34, not `1e-06` or `1e-03`. I saw that number before I saw the accuracy and briefly assumed the quantization was broken.

It wasn't. Argmax agreement with fp32 was 99.49%, and test accuracy went up. Logits are unnormalized scores, and shifting all of them by a similar amount changes nothing about the prediction. So for fp32-to-fp32 conversions, max logit diff is the right check; across a precision change, compare decisions instead (argmax agreement for a classifier, your actual tolerance spec for a regression model).

## ResNet18: the speedup went away

A 1.5 MB CNN is a toy, so I ran size and latency on ResNet18 with the same static int8 recipe:

| Model | Size | Latency b=1 |
|---|---|---|
| ResNet18 fp32 | 42.6 MB | 6.31 ms |
| ResNet18 static int8 | 10.7 MB | 6.43 ms |

Size: 4x, as always. Speed: nothing. The two latencies are within measurement noise, and I don't think it's a bug. This CPU runs fp32 convolutions through very mature vectorized kernels, and the int8 path (quantize, integer conv, dequantize) only breaks even against them at this model size. The small CNN got its 1.7x because its fp32 baseline had less optimized headroom, not because int8 is inherently fast.

![Two views of the same quantized model: on a desktop CPU the speedup bar is flat, on an NPU with INT8 MACs it is tall](./figure-2.jpg)

This is the measured version of the argument in the [edge deployment post](/posts/optimizing-deep-learning-models-for-edge-via-quantization/): the latency win comes from hardware with dedicated integer units (NPU MACs, DSP instructions), not from int8 being cheaper everywhere. On my workstation, static quantization of ResNet18 buys memory footprint and bandwidth, which on an embedded target is often the constraint anyway. But if you benchmark on the development machine and promise a 3x speedup on the device, the device may not deliver it, in either direction.

## What I'd tell someone doing this for the first time

Build an `InferenceSession` the moment the quantized file exists. If dynamic quantization refuses to load a conv model, it's the `QInt8`/`ConvInteger` problem, not your model. Use static quantization for conv nets and keep dynamic for matmul-heavy models. Run `quant_pre_process`, and make the calibration reader feed exactly what inference feeds. Judge the result by task metrics and argmax agreement, not by logit differences. And measure latency on the target, because the desktop numbers don't answer the question you actually have.

Total time from fp32 ONNX to a verified int8 model was under an hour, most of it spent on the `ConvInteger` surprise.

## References

- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [PyTorch documentation, torch.onnx](https://pytorch.org/docs/stable/onnx.html)
- [ONNX Runtime documentation, Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
- [ONNX Runtime documentation](https://onnxruntime.ai/docs/)
- [He et al., Deep Residual Learning for Image Recognition (2015)](https://arxiv.org/abs/1512.03385)
