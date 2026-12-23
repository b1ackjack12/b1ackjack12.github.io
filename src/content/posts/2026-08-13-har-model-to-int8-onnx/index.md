---
title: "The HAR CNN as int8 ONNX: 3.6x smaller, 0.13 points lost, same two traps"
description: "Exporting the 1D activity-recognition CNN to ONNX and quantizing it to int8. The two quantization traps from the 2D CNN fire again, the model shrinks 3.6x, and accuracy drops 0.13 points."
seoTitle: "Deploying a HAR CNN: ONNX Export and int8 Quantization"
seoDescription: "Exporting the 1D activity-recognition CNN to ONNX, quantizing to int8 and checking which quantization traps fire again on a 100 KB model."
series: "imu-har"
slug: "har-model-to-int8-onnx"
date: 2026-08-13
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "onnx", "quantization", "deployment", "edge computing"]
---

In the last two posts I took an activity-recognition model through [a subject-wise evaluation](/posts/imu-har-subject-vs-random-split/) and [a breakdown of where it fails](/posts/har-loso-error-analysis/). This post does the deployment step: export it, quantize it, and measure what survived. It also settles something from July: [my quantization post](/posts/quantizing-onnx-models-in-practice/) documented a set of traps on a 2D image CNN, and I claimed they were general. Do they fire on a 1D convnet with different tensor shapes and kernels?

The subject is the three-layer 1D CNN from the LOSO post, 95,878 parameters, trained on the official UCI HAR split to 93.99% test accuracy. As a float32 ONNX file it weighs 374 KB. That sounds like nothing until you remember the target is a wearable MCU with flash and RAM measured in hundreds of kilobytes, shared with a radio stack and a firmware image. Size is the budget that matters first.

## Export

The export gave me nothing to write about. The [export checklist](/posts/what-actually-breaks-exporting-pytorch-to-onnx/) (dynamic batch axis, load the artifact, compare outputs) is routine by now. Worst-case logit difference against PyTorch: `4.3e-06` across all 2,947 test windows, accuracy identical to the fourth decimal. `Conv1d`, `BatchNorm1d`, `MaxPool1d` and `AdaptiveAvgPool1d` all have clean ONNX lowerings. Ten minutes, including the parity check.

## Both traps fire again

Then quantization, where the July post's two problems were waiting exactly where I'd left them.

First: `quantize_dynamic` with `weight_type=QuantType.QInt8` produced a file that writes successfully and never loads: `NOT_IMPLEMENTED : Could not find an implementation for ConvInteger(10)`. Same failure as July, now on a `Conv1d` graph. The quantizer emits signed-int8 `ConvInteger` nodes and onnxruntime's CPU provider still only implements the unsigned variant, one minor version later. I now build a session immediately after writing any quantized file, and that habit caught it in seconds.

Second: dynamic quantization with `QUInt8`, the variant that does load, ran batch-1 inference 4.2x slower than fp32 (0.262 ms vs. 0.062 ms). In July the same thing happened to the 2D CNN, because computing activation scales on every inference swamps the integer-math gains for convolutions. Dynamic quantization is still a matmul-model tool that happens to accept conv models without complaint.

So both generalizations held. The better payoff was time: in July these two surprises ate most of an afternoon; with the failure modes written down, the whole quantization step took twenty minutes including the reruns.

## Static int8

Static quantization used 200 calibration windows drawn from training data, with the same normalization as inference (the calibration-mismatch trap from July also still applies). The calibration reader is this:

```python
class Calib(CalibrationDataReader):
    def __init__(self, x, n=200, b=20):
        idx = np.random.RandomState(0).choice(len(x), n, replace=False)
        xs = x[idx]
        self.batches = [xs[i:i+b] for i in range(0, n, b)]
        self.it = iter(self.batches)
    def get_next(self):
        v = next(self.it, None)
        return None if v is None else {"input": v}

static8 = os.path.join(OUT, "har_static_int8.onnx")
quantize_static(pre, static8, Calib(xtr), weight_type=QuantType.QInt8)
```

| model | size | accuracy | agreement with fp32 | batch-1 latency (desktop CPU) |
|---|---|---|---|---|
| fp32 ONNX | 374 KB | 93.99% | — | 0.062 ms |
| dynamic quint8 | 100 KB | 93.93% | 99.69% | 0.262 ms |
| static int8 | **103 KB** | 93.86% | 99.69% | **0.033 ms** |

Size: 3.6x smaller with static quantization and 3.7x with dynamic, the one promise quantization always keeps, now confirmed on a second architecture. Accuracy: static int8 lost 0.13 points, which on this test set is four windows out of 2,947; the model disagrees with its fp32 parent on nine windows total. Given the [LOSO finding](/posts/har-loso-error-analysis/) that the dominant error mode is a sit/stand ambiguity worth hundreds of windows, the quantization penalty is a rounding error.

![A large glowing model crystal being compressed through a forge into a tiny dense cube, with a balance scale showing the tiny cube weighing almost the same in accuracy](./figure-1.jpg)

## The latency column doesn't matter here

Static int8 also ran 1.9x faster than fp32, but for this workload the latency column is close to meaningless. HAR windows are 2.56 seconds with 50% overlap, so the model runs once every 1.28 seconds. At 0.033 ms per inference the classifier uses 0.003% of its real-time budget; at fp32's 0.062 ms it used 0.005%. Speed was never the constraint. This matches the [ResNet18 finding from July](/posts/quantizing-onnx-models-in-practice/). For sensor work the wins that matter are the 3.6x flash footprint, the lower memory traffic (which on battery-powered hardware is energy), and the fact that many MCU-class targets execute int8 natively but do float slowly or not at all. For a wearable, int8 is often the entry requirement rather than an optimization.

One caveat: my measurements ran on a desktop x86 CPU. The ratios I'd trust to transfer are size and accuracy; on a Cortex-M the latency picture shifts by orders of magnitude, and only a measurement on the actual silicon settles it.

## Where the series ends up

Three posts, one model. Split by subject or the number is misleading; read the confusion matrix or the number hides the mechanism; quantize with the traps mapped and the artifact costs four windows of accuracy for a 3.6x smaller flash footprint. The 374 KB float model and the 103 KB int8 model make the same sit/stand mistakes on the same difficult subjects. That fix is still the per-subject calibration idea from the LOSO post, a firmware feature rather than a quantization flag.

## References

- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
- [ONNX Runtime documentation, Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
