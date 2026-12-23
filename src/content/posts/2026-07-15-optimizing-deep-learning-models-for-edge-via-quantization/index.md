---
title: "Quantizing models for embedded targets: try PTQ first, budget for QAT"
description: "Notes from shipping models on embedded hardware: PTQ versus QAT, calibration data that matches deployment, memory layouts, bit-widths, and per-layer sensitivity analysis."
seoTitle: "Quantization for Edge Devices: Lessons From Real Hardware"
seoDescription: "PTQ vs QAT, memory layouts and the hardware constraints that only show up on deployment day, from models on embedded targets."
series: "deployment"
slug: "optimizing-deep-learning-models-for-edge-via-quantization"
date: 2026-07-15
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["deep learning", "edge computing", "quantization", "machine learning", "model optimization"]
---

This is my day job. I develop algorithms for IMU sensors and image processing, and the models I work on have to run on embedded targets, not on the workstation GPU they were trained on. The gap between "the model works in the notebook" and "the model runs inside the device's power and latency budget" is where quantization stops being a textbook topic and turns into a series of concrete decisions.

Edge devices (phones, microcontrollers, embedded vision systems) are limited by thermal headroom, battery and silicon area, and neural networks want compute and memory. Quantization is the main bridge: reducing the precision of weights and activations shrinks the model and speeds up inference on hardware with integer units.

## The precision trade-off

Quantization maps floating-point numbers (usually FP32) to lower-precision integers (INT8 or below). The affine form uses a scale factor and a zero-point to map the float range onto the integer set.

The hard part is keeping accuracy. Lower precision adds quantization noise, the difference between the original float value and its integer version. Modern accelerators have dedicated INT8 multiply-accumulate units that make the speedup real, but a badly quantized model can lose most of its accuracy.

## PTQ versus QAT

Two workflows:

*   Post-Training Quantization (PTQ) quantizes an already-trained float model. It's fast, needs little data, and typically uses a small calibration set to pick the activation scales.
*   Quantization-Aware Training (QAT) simulates quantization during training so the weights adapt to the noise. It usually beats PTQ on accuracy, especially at low bit-widths (4-bit or 2-bit).

My rule: always try PTQ first, but budget for QAT before promising anyone a delivery date. PTQ takes an afternoon and tells you right away whether the model is quantization-friendly. When it isn't (vision models with unusual activation distributions are frequent offenders), the accuracy drop lands in exactly the edge cases you care about, and no amount of calibration data fixes it. That's the signal to switch to QAT rather than keep tuning PTQ parameters.

Another thing I learned: make the calibration set look like deployment data, not training data. A model calibrated on clean, well-lit training images can quantize badly for the noisy, low-light frames the device actually sees, because the activation ranges picked during calibration don't cover the real distribution.

## Hardware constraints and memory layout

On edge hardware the theoretical speedup is gated by the specific implementation. Many NPUs and DSPs need data in a particular memory layout, NCHW or NHWC, to reach full throughput.

Bit-width support matters too. INT8 is the standard for general inference, but some accelerators natively support sub-8-bit precision (INT4 or INT2). Using those needs careful per-channel or per-tensor quantization, since rounding errors accumulate quickly through a deep network. Check the target silicon's technical reference manual for whether it supports symmetric or asymmetric quantization, because that changes the cost of the de-quantization step at runtime.

![A memory block diagram illustrating data packing, where four INT8 values are arranged into a single 32-bit word](./figure-2.jpg)

## Latency against model density

Moving to lower precision generally gives you:

1.  Less memory bandwidth: much less data moving from DRAM to the processing core.
2.  Higher throughput: more operations per second from smaller integer math.
3.  Some accuracy loss: a drop in top-1 or top-5 depending on how sensitive the architecture is.

For deployment, a sensitivity analysis is worth the time. Quantize one layer at a time and measure the accuracy drop; the layers that hurt most stay at higher precision (INT16 or FP16) while the rest go to INT8. This is usually called mixed-precision quantization.

![A line graph comparing two curves: inference latency dropping as precision decreases, while accuracy gradually degrades](./figure-3.jpg)

## Conclusion

Quantization isn't one-size-fits-all; it's a design choice balanced against the edge hardware you're targeting. PTQ gets you a deployable model fast and QAT gets you the accuracy back when PTQ isn't enough. Whatever you pick, read the hardware vendor's documentation first, because the layout, bit-width and symmetry it supports decide what your strategy can be.

## References

- [Guo et al., On Calibration of Modern Neural Networks (2017)](https://arxiv.org/abs/1706.04599)
- [ONNX Runtime documentation, Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)
