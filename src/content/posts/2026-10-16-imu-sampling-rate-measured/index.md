---
title: "Decimating my IMU from 50 Hz to 12.5 Hz made the activity model better"
description: "HAR windows resampled from 50 Hz to 25, 12.5 and 6.25 Hz over fifty paired subject splits. Half the rate is free, a quarter with proper decimation is better (+0.47, t = 4.3), and only naive 6.25 Hz loses."
seoTitle: "IMU Sampling Rate Measured: 12.5 Hz Beats 50 Hz"
seoDescription: "Resampling HAR windows to 25, 12.5 and 6.25 Hz over fifty paired subject splits: half the rate is free and a quarter is better (t = 4.3)."
series: "imu-har"
slug: "imu-sampling-rate-measured"
date: 2026-10-16
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "har", "sensors", "deployment", "signal processing"]
---

In an [earlier post](/posts/har-window-length-measured/) I shortened my HAR model's 2.56-second window and every halving cost accuracy, down to −0.87 points and a −1.98 drop for the worst subject at 32 samples. But cutting the window short is only one of two ways to shrink the input. The other is to keep the full 2.56 seconds and sample them with a slower clock. For a wearable that's the knob that matters: the sample rate drives the sensor's power draw, the radio bytes and the model's FLOPs, and 50 Hz is just what the dataset shipped with.

So I ran [the usual harness](/posts/har-augmentation-fifty-splits/), 50 paired subject splits, with the 50 Hz windows downsampled to 25, 12.5 and 6.25 Hz over the same time span. Each rate comes in two flavors: naive striding (`x[:, :, ::k]`, just drop samples) and proper decimation (low-pass filter first, then drop, via `scipy.signal.decimate`). The gap between the two is itself a measurement of how much aliasing hurts on real signals.

The variants are built like this:

```python
FACTORS = [2, 4, 8]  # 25 Hz, 12.5 Hz, 6.25 Hz


def make_variants(X):
    out = {"50hz": X}
    for k in FACTORS:
        rate = 50 / k
        out[f"{rate:g}hz-naive"] = np.ascontiguousarray(X[:, :, ::k])
        out[f"{rate:g}hz-aa"] = np.ascontiguousarray(
            decimate(X, k, axis=2, zero_phase=True).astype(np.float32))
    return out
```

## Half the data is free, a quarter is better

| rate | samples | flavor | accuracy | Δ vs 50 Hz | t | worst subject Δ |
|---|---|---|---|---|---|---|
| 50 Hz | 128 | — | 92.66 ±2.75 | — | — | — |
| 25 Hz | 64 | naive | 92.75 | +0.09 | +1.6 | +0.32 |
| 25 Hz | 64 | anti-aliased | 92.73 | +0.08 | +1.2 | +0.21 |
| 12.5 Hz | 32 | naive | 92.84 | +0.18 | +2.1 | +0.47 |
| **12.5 Hz** | **32** | **anti-aliased** | **93.12** | **+0.47** | **+4.3** | **+1.93** |
| 6.25 Hz | 16 | naive | 92.37 | **−0.29** | −2.8 | −0.69 |
| 6.25 Hz | 16 | anti-aliased | 92.57 | −0.09 | −0.8 | −0.81 |

Three things came out of this. First, 25 Hz is free: both flavors sit within noise of the baseline, so half the sample rate costs nothing. Second, 6.25 Hz is where the information actually runs out, and how you get there matters. Naive striding loses a statistically solid −0.29, while the anti-aliased version turns that into nothing (−0.09, t = −0.8). That gap is textbook aliasing, above-Nyquist energy folding back into the band as noise when you skip the low-pass filter.

Third, and the reason I wrote this up: 12.5 Hz with proper decimation beats the full-rate baseline, by +0.47 with a t of 4.3 and 35 wins in 50 splits. The worst subject in each split improves by +1.93 on average, the hardest-subject margin [every augmentation experiment](/posts/imu-rotation-angle-sweep/) has been chasing. A quarter of the data, a better model, and the improvement comes from the step everyone treats as a chore: at this rate the anti-aliasing filter more than doubles the naive flavor's gain (+0.47 vs +0.18).

![Three flipbooks of a runner: a thick one with smooth motion, a thinner one slightly choppy, and a sparse one where the pose jumps between pages](./figure-1.jpg)

## Nyquist explains most of it

None of this is mysterious after the fact. Human gait has its fundamental around 1–2 Hz with the discriminative harmonics mostly below ~6 Hz, and the UCI pipeline low-pass filtered everything at 20 Hz before windowing anyway. Sampling at 12.5 Hz (Nyquist 6.25 Hz) still covers essentially the whole band that separates walking from climbing stairs, so 50 Hz was oversampling by an order of magnitude. At 6.25 Hz (Nyquist ≈ 3 Hz) you start clipping real harmonics, which is where the table's first significant loss appears. The improvement at 12.5 Hz probably stacks two effects I can't separate with these arms: the decimation filter removes high-frequency sensor noise the activity never needed, and the same fixed-size conv kernels now span 4x more of the gait cycle. I don't know their shares.

Put this table next to the window-length one and the contrast is the real lesson. Thirty-two samples as a cropped window (0.64 s at 50 Hz): −0.87, worst subjects −1.98. The same thirty-two samples as a decimated window (the full 2.56 s at 12.5 Hz): +0.47, worst subjects +1.93. Same tensor shape, a four-point swing. The model doesn't need a fast clock. It needs the full window.

If you're shipping an IMU model, sweep the sample rate downward before you shrink anything else. The [CPU serving post](/posts/cpu-vs-gpu-serving-crossover/) already had this model class at 66 microseconds per inference at batch 1; a 4x shorter input only widens that margin, and the sensor (the actual battery cost on a wearable) does 4x less work. Just don't skip the low-pass filter. It's one `scipy.signal.decimate` call at training time and a small IIR on-device.

Caveats: one dataset whose signals were already cleanly filtered at capture, one small CNN, subjects walking in a lab. A noisier consumer IMU may move the cliff, which is an argument for running this cheap sweep on your own data rather than trusting 50 Hz.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
