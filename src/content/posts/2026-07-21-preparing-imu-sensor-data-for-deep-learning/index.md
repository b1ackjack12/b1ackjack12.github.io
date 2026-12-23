---
title: "Preparing IMU sensor data for deep learning: units, timestamps, gravity, windows"
description: "The preprocessing checklist I use for accelerometer and gyroscope data: check units, resample on real timestamps, decide what to do with gravity, and cut windows after the split so accuracy isn't inflated."
seoTitle: "Preparing IMU Sensor Data for Deep Learning"
seoDescription: "Turning raw accelerometer and gyroscope streams into training data: timestamps, gravity, windowing, and the leaks that inflate accuracy."
series: "imu-har"
slug: "preparing-imu-sensor-data-for-deep-learning"
date: 2026-07-21
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensor-data", "signal-processing", "deep-learning", "pytorch", "machine-learning"]
---

Most of what I know about feeding IMU data into neural networks I learned by watching models fail. Not loudly, either. They posted a respectable validation accuracy and then fell apart the moment they saw data from a device they hadn't been trained on. In nearly every case the problem wasn't the architecture. It was upstream, in the twenty lines of preprocessing everyone writes in five minutes and never looks at again.

Inertial sensors are my day job, so this is the checklist I'd hand to anyone picking up an IMU dataset for the first time. All of it has bitten me at least once.

## Know what the sensor is measuring

An accelerometer at rest does not read zero. It reads gravity: a device lying flat on a table reports roughly 9.81 m/s² on one axis. If you feed raw accelerometer values into a model expecting "motion", the largest component of the signal is actually orientation. That isn't necessarily bad, but decide whether gravity stays in, gets subtracted, or becomes its own channel, instead of letting the default happen.

The gyroscope's trap is units. Some drivers report rad/s, others deg/s, a factor of about 57 apart. A model will happily train on either, and even on a dataset where half the devices report one and half the other, which is how you get a mysterious per-device accuracy gap months later. Print the value ranges of every channel from every device before anything else. It takes two minutes and has saved me more debugging time than any profiler.

![Raw accelerometer and gyroscope traces from a moving device, with the constant gravity component visible as an offset](./figure-1.jpg)

## Timestamps are part of the data

Datasets advertise a sampling rate, "100 Hz", and pipelines take it at face value. Real logs from real devices are messier: jitter, gaps where the OS deprioritized the sensor service, bursts of duplicated timestamps. If you ignore that and window by sample count, two "2-second" windows can cover quite different amounts of real time.

My habit is to resample everything onto a uniform time grid before any other step, with linear interpolation per channel:

```python
import numpy as np

def resample_uniform(t, x, rate_hz):
    """t: (N,) timestamps in seconds, x: (N, C) samples."""
    t_new = np.arange(t[0], t[-1], 1.0 / rate_hz)
    return t_new, np.stack(
        [np.interp(t_new, t, x[:, c]) for c in range(x.shape[1])], axis=1
    )
```

Across a large gap linear interpolation produces suspiciously straight lines, so I detect gaps longer than a few sample periods and split the recording there instead. A model trained on interpolated flat lines learns that flat lines are normal.

Also, if you downsample (say, 200 Hz logs to a 50 Hz model input), low-pass filter first. Skipping the anti-aliasing step folds high-frequency content down into your band, and vibration from machinery, footsteps or a shaky mount lives exactly there.

## Gravity: subtract it, keep it, or split it

Three defensible options, and I've shipped all three at different times:

*   Keep it. Simplest, and often fine. Gravity encodes device orientation, which for activity recognition is informative (a phone in a pocket sits differently from one in a hand).
*   Remove it. Estimate the gravity vector with a low-pass filter (a cutoff around 0.3 Hz is a common starting point) and subtract it, leaving linear acceleration. Useful when orientation is a nuisance variable.
*   Split it. Feed the low-passed gravity estimate and the residual as separate channels. Costs channels, but the model no longer spends capacity on the separation.

The wrong move is subtracting a constant per recording. Devices rotate during use, gravity moves between axes, and a static subtraction leaves artifacts that look like phantom accelerations.

## Windowing, and the leak nobody notices

Sequence models need fixed-length windows, and for human motion at 50 Hz, windows of one to three seconds with around 50% overlap are a reasonable default. The length is rarely the problem. What overlap does to your evaluation is.

Overlapping windows from the same recording are near-duplicates; 50% of their samples are literally shared. Pool all windows and split train/validation randomly and you've put near-copies of training data in the validation set, so the accuracy number measures memorization. This is the most common flaw I see in published IMU pipelines, and it's why results sometimes drop by double digits on a new user.

![Overlapping sliding windows cut from a continuous sensor stream, with adjacent windows sharing half their samples](./figure-2.jpg)

Split at the highest level that matters for deployment: by subject if the model has to generalize to new people, at minimum by recording session. Cut windows after the split, never before. Same for normalization: compute per-channel mean and standard deviation on the training split only, then apply those everywhere. Statistics over the full dataset are a quieter version of the same leak.

## Wiring it into PyTorch

Once those decisions are made, the `Dataset` is boring, which is how it should be. The one choice I'd argue for: do the resampling, filtering and windowing offline, store the results, and keep `__getitem__` nearly free. IMU tensors are tiny next to images, so precomputing costs little disk and removes a whole category of CPU-bottleneck problems (see the [pipeline profiling post](/posts/optimizing-pytorch-deep-learning-pipelines/)).

```python
import torch
from torch.utils.data import Dataset

class IMUWindows(Dataset):
    def __init__(self, windows, labels, mean, std):
        self.x = torch.as_tensor(windows, dtype=torch.float32)  # (N, T, C)
        self.y = torch.as_tensor(labels, dtype=torch.long)
        self.mean = torch.as_tensor(mean, dtype=torch.float32)  # (C,)
        self.std = torch.as_tensor(std, dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return (self.x[i] - self.mean) / self.std, self.y[i]
```

If you augment, augment in ways the physics allows. Random rotations of the sensor frame are good: they simulate the device being mounted differently, which is exactly the variation you'll face in deployment. Time-warping and channel-swapping need more care. Swapping the x and y axes of a gyroscope isn't label-preserving if your classes depend on the direction of rotation.

## The short version

Print your units. Trust timestamps, not sample counts. Decide what to do with gravity instead of inheriting a default. Cut windows after splitting, and normalize with training statistics only. None of it shows up in the model diagram, but in my experience it moves accuracy on new devices and new users far more than a fancier architecture does.

## References

- [PyTorch documentation](https://pytorch.org/docs/stable/index.html)
