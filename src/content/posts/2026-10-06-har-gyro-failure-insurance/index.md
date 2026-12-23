---
title: "A dead gyro cost my HAR model 2.83 points; the gyro's information was worth 0.94"
description: "Fifty paired subject splits with the gyro triad zeroed at test time. The standard model drops 2.83 points, an accel-only model trails by just 0.94, and gyro-dropout training cuts the crash to 0.83 for a 0.29 premium."
seoTitle: "When the Gyroscope Fails: Channel Dropout for IMU Models"
seoDescription: "An unprepared HAR model loses 2.8 points when the gyro flatlines; a gyro-free model trails by only 0.9. Channel-dropout training buys back the gap."
series: "imu-har"
slug: "har-gyro-failure-insurance"
date: 2026-10-06
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensors", "activity recognition", "robustness", "deployment"]
---

Every model in [my HAR series](/posts/imu-har-subject-vs-random-split/) consumes nine channels: body acceleration, gyroscope, total acceleration, three axes each. Nothing in a product guarantees that. Real wearables power-gate the gyroscope to save battery (it's the hungriest sensor in the IMU), cheaper SKUs ship accelerometer-only, and drivers sometimes drop a channel. What the model gets then is zeros where a sensor used to be, and I had never tested that. So, [the 50-split harness](/posts/har-augmentation-fifty-splits/) again, with three models per split: the standard 9-channel model, the same architecture trained with channel dropout (each sample in a batch has its gyro triad zeroed with probability 0.5), and a dedicated 6-channel accelerometer-only model. A dead gyro is simulated by zeroing the triad in normalized space, and every comparison is paired within split.

The dropout is a few lines inside the training loop:

```python
            if gyro_dropout:
                keep = (torch.rand(xb.shape[0], 1, 1, device=xb.device) >= 0.5).float()
                mask = torch.ones_like(xb)
                mask[:, GYRO, :] = keep  # (B,1,1) broadcasts over the gyro triad
                xb = xb * mask
```

## Lost information versus shock

| configuration | accuracy | paired delta vs healthy baseline |
|---|---|---|
| standard model, all sensors healthy | 92.66 | — |
| standard model, **gyro dead** | 89.82 | **−2.83 (t = −15.4)** |
| accel-only model (never had a gyro) | 91.72 | −0.94 |
| dropout-trained, all sensors healthy | 92.36 | −0.29 |
| dropout-trained, **gyro dead** | **91.83** | **−0.83** |

The unprepared model loses 2.83 points when the gyro flatlines. But the accel-only model, which shows what six channels can do, sits just 0.94 below the full baseline. So the gyroscope's information is worth about one point, and the other 1.9 points of the crash are distribution shock: the conv filters expect correlated gyro structure, get constant mean values instead, and the disturbance spreads through the channel-mixing features. The failure costs three times what the lost information justifies, because the model was never shown the failure.

Channel dropout fixes most of it. Trained with gyro-dropout at p = 0.5, the model pays a 0.29-point premium while all sensors are healthy, real (t = −3.4) but small, and its dead-gyro accuracy lands at 91.83. The crash shrinks from −2.83 to −0.83, under the floor set by the dedicated accel-only model (91.72). One set of weights now covers both modes: three tenths of a point behind the specialist when healthy, a tenth ahead when crippled. If your spec sheet has a sensor-failure or battery-saving mode, this is about the cheapest robustness I've found in [this series](/posts/har-augmentation-fifty-splits/): three lines of augmentation, no extra models to ship.

![An acrobat who trained occasionally with one arm tied stumbling only slightly when an arm gives out mid-performance, next to an untrained acrobat collapsing entirely from the same injury](./figure-1.jpg)

## The general version

Two broader readings. The gyro's one-point value is worth weighing against its battery draw. These numbers say an accel-only SKU concedes less accuracy than [a random train/test split overstates by](/posts/imu-har-subject-vs-random-split/), and if the gyro stays, power-gating it opportunistically is nearly free provided the model trained for it. And the shape of the result goes beyond IMUs. Whenever an input can vanish at inference (a sensor, a feature pipeline, a metadata field), the cost of its absence splits into information lost and shock from a condition never seen in training, and only the first part is irreducible. Train the specialist without that input for the floor, compare it to the surprised generalist for the crash, and input dropout recovers most of the gap.

Caveats: one dataset, one failure pattern (clean triad-wide zeros; real sensor death can be noisier and partial), lab-grade mounting, and a dropout rate I didn't sweep. Still, my model's gyro dependence was two-thirds habit and one-third need, and three lines of training code turned the habit into insurance.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
