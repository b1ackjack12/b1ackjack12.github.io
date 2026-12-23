---
title: "A measured checklist for evaluating an IMU activity-recognition model on UCI HAR"
description: "Splits, window length, sampling rate, sensor loss, gravity and mounting for a wearable activity classifier, with the numbers I measured on UCI HAR over fifty paired subject splits."
seoTitle: "Evaluating an IMU Activity Recognition Model: UCI HAR Guide"
seoDescription: "Subject splits, window length, sampling rate, gravity removal and mounting angle for IMU activity recognition, each with measured numbers from UCI HAR."
slug: "imu-har-evaluation-guide"
date: 2026-12-23
author: "B1ack"
series: "imu-har"
tags: ["guide", "imu", "har", "evaluation", "sensors"]
draft: false
---

Split by subject, report the worst held-out subject next to the mean, and compare settings as paired differences over about fifty splits, because a single subject split moves the headline number by more than a point. On UCI HAR with a small 1-D CNN, the choices that paid off were rotation augmentation, an anti-aliased 12.5 Hz input, gyro dropout, more subjects instead of more hours, and keeping gravity in the accelerometer signal.

This page collects measurements from eleven earlier posts so they can be looked up in one place. Every number below is copied from the linked post. Unless a row says otherwise, the protocol is fifty random subject splits with nine of the thirty subjects held out, and a delta is the mean of the within-split differences against the baseline trained on the same split with the same seed. "Worst subject" is the lowest per-person accuracy among the nine held out.

| decision | what the measurement said | source post |
|---|---|---|
| How to split | Random window split 96.29% ± 0.24, subject split 94.46% ± 1.41 (five seeds); per-subject accuracy from 100% down to 73.5% | [Random vs subject split](/posts/imu-har-subject-vs-random-split/) |
| How many splits | Five splits called rotation ±15° null; fifty paired splits measured +0.35 (t = +3.4) | [Fifty subject splits](/posts/har-augmentation-fifty-splits/) |
| Augmentation | Jitter 0.1σ −0.38, scaling ±10% +0.15, rotation ±30° +0.43 overall and +2.14 on the worst subject | [Fifty subject splits](/posts/har-augmentation-fifty-splits/), [rotation angle sweep](/posts/imu-rotation-angle-sweep/) |
| Window length | 64 samples −0.34, 32 samples −0.87 overall and −1.98 on the worst subject | [Window length](/posts/har-window-length-measured/) |
| Sampling rate | 25 Hz within noise; 12.5 Hz anti-aliased +0.47 (t = +4.3); 6.25 Hz naive −0.29 | [Sampling rate](/posts/imu-sampling-rate-measured/) |
| Losing a sensor | Gyro zeroed at test time −2.83; with gyro dropout in training −0.83 | [Gyro failure](/posts/har-gyro-failure-insurance/) |
| Subjects or hours | The same ~3,419 windows drawn from 21 subjects beat 10 subjects' full recordings by +1.18 (t = 5.3) | [Subjects vs hours](/posts/har-subjects-vs-hours/) |
| Keep or remove gravity | Raw accelerometer + gyro 92.17, gravity removed + gyro 87.35 | [Gravity channels](/posts/har-accelerometer-gravity-channels/) |
| Mounting orientation | At a 30° test rotation the raw model is 8.36 behind the gravity-removed one; with ±30° rotation augmentation on both it is 3.28 ahead | [Orientation shift](/posts/har-orientation-shift-gravity/) |

## How to split

In the [random versus subject split comparison](/posts/imu-har-subject-vs-random-split/), five seeds each, a random window split scored 96.29% ± 0.24 and a subject split 94.46% ± 1.41. That is 1.8 points of inflation. The bigger difference is the spread: across the held-out people, accuracy ran from 100% down to 73.5% for subject 10, and a random split can't show that because every test window comes from someone the model trained on. The split is this:

```python
for seed in SEEDS:
    rng = np.random.RandomState(seed)
    test_subj = rng.choice(rng_subjects, 9, replace=False)
    mask = np.isin(S, test_subj)
    acc, preds, _ = run(X[~mask], Y[~mask], X[mask], Y[mask], seed)
```

The [leave-one-subject-out run](/posts/har-loso-error-analysis/) (30 models, each tested on one unseen person) gave a mean of 94.31% with a standard deviation of 6.66 across subjects and a worst subject at 77.0%. Of 567 misclassifications, 485 (86%) were sitting confused with standing. Normalising each subject by their own statistics raised the mean to 95.75% and the worst subject to 82.7%, but subject 9 dropped from 86.8% to 83.7%.

The size of the inflation probably depends on UCI HAR's 50% window overlap, so expect a different figure on data windowed another way.

## How many splits you need to see a one-point effect

The [first augmentation test](/posts/imu-augmentation-measured/) used five splits, where the split-to-split noise was about ±1.6 points. Pairing each configuration against the baseline on the same split still found jitter losing in five of five (mean −0.74, t = 5.2). It also suggested scaling lifted the worst subject from 78.8% to 81.0% and that rotation did nothing. [Fifty paired splits](/posts/har-augmentation-fifty-splits/) cut the scaling gain to +1.00 (t = +3.2) and put rotation ±15° first at +0.35 overall (t = +3.4) and +1.55 on the worst subject (t = +4.6). The baseline itself moved from 94.45% on five splits to 92.67% on fifty. The paired statistic is three lines:

```python
            d = np.array(r[metric]) - np.array(base[metric])
            t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
            wins = (d > 0).sum()
```

So for effects of a point or less I use fifty splits and pair them. This is affordable only because a training run here takes three seconds, and 200 runs took eight minutes. With a model that trains for hours you'd have to settle for fewer splits and wider error bars.

## Augmentation

In the [fifty-split comparison](/posts/har-augmentation-fifty-splits/), Gaussian jitter at 0.1σ cost 0.38 points (t = −4.9, 11 wins of 50), scaling ±10% gained +0.15 (t = +2.8), and rotation ±15° gained +0.35. The [rotation angle sweep](/posts/imu-rotation-angle-sweep/) then tried six ranges. ±5° did nothing (+0.09), ±30° was best at +0.43 overall (t = 2.6) and +2.14 on the worst subject (t = 5.0), and ±90° faded to +0.18 (t = 0.8) overall while keeping +2.09 on the worst subject. The sweep's ±15° row reads +0.36 and +1.53, slightly off the +0.35 and +1.55 in the fifty-split post. The rotation applies one matrix to all three xyz triads of a window:

```python
    if rot_deg > 0:
        B = xb.shape[0]
        R = random_rotations(B, rot_deg, xb.device)          # same R for all triads
        x = xb.view(B, 3, 3, -1)                              # (B, triad, xyz, T)
        x = torch.einsum("bij,btjl->btil", R, x)
        xb = x.reshape(B, 9, -1)
```

My explanation for the jitter result is that sitting and standing differ by a small steady gravity offset, which noise covers up. A task with only dynamic activities may not show that harm. All of this is on lab data with a fixed waist mount.

## Window length

The [window length test](/posts/har-window-length-measured/) centre-cropped the 128-sample, 2.56-second window. Against a baseline of 92.66 (worst subject 77.12), 96 samples cost −0.11 (t = −2.8), 64 samples −0.34 (t = −8.1), and 32 samples −0.87 (t = −10.8). The worst subject lost −0.24, −0.83 and −1.98, more than double the average cost at the short end.

```python
        for L in LENGTHS:
            Xc = crop(X, L)
            a, preds = run(Xc[~mask], Y[~mask], Xc[mask], Y[mask], seed, {})
```

These are crops of fixed windows, not a re-windowing of the raw stream, and the six activities are coarse. Gestures or sport technique plausibly need more context.

## Sampling rate

The [sampling rate test](/posts/imu-sampling-rate-measured/) kept the full 2.56 seconds and lowered the rate, with and without a low-pass filter first. 25 Hz was within noise (+0.09 naive, +0.08 anti-aliased). 12.5 Hz anti-aliased scored 93.12, which is +0.47 over 50 Hz (t = +4.3, 35 wins in 50) and +1.93 on the worst subject; naive striding at the same rate gave +0.18. At 6.25 Hz naive striding lost −0.29 (t = −2.8) and the anti-aliased version −0.09 (t = −0.8).

```python
def make_variants(X):
    out = {"50hz": X}
    for k in FACTORS:
        rate = 50 / k
        out[f"{rate:g}hz-naive"] = np.ascontiguousarray(X[:, :, ::k])
        out[f"{rate:g}hz-aa"] = np.ascontiguousarray(
            decimate(X, k, axis=2, zero_phase=True).astype(np.float32))
    return out
```

The same 32 samples as a 0.64-second crop cost −0.87, so the model needs the full window more than a fast clock. UCI HAR was already low-pass filtered at 20 Hz before windowing. A noisier consumer IMU may put the cliff somewhere else.

## Losing a sensor

In the [gyro failure test](/posts/har-gyro-failure-insurance/) the standard nine-channel model scored 92.66 and dropped to 89.82 when the gyro triad was zeroed at test time (−2.83, t = −15.4). A model trained on accelerometer channels only scored 91.72, just 0.94 below the baseline. Training with the gyro zeroed with probability 0.5 per sample cost 0.29 with all sensors healthy (92.36, t = −3.4) and held 91.83 with the gyro dead (−0.83).

```python
            if gyro_dropout:
                keep = (torch.rand(xb.shape[0], 1, 1, device=xb.device) >= 0.5).float()
                mask = torch.ones_like(xb)
                mask[:, GYRO, :] = keep  # (B,1,1) broadcasts over the gyro triad
                xb = xb * mask
```

The failure here is clean zeros across the whole triad. Real sensor faults can be noisy or partial, and I didn't sweep the dropout rate.

## More subjects or more hours

The [subjects versus hours test](/posts/har-subjects-vs-hours/) trained on 21, 15, 10 or 5 of the pool subjects. Against 92.66 for all 21 (about 7,208 windows), 15 subjects cost −0.61, 10 cost −1.40 and 5 cost −3.24, with the worst subject down −2.30, −5.70 and −9.02. The control arm drew the 10-subject window count (about 3,419) from all 21 people:

```python
# diversity control: same window count as s10, drawn from all 21 pool subjects
pool_idx = np.where(np.isin(S, pool))[0]
sub_idx = rng.choice(pool_idx, n10_count, replace=False)
a, preds = run(X[sub_idx], Y[sub_idx], X[te_mask], Y[te_mask], seed, {})
```

It scored 92.44, which is −0.22 from the full set (t = −1.5) and +1.18 over the 10-subject arm (t = 5.3, forty wins in fifty). The pool is capped at 21 people in lab conditions, so I can't say where adding subjects stops helping.

## Keep or remove gravity

The [gravity channel comparison](/posts/har-accelerometer-gravity-channels/) trained the same model on seven channel subsets. Raw accelerometer plus gyro scored 92.17 and gravity-removed accelerometer plus gyro 87.35, a paired gap of 4.81 (t = 12.7, fifty of fifty). On sitting, standing and lying the gap was 9.61; on the walking classes the gravity-removed input was ahead by 0.97 (t = −4.8). All nine channels scored 92.64, 0.47 above the raw six. The gravity estimate is the dataset's own:

```python
grav = X[:, TOTAL, :] - X[:, BODY, :]           # the dataset's gravity estimate
X = np.concatenate([X, grav], axis=1).astype(np.float32)   # 12 channels
```

The later orientation post reran this comparison and got 4.59 (t = 13.6, 48 of 50 splits), not 4.81. Neither post explains the difference. If every activity in your task is dynamic, the case for keeping gravity is weaker.

## Mounting orientation

The [orientation shift test](/posts/har-orientation-shift-gravity/) rotated the test windows by a fixed angle about a random axis. Without augmentation the raw model's lead over the gravity-removed one went from +4.59 at 0° to a tie at 15° (+0.12, t = 0.4), then 8.36 behind at 30° (t = −18.3), 15.37 behind at 60° and 13.43 behind at 90°. Training with random rotations up to ±30° gained the raw model +0.78 at 0° (t = 3.1) and +4.34, +12.82, +22.09 and +14.02 at 15°, 30°, 60° and 90°. That augmented raw model beat the plain gravity-removed one by +5.36, +4.46, +4.46, +6.72 and +0.59 across the five angles.

```python
if rot_deg > 0:
    xb = rotate_triads(xb, random_rotations(xb.shape[0], rot_deg, dev))
xb = (xb - mean) / std
```

At 90° the best cell in the table is 58.11, so none of these models handles a quarter turn. A random axis per window is a stronger shift than a device tilting in one plane, I only augmented at ±30°, and the rotation is applied before standardisation here but after it in the September sweep, so the two augmentation results are separate experiments.

## Checklist

1. Hold out whole subjects, never random windows.
2. Report the worst held-out subject and the per-class confusion next to the mean.
3. Compare settings on the same splits and seeds, as paired differences, over about fifty splits if runs are cheap.
4. Leave jitter off; train with random rotations of about ±30°.
5. Sweep the sampling rate down with a low-pass filter before shortening the window.
6. If a sensor can drop out in the product, zero it at random during training.
7. Spend the collection budget on more people before longer sessions.
8. Keep gravity if the task has static postures, and add rotation augmentation if the mounting can vary.

A few caveats. All of this comes from one dataset recorded with one waist-mounted phone in a lab, one small three-layer CNN, and one training budget. None of the source posts tests another device position, a larger model or field data, and several of the effects are under half a point. Treat the numbers as a reason to run the same sweeps on your own data.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
