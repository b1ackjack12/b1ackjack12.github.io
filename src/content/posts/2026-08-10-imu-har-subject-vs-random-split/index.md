---
title: "The HAR model that scores 94% on average scores 74% for one held-out subject"
description: "Random versus subject splits on UCI HAR with a small 1D CNN, five seeds each. Random splitting inflated accuracy by 1.8 points; per-subject accuracy ranged from 100% down to 73.5%, which turned out to matter more."
seoTitle: "Random vs Subject Split for IMU Activity Recognition"
seoDescription: "Random vs subject splits on real sensor data, 10 trained models: a per-user accuracy spread from 94% down to 74% that matters more than leakage."
series: "imu-har"
slug: "imu-har-subject-vs-random-split"
date: 2026-08-10
author: "B1ack"
draft: false
thumbnail: "./thumbnail.jpg"
tags: ["imu", "sensors", "deep-learning", "evaluation", "time-series"]
---

In [my post on preparing IMU data for deep learning](/posts/preparing-imu-sensor-data-for-deep-learning/) I said, with the confidence of someone repeating lab wisdom, that you must split train and test by subject, by person, because random window splits leak information and inflate accuracy. I believe that, but I had never attached a number to it. So I ran the experiment, and the number I went looking for turned out to be the less interesting one.

The data is UCI HAR: 30 subjects, smartphone accelerometer and gyroscope at 50 Hz, six activities (walking, stairs up/down, sitting, standing, lying), already windowed into 10,299 windows of 128 samples × 9 raw channels. The model is a small three-layer 1D CNN, a few seconds to train. Both protocols hold out ~30% of windows; the only difference is how. Random: shuffle all windows, cut. Subject: pick 9 of the 30 people and hold out every window they produced, so the test set is people the model has never seen, which is the deployment condition for any activity tracker. Five seeds each, per-channel normalization computed on train data only (the prep post explains why), fresh subject draw per seed. The subject split is this:

```python
for seed in SEEDS:
    rng = np.random.RandomState(seed)
    test_subj = rng.choice(rng_subjects, 9, replace=False)
    mask = np.isin(S, test_subj)
    acc, preds, _ = run(X[~mask], Y[~mask], X[mask], Y[mask], seed)
    sub_accs.append(acc)
    for s in test_subj:
        m = S[mask] == s
        per_subj[int(s)] = (preds[m] == Y[mask][m]).mean()
```

## The number I went looking for

| protocol | test accuracy (5 seeds) |
|---|---|
| random window split | 96.29% ± 0.24 |
| subject split | 94.46% ± 1.41 |

The leakage is real and points the way the usual advice says: random splitting inflates accuracy, by 1.8 points here. UCI HAR's windows overlap by 50%, so a random split routinely puts a window in train whose 64-sample-sharing neighbor sits in test, and the model gets partial credit for memorization.

But 1.8 points isn't the catastrophe my earlier warning implied. It isn't ten points; a leaderboard built on the wrong split would rank models mostly the same way. If the story ended there, the verdict would be "correct advice, overstated stakes". It doesn't, because the two rows also differ in their standard deviations. The random split is stable across seeds (±0.24); the subject split swings six times harder (±1.41). That spread isn't training noise, it's which subjects landed in the test draw.

## The number hiding under it

For every subject-split run I also recorded accuracy per held-out person. Across the 45 subject evaluations, several subjects score a clean 100%. Subject 14 gets 81%. Subject 16 gets 77%. Subject 10, a person invisible in the aggregate table, gets 73.5%.

So the model that reports "94.46% accurate" is a 100% model for some people and a 74% model for others. One person in the test draw moves the headline by a full point; deploy to a population and a meaningful fraction of users get an experience twenty points worse than the benchmark claimed. People wear sensors differently, move differently, climb stairs at different cadences, and nothing guarantees a model trained on 21 other people covers that. Presumably obvious to anyone who has shipped a wearable; it was theoretical to me until I saw the per-subject numbers.

![A row of identical-looking gift boxes on a conveyor being weighed, with the scale readouts wildly different for each box despite the boxes looking the same](./figure-1.jpg)

And this is what closes the loop on the split question: the random split cannot see any of this. Shuffle everyone's windows together and every test window comes from a person the model already studied; subject 10 disappears from your metrics entirely. The real cost of the wrong split isn't the 1.8 points of inflation, it's that the evaluation can no longer ask "who does this fail for?", which on sensor data from human bodies is usually the question that decides whether the thing ships. I made a similar argument about [aggregate metrics hiding failure modes for LLMs](/posts/why-perplexity-is-a-vanity-metric-for-llm-evaluation/) and apparently needed to rediscover it in my own domain.

## What changes in my evaluations

Three adjustments, in order of cost. First, unchanged: split by subject, but now with a better reason, not mainly the 1.8 points but because it's the only protocol that measures the deployment question. Second, report the per-subject distribution, or at least worst-subject accuracy, next to the mean; it costs one groupby. Third, treat single-draw benchmarks with 9 test subjects as ±1.4-point measurements. Two papers claiming 95.1% and 96.3% on the same dataset with different subject draws may be reporting the same model. Full leave-one-subject-out (30 runs here, under two minutes at a few seconds per model) is the right tool when a comparison matters.

The prep post's advice survives, then, but the reasoning under it got replaced. I warned about leakage and should have warned about people. On this dataset the leakage was worth 1.8 points; the gap between the luckiest and unluckiest subject was worth 26.

## References

- [UCI Machine Learning Repository, Human Activity Recognition Using Smartphones dataset](https://archive.ics.uci.edu/dataset/240/human+activity+recognition+using+smartphones)
