---
title: "How I keep up with AI: release notes and docs instead of commentary"
description: "The reading routine I use to follow AI as a working engineer: official docs, changelogs and technical reports first, and nothing changes in my stack on the strength of a summary."
seoTitle: "Keeping Up With AI Through Primary Sources"
seoDescription: "A reading workflow for following AI as a working engineer: official docs, technical reports and changelogs instead of commentary."
slug: "mastering-ai-trends-via-primary-sources"
date: 2026-07-13
author: "B1ack"
draft: false
noindex: true
thumbnail: "./thumbnail.jpg"
tags: ["artificial intelligence", "software development", "technical documentation", "research"]
---

I don't work at an AI lab. I'm an algorithm developer who uses machine learning as a tool, so I can't spend hours a day following the field, but I also can't miss a change that breaks my pipeline or an optimization that would halve my inference time. This is the reading habit I ended up with after noticing that most of my "AI news" time went on secondhand summaries of things I could have read myself.

I should admit why I feel strongly about this: I've already paid for not doing it. An early version of [my CUDA/cuDNN setup post](/posts/optimizing-deep-learning-cuda-cudnn-setup/) had install instructions written partly from memory: the `.tgz` tarball name, the old extract-and-copy procedure. When I checked NVIDIA's current install guide line by line, several details had changed: cuDNN 9.x ships as `.tar.xz`, the recommended copy procedure is different, and CUDA samples haven't been bundled with the installer since 11.6. Nothing announced any of that. I had republished my secondary sources' lag under my own name, and fixing it turned "read primary sources" from advice I nodded at into something I do.

## Docs and release notes first

A blogger summarizing a release pays nothing for being subtly wrong; the vendor's documentation has to be right because people build on it. When I needed to know whether an operator could be exported to ONNX, the answer wasn't in any tutorial. It was in the exporter's error text and the PyTorch GitHub issues around it, which led to [an afternoon of testing both exporters](/posts/what-actually-breaks-exporting-pytorch-to-onnx/) and finding that the newer one handled what the older one refused. Tutorials describe the API at one moment. Release notes describe the deltas, which is what you need past the beginner stage.

So my first filter for any claim that matters is whether I can trace it to a release note, a doc page, a technical report, or the source. If not, it goes in the "interesting, unverified" pile, and nothing from that pile changes my pipeline.

![A pipeline from an arXiv preprint and official docs to a developer's evaluation](./figure-1.jpg)

## Read for mechanics, not verdicts

The second habit: when a new architecture or pattern gets loud (agents, RAG variants, a new attention mechanism), I skip the takes and look for the mechanical description. What state does it keep? What does it retrieve, when, and how is the context assembled? What failure modes do the authors list? A RAG system, mechanically, is a retrieval index, a ranking step and a context assembly policy; at that level you can judge which claims are plausible for your data without waiting for a benchmark.

Technical reports help here more than their reputation suggests, because the most honest section of any paper is the limitations section, where the authors tell you under their own names where the thing breaks. I read that before the results now. A thin or evasive one tells you something too.

![A RAG architecture: a user query retrieving from a vector database into the model](./figure-2.jpg)

## The weekly loop

The recurring list is short:

- Release notes and changelogs, weekly. PyTorch, CUDA/cuDNN, onnxruntime, and the API providers I depend on. Fifteen minutes; these pages are terse and describe only what shipped. It's the highest-yield slot, and where I'd have caught the cuDNN packaging change before publishing it wrong.
- Repository watch, passively. Issues and pull requests on the handful of libraries my pipeline lives on. PRs show features before the marketing does, and issue threads show failure modes before the docs admit them. The `dynamo=True` ONNX exporter behaviour I tested was in GitHub issues long before it was documented.
- Papers on demand, not on schedule. I read a technical report when a decision depends on it, methods and limitations first. A paper skimmed for its abstract is a secondhand source of your own making.

![A weekly calendar with icons for checking repositories, conference workshops, and provider changelogs](./figure-3.jpg)

## Skepticism as a scheduling policy

None of this takes unusual discipline once you accept that "revolutionary" claims are cheap and infrastructure transitions are slow. Whatever matters will still matter in two weeks, by which time it will have documentation, reported issues and a limitations section. The things that bite on an ordinary workday are the quiet ones: a changed archive format, a deprecated flag, an exporter whose coverage silently differs from its predecessor. Those never trend. They only show up in the primary record.

Keeping up with AI, for a working engineer, means reading closer to the source rather than reading more: fewer items, higher trust, and nothing in my stack changes on the strength of a summary alone. So far I've been burned by exactly one kind of source, and it wasn't the documentation.
