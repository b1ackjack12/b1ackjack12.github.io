---
title: "My first system prompt was 79 tokens; the one I use now is 21"
description: "Token counts from my own prompts, measured with tiktoken: a terse system prompt is 3.8x smaller, trimmed few-shot inputs go from 72 to 30 tokens, and two-thirds of a chatty response is wrapping."
seoTitle: "LLM Token Efficiency: Prompt, RAG and Output Tactics"
seoDescription: "What strict API quotas taught me about prompt design, RAG context control and structured outputs, with real token counts."
slug: "optimizing-llm-token-efficiency"
date: 2026-07-13
author: "B1ack"
draft: false
noindex: true
thumbnail: "./thumbnail.jpg"
tags: ["llm", "ai-engineering", "prompt-engineering", "cost-optimization"]
---

I learned token efficiency the involuntary way, building side-project tooling against free-tier API quotas, where a wasteful prompt doesn't just cost money, it locks you out for the rest of the day. Every pattern below came from making a fixed daily budget do real work. Advice about "concise prompts" usually comes with no numbers attached, so I ran my own prompts through a tokenizer first.

Measuring takes one line with `tiktoken` and the `o200k_base` encoding current OpenAI models use:

```python
import tiktoken
enc = tiktoken.get_encoding("o200k_base")
print(len(enc.encode(my_system_prompt)))
```

Run that on your own system prompt. Mine was embarrassing the first time.

## The system prompt

Here's a system prompt close to the first one I shipped, written like an email to a colleague: "I would like you to act as a helpful and professional assistant that specializes in summarizing text documents… please make sure the summary is accurate and well-written… thank you very much for your help!" Tokenized: 79 tokens. The version I use now says the same thing in the register of a function signature, "Task: Summarize the document. Rules: key points only; no information not in the source." Tokenized: 21 tokens.

That's a 3.8x difference on text that is re-sent with every call, and in multi-turn conversations with every turn. At a modest 2,000 calls a day the polite version costs 158,000 tokens daily against the terse version's 42,000, and the difference bought nothing, because the model doesn't need to be thanked. What helped me was to treat the system prompt as a config file, not a message.

![A verbose natural-language prompt beside a concise, structured prompt](./figure-1.jpg)

## Few-shot examples are paid for on every call

Few-shot examples earn their tokens when they show a pattern the model would otherwise miss, but every token in an example is billed on every call, forever. One of my sentiment-extraction examples originally used a realistic five-line product review as its input: 72 tokens. Trimming it to the two clauses that carried the signal ("Battery dies in 3 hours. Screen is nice.") kept the pattern at 30 tokens. Multiply that by three examples and every call the pipeline ever makes.

The same applies to RAG. Retrieval exists so you don't ship the whole knowledge base in the context window, and the default failure is retrieving too much "just in case". Every chunk you append costs tokens and the model's attention. My rule from the quota days: start with fewer retrieved chunks than feels safe and raise the count only when you can point to failures caused by missing context. Missing-context failures are loud and easy to diagnose; bloated-context costs are silent and permanent.

![A vector database returning only the most relevant snippets into the prompt context](./figure-2.jpg)

## Output tokens cost twice

Output tokens are priced higher than input tokens on most pricing pages, and they cost latency too, since generation is sequential and a response twice as long takes about twice as long to stream. So conversational filler is expensive. I tokenized a typical "helpful" answer to a sentiment-classification request, the kind that opens with "Sure! I analyzed the review you provided…" and closes by offering to analyze more reviews, with the JSON in the middle: 83 tokens, of which the JSON payload is 27 tokens. Two-thirds of the response was wrapping. Constrained output modes (JSON mode, schema-enforced responses) strip exactly that, and remove the fragile regex step where you fish the JSON out of the prose.

One more pattern that took me a while: split generation into two calls instead of demanding one big structured response. I first ask for the long free-form content, then make a second, much smaller call that extracts just the metadata (title, tags, summary) as JSON. Smaller models often mangle a large combined "content + metadata" schema, and one malformed response means regenerating everything, which costs far more than the extra call. Two focused requests were cheaper and more reliable than one fragile mega-prompt.

![A verbose free-text response compared with a compact structured JSON output](./figure-3.jpg)

## Measure your own pipeline

The numbers above are from my prompts and one tokenizer; yours will differ, which is why the one-liner matters more than any of my counts. Two habits survived after the quota pressure was gone. I log token usage per request type rather than the monthly total, because the total hides which pattern is expensive. And when a prompt's count creeps up, I check whether the task should be split into smaller sequential calls.

None of this is exotic. It's profiling before optimizing, [the way I approach GPU pipelines](/posts/optimizing-pytorch-deep-learning-pipelines/), applied to an API budget: measure first, and the waste usually shows itself. Mine was 58 tokens of politeness on every call.
