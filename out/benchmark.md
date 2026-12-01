# Benchmark results

25 questions · generator = MODEL_STRONG (`allam-2-7b`) · judge = same model, judge cost excluded

prices (USD per 1M tokens in / out, as recorded per row): strong 0.15 / 0.6 · fast 0.15 / 0.6

| system | accuracy | gold-page recall | latency (s) | LLM calls | tokens in / out | cost / q (USD) | errors |
|---|---|---|---|---|---|---|---|
| closed_book | 26% | 0% | 3.03 | 1.0 | 57 / 85 | 0.0001 | 0 |
| flat | 94% | 93% | 5.96 | 1.0 | 1047 / 68 | 0.0002 | 0 |
| agentic | 92% | 92% | 7.36 | 2.1 | 1725 / 158 | 0.0004 | 0 |
| wiki | 58% | 98% | 16.07 | 1.0 | 2265 / 83 | 0.0004 | 0 |
| graph | 78% | 78% | 29.26 | 1.0 | 2786 / 94 | 0.0005 | 0 |
| hybrid | 78% | 98% | 29.38 | 1.0 | 2789 / 90 | 0.0005 | 0 |

## Accuracy by question type

| type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|
| aggregation (n=2) | 25% | 75% | 50% | 25% | 75% | 75% |
| conflict (n=1) | 0% | 50% | 50% | 50% | 100% | 100% |
| cross_component (n=3) | 33% | 100% | 100% | 33% | 83% | 83% |
| multi_hop (n=4) | 38% | 100% | 88% | 62% | 50% | 50% |
| single_hop (n=13) | 19% | 96% | 100% | 62% | 81% | 81% |
| unanswerable (n=2) | 50% | 100% | 100% | 100% | 100% | 100% |

## One-off indexing cost

| index | LLM calls | tokens in / out | LLM time (s) | cost (USD) |
|---|---|---|---|---|
| wiki | 22 | 60060 / 32182 | 611.6 | 0.0283 |
| graph | 69 | 64249 / 42653 | 706.5 | 0.0352 |

## Per-question scores

| id | type | closed_book | flat | agentic | wiki | graph | hybrid |
|---|---|---|---|---|---|---|---|
| q01 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q02 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q03 | single_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q04 | single_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q05 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q06 | multi_hop | 0.5 | 1.0 | 1.0 | 1.0 | 0.0 | 0.0 |
| q07 | aggregation | 0.5 | 0.5 | 0.0 | 0.5 | 1.0 | 1.0 |
| q08 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 | 0.5 |
| q09 | cross_component | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q10 | cross_component | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q11 | conflict | 0.0 | 0.5 | 0.5 | 0.5 | 1.0 | 1.0 |
| q12 | single_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q13 | single_hop | 0.0 | 1.0 | 1.0 | 0.0 | 1.0 | 1.0 |
| q14 | cross_component | 0.0 | 1.0 | 1.0 | 0.0 | 0.5 | 0.5 |
| q15 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 1.0 | 1.0 |
| q16 | single_hop | 0.0 | 1.0 | 1.0 | 0.5 | 0.5 | 0.5 |
| q17 | multi_hop | 0.5 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q18 | multi_hop | 0.0 | 1.0 | 0.5 | 0.5 | 0.5 | 0.5 |
| q19 | single_hop | 0.5 | 1.0 | 1.0 | 0.5 | 0.0 | 0.0 |
| q20 | single_hop | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q21 | aggregation | 0.0 | 1.0 | 1.0 | 0.0 | 0.5 | 0.5 |
| q22 | single_hop | 0.0 | 0.5 | 1.0 | 1.0 | 0.5 | 0.5 |
| q23 | multi_hop | 0.5 | 1.0 | 1.0 | 0.0 | 0.5 | 0.5 |
| q24 | unanswerable | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |
| q25 | unanswerable | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | 1.0 |

Prices come from PRICE_* in .env at run time (placeholders unless you set them); indexing cost is priced when the index is built. Latency = max(wall time, recorded LLM time): cache hits replay the original call latency.
