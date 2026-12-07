# Where Pretraining Data Comes From (and Why Most of the Web Gets Thrown Away)

*Kile Research · Build a Model: From Pretraining to RL · Part 2 · ~8 min read*

> **Draft.** The code has passed a CPU smoke test but has not run on an H100 yet. Each `{{RESULT: …}}` will be filled from our H100 run's `metrics.json`. Each `{{CHECK: …}}` is an expectation we will verify against that run.

---

In Part 1 we saw that a base model's knowledge comes from pretraining. But what does it actually read?

"The internet" is the short answer, and it's misleading. Raw web pages are mostly menus, cookie banners, spam, copies of other pages and text in formats no model should imitate. Teams building large models report that **data quality matters as much as model size**: the same model trained on cleaner text learns more from each token.

Today we build the corpus KileGPT will learn from: about a billion tokens of educational web text, filtered, de-duplicated and split.

## Why it matters

Your model can only be as good as what it reads. It also gets graded on **held-out** text it never trained on, and if copies of that text leak into training, your evaluation lies to you. Filtering, **deduplication** (removing repeated documents) and a clean train/validation split are the unglamorous steps that make every later number honest.

## The concept: a data pipeline in four stages

```
FineWeb-Edu stream ─► quality filters ─► dedup ─► hash split ─► train_000.jsonl …  val.jsonl
   (web pages)        (drop junk)       (drop copies) (99.5 / 0.5%)
```

**Our source: FineWeb-Edu.** Hugging Face built FineWeb from 96 Common Crawl snapshots, then made FineWeb-Edu by scoring every page with a classifier trained to spot educational content and keeping the high scorers. We stream its `sample-10BT` subset, so we never download the whole thing.

**Quality filters.** Our filters are deliberately simple rules, in the spirit of the published C4 and Gopher rules ([`data.py`](../../labs/model-dev/kilegpt/data.py)):

| Rule | Removes |
|---|---|
| `too_short` / `too_long` | Fragments, and giant dumps |
| `low_alpha_ratio` | Pages that are mostly symbols, numbers or markup |
| `odd_word_length` | Gibberish and base64-like strings |
| `repeated_lines` | Boilerplate such as navigation menus |

FineWeb-Edu is already heavily filtered, so expect few rejections. The point is to see each rule work.

**Deduplication.** We normalize each document (lower-case it, keep only letters and spaces), hash it, and drop any hash we've already seen. That catches exact and near-exact copies. Production pipelines also use **MinHash** to catch documents that are merely similar, but that needs more machinery than one article allows.

**Hash-based split.** Whether a document goes to validation depends on its hash, not on chance. The same text always lands on the same side, so it can never appear in both train and validation.

## Hands-on

### What you need

- The pod from Part 0, with the timing run from [`RUNBOOK.md`](../../labs/model-dev/RUNBOOK.md) done. It sets `PRETRAIN_TOKENS`, how many tokens Part 6 will train on.
- About {{CHECK: fill in the real Part 2 duration}} of mostly network time, and about 10 GB free on `/workspace`

### Step 1: Build the corpus

```bash
cd /workspace/KileResearch/labs/model-dev
bash part02/run.sh
```

The script collects about 15% more text than the token budget needs, because not every token is used for training.

✅ **You should see** progress lines such as `seen 100,000 docs, kept 99,8xx, 0.48 GB text` every 100k documents.

### Step 2: Check the output files

```bash
ls -lh /workspace/data/text | head
```

✅ **You should see** several `train_NNN.jsonl` shards of 50,000 documents each, and one `val.jsonl`.

### Step 3: Read the stats

Open `results/model-dev/part02/metrics.json` and the chart `removed_by_rule.png`.

✅ **You should see** how many documents were seen, kept and removed by each rule, the median document length and the top 10 web domains.

## Expected results

Our run on {{RESULT: part02.env.gpu_name}} (the GPU sits idle here; this part is CPU and network work):

| | Value |
|---|---|
| Documents seen | {{RESULT: part02.docs_seen}} |
| Documents kept | {{RESULT: part02.docs_kept}} ({{RESULT: part02.kept_fraction}} of seen) |
| Removed, by rule | {{RESULT: part02.removed_by_rule}} |
| Text kept | {{RESULT: part02.chars_kept}} characters |
| Median document | {{RESULT: part02.doc_chars_median}} characters (10th–90th percentile: {{RESULT: part02.doc_chars_p10}}–{{RESULT: part02.doc_chars_p90}}) |
| Validation documents | {{RESULT: part02.val_docs}} |
| Estimated GPT-2 tokens | {{RESULT: part02.est_gpt2_tokens_total}} (at {{RESULT: part02.gpt2_chars_per_token}} characters per token) |

{{FIGURE: part02/removed_by_rule.png}}

Top domains: {{RESULT: part02.top_domains}}

**What it means.** {{CHECK: we expect a high kept fraction (FineWeb-Edu is pre-filtered), with duplicates and short pages the most common removals. Rewrite if a different rule dominates.}} An interesting example to look at is `example_kept_doc` in `metrics.json`, a real page the model will learn from.

**Time and cost:** {{RESULT: part02.wall_clock_seconds}} s. {{CHECK: cost at our pod's hourly rate. Note that this step could run on a cheaper CPU pod.}}

## Troubleshooting

- **The stream stalls or `ConnectionError` appears**: Hugging Face streaming sometimes hiccups. Re-run the script; it starts clean each time. If it keeps failing, `huggingface-cli login` raises your rate limits.
- **Disk full**: check `df -h /workspace`. One billion tokens is roughly 5 GB of text here, and Part 3 adds about 2 GB of token shards.
- **A rule removes almost everything**: you've probably changed a threshold. Defaults are in `quality_reason()`.

## Key takeaways

- Pretraining data is curated, not just collected. Filtering and dedup are core parts of model quality.
- Simple heuristic filters catch a surprising amount of junk. Classifier-based filters (like FineWeb-Edu's) go further.
- Deduplicate before you split, and split by hash, so validation scores stay honest.
- Always look at a few kept and removed documents yourself. Statistics hide surprises.

## What's next

Our corpus is text, but models read **tokens**. In **Part 3** we'll train our own tokenizer on this corpus and compare it with GPT-2's. You first met tokens in [Beginner's Guide to Inference, Part 2](../02-tokens-explained.md).

*Add your own filter rule, re-run, and tell us in the comments what it caught.*

## References

- Penedo et al., [The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale](https://arxiv.org/abs/2406.17557), 2024
- Raffel et al., [Exploring the Limits of Transfer Learning with a Unified Text-to-Text Transformer](https://arxiv.org/abs/1910.10683) (C4 cleaning rules), 2020
- Rae et al., [Scaling Language Models: Methods, Analysis & Insights from Training Gopher](https://arxiv.org/abs/2112.11446) (quality filters, Appendix A), 2021
- Lee et al., [Deduplicating Training Data Makes Language Models Better](https://arxiv.org/abs/2107.06499), 2022
