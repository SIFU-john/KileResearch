# Where Pretraining Data Comes From (and Why Most of the Web Gets Thrown Away)

*Kile Research · Build a Model: From Pretraining to RL · Part 2 · ~8 min read*

> **Test rig:** every number below comes from our run on 1× NVIDIA H100 80GB HBM3 (SXM) on RunPod, torch 2.8.0 + CUDA 12.8, transformers 4.57.6, on 7 December 2026. Raw logs and metrics: [`results/model-dev/part02/`](../../results/model-dev/part02/).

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
- About 10 minutes (ours took 10.2) of mostly network time, and about 10 GB free on `/workspace`

### Step 1: Build the corpus

```bash
cd /workspace/KileResearch/labs/model-dev
bash part02/run.sh
```

The script collects about 15% more text than the token budget needs, because not every token is used for training.

✅ **You should see** progress lines such as `seen 100,000 docs, kept 99,863, 0.47 GB text` (our first line) every 100k documents.

### Step 2: Check the output files

```bash
ls -lh /workspace/data/text | head
```

✅ **You should see** several `train_NNN.jsonl` shards of 50,000 documents each, and one `val.jsonl`.

### Step 3: Read the stats

Open `results/model-dev/part02/metrics.json` and the chart `removed_by_rule.png`.

✅ **You should see** how many documents were seen, kept and removed by each rule, the median document length and the top 10 web domains.

## Expected results

Our run on NVIDIA H100 80GB HBM3 (the GPU sits idle here; this part is CPU and network work):

| | Value |
|---|---|
| Documents seen | 1,205,393 |
| Documents kept | 1,198,615 (99.4% of seen) |
| Removed, by rule | too long 1,052, low alpha ratio 305, duplicate 5,390, odd word length 17, repeated lines 11, too short 3 |
| Text kept | 5,520,002,035 characters |
| Median document | 2,933 characters (10th–90th percentile: 970–8,903) |
| Validation documents | 6,015 |
| Estimated GPT-2 tokens | 1,203,685,143 (at 4.586 characters per token) |

![Bar chart of how many documents each quality filter removed](../../results/model-dev/part02/removed_by_rule.png)

Top domains: en.wikipedia.org (7,980), reference.com (3,201), britannica.com (2,494), enotes.com (2,451), teacherspayteachers.com (2,326), slideplayer.com (1,824), phys.org (1,698), redorbit.com (1,506), eurekalert.org (1,505), sciencedaily.com (1,439)

**What it means.** As expected, FineWeb-Edu is already clean: our filters kept 99.4% of the documents we streamed. The biggest removal wasn't junk at all, it was **duplicates**, 5,390 of them, roughly one in every 220 pages. Next came 1,052 documents over 100,000 characters, mostly long reference dumps, and 305 pages that were mostly numbers or symbols. Only 3 pages were too short, because FineWeb's own pipeline had already removed short pages. The top domains, Wikipedia, reference.com and Britannica, show the "educational" classifier at work. An interesting example to look at is `example_kept_doc` in `metrics.json`, a real page the model will learn from.

**Time and cost:** 10.2 min of run time on the H100, about $0.75 at our pod's $4.40 per GPU-hour (script time only; pod start-up and idle time add to this).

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
