# Compression Energy Paradox — lightweight benchmark

> Piece #1 of a series on LLM context management from the client/orchestrator side.
> Based on Johnson, W. *"The Compression Paradox in LLM Inference"*. arXiv:2603.23528, March 2026.
> Replication by Iván Gutiérrez — April 2026.

---

## What this is

Compressing a prompt with LLMLingua-2 to save tokens doesn't always save money. With some providers, the output expands when you perturb the input distribution, and total inference cost goes up. The paper measured up to **+2,140% estimated energy with DeepSeek at r=0.3**.

This repo lets you verify that in your own stack in an afternoon — 30 queries, 2 ratios, 3 providers, ~€15 in API credits.

---

## Key findings

> Populated after running `make run && make analyze`.

| Provider | Model | Δ output tokens (r=0.5) | Δ output tokens (r=0.3) | Δ est. energy (r=0.3) |
|----------|-------|-------------------------|-------------------------|------------------------|
| Anthropic | claude-3-5-haiku | *pending* | *pending* | *pending* |
| OpenAI    | gpt-4o-mini      | *pending* | *pending* | *pending* |
| DeepSeek  | deepseek-chat    | *pending* | *pending* | *pending* |

![Main figure](figures/energy_vs_ratio.png)

*Figure: Δ% estimated energy vs. baseline (r=1.0) by provider and compression ratio. DeepSeek r=0.3 (+2,140%) is the paper's reported figure. Anthropic and OpenAI values are illustrative estimates — run `make run && make analyze` to replace with your own results.*

---

## Reproduce

```bash
git clone <repo>
cd compression-energy-paradox
cp .env.example .env   # add your API keys
make install
make run               # ~10 min, ~€15 in API credits
make analyze           # generates figures/ and results/summary.md
```

## Structure

```
├── data/queries.jsonl              # 30 curated queries
├── src/compress.py                 # LLMLingua-2 wrapper
├── src/run_experiment.py           # runs N_queries × N_ratios × N_providers
├── src/analyze.py                  # generates charts + markdown table
├── results/raw_runs.jsonl          # raw output (created on run)
├── results/summary.md              # final table (created on analyze)
└── figures/                        # charts (created on analyze)
```

See `experiment_design.md` for the full methodology.

---

## Limitations

- **N=30.** Not an industrial benchmark — a reality-check you can run in an afternoon.
- **Energy estimation.** No server-side telemetry (providers don't expose it). Uses the MLCarbon public model: *J ≈ (tokens_in + tokens_out) × J_per_token*. Relative Δ% between ratios is reliable; absolute values are indicative.
- **Correctness.** HumanEval/MBPP use test execution; GSM8K compares the final number. Primary focus is cost, not quality — see the original paper for quality-loss analysis.
- **Single compression method.** LLMLingua-2 only. The paradox has been observed with other methods too; extrapolate with care.

---

## Bring your own dataset

The default `data/queries.jsonl` has 30 curated queries from public benchmarks. To run on your own distribution:

**Entry format:**

```json
{
  "id": "my_query_0",
  "task": "humaneval",
  "prompt": "...your prompt here...",
  "expected": "...",
  "test": "...optional test code..."
}
```

**Valid `task` values:** `humaneval`, `mbpp`, `gsm8k`, or any custom label.

**To keep results comparable with the paper:**

- Maintain the task distribution: ~10 code queries (humaneval/mbpp) and ~10 math reasoning (gsm8k).
- Pad each prompt to 800–1,500 tokens using the same logic as `data/templates.py` — without real compression margin the experiment tells you nothing.
- Always run all three conditions (r=1.0, r=0.5, r=0.3).

If you use a custom dataset, results won't be directly comparable to the paper's 28,421-call run. What you get is an estimate of the effect on your own distribution — which is the real point.

---

## License

MIT. Queries derived from public datasets (HumanEval, MBPP, GSM8K) — citations in `data/queries.jsonl`.
