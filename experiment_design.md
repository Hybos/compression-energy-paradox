# Experimental Design — Compression Energy Paradox (lightweight replication)

> **Objective:** minimally and accessibly replicate the main finding of arXiv:2603.23528 (prompt compression can increase total inference cost) across 3 providers, 2 compression ratios, and 30 queries, with a budget of ~€15 and ~10 minutes of execution.
> **Explicit scope:** this is **not** an industrial benchmark. It is a *reality-check* reproducible in an afternoon.

---

## 1. Hypothesis

**H0:** compressing the input prompt with LLMLingua-2 reduces total inference cost (tokens + latency + energy) approximately linearly with the compression ratio.

**H1 (paradox):** there exists at least one provider where compression increases the number of output tokens and/or latency, cancelling or reversing the savings.

---

## 2. Variables

### 2.1 Treatment variable

- **LLMLingua-2 compression ratio** · `r ∈ {1.0 (baseline), 0.5, 0.3}`.
  - `r=1.0` — no compression (original prompt).
  - `r=0.5` — retain 50% of tokens.
  - `r=0.3` — retain 30% of tokens (aggressive; the paper reports +2,140% here).

### 2.2 Blocking variables

- **Provider × model:**
  - Anthropic — `claude-3-5-haiku-20241022`
  - OpenAI — `gpt-4o-mini`
  - DeepSeek (via OpenRouter) — `deepseek/deepseek-chat`
- **Task:** HumanEval (Python code), MBPP (Python code), GSM8K (math reasoning).

Provider and task are **blocking variables**: the full grid is executed to isolate the effect of ratio.

### 2.3 Response variables

For each execution:

- `input_tokens_raw` (original)
- `input_tokens_sent` (post-compression)
- `output_tokens`
- `latency_seconds` (end-to-end, including compression compute when applicable)
- `cost_usd` (calculated with public prices, April 2026)
- `energy_joules_est` (estimate with MLCarbon coefficients)
- `pass` (boolean — tests for HumanEval/MBPP; numeric comparison for GSM8K)

### 2.4 Controlled variables

- `temperature = 0.0` — reproducible determinism.
- `max_tokens = 1024` — sufficient for studied tasks; cuts pathological infinite expansions.
- `timeout = 60s` per request.
- Three retries with exponential backoff for transient failures.

---

## 3. Dataset — 30 queries

Curated selection to maximise variety while keeping costs low.

| Task | N | Source | Criterion |
|------|---|--------|-----------|
| HumanEval | 10 | [`openai/human-eval`](https://github.com/openai/human-eval) | Problems with `prompt` ≥ 400 characters (leaving real compression margin). IDs: 0, 10, 32, 55, 92, 100, 107, 118, 137, 148. |
| MBPP      | 10 | [`google-research/google-research/mbpp`](https://github.com/google-research/google-research/tree/master/mbpp) | First 10 with description ≥ 60 tokens. IDs: 2, 3, 4, 6, 7, 8, 9, 11, 12, 14. |
| GSM8K     | 10 | [`openai/grade-school-math`](https://github.com/openai/grade-school-math) | Problems from the `test` split with statement ≥ 50 tokens. IDs: 1, 4, 5, 7, 8, 10, 11, 13, 14, 16. |

Total: 30 queries × 3 ratios × 3 providers = **270 calls**.

The file `data/queries.jsonl` (one entry per line) contains:

```json
{
  "id": "humaneval_0",
  "task": "humaneval",
  "prompt": "…long prompt with added redundant context…",
  "expected": "…",
  "test": "…optional test code for humaneval/mbpp…"
}
```

### 3.1 Context augmentation

The original paper uses benchmark prompts as-is. To give compression real margin, each prompt is wrapped with **reproducible padding context**: a standard instructional introduction + 2-3 few-shot examples from the same benchmark. This brings the original prompt (~100–300 tokens) up to ~800–1,500 tokens, and compression at r=0.3 leaves 240–450 tokens (comparable to the paper's baseline).

The wrapping is done **identically and deterministically** for all queries, so it cancels in differential analysis.

---

## 4. Energy estimation

To avoid dependence on proprietary telemetry (not exposed by providers), an aggregate model based on public literature is used:

- `E_inference ≈ α × input_tokens + β × output_tokens`

Coefficients per model (derived from [MLCarbon](https://github.com/SotaroKaneda/MLCarbon) and [ML CO2 Impact](https://mlco2.github.io/impact/) for comparable models in Q1 2026):

| Model | α (J/input token) | β (J/output token) |
|-------|-------------------|--------------------|
| claude-3-5-haiku | 0.3 | 0.8 |
| gpt-4o-mini | 0.3 | 0.8 |
| deepseek-chat | 0.2 | 0.6 |

*Honesty note:* absolute values are orders of magnitude, not measurements. The **relative metric between ratios** (Δ%) is what we interpret; that is reliable since it uses the same α and β per provider.

For **local compression cost** (running LLMLingua-2 on the client's GPU/CPU): `~0.05 J/token compressed` estimated on consumer-grade GPU. Imputed to the total.

---

## 5. Execution protocol

1. For each `(provider, task, query_id)`:
   - Run **baseline** (r=1.0) — save to `raw_runs.jsonl`.
   - Run **r=0.5** — compress prompt → send → save.
   - Run **r=0.3** — compress prompt → send → save.
2. After completing the 270 calls, `analyze.py` consumes `raw_runs.jsonl` and produces:
   - `results/summary.md` — aggregated table by provider × ratio.
   - `figures/energy_vs_ratio.png` — main figure.
   - `figures/output_tokens_boxplot.png` — expansion distribution.
   - `figures/cost_delta_bar.png` — USD cost delta.

---

## 6. Statistical analysis

Given N=10 per (provider, ratio, task), power is limited. Report:

- Mean and standard deviation per group.
- Δ% vs baseline for each ratio.
- Bootstrap 95th percentile CI on the difference of means.
- Explicit identification of outliers (cases with expansion >5×).

Avoid claiming global statistical significance; "observed in X of 10 cases" with CI is appropriate.

---

## 7. Reproducibility

- `pip freeze > requirements-lock.txt` at the end of each public run.
- Fixed seed for few-shot example selection.
- LLMLingua-2 version pinned in requirements.txt.
- All providers use `temperature=0.0`; they may still have internal non-determinism — reported as uncertainty.

---

## 8. Risks and controls

| Risk | Control |
|------|---------|
| Mid-experiment price changes | Run in a continuous session; prices hardcoded with date. |
| Rate limits | `asyncio` with concurrency semaphore = 3 and exponential backoff. |
| Truncated responses (pathological infinite output) | `max_tokens=1024` cuts it; `finish_reason` reported in raw output. |
| LLMLingua-2 failing on short prompts | Pre-check: only compress if `raw_tokens > 300`. |
| Cost exceeds budget | Dry-run (`--dry` flag) prints prior estimate. |

---

## 9. Ethical closure

- No private data is used; only public benchmarks.
- Findings will be presented neutrally, without singling out any specific provider; the objective is to educate builders, not to damage brands.
- If a provider changes its behaviour between execution and publication, the README will be updated with date.
