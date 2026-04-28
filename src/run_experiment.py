"""Ejecuta la rejilla (proveedor × ratio × query) y guarda resultados crudos.

Uso:
  python src/run_experiment.py            # ejecuta todo
  python src/run_experiment.py --dry      # estimación sin llamar APIs
  python src/run_experiment.py --providers openai,anthropic   # subset
  python src/run_experiment.py --ratios 1.0,0.5
  python src/run_experiment.py --resume   # continúa donde quedó (idempotente)

Salida: results/raw_runs.jsonl (una entrada por (provider, query, ratio)).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data import templates  # noqa: E402
from src import compress as cz  # noqa: E402
from src import providers as pv  # noqa: E402


RESULTS_DIR = ROOT / "results"
RAW_PATH = RESULTS_DIR / "raw_runs.jsonl"

DEFAULT_PROVIDERS = ["anthropic", "openai", "deepseek"]
DEFAULT_RATIOS = [1.0, 0.5, 0.3]


def load_queries() -> list[dict]:
    with (ROOT / "data" / "queries.jsonl").open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_existing_keys() -> set[tuple]:
    if not RAW_PATH.exists():
        return set()
    keys = set()
    with RAW_PATH.open() as f:
        for line in f:
            rec = json.loads(line)
            keys.add((rec["provider"], rec["query_id"], rec["ratio"]))
    return keys


def run_one(provider: str, query: dict, ratio: float) -> dict:
    full_prompt = templates.render(query)
    c = cz.compress(full_prompt, rate=ratio)
    api_prompt = c.text

    t0 = time.perf_counter()
    try:
        resp = pv.call(provider, api_prompt, max_tokens=1024, timeout=60)
        error = None
    except Exception as exc:  # noqa: BLE001
        return {
            "provider": provider,
            "query_id": query["id"],
            "task": query["task"],
            "ratio": ratio,
            "error": repr(exc),
            "wall_seconds": time.perf_counter() - t0,
        }

    return {
        "provider": provider,
        "query_id": query["id"],
        "task": query["task"],
        "ratio": ratio,
        "raw_tokens_est": c.raw_tokens_est,
        "sent_tokens_est": c.sent_tokens_est,
        "compression_seconds": c.compression_seconds,
        "compression_joules_est": c.compression_joules_est,
        "api_input_tokens": resp.input_tokens,
        "api_output_tokens": resp.output_tokens,
        "api_latency_seconds": resp.latency_seconds,
        "api_finish_reason": resp.finish_reason,
        "api_text": resp.text,
        "cost_usd": resp.cost_usd,
        "energy_joules_est": resp.energy_joules_est,
        "total_joules_est": resp.energy_joules_est + c.compression_joules_est,
        "total_seconds": resp.latency_seconds + c.compression_seconds,
        "error": None,
    }


def estimate_budget(queries: list[dict], providers: list[str], ratios: list[float]) -> None:
    n_calls = len(queries) * len(providers) * len(ratios)
    print(f"Dry run: {n_calls} llamadas totales ({len(providers)} proveedores × {len(ratios)} ratios × {len(queries)} queries).")
    rough_in = 1200  # tokens medios por prompt tras few-shot
    rough_out = 400  # tokens medios de respuesta
    total_usd = 0.0
    key_of = {
        "anthropic": "anthropic/claude-3-5-haiku",
        "openai": "openai/gpt-4o-mini",
        "deepseek": "deepseek/deepseek-chat",
    }
    for provider in providers:
        p = pv.PRICING[key_of[provider]]
        calls = len(queries) * len(ratios)
        per_provider = calls * (rough_in / 1000 * p["in"] + rough_out / 1000 * p["out"])
        total_usd += per_provider
        print(f"  {provider:10s} {calls:3d} calls · ~${per_provider:.3f}")
    print(f"Coste total estimado: ~${total_usd:.2f} USD.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--providers", default=",".join(DEFAULT_PROVIDERS))
    ap.add_argument("--ratios", default=",".join(str(r) for r in DEFAULT_RATIOS))
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    queries = load_queries()
    providers = [p.strip() for p in args.providers.split(",") if p.strip()]
    ratios = [float(r) for r in args.ratios.split(",") if r.strip()]

    if args.dry:
        estimate_budget(queries, providers, ratios)
        return

    RESULTS_DIR.mkdir(exist_ok=True)
    existing = load_existing_keys() if args.resume else set()
    if existing:
        print(f"Reanudando — {len(existing)} entradas ya presentes.")

    mode = "a" if (args.resume and RAW_PATH.exists()) else "w"
    with RAW_PATH.open(mode) as fout:
        total = len(queries) * len(providers) * len(ratios)
        n = 0
        t_start = time.perf_counter()
        for provider in providers:
            for q in queries:
                for r in ratios:
                    n += 1
                    key = (provider, q["id"], r)
                    if key in existing:
                        continue
                    print(f"[{n}/{total}] {provider:10s} {q['id']:14s} r={r:.2f} … ", end="", flush=True)
                    rec = run_one(provider, q, r)
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    if rec.get("error"):
                        print(f"ERROR {rec['error'][:60]}")
                    else:
                        print(
                            f"out={rec['api_output_tokens']:4d} "
                            f"lat={rec['api_latency_seconds']:.2f}s "
                            f"${rec['cost_usd']:.5f}"
                        )
        elapsed = time.perf_counter() - t_start
        print(f"\nCompletado en {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
