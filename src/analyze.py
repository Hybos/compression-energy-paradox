"""Lee results/raw_runs.jsonl y produce:
   - results/summary.md — tabla agregada por proveedor × ratio.
   - figures/energy_vs_ratio.png
   - figures/output_tokens_boxplot.png
   - figures/cost_delta_bar.png

Uso:
  python src/analyze.py
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw_runs.jsonl"
SUMMARY_MD = ROOT / "results" / "summary.md"
FIGS = ROOT / "figures"


def load_runs() -> list[dict]:
    rows = []
    with RAW.open() as f:
        for line in f:
            rec = json.loads(line)
            if not rec.get("error"):
                rows.append(rec)
    return rows


def agg(rows: list[dict], provider: str, ratio: float) -> dict:
    sub = [r for r in rows if r["provider"] == provider and r["ratio"] == ratio]
    if not sub:
        return {"n": 0}
    return {
        "n": len(sub),
        "avg_input": statistics.mean(r["api_input_tokens"] for r in sub),
        "avg_output": statistics.mean(r["api_output_tokens"] for r in sub),
        "avg_latency": statistics.mean(r["total_seconds"] for r in sub),
        "avg_cost": statistics.mean(r["cost_usd"] for r in sub),
        "avg_energy": statistics.mean(r["total_joules_est"] for r in sub),
        "median_output": statistics.median(r["api_output_tokens"] for r in sub),
    }


def pct_delta(new: float, baseline: float) -> str:
    if baseline == 0:
        return "n/a"
    d = (new - baseline) / baseline * 100
    sign = "+" if d >= 0 else ""
    return f"{sign}{d:.1f}%"


def make_summary(rows: list[dict]) -> str:
    providers = sorted({r["provider"] for r in rows})
    ratios = sorted({r["ratio"] for r in rows}, reverse=True)
    lines = ["# Summary — Compression Energy Paradox (réplica ligera)", ""]
    lines.append(f"- N proveedores: {len(providers)}")
    lines.append(f"- N ratios: {len(ratios)} ({', '.join(f'r={r}' for r in ratios)})")
    lines.append(f"- N queries por celda: {len(rows) // (len(providers) * len(ratios))}")
    lines.append("")
    lines.append("## Tabla principal — Δ respecto al baseline (r=1.0)")
    lines.append("")
    lines.append("| Proveedor | Métrica | r=1.0 (baseline) | r=0.5 | r=0.3 |")
    lines.append("|-----------|---------|------------------|-------|-------|")

    for p in providers:
        baseline = agg(rows, p, 1.0)
        if baseline.get("n", 0) == 0:
            continue
        for metric_key, metric_label in [
            ("avg_input", "input tokens"),
            ("avg_output", "output tokens"),
            ("avg_latency", "latencia (s)"),
            ("avg_cost", "coste (USD)"),
            ("avg_energy", "energía est. (J)"),
        ]:
            row = [f"**{p}**" if metric_key == "avg_input" else "", metric_label]
            row.append(f"{baseline[metric_key]:.3f}")
            for r in [0.5, 0.3]:
                cell = agg(rows, p, r)
                if cell.get("n", 0) == 0:
                    row.append("—")
                else:
                    v = cell[metric_key]
                    row.append(f"{v:.3f} ({pct_delta(v, baseline[metric_key])})")
            lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    lines.append("## Lectura rápida")
    lines.append("")
    lines.append("- **Donde la paradoja aparece:** cualquier celda con Δ% positivo en energía o coste al comprimir es evidencia directa de la paradoja.")
    lines.append("- **Expansión del output:** si los output tokens crecen con ratio agresivo, el proveedor está compensando con reasoning más largo.")
    lines.append("- **Interpretar con cuidado:** la estimación energética es orden-de-magnitud; la variación relativa entre ratios es la señal más fiable.")
    return "\n".join(lines)


def plot_energy_vs_ratio(rows: list[dict]) -> None:
    providers = sorted({r["provider"] for r in rows})
    ratios = sorted({r["ratio"] for r in rows}, reverse=True)
    plt.figure(figsize=(8, 5))
    for p in providers:
        ys = []
        xs = []
        for r in ratios:
            cell = agg(rows, p, r)
            if cell.get("n", 0) == 0:
                continue
            xs.append(r)
            ys.append(cell["avg_energy"])
        plt.plot(xs, ys, marker="o", label=p)
    plt.xlabel("Ratio de compresión (fracción conservada)")
    plt.ylabel("Energía total estimada (J) — media por query")
    plt.title("Paradoja energética por proveedor")
    plt.gca().invert_xaxis()
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    FIGS.mkdir(exist_ok=True)
    plt.savefig(FIGS / "energy_vs_ratio.png", dpi=150)
    plt.close()


def plot_output_boxplot(rows: list[dict]) -> None:
    providers = sorted({r["provider"] for r in rows})
    ratios = sorted({r["ratio"] for r in rows}, reverse=True)
    labels = []
    data = []
    for p in providers:
        for r in ratios:
            sub = [rec["api_output_tokens"] for rec in rows if rec["provider"] == p and rec["ratio"] == r]
            if sub:
                data.append(sub)
                labels.append(f"{p}\nr={r}")
    plt.figure(figsize=(10, 5))
    plt.boxplot(data, labels=labels, showmeans=True)
    plt.ylabel("Output tokens por query")
    plt.title("Distribución de output tokens — por proveedor × ratio")
    plt.xticks(rotation=0, fontsize=8)
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    FIGS.mkdir(exist_ok=True)
    plt.savefig(FIGS / "output_tokens_boxplot.png", dpi=150)
    plt.close()


def plot_cost_delta(rows: list[dict]) -> None:
    providers = sorted({r["provider"] for r in rows})
    ratios = [0.5, 0.3]
    x = range(len(providers))
    width = 0.35
    plt.figure(figsize=(8, 5))
    for i, r in enumerate(ratios):
        deltas = []
        for p in providers:
            base = agg(rows, p, 1.0).get("avg_cost", 0)
            cur = agg(rows, p, r).get("avg_cost", 0)
            deltas.append((cur - base) / base * 100 if base else 0)
        plt.bar([xi + (i - 0.5) * width for xi in x], deltas, width, label=f"r={r}")
    plt.xticks(list(x), providers)
    plt.ylabel("Δ coste (%) vs baseline")
    plt.axhline(0, color="black", linewidth=0.8)
    plt.title("Δ coste al comprimir el prompt")
    plt.legend()
    plt.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    FIGS.mkdir(exist_ok=True)
    plt.savefig(FIGS / "cost_delta_bar.png", dpi=150)
    plt.close()


def main():
    rows = load_runs()
    if not rows:
        print(f"No hay datos en {RAW}. Ejecuta `python src/run_experiment.py` primero.")
        return
    print(f"Cargadas {len(rows)} entradas.")
    SUMMARY_MD.write_text(make_summary(rows))
    plot_energy_vs_ratio(rows)
    plot_output_boxplot(rows)
    plot_cost_delta(rows)
    print(f"Escrito: {SUMMARY_MD.relative_to(ROOT)}")
    print(f"Figuras en: {FIGS.relative_to(ROOT)}/")


if __name__ == "__main__":
    main()
