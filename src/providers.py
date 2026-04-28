"""Cliente unificado para los tres proveedores: Anthropic, OpenAI, DeepSeek (via OpenRouter).

Cada adapter implementa `call(prompt: str, max_tokens: int, timeout: int) -> ProviderResponse`
con el mismo contrato. Precios, coeficientes energéticos y headers quedan hardcoded
con fecha abril 2026 — si vuelves a ejecutar este código en 2027, revisa `PRICING` y `ENERGY`.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Literal

# ---------------------------------------------------------------------------
# Pricing (USD per 1K tokens) — snapshot abril 2026
# ---------------------------------------------------------------------------
PRICING = {
    "anthropic/claude-3-5-haiku": {"in": 0.0008, "out": 0.004},
    "openai/gpt-4o-mini":         {"in": 0.00015, "out": 0.0006},
    "deepseek/deepseek-chat":     {"in": 0.00014, "out": 0.00028},
}

# ---------------------------------------------------------------------------
# Energy coefficients (J per token) — derivados de MLCarbon / ML CO2 Impact
# Nota: los absolutos son órdenes de magnitud. El Δ% entre ratios es la señal útil.
# ---------------------------------------------------------------------------
ENERGY = {
    "anthropic/claude-3-5-haiku": {"alpha_in": 0.3, "beta_out": 0.8},
    "openai/gpt-4o-mini":         {"alpha_in": 0.3, "beta_out": 0.8},
    "deepseek/deepseek-chat":     {"alpha_in": 0.2, "beta_out": 0.6},
}


@dataclass
class ProviderResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    finish_reason: str
    cost_usd: float
    energy_joules_est: float


def _cost(model_key: str, in_tok: int, out_tok: int) -> float:
    p = PRICING[model_key]
    return (in_tok / 1000.0) * p["in"] + (out_tok / 1000.0) * p["out"]


def _energy(model_key: str, in_tok: int, out_tok: int) -> float:
    e = ENERGY[model_key]
    return in_tok * e["alpha_in"] + out_tok * e["beta_out"]


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------
def call_anthropic(prompt: str, max_tokens: int = 1024, timeout: int = 60) -> ProviderResponse:
    try:
        import anthropic  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pip install anthropic") from exc

    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"], timeout=timeout)
    model_key = "anthropic/claude-3-5-haiku"
    t0 = time.perf_counter()
    resp = client.messages.create(
        model="claude-3-5-haiku-20241022",
        max_tokens=max_tokens,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    dt = time.perf_counter() - t0
    text = "".join(b.text for b in resp.content if b.type == "text")
    in_tok = resp.usage.input_tokens
    out_tok = resp.usage.output_tokens
    return ProviderResponse(
        text=text,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_seconds=dt,
        finish_reason=resp.stop_reason or "unknown",
        cost_usd=_cost(model_key, in_tok, out_tok),
        energy_joules_est=_energy(model_key, in_tok, out_tok),
    )


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------
def call_openai(prompt: str, max_tokens: int = 1024, timeout: int = 60) -> ProviderResponse:
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pip install openai") from exc

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"], timeout=timeout)
    model_key = "openai/gpt-4o-mini"
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        max_tokens=max_tokens,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    dt = time.perf_counter() - t0
    text = resp.choices[0].message.content or ""
    in_tok = resp.usage.prompt_tokens
    out_tok = resp.usage.completion_tokens
    return ProviderResponse(
        text=text,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_seconds=dt,
        finish_reason=resp.choices[0].finish_reason or "unknown",
        cost_usd=_cost(model_key, in_tok, out_tok),
        energy_joules_est=_energy(model_key, in_tok, out_tok),
    )


# ---------------------------------------------------------------------------
# DeepSeek (via OpenRouter, OpenAI-compatible endpoint)
# ---------------------------------------------------------------------------
def call_deepseek(prompt: str, max_tokens: int = 1024, timeout: int = 60) -> ProviderResponse:
    try:
        from openai import OpenAI  # type: ignore
    except ImportError as exc:
        raise RuntimeError("pip install openai") from exc

    client = OpenAI(
        api_key=os.environ["OPENROUTER_API_KEY"],
        base_url="https://openrouter.ai/api/v1",
        timeout=timeout,
    )
    model_key = "deepseek/deepseek-chat"
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model="deepseek/deepseek-chat",
        max_tokens=max_tokens,
        temperature=0.0,
        messages=[{"role": "user", "content": prompt}],
    )
    dt = time.perf_counter() - t0
    text = resp.choices[0].message.content or ""
    in_tok = resp.usage.prompt_tokens
    out_tok = resp.usage.completion_tokens
    return ProviderResponse(
        text=text,
        input_tokens=in_tok,
        output_tokens=out_tok,
        latency_seconds=dt,
        finish_reason=resp.choices[0].finish_reason or "unknown",
        cost_usd=_cost(model_key, in_tok, out_tok),
        energy_joules_est=_energy(model_key, in_tok, out_tok),
    )


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------
ProviderName = Literal["anthropic", "openai", "deepseek"]

DISPATCH = {
    "anthropic": call_anthropic,
    "openai": call_openai,
    "deepseek": call_deepseek,
}


def call(provider: ProviderName, prompt: str, **kwargs) -> ProviderResponse:
    return DISPATCH[provider](prompt, **kwargs)
