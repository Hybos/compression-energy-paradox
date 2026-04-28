"""Wrapper sobre LLMLingua-2.

Expone `compress(text: str, rate: float) -> CompressionResult` con coste/latencia
del paso de compresión para poder imputarlo al total.

Si `rate == 1.0`, devuelve el texto tal cual (baseline).
Si `rate < 1.0`, usa LLMLingua-2. La primera invocación descarga y carga el modelo
(xlm-roberta-large por defecto); las siguientes reusan la instancia.

El modelo corre en CPU por defecto para reproducibilidad; pasar `device='cuda'`
para acelerar si hay GPU disponible.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class CompressionResult:
    text: str
    raw_tokens_est: int  # estimación por heurística whitespace
    sent_tokens_est: int
    compression_seconds: float
    compression_joules_est: float


# Heurística simple — tokenizer-free. Suficiente para comparar ratios,
# no para precisión contra el tokenizer del proveedor (esa medición viene en la respuesta API).
def _approx_tokens(text: str) -> int:
    # Regla pulgar: 1 token ≈ 0.75 palabras en inglés; 1 palabra ≈ 1.33 tokens.
    return max(1, int(len(text.split()) * 1.33))


# Estimación energética del paso de compresión local.
# Coeficiente conservador consumer-grade GPU (~0.05 J/token procesado).
COMPRESSION_J_PER_TOKEN = 0.05


class _LazyLLMLingua:
    """Carga perezosa del PromptCompressor de LLMLingua-2."""

    _instance = None

    @classmethod
    def get(cls, device: str = "cpu"):
        if cls._instance is None:
            try:
                from llmlingua import PromptCompressor  # type: ignore
            except ImportError as exc:
                raise RuntimeError(
                    "LLMLingua no está instalado. Ejecuta `pip install llmlingua`."
                ) from exc
            cls._instance = PromptCompressor(
                model_name="microsoft/llmlingua-2-xlm-roberta-large-meetingbank",
                use_llmlingua2=True,
                device_map=device,
            )
        return cls._instance


def compress(
    text: str,
    rate: float,
    device: str = "cpu",
    min_tokens_to_compress: int = 300,
) -> CompressionResult:
    """Comprime `text` al ratio `rate` (fracción de tokens a conservar).

    rate=1.0 → pasa tal cual (baseline, sin coste de compresión).
    rate<1.0 → LLMLingua-2.
    Si el texto tiene < min_tokens_to_compress tokens, tampoco comprime (evita
    degradación patológica documentada con prompts muy cortos).
    """
    raw_est = _approx_tokens(text)

    if rate >= 0.999 or raw_est < min_tokens_to_compress:
        return CompressionResult(
            text=text,
            raw_tokens_est=raw_est,
            sent_tokens_est=raw_est,
            compression_seconds=0.0,
            compression_joules_est=0.0,
        )

    compressor = _LazyLLMLingua.get(device=device)
    t0 = time.perf_counter()
    out = compressor.compress_prompt(
        text,
        rate=rate,
        force_tokens=["\n", "?", "."],
    )
    dt = time.perf_counter() - t0

    compressed_text = out["compressed_prompt"]
    sent_est = _approx_tokens(compressed_text)
    return CompressionResult(
        text=compressed_text,
        raw_tokens_est=raw_est,
        sent_tokens_est=sent_est,
        compression_seconds=dt,
        compression_joules_est=raw_est * COMPRESSION_J_PER_TOKEN,
    )
