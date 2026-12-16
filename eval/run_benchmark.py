"""Run RAG pipeline configurations over eval/dataset.jsonl and save results."""

from __future__ import annotations

import argparse
import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langchain_community.callbacks import get_openai_callback

from agent.graph import run_agent
from agent.llm import get_base_llm, get_llm
from app.config import settings
from rag.reranker import get_reranker

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = EVAL_DIR / "dataset.jsonl"
RESULTS_DIR = EVAL_DIR / "results"

load_dotenv()

if getattr(settings, "openai_api_key", None) and not os.environ.get("OPENAI_API_KEY"):
    os.environ["OPENAI_API_KEY"] = settings.openai_api_key


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_no} of {path}") from exc
    return rows


def reset_provider_caches() -> None:
    """Clear LRU caches so config switches take effect in-process."""
    for cached_fn in (get_reranker, get_base_llm, get_llm):
        if hasattr(cached_fn, "cache_clear"):
            cached_fn.cache_clear()


def _resolve_active_model_label() -> str | None:
    backend = str(getattr(settings, "model_backend", "api")).lower()
    if backend == "qwen":
        return getattr(settings, "qwen_model", None)
    if backend == "oss":
        return getattr(settings, "oss_model", None)
    return getattr(settings, "api_model", None)


def apply_run_config(
    hybrid_enabled: bool | None,
    reranker_provider: str | None,
    model_backend: str | None = None,
    model_name: str | None = None,
) -> None:
    if hybrid_enabled is not None and hasattr(settings, "hybrid_enabled"):
        settings.hybrid_enabled = hybrid_enabled
    if reranker_provider is not None and hasattr(settings, "reranker_provider"):
        settings.reranker_provider = reranker_provider.lower()
    if model_backend is not None and hasattr(settings, "model_backend"):
        settings.model_backend = model_backend.lower()

    if model_name is not None:
        backend = str(getattr(settings, "model_backend", "api")).lower()
        if backend == "qwen":
            settings.qwen_model = model_name
            settings.qwen_better_model = model_name
        elif backend == "oss":
            settings.oss_model = model_name
        else:
            settings.api_model = model_name
            settings.better_model = model_name

    reset_provider_caches()


def _extract_usage_from_result(result: dict[str, Any]) -> tuple[int, int]:
    """Fallback extractor if run_agent returns usage_metadata on messages or result['usage']."""
    usage = result.get("usage")
    if isinstance(usage, dict):
        in_tok = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        if in_tok or out_tok:
            return in_tok, out_tok

    in_total = 0
    out_total = 0
    for msg in result.get("messages") or []:
        meta = getattr(msg, "usage_metadata", None)
        if isinstance(meta, dict):
            in_total += int(meta.get("input_tokens") or 0)
            out_total += int(meta.get("output_tokens") or 0)
    return in_total, out_total


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def run_single_item(
    item: dict[str, Any],
    run_prefix: str,
    input_cost_per_1m: float = 0.0,
    output_cost_per_1m: float = 0.0,
) -> dict[str, Any]:
    """Execute one query against the RAG pipeline and capture outputs, latency, and token cost."""
    question: str = item["question"]
    ground_truth: str = (
        item.get("ground_truth_answer")
        or item.get("ground_truth")
        or ""
    )
    language: str = item.get("language", "unknown")
    sample_id: str = str(item.get("id", ""))
    session_id = f"eval-{run_prefix}-{sample_id}-{uuid.uuid4().hex[:8]}"

    t0 = time.perf_counter()
    with get_openai_callback() as cb:
        result = run_agent(query=question, session_id=session_id)

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
    elapsed_s = max(elapsed_ms / 1000.0, 1e-6)

    answer: str = result.get("answer", "")
    sources: list[dict[str, Any]] = result.get("sources") or []
    contexts: list[str] = [
        src["text"] for src in sources if isinstance(src, dict) and src.get("text")
    ]

    input_tokens = int(cb.prompt_tokens or 0)
    output_tokens = int(cb.completion_tokens or 0)
    if input_tokens == 0 and output_tokens == 0:
        input_tokens, output_tokens = _extract_usage_from_result(result)

    total_tokens = input_tokens + output_tokens
    tokens_per_sec = round(output_tokens / elapsed_s, 1) if output_tokens > 0 else None

    if input_cost_per_1m > 0 or output_cost_per_1m > 0:
        cost_usd = round(
            (input_tokens / 1_000_000.0) * input_cost_per_1m
            + (output_tokens / 1_000_000.0) * output_cost_per_1m,
            6,
        )
    elif cb.total_cost and cb.total_cost > 0:
        cost_usd = round(float(cb.total_cost), 6)
    else:
        cost_usd = 0.0

    return {
        "id": sample_id,
        "language": language,
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth,
        "latency_ms": elapsed_ms,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "output_tokens_per_sec": tokens_per_sec,
        "cost_usd": cost_usd,
    }


def run_benchmark(
    dataset_path: Path,
    run_name: str,
    hybrid_enabled: bool | None,
    reranker_provider: str | None,
    model_backend: str | None = None,
    model_name: str | None = None,
    input_cost_per_1m: float = 0.0,
    output_cost_per_1m: float = 0.0,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_run_config(
        hybrid_enabled=hybrid_enabled,
        reranker_provider=reranker_provider,
        model_backend=model_backend,
        model_name=model_name,
    )

    items = load_jsonl(dataset_path)
    records = []
    for idx, item in enumerate(items, start=1):
        rec = run_single_item(
            item,
            run_prefix=run_name,
            input_cost_per_1m=input_cost_per_1m,
            output_cost_per_1m=output_cost_per_1m,
        )
        records.append(rec)
        print(
            f"[{idx}/{len(items)}] id={rec['id']} "
            f"contexts={len(rec['contexts'])} latency={rec['latency_ms']} ms "
            f"tokens={rec['input_tokens']}+{rec['output_tokens']} cost=${rec['cost_usd']:.6f}"
        )

    latencies = [r["latency_ms"] for r in records]
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0
    p95_latency_ms = _percentile(latencies, 95)
    total_input_tokens = sum(r["input_tokens"] for r in records)
    total_output_tokens = sum(r["output_tokens"] for r in records)
    total_cost_usd = round(sum(r["cost_usd"] for r in records), 6)
    avg_cost_usd = round(total_cost_usd / len(records), 6) if records else 0.0

    payload = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "dataset": str(dataset_path),
        "config": {
            "model_backend": getattr(settings, "model_backend", model_backend),
            "model_name": _resolve_active_model_label(),
            "hybrid_enabled": getattr(settings, "hybrid_enabled", hybrid_enabled),
            "reranker_provider": getattr(settings, "reranker_provider", reranker_provider),
            "reranker_model": getattr(settings, "reranker_model", None),
            "input_cost_per_1m": input_cost_per_1m,
            "output_cost_per_1m": output_cost_per_1m,
        },
        "summary": {
            "num_samples": len(records),
            "avg_latency_ms": avg_latency_ms,
            "p95_latency_ms": p95_latency_ms,
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "total_cost_usd": total_cost_usd,
            "avg_cost_per_query_usd": avg_cost_usd,
        },
        "results": records,
    }

    out_path = RESULTS_DIR / f"{run_name}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"Saved benchmark output -> {out_path} "
        f"({len(records)} items, avg {avg_latency_ms} ms, p95 {p95_latency_ms} ms, "
        f"total ${total_cost_usd:.6f})"
    )
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG benchmark over dataset.jsonl")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-name", type=str, default="baseline")
    parser.add_argument(
        "--model-backend",
        type=str,
        choices=["api", "qwen", "oss"],
        default=None,
        help="Override model_backend ('api', 'qwen', or 'oss')",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model name for the active model_backend",
    )
    parser.add_argument(
        "--hybrid",
        type=str,
        choices=["true", "false"],
        default=None,
        help="Override hybrid search setting if present on settings",
    )
    parser.add_argument(
        "--reranker-provider",
        type=str,
        choices=["api", "oss", "cohere"],
        default=None,
        help="Override reranker provider (e.g., oss, api, cohere)",
    )
    parser.add_argument(
        "--input-cost-per-1m",
        type=float,
        default=0.0,
        help="Input token price in USD per 1M tokens (0.0 for free/self-hosted)",
    )
    parser.add_argument(
        "--output-cost-per-1m",
        type=float,
        default=0.0,
        help="Output token price in USD per 1M tokens (0.0 for free/self-hosted)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    hybrid_flag = None if args.hybrid is None else (args.hybrid == "true")
    run_benchmark(
        dataset_path=args.dataset,
        run_name=args.run_name,
        hybrid_enabled=hybrid_flag,
        reranker_provider=args.reranker_provider,
        model_backend=args.model_backend,
        model_name=args.model,
        input_cost_per_1m=args.input_cost_per_1m,
        output_cost_per_1m=args.output_cost_per_1m,
    )