"""Run RAG pipeline configurations over eval/dataset.jsonl and save results."""

from __future__ import annotations
import os
from dotenv import load_dotenv

import argparse
import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.graph import run_agent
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
    if hasattr(get_reranker, "cache_clear"):
        get_reranker.cache_clear()


def apply_run_config(
    hybrid_enabled: bool | None,
    reranker_provider: str | None,
) -> None:
    if hybrid_enabled is not None and hasattr(settings, "hybrid_enabled"):
        setattr(settings, "hybrid_enabled", hybrid_enabled)
    if reranker_provider is not None and hasattr(settings, "reranker_provider"):
        setattr(settings, "reranker_provider", reranker_provider)
    reset_provider_caches()


def run_single_item(item: dict[str, Any], run_prefix: str) -> dict[str, Any]:
    """Execute one query against the RAG pipeline and capture outputs + latency."""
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

    result = run_agent(query=question, session_id=session_id)
    answer: str = result.get("answer", "")
    sources: list[dict[str, Any]] = result.get("sources") or []
    contexts: list[str] = [
        src["text"] for src in sources if isinstance(src, dict) and src.get("text")
    ]

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

    return {
        "id": sample_id,
        "language": language,
        "question": question,
        "answer": answer,
        "contexts": contexts,
        "ground_truth": ground_truth,
        "latency_ms": elapsed_ms,
    }


def run_benchmark(
    dataset_path: Path,
    run_name: str,
    hybrid_enabled: bool | None,
    reranker_provider: str | None,
) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    apply_run_config(hybrid_enabled=hybrid_enabled, reranker_provider=reranker_provider)

    items = load_jsonl(dataset_path)
    records = []
    for idx, item in enumerate(items, start=1):
        rec = run_single_item(item, run_prefix=run_name)
        records.append(rec)
        print(
            f"[{idx}/{len(items)}] id={rec['id']} "
            f"contexts={len(rec['contexts'])} latency={rec['latency_ms']} ms"
        )

    latencies = [r["latency_ms"] for r in records]
    avg_latency_ms = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    payload = {
        "run_name": run_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": str(dataset_path),
        "config": {
            "hybrid_enabled": getattr(settings, "hybrid_enabled", hybrid_enabled),
            "reranker_provider": getattr(settings, "reranker_provider", reranker_provider),
            "reranker_model": getattr(settings, "reranker_model", None),
        },
        "summary": {
            "num_samples": len(records),
            "avg_latency_ms": avg_latency_ms,
        },
        "results": records,
    }

    out_path = RESULTS_DIR / f"{run_name}.json"
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved benchmark output -> {out_path} ({len(records)} items, avg {avg_latency_ms} ms)")
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RAG benchmark over dataset.jsonl")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--run-name", type=str, default="baseline")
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
        default=None,
        help="Override reranker provider (e.g., oss, api, cohere)",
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
    )
