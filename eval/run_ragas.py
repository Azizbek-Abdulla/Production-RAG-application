"""Score a benchmark output file in eval/results/ using RAGAS metrics."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from ragas import evaluate
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from app.config import settings

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_DIR = EVAL_DIR / "results"


def build_hf_dataset(records: list[dict[str, Any]]) -> Dataset:
    return Dataset.from_dict(
        {
            "question": [r["question"] for r in records],
            "answer": [r["answer"] for r in records],
            "contexts": [r["contexts"] for r in records],
            "ground_truth": [r.get("ground_truth", "") for r in records],
        }
    )


def score_benchmark_file(
    input_path: Path,
    judge_model: str,
    embedding_model: str,
    max_workers: int = 4,
    timeout: int = 120,
) -> Path:
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = raw["results"]
    run_name: str = raw.get("run_name", input_path.stem)

    api_key = getattr(settings, "openai_api_key", None)
    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(model=judge_model, temperature=0, api_key=api_key)
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(model=embedding_model, api_key=api_key)
    )

    hf_dataset = build_hf_dataset(records)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]

    ragas_result = evaluate(
        dataset=hf_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=RunConfig(max_workers=max_workers, timeout=timeout),
        raise_exceptions=False,
    )

    df = ragas_result.to_pandas()
    metric_cols = [
        col for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        if col in df.columns
    ]

    summary_scores: dict[str, float | None] = {}
    for col in metric_cols:
        mean_val = df[col].mean(skipna=True)
        summary_scores[col] = None if mean_val != mean_val else round(float(mean_val), 4)

    per_sample_scores = df.to_dict(orient="records")

    report = {
        "run_name": run_name,
        "source_benchmark": str(input_path),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "judge": {
            "llm_model": judge_model,
            "embedding_model": embedding_model,
        },
        "summary_scores": summary_scores,
        "benchmark_summary": raw.get("summary", {}),
        "per_sample": per_sample_scores,
    }

    out_path = RESULTS_DIR / f"{run_name}_ragas.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved RAGAS report -> {out_path}")
    print("Summary scores:", json.dumps(summary_scores, indent=2))
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved benchmark results with RAGAS")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to benchmark JSON file in eval/results/",
    )
    parser.add_argument("--judge-model", type=str, default="gpt-4o-mini")
    parser.add_argument("--embedding-model", type=str, default="text-embedding-3-small")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=120)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    score_benchmark_file(
        input_path=args.input,
        judge_model=args.judge_model,
        embedding_model=args.embedding_model,
        max_workers=args.max_workers,
        timeout=args.timeout,
    )