from __future__ import annotations

import argparse
import json
import re
from datetime import UTC, datetime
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

_FOOTER_PATTERN = re.compile(
    r"\n+\s*(?:"
    r"Real\s+source|Filename|Source(?:s)?|Manba(?:lar)?|"
    r"Fayl(?: va sahifa| nomi)?|Foydalanilgan manbalar?"
    r"|Использованные источники|Источник|Файл(?: и страницы| и страница)?"
    r")\s*:.*$",
    flags=re.IGNORECASE | re.DOTALL,
)
_TRAILING_SOURCE_LINE = re.compile(
    r"^[\s\-\*\(\[_]*(?:"
    r"[\w.\-]+\.(?:pdf|docx|txt|md)\b"
    r"|\d+[\s\-]*sahifa\b"
    r"|page(?:s)?\s*:?\s*\d+"
    r"|стр\.?\s*\d+\b"
    r"|страниц[аы]\s*:?\s*\d+"
    r").*$",
    flags=re.IGNORECASE,
)
_SPURIOUS_NOT_FOUND = re.compile(
    r"(?:\s*\n+\s*|\s+)(?:Not found\.?|Boshqa ma'lumotlar topilmadi\.?|"
    r"Не найдено\.?|Not covered:.*)\s*$",
    flags=re.IGNORECASE,
)
_CITATION_TAG_PATTERN = re.compile(r"\s*\[C\d+(?:\s*,\s*C\d+)*\]")


def _clean_answer_for_eval(answer: str) -> str:
    """Removes inline [C1] tags, spurious Not found tails, and trailing file/page footers."""
    cleaned = _FOOTER_PATTERN.sub("", answer or "")
    cleaned = _CITATION_TAG_PATTERN.sub("", cleaned)

    lines = [line.rstrip() for line in cleaned.strip().splitlines() if line.strip()]
    while lines and _TRAILING_SOURCE_LINE.match(lines[-1]):
        lines.pop()

    cleaned = "\n".join(lines).strip()
    cleaned = _SPURIOUS_NOT_FOUND.sub("", cleaned).strip()
    cleaned = _SPURIOUS_NOT_FOUND.sub("", cleaned).strip()
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def build_hf_dataset(records: list[dict[str, Any]]) -> Dataset:
    return Dataset.from_dict(
        {
            "question": [r["question"] for r in records],
            "answer": [_clean_answer_for_eval(r["answer"]) for r in records],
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
    df["language"] = [r.get("language", "unknown") for r in records]

    metric_cols = [
        col
        for col in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
        if col in df.columns
    ]

    summary_scores: dict[str, float | None] = {}
    for col in metric_cols:
        mean_val = df[col].mean(skipna=True)
        summary_scores[col] = None if mean_val != mean_val else round(float(mean_val), 4)

    scores_by_language: dict[str, dict[str, float | None]] = {}
    for lang, group in df.groupby("language"):
        lang_scores: dict[str, float | None] = {}
        for col in metric_cols:
            mean_val = group[col].mean(skipna=True)
            lang_scores[col] = None if mean_val != mean_val else round(float(mean_val), 4)
        scores_by_language[str(lang)] = lang_scores

    per_sample_scores = df.to_dict(orient="records")

    report = {
        "run_name": run_name,
        "source_benchmark": str(input_path),
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "judge": {
            "llm_model": judge_model,
            "embedding_model": embedding_model,
        },
        "summary_scores": summary_scores,
        "scores_by_language": scores_by_language,
        "benchmark_summary": raw.get("summary", {}),
        "per_sample": per_sample_scores,
    }

    out_path = RESULTS_DIR / f"{run_name}_ragas.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved RAGAS report -> {out_path}")
    print("Summary scores:", json.dumps(summary_scores, indent=2))
    print("Scores by language:", json.dumps(scores_by_language, indent=2))
    return out_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate saved benchmark results with RAGAS")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Path to benchmark JSON file in eval/results/",
    )
    parser.add_argument("--judge-model", type=str, default="gpt-4.1")
    parser.add_argument("--embedding-model", type=str, default="text-embedding-3-large")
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
