"""Evaluation harness.

Runs the RAG pipeline over a golden Q/A set and reports two tiers of metrics:

  * Validated on the keyless `fake` path (no API key needed):
      - context_recall@k : did we retrieve at least one expected source?
      - recall@1         : was the very top result an expected source?
      - MRR              : mean reciprocal rank of the first expected source
      - avg cost / latency per query
  * Need real *semantic* embeddings (EMBEDDING_PROVIDER=openai or hf):
      - refusal_accuracy  : out-of-scope questions correctly refused
        (keyword-hashing fake embeddings cannot judge semantic relevance, so
         this number is only meaningful with real semantic embeddings)
  * Need a real LLM judge (LLM_PROVIDER=openai; Ragas calls OpenAI):
      - Ragas: faithfulness, answer_relevancy, context_precision, context_recall
  * Follow-up questions (eval/golden_multiturn.jsonl): the same rank metrics,
    scored WITH and WITHOUT the chat history -- an A/B of the conversational
    rewrite. On the keyless path the rewrite is the deterministic heuristic; with
    LLM_PROVIDER=openai/hf it is a real LLM rewrite.

Results are written to eval/results/ as JSON + a Markdown table for the README.

Usage:
  python -m eval.run_eval                      # single run (+ Ragas if available)
  python -m eval.run_eval --no-ragas           # retrieval metrics only
  python -m eval.run_eval --min-recall 0.8     # fail (exit 1) if recall drops -> CI gate
  python -m eval.run_eval --compare            # A/B benchmark: vector vs hybrid retrieval
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

# Allow running as `python -m eval.run_eval` from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.rag.config import get_settings  # noqa: E402
from src.rag.ingest import ingest  # noqa: E402
from src.rag.pipeline import RAGPipeline  # noqa: E402

GOLDEN = Path(__file__).parent / "golden_set.jsonl"      # the labelled question set
GOLDEN_MULTITURN = Path(__file__).parent / "golden_multiturn.jsonl"  # follow-ups + history
# Single source of truth with the API's /eval-results reader (repo-anchored by
# default; both honour EVAL_RESULTS_DIR).
RESULTS_DIR = Path(get_settings().eval_results_dir)      # where reports are written
REFUSAL_MARKER = "don't have enough information"          # substring that marks a refusal
# Eval queries write their traces here (gitignored), not to the app's trace
# file, so /metrics keeps reflecting real user traffic only.
EVAL_TRACE_DIR = Path(__file__).parent / "traces"


def load_golden(path: Path = GOLDEN) -> list[dict]:
    """Load a golden Q/A set (one JSON object per non-empty line); [] if absent."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def _ordered_sources(ans) -> list[str]:
    """Retrieved sources in rank order, de-duplicated (first occurrence wins)."""
    seen: list[str] = []
    for c in ans.citations:
        if c.source not in seen:
            seen.append(c.source)
    return seen


def retrieval_metrics(rows: list[dict], pipeline: RAGPipeline) -> tuple[dict, list[dict]]:
    """Score the pipeline over the golden set.

    For answerable questions computes context_recall@k, recall@1 and MRR (based on
    the rank of the first expected source among the retrieved ones). For
    out-of-scope questions (no expected sources) checks whether the answer refused.
    Returns (aggregate_metrics, per_question_detail).
    """
    answerable_total = 0
    answerable_hits = 0    # at least one expected source retrieved
    top1_hits = 0          # the very top source was expected
    rr_sum = 0.0           # running sum of reciprocal ranks (for MRR)
    refusal_total = 0
    refusal_correct = 0
    per_q = []

    for r in rows:
        ans = pipeline.answer(r["question"])
        ordered = _ordered_sources(ans)
        expected = set(r.get("expected_sources", []))
        is_refusal_q = len(expected) == 0
        refused = REFUSAL_MARKER in ans.answer.lower()

        # Rank (0-based) of the first retrieved source that is expected, else None.
        rank = next((i for i, s in enumerate(ordered) if s in expected), None)

        if is_refusal_q:
            refusal_total += 1
            refusal_correct += int(refused)
            hit = refused
        else:
            answerable_total += 1
            answerable_hits += int(rank is not None)
            top1_hits += int(rank == 0)
            rr_sum += (1.0 / (rank + 1)) if rank is not None else 0.0
            hit = rank is not None

        per_q.append(
            {
                "question": r["question"],
                "answer": ans.answer,
                "ground_truth": r.get("ground_truth", ""),
                "expected_sources": sorted(expected),
                "retrieved_sources": ordered,
                "refusal_question": is_refusal_q,
                "correct": hit,
                "first_relevant_rank": (rank + 1) if rank is not None else None,
                "cost_usd": round(ans.cost_usd, 8),
                "latency_ms": round(sum(ans.timings_ms.values()), 1),
            }
        )

    metrics = {
        "context_recall_at_k": round(answerable_hits / answerable_total, 3) if answerable_total else None,
        "recall_at_1": round(top1_hits / answerable_total, 3) if answerable_total else None,
        "mrr": round(rr_sum / answerable_total, 3) if answerable_total else None,
        "refusal_accuracy": round(refusal_correct / refusal_total, 3) if refusal_total else None,
        "answerable_questions": answerable_total,
        "refusal_questions": refusal_total,
        "avg_cost_usd": round(sum(q["cost_usd"] for q in per_q) / len(per_q), 8) if per_q else 0,
        "avg_latency_ms": round(sum(q["latency_ms"] for q in per_q) / len(per_q), 1) if per_q else 0,
    }
    return metrics, per_q


def followup_metrics(rows: list[dict], pipeline: RAGPipeline) -> tuple[dict, list[dict]]:
    """Score follow-up questions WITH and WITHOUT their chat history.

    Each multi-turn row is a short conversation plus a follow-up ("does deleting
    it ...?"). The same rank metrics as `retrieval_metrics` are computed twice,
    so the delta is exactly what the conversational rewrite buys. The answer cache
    is cleared before each pass, so cost/latency reflect real work.
    Returns ({"questions", "with_history", "without_history"}, per_question_detail).
    """
    rows = [r for r in rows if r.get("expected_sources")]  # rank metrics: answerable only

    def score(use_history: bool) -> tuple[dict, list[dict]]:
        pipeline.clear_cache()
        hits = top1 = 0
        rr_sum = cost = 0.0
        detail = []
        for r in rows:
            ans = pipeline.answer(r["question"], history=r["history"] if use_history else None)
            ordered = _ordered_sources(ans)
            expected = set(r["expected_sources"])
            rank = next((i for i, s in enumerate(ordered) if s in expected), None)
            hits += int(rank is not None)
            top1 += int(rank == 0)
            rr_sum += (1.0 / (rank + 1)) if rank is not None else 0.0
            cost += ans.cost_usd
            detail.append({"searched_as": ans.standalone_question, "retrieved_sources": ordered,
                           "first_relevant_rank": (rank + 1) if rank is not None else None})
        n = len(rows)
        return {
            "context_recall_at_k": round(hits / n, 3) if n else None,
            "recall_at_1": round(top1 / n, 3) if n else None,
            "mrr": round(rr_sum / n, 3) if n else None,
            "avg_cost_usd": round(cost / n, 8) if n else 0,
        }, detail

    with_m, with_d = score(use_history=True)
    without_m, without_d = score(use_history=False)
    per_q = [
        {
            "question": r["question"],
            "history": r["history"],
            "expected_sources": sorted(r["expected_sources"]),
            "with_history": w,
            "without_history": wo,
        }
        for r, w, wo in zip(rows, with_d, without_d, strict=True)
    ]
    return {"questions": len(rows), "with_history": with_m, "without_history": without_m}, per_q


def _ragas_judge(settings):
    """The chat model Ragas judges with: ours. Its built-in default is gpt-4o-mini, which
    OpenAI retires on 2027-01-14. No temperature here -- Ragas sets its own per call,
    which GPT-6 allows only with reasoning effort "none"."""
    from langchain_openai import ChatOpenAI

    effort = {"reasoning_effort": "none"} if settings.openai_reasoning_effort else {}
    return ChatOpenAI(
        model=settings.openai_llm_model, api_key=settings.openai_api_key,
        timeout=settings.openai_timeout_s, max_retries=settings.openai_max_retries, **effort,
    )


def ragas_metrics(rows: list[dict], pipeline: RAGPipeline) -> dict | None:
    """Generation-quality metrics. Requires a real LLM and the `ragas` package.

    Targets the ragas 0.1.x API (pinned in requirements.txt). Wrapped defensively
    so a version mismatch degrades to "skipped" instead of crashing the harness.
    """
    if pipeline.settings.llm_provider != "openai":
        print("[ragas] skipped (LLM_PROVIDER != openai)")
        return None
    # Ragas builds its own OpenAIEmbeddings (we only pass it the chat model), which read
    # OPENAI_API_KEY from the OS environment -- NOT our pydantic-settings `.env`. The
    # pipeline passes the key explicitly (so answers/embeddings already worked), but the
    # Ragas embeddings can't see it. Bridge the loaded key into the env var Ragas expects.
    if pipeline.settings.openai_api_key and not os.environ.get("OPENAI_API_KEY"):
        os.environ["OPENAI_API_KEY"] = pipeline.settings.openai_api_key
    try:
        from datasets import Dataset
        from ragas import evaluate
        from ragas.metrics import (
            answer_relevancy,
            context_precision,
            context_recall,
            faithfulness,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[ragas] skipped (import failed: {exc})")
        return None

    records = {"question": [], "answer": [], "contexts": [], "ground_truth": []}
    for r in rows:
        if not r.get("expected_sources"):
            continue
        ans = pipeline.answer(r["question"])
        # Use the FULL retrieved chunk text (not the truncated citation snippet),
        # so faithfulness / context metrics judge the real context.
        hits, _ = pipeline.retriever.retrieve(r["question"])
        contexts = [h.doc.text for h in hits] or [c.snippet for c in ans.citations]
        records["question"].append(r["question"])
        records["answer"].append(ans.answer)
        records["contexts"].append(contexts)
        records["ground_truth"].append(r["ground_truth"])

    try:
        ds = Dataset.from_dict(records)
        result = evaluate(
            ds,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=_ragas_judge(pipeline.settings),
        )
        return {k: round(float(v), 3) for k, v in dict(result).items()}
    except Exception as exc:  # noqa: BLE001
        print(f"[ragas] skipped (evaluation failed: {exc}); ensure ragas<0.2 is installed")
        return None


def write_report(
    metrics: dict,
    ragas: dict | None,
    per_q: list[dict],
    followup: dict | None = None,
    followup_q: list[dict] | None = None,
) -> Path:
    """Write the eval results to eval/results/ as a JSON file + a Markdown table.

    Returns the path of the Markdown report.
    """
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    settings = get_settings()
    semantic = settings.embedding_provider in ("openai", "hf")  # both are real semantic embeddings

    payload = {
        "timestamp": stamp,
        "providers": {
            "llm": settings.llm_provider,
            "llm_model": settings.openai_llm_model if settings.llm_provider == "openai" else None,
            "embedding": settings.embedding_provider,
            "vector_backend": settings.vector_backend,
            "retrieval_mode": settings.retrieval_mode,
            "top_k": settings.top_k,
        },
        "retrieval_metrics": metrics,
        "ragas_metrics": ragas,
        "per_question": per_q,
        "followup_metrics": followup,
        "followup_per_question": followup_q or [],
    }
    (RESULTS_DIR / f"eval-{stamp}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Note when refusal accuracy isn't meaningful (keyword-hashing fake embeddings).
    refusal_note = "" if semantic else " _(needs semantic embeddings; not meaningful on fake path)_"
    lines = [
        "# Evaluation Results",
        "",
        f"- Run: `{stamp}`",
        f"- Providers: llm=`{settings.llm_provider}`, embedding=`{settings.embedding_provider}`, "
        f"backend=`{settings.vector_backend}`, mode=`{settings.retrieval_mode}`, top_k=`{settings.top_k}`",
        "",
        "## Retrieval metrics",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Context recall@k (answerable) | {metrics['context_recall_at_k']} |",
        f"| Recall@1 | {metrics['recall_at_1']} |",
        f"| MRR | {metrics['mrr']} |",
        f"| Refusal accuracy (out-of-scope) | {metrics['refusal_accuracy']}{refusal_note} |",
        f"| Avg cost / query (USD) | {metrics['avg_cost_usd']} |",
        f"| Avg latency / query (ms) | {metrics['avg_latency_ms']} |",
    ]
    if ragas:
        lines += ["", "## Generation metrics (Ragas)", "", "| Metric | Value |", "|---|---|"]
        lines += [f"| {k} | {v} |" for k, v in ragas.items()]
    if followup:
        wo, w = followup["without_history"], followup["with_history"]
        rewrite = "LLM rewrite" if settings.llm_provider in ("openai", "hf") else "keyless heuristic"
        lines += [
            "",
            f"## Follow-up questions ({followup['questions']} multi-turn, {rewrite})",
            "",
            "| Metric | without history | with history | delta |",
            "|---|---|---|---|",
        ]
        for key, label in (("context_recall_at_k", "Context recall@k"),
                           ("recall_at_1", "Recall@1"), ("mrr", "MRR")):
            lines.append(f"| {label} | {wo[key]} | {w[key]} | {_delta(wo[key], w[key])} |")
    md_path = RESULTS_DIR / f"eval-{stamp}.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def _delta(before, after) -> str:
    """Signed difference after-minus-before, or 'n/a' when either side is missing."""
    if before is None or after is None:
        return "n/a"
    d = round(after - before, 3)
    return f"+{d}" if d > 0 else str(d)


def run_compare(rows: list[dict]) -> Path:
    """A/B benchmark: vector vs hybrid retrieval over the same index.

    Builds a pipeline in each retrieval mode (cache disabled for a clean
    measurement), scores both, prints the per-mode numbers, and writes a delta
    table to eval/results/. Returns the report path.
    """
    base = get_settings()
    modes = ["vector", "hybrid"]
    results: dict[str, dict] = {}
    for mode in modes:
        # Override just the retrieval mode; reuse the already-built index on disk.
        s = base.model_copy(
            update={"retrieval_mode": mode, "enable_cache": False, "trace_dir": EVAL_TRACE_DIR}
        )
        pipeline = RAGPipeline(settings=s)
        metrics, _ = retrieval_metrics(rows, pipeline)
        results[mode] = metrics
        print(f"\n=== mode={mode} ===")
        for key in ("context_recall_at_k", "recall_at_1", "mrr", "avg_latency_ms"):
            print(f"  {key}: {metrics[key]}")

    def delta(metric: str) -> str:
        """Format the hybrid-minus-vector difference for one metric."""
        v, h = results["vector"][metric], results["hybrid"][metric]
        if v is None or h is None:
            return "n/a"
        d = round(h - v, 3)
        return f"+{d}" if d > 0 else str(d)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = [
        "# Retrieval A/B: vector vs hybrid",
        "",
        f"- Run: `{stamp}` · embedding=`{base.embedding_provider}` · top_k=`{base.top_k}`",
        "",
        "| Metric | vector | hybrid | delta |",
        "|---|---|---|---|",
        f"| Context recall@k | {results['vector']['context_recall_at_k']} | "
        f"{results['hybrid']['context_recall_at_k']} | {delta('context_recall_at_k')} |",
        f"| Recall@1 | {results['vector']['recall_at_1']} | "
        f"{results['hybrid']['recall_at_1']} | {delta('recall_at_1')} |",
        f"| MRR | {results['vector']['mrr']} | {results['hybrid']['mrr']} | {delta('mrr')} |",
        "",
        "_Hybrid = vector + BM25 keyword search fused with Reciprocal Rank Fusion._",
        "_The keyless fake embedder also matches on keywords, so there the two are_",
        "_close by construction; judge hybrid on real semantic embeddings._",
    ]
    out = RESULTS_DIR / f"compare-{stamp}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    # Structured sibling so the Evaluation dashboard can chart the A/B directly.
    (RESULTS_DIR / f"compare-{stamp}.json").write_text(
        json.dumps(
            {
                "timestamp": stamp,
                "providers": {"embedding": base.embedding_provider, "top_k": base.top_k},
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return out


def main() -> None:
    """CLI entry point: parse flags, (re)ingest, evaluate, report, and gate on recall."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-ragas", action="store_true")
    parser.add_argument("--compare", action="store_true", help="Benchmark vector vs hybrid retrieval.")
    parser.add_argument(
        "--min-recall",
        type=float,
        default=0.0,
        help="Fail (exit 1) if context_recall@k falls below this. Use as a CI gate.",
    )
    args = parser.parse_args()

    print("Re-ingesting corpus for a clean evaluation run...")
    ingest(reset=True)
    rows = load_golden()
    print(f"Loaded {len(rows)} questions.")

    if args.compare:
        out = run_compare(rows)
        print(f"\nA/B report written to {out}")
        return

    settings = get_settings().model_copy(update={"trace_dir": EVAL_TRACE_DIR})
    pipeline = RAGPipeline(settings=settings)
    metrics, per_q = retrieval_metrics(rows, pipeline)
    # Ragas BEFORE the follow-up pass: it re-asks the main questions and reuses the
    # answers cached above, while followup_metrics clears that cache.
    ragas = None if args.no_ragas else ragas_metrics(rows, pipeline)
    followup, followup_q = None, None
    mt_rows = load_golden(GOLDEN_MULTITURN)
    if mt_rows:
        followup, followup_q = followup_metrics(mt_rows, pipeline)
    md_path = write_report(metrics, ragas, per_q, followup, followup_q)

    print("\n=== Retrieval metrics ===")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    if followup:
        print(f"\n=== Follow-up questions ({followup['questions']}): without -> with history ===")
        for k in ("context_recall_at_k", "recall_at_1", "mrr"):
            wo, w = followup["without_history"][k], followup["with_history"][k]
            print(f"  {k}: {wo} -> {w} ({_delta(wo, w)})")
    if ragas:
        print("\n=== Ragas metrics ===")
        for k, v in ragas.items():
            print(f"  {k}: {v}")
    print(f"\nReport written to {md_path}")

    # CI gate: fail the build if retrieval quality regressed below the threshold.
    recall = metrics["context_recall_at_k"] or 0.0
    if args.min_recall and recall < args.min_recall:
        print(f"\nFAIL: context_recall@k {recall} < required {args.min_recall}")
        sys.exit(1)


if __name__ == "__main__":
    main()
