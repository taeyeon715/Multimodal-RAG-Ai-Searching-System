from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.eval.run_eval import load_eval_queries
from src.search.query_analyzer import analyze_query


def expected_result_type(expected_intent: str) -> str:
    mapping = {
        "video_search": "video",
        "scene_search": "scene",
        "in_video_search": "in_video",
        "compound_scene_search": "compound",
        "summary": "summary",
    }
    return mapping.get(expected_intent, "")


def _decomposition_correct(expected_intent: str, query: str, video_query: str, scene_query: str) -> bool:
    if expected_intent != "compound_scene_search":
        return True
    return bool(video_query.strip()) and bool(scene_query.strip()) and scene_query.strip() != query.strip()


def _recipe_hint_correct(expected_intent: str, query: str, recipe_name_hint: str) -> bool:
    if expected_intent != "compound_scene_search":
        return True
    if not recipe_name_hint.strip():
        return False
    left = query.split("에서", 1)[0].replace("영상", "").replace("요리", "").strip()
    compact_left = left.replace(" ", "")
    compact_hint = recipe_name_hint.replace(" ", "")
    return bool(compact_left) and (compact_left in compact_hint or compact_hint in compact_left)


def evaluate_analyzer(queries: pd.DataFrame, mode: str | None = None) -> tuple[pd.DataFrame, dict[str, float]]:
    rows = []
    for _, row in queries.iterrows():
        query = str(row["query"])
        target_video_id = str(row.get("target_video_id", "") or "").strip() or None
        plan = analyze_query(query, target_video_id, mode=mode)
        expected_intent_value = str(row.get("expected_intent", ""))
        expected_result_value = str(row.get("expected_result_type", "")) or expected_result_type(expected_intent_value)
        expected_scope_value = str(row.get("expected_scope", ""))
        decomposition_correct = _decomposition_correct(
            expected_intent_value,
            query,
            plan.video_query,
            plan.scene_query,
        )
        recipe_hint_correct = _recipe_hint_correct(expected_intent_value, query, plan.recipe_name_hint)
        rows.append(
            {
                "query": query,
                "expected_intent": expected_intent_value,
                "predicted_intent": plan.intent,
                "intent_correct": expected_intent_value == plan.intent,
                "expected_result_type": expected_result_value,
                "predicted_result_type": expected_result_type(plan.intent),
                "result_type_correct": expected_result_value == expected_result_type(plan.intent),
                "expected_scope": expected_scope_value,
                "predicted_scope": plan.scope,
                "scope_correct": (not expected_scope_value) or expected_scope_value == plan.scope,
                "video_query": plan.video_query,
                "scene_query": plan.scene_query,
                "recipe_name_hint": plan.recipe_name_hint,
                "decomposition_correct": decomposition_correct,
                "recipe_hint_correct": recipe_hint_correct,
                "weights_text": plan.weights.text,
                "weights_image": plan.weights.image,
                "confidence": plan.confidence,
                "reason": plan.reason,
                "analyzer": plan.analyzer,
                "fallback_reason": plan.fallback_reason,
            }
        )
    detail = pd.DataFrame(rows)
    total = len(detail)
    compound = detail[detail["expected_intent"] == "compound_scene_search"] if total else detail
    summary = {
        "queries": float(total),
        "intent_accuracy": float(detail["intent_correct"].mean()) if total else 0.0,
        "result_type_accuracy": float(detail["result_type_correct"].mean()) if total else 0.0,
        "scope_accuracy": float(detail["scope_correct"].mean()) if total else 0.0,
        "compound_queries": float(len(compound)),
        "compound_decomposition_accuracy": float(compound["decomposition_correct"].mean()) if len(compound) else 0.0,
        "compound_recipe_hint_accuracy": float(compound["recipe_hint_correct"].mean()) if len(compound) else 0.0,
    }
    return detail, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Query Analyzer routing")
    parser.add_argument("--queries", required=True, help="Path to evaluation query CSV or Parquet")
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--mode", default="", help="Optional analyzer mode: gemini or rule")
    args = parser.parse_args()

    queries = load_eval_queries(args.queries)
    detail, summary = evaluate_analyzer(queries, mode=args.mode or None)
    print(pd.DataFrame([summary]).to_string(index=False))
    if args.output_csv:
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        detail.to_csv(args.output_csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
