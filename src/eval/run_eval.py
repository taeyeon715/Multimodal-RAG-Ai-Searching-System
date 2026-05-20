from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.eval.metrics import TimeRange, mean_reciprocal_rank, rank_for_video_ids, recall_at_k, temporal_iou


COLLECTION_NAME = "cooking_segments"


REQUIRED_QUERY_COLUMNS = [
    "query",
    "query_type",
    "expected_intent",
    "expected_result_type",
    "positive_segments",
]

OPTIONAL_QUERY_COLUMNS = {
    "positive_video_ids": "",
    "target_video_id": "",
    "eval_group": "",
    "notes": "",
}


def load_eval_queries(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".csv":
        queries = pd.read_csv(path, encoding="utf-8-sig").fillna("")
    elif path.suffix.lower() in {".parquet", ".pq"}:
        queries = pd.read_parquet(path).fillna("")
    else:
        raise ValueError(f"Unsupported query file format: {path.suffix}")
    for column, default in OPTIONAL_QUERY_COLUMNS.items():
        if column not in queries.columns:
            queries[column] = default
    queries["eval_group"] = queries.apply(_resolve_eval_group, axis=1)
    validate_eval_queries(queries)
    return queries


def _resolve_eval_group(row: pd.Series) -> str:
    value = str(row.get("eval_group", "") or "").strip()
    if value:
        return value
    return "secondary" if str(row.get("query_type", "")) == "visual_state" else "main"


def validate_eval_queries(queries: pd.DataFrame) -> None:
    missing = [col for col in REQUIRED_QUERY_COLUMNS if col not in queries.columns]
    if missing:
        raise ValueError(f"Evaluation queries missing columns: {missing}")
    for idx, value in enumerate(queries["positive_segments"].tolist(), start=1):
        segments = _load_positive_segments(value)
        positive_video_ids = _load_positive_video_ids(queries.iloc[idx - 1].get("positive_video_ids", ""), segments)
        result_type = str(queries.iloc[idx - 1].get("expected_result_type", ""))
        if not segments and result_type != "video":
            raise ValueError(f"Row {idx} has no positive segments")
        if result_type == "video" and not positive_video_ids:
            raise ValueError(f"Row {idx} has no positive video ids")


def _load_positive_segments(value: Any) -> list[TimeRange]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        parsed = json.loads(value)
    else:
        parsed = value
    return [
        TimeRange(
            video_id=str(item["video_id"]),
            start_time=float(item["start_time"]),
            end_time=float(item["end_time"]),
        )
        for item in parsed
    ]


def _load_positive_video_ids(value: Any, fallback_segments: list[TimeRange] | None = None) -> set[str]:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            parsed: Any = []
        elif stripped.startswith("["):
            parsed = json.loads(stripped)
        else:
            parsed = [part.strip() for part in stripped.replace(";", ",").split(",")]
    elif value is None:
        parsed = []
    else:
        parsed = value
    video_ids = {str(item).strip() for item in parsed if str(item).strip()}
    if not video_ids and fallback_segments:
        video_ids = {segment.video_id for segment in fallback_segments if segment.video_id}
    return video_ids


def _candidate_range(candidate: Any) -> TimeRange:
    payload = dict(candidate.payload or {})
    return TimeRange(
        video_id=str(payload.get("video_id", "")),
        start_time=float(payload.get("start_time", payload.get("current_time", 0.0)) or 0.0),
        end_time=float(payload.get("end_time", payload.get("current_time", 0.0)) or 0.0),
    )


def _candidate_video_id(candidate: Any) -> str:
    video_id = getattr(candidate, "video_id", "")
    if video_id:
        return str(video_id)
    payload = dict(getattr(candidate, "payload", None) or {})
    return str(payload.get("video_id", ""))


def _rank_for_results(results: list[Any], positives: list[TimeRange], iou_threshold: float) -> tuple[int | None, float]:
    best_iou = 0.0
    for idx, result in enumerate(results, start=1):
        pred = _candidate_range(result)
        ious = [temporal_iou(pred, gold) for gold in positives]
        local_best = max(ious) if ious else 0.0
        best_iou = max(best_iou, local_best)
        if local_best >= iou_threshold:
            return idx, best_iou
    return None, best_iou


def _rank_for_video_results(results: list[Any], positive_video_ids: set[str]) -> int | None:
    return rank_for_video_ids([_candidate_video_id(result) for result in results], positive_video_ids)


def _is_video_eval(row: pd.Series) -> bool:
    expected_result_type = str(row.get("expected_result_type", "")).strip()
    expected_intent = str(row.get("expected_intent", "")).strip()
    query_type = str(row.get("query_type", "")).strip()
    return expected_result_type == "video" or expected_intent == "video_search" or query_type == "recipe"


def _search_results_for_mode(
    row: pd.Series,
    client: Any,
    bge: Any,
    siglip: Any,
    mode: str,
    collection_name: str,
    top_k: int,
    use_recipe_boost: bool = True,
) -> list[Any]:
    from src.search.hybrid_search import hybrid_search, image_search, text_search
    from src.search.unified_search import unified_search

    query = str(row["query"])
    video_id = str(row.get("target_video_id", "") or "").strip() or None
    if mode == "text-only":
        return text_search(client, bge, query, collection_name, top_n=max(top_k * 4, top_k), video_id=video_id)
    if mode == "image-only":
        return image_search(client, siglip, query, collection_name, top_n=max(top_k * 4, top_k), video_id=video_id)
    if mode == "hybrid":
        return hybrid_search(client, bge, siglip, query, collection_name, top_k=max(top_k * 4, top_k), video_id=video_id)
    if mode == "unified":
        unified = unified_search(
            client,
            bge,
            siglip,
            query,
            collection_name=collection_name,
            top_k=top_k,
            optional_video_id=video_id,
            use_recipe_boost=use_recipe_boost,
        )
        return unified.videos if _is_video_eval(row) else unified.scenes
    raise ValueError(f"Unknown mode: {mode}")


def evaluate_queries(
    queries: pd.DataFrame,
    client: Any,
    bge: Any,
    siglip: Any,
    mode: str,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 5,
    iou_threshold: float = 0.3,
    use_recipe_boost: bool = True,
) -> dict[str, float]:
    ranks: list[int | None] = []
    best_ious: list[float] = []
    for _, row in queries.iterrows():
        positives = _load_positive_segments(row["positive_segments"])
        results = _search_results_for_mode(
            row,
            client,
            bge,
            siglip,
            mode,
            collection_name,
            top_k,
            use_recipe_boost=use_recipe_boost,
        )
        if _is_video_eval(row):
            positive_video_ids = _load_positive_video_ids(row.get("positive_video_ids", ""), positives)
            rank = _rank_for_video_results(results, positive_video_ids)
            best_iou = 0.0
        else:
            rank, best_iou = _rank_for_results(results, positives, iou_threshold)
        ranks.append(rank)
        best_ious.append(best_iou)
    return {
        "mode": mode,
        "query_type": "overall",
        "queries": float(len(queries)),
        "recall@1": recall_at_k(ranks, 1),
        "recall@5": recall_at_k(ranks, 5),
        "mrr": mean_reciprocal_rank(ranks),
        "mean_best_iou": sum(best_ious) / len(best_ious) if best_ious else 0.0,
    }


def evaluate_queries_by_type(
    queries: pd.DataFrame,
    client: Any,
    bge: Any,
    siglip: Any,
    mode: str,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 5,
    iou_threshold: float = 0.3,
    use_recipe_boost: bool = True,
) -> list[dict[str, float]]:
    rows = [
        evaluate_queries(
            queries,
            client,
            bge,
            siglip,
            mode,
            collection_name,
            top_k,
            iou_threshold,
            use_recipe_boost=use_recipe_boost,
        )
    ]
    for query_type, group in queries.groupby("query_type", sort=True):
        metrics = evaluate_queries(
            group,
            client,
            bge,
            siglip,
            mode,
            collection_name,
            top_k,
            iou_threshold,
            use_recipe_boost=use_recipe_boost,
        )
        metrics["query_type"] = str(query_type)
        rows.append(metrics)
    return rows


def evaluate_queries_by_group(
    queries: pd.DataFrame,
    client: Any,
    bge: Any,
    siglip: Any,
    mode: str,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 5,
    iou_threshold: float = 0.3,
    use_recipe_boost: bool = True,
) -> list[dict[str, float | str]]:
    rows: list[dict[str, float | str]] = []
    for group_name, group_df in [
        ("all", queries),
        ("main", queries[queries["eval_group"] == "main"]),
        ("secondary", queries[queries["eval_group"] == "secondary"]),
    ]:
        if group_df.empty:
            continue
        for metrics in evaluate_queries_by_type(
            group_df,
            client,
            bge,
            siglip,
            mode,
            collection_name,
            top_k,
            iou_threshold,
            use_recipe_boost=use_recipe_boost,
        ):
            metrics["eval_group"] = group_name
            if group_name == "main" and metrics["query_type"] == "overall":
                metrics["query_type"] = "main_overall"
            rows.append(metrics)
    return rows


def _best_iou_for_result(result: Any, positives: list[TimeRange]) -> float:
    pred = _candidate_range(result)
    ious = [temporal_iou(pred, gold) for gold in positives]
    return max(ious) if ious else 0.0


def _score_fields(result: Any) -> dict[str, float]:
    return {
        "score": float(getattr(result, "score", 0.0) or 0.0),
        "text_score": float(getattr(result, "text_score", 0.0) or 0.0),
        "image_score": float(getattr(result, "image_score", 0.0) or 0.0),
        "hybrid_score": float(getattr(result, "hybrid_score", getattr(result, "score", 0.0)) or 0.0),
    }


def export_query_topk_details(
    queries: pd.DataFrame,
    client: Any,
    bge: Any,
    siglip: Any,
    modes: list[str] | None = None,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 5,
    use_recipe_boost: bool = True,
) -> pd.DataFrame:
    modes = modes or ["text-only", "image-only", "hybrid", "unified"]
    rows: list[dict[str, Any]] = []
    for _, row in queries.iterrows():
        positives = _load_positive_segments(row["positive_segments"])
        positive_video_ids = _load_positive_video_ids(row.get("positive_video_ids", ""), positives)
        unified_plan: Any = None
        for mode in modes:
            if mode == "unified":
                from src.search.unified_search import unified_search

                query = str(row["query"])
                video_id = str(row.get("target_video_id", "") or "").strip() or None
                unified = unified_search(
                    client,
                    bge,
                    siglip,
                    query,
                    collection_name=collection_name,
                    top_k=top_k,
                    optional_video_id=video_id,
                    use_recipe_boost=use_recipe_boost,
                )
                unified_plan = unified.plan
                results = (unified.videos if _is_video_eval(row) else unified.scenes)[:top_k]
            else:
                results = _search_results_for_mode(
                    row,
                    client,
                    bge,
                    siglip,
                    mode,
                    collection_name,
                    top_k,
                    use_recipe_boost=use_recipe_boost,
                )[:top_k]
            for rank, result in enumerate(results, start=1):
                payload = dict(getattr(result, "payload", None) or {})
                video_id = _candidate_video_id(result)
                scores = _score_fields(result)
                rows.append(
                    {
                        "query": row["query"],
                        "query_type": row["query_type"],
                        "eval_group": row.get("eval_group", ""),
                        "mode": mode,
                        "use_recipe_boost": use_recipe_boost if mode == "unified" else "",
                        "rank": rank,
                        "video_id": video_id,
                        "recipe_name": getattr(result, "recipe_name", payload.get("recipe_name", "")),
                        "start_time": payload.get("start_time", ""),
                        "end_time": payload.get("end_time", ""),
                        "caption": payload.get("caption", ""),
                        "score": scores["score"],
                        "text_score": scores["text_score"],
                        "image_score": scores["image_score"],
                        "hybrid_score": scores["hybrid_score"],
                        "video_hit": video_id in positive_video_ids if positive_video_ids else False,
                        "best_iou": 0.0 if _is_video_eval(row) else _best_iou_for_result(result, positives),
                        "analyzer": getattr(unified_plan, "analyzer", "") if mode == "unified" else "",
                        "intent": getattr(unified_plan, "intent", "") if mode == "unified" else "",
                        "scope": getattr(unified_plan, "scope", "") if mode == "unified" else "",
                        "video_query": getattr(unified_plan, "video_query", "") if mode == "unified" else "",
                        "scene_query": getattr(unified_plan, "scene_query", "") if mode == "unified" else "",
                        "recipe_name_hint": getattr(unified_plan, "recipe_name_hint", "") if mode == "unified" else "",
                        "analyzer_confidence": getattr(unified_plan, "confidence", "") if mode == "unified" else "",
                    }
                )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate search pipeline")
    parser.add_argument("--queries", required=True, help="Path to evaluation query CSV or Parquet")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--collection", default=COLLECTION_NAME)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--modes", nargs="+", default=["text-only", "image-only", "hybrid", "unified"])
    parser.add_argument("--output-csv", default="")
    parser.add_argument("--output-topk-csv", default="")
    parser.add_argument("--no-recipe-boost", action="store_true")
    args = parser.parse_args()

    from src.index.qdrant_client import get_qdrant_client
    from src.models.bge_encoder import BGEEncoder
    from src.models.siglip_encoder import SigLIPEncoder

    queries = load_eval_queries(Path(args.queries))
    client = get_qdrant_client()
    bge = BGEEncoder()
    siglip = SigLIPEncoder(adapter_path=args.adapter_path)
    rows = []
    use_recipe_boost = not args.no_recipe_boost
    for mode in args.modes:
        rows.extend(
            evaluate_queries_by_group(
                queries,
                client,
                bge,
                siglip,
                mode,
                args.collection,
                args.top_k,
                use_recipe_boost=use_recipe_boost,
            )
        )
    result_df = pd.DataFrame(rows)
    print(result_df.to_string(index=False))
    if args.output_csv:
        Path(args.output_csv).parent.mkdir(parents=True, exist_ok=True)
        result_df.to_csv(args.output_csv, index=False, encoding="utf-8-sig")
    if args.output_topk_csv:
        topk_df = export_query_topk_details(
            queries,
            client,
            bge,
            siglip,
            args.modes,
            args.collection,
            args.top_k,
            use_recipe_boost=use_recipe_boost,
        )
        Path(args.output_topk_csv).parent.mkdir(parents=True, exist_ok=True)
        topk_df.to_csv(args.output_topk_csv, index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
