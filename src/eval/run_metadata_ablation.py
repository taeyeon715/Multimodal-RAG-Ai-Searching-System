from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.eval.run_eval import evaluate_queries_by_group, export_query_topk_details, load_eval_queries
from src.index.build_index import TEXT_PROFILES, build_and_upsert


@dataclass(frozen=True)
class AblationCondition:
    condition: str
    text_profile: str
    collection_name: str
    use_recipe_boost: bool


def collection_name_for_profile(collection_prefix: str, text_profile: str) -> str:
    return f"{collection_prefix}_{text_profile}"


def default_conditions(profiles: Iterable[str], collection_prefix: str) -> list[AblationCondition]:
    conditions: list[AblationCondition] = []
    for profile in profiles:
        collection_name = collection_name_for_profile(collection_prefix, profile)
        conditions.append(
            AblationCondition(
                condition=profile,
                text_profile=profile,
                collection_name=collection_name,
                use_recipe_boost=True,
            )
        )
        if profile != "manual_recipe":
            conditions.append(
                AblationCondition(
                    condition=f"{profile}_no_recipe_boost",
                    text_profile=profile,
                    collection_name=collection_name,
                    use_recipe_boost=False,
                )
            )
    return conditions


def _validate_profiles(profiles: list[str]) -> None:
    invalid = [profile for profile in profiles if profile not in TEXT_PROFILES]
    if invalid:
        raise ValueError(f"Unknown text profiles: {invalid}. Expected one of {TEXT_PROFILES}")


def _write_pivot(summary_df: pd.DataFrame, metric: str, output_path: Path) -> pd.DataFrame:
    main_df = summary_df[
        (summary_df["eval_group"] == "main") & (summary_df["query_type"].isin(["main_overall", "recipe", "compound"]))
    ]
    pivot = main_df.pivot_table(
        index=["condition", "mode"],
        columns="query_type",
        values=metric,
        aggfunc="first",
    ).reset_index()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pivot.to_csv(output_path, index=False, encoding="utf-8-sig")
    return pivot


def run_metadata_ablation(
    segments_path: Path,
    queries_path: Path,
    adapter_path: str,
    profiles: list[str],
    collection_prefix: str,
    modes: list[str],
    output_dir: Path,
    batch_size: int = 32,
    top_k: int = 5,
    recreate: bool = False,
    skip_build: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    _validate_profiles(profiles)

    from src.index.qdrant_client import get_qdrant_client
    from src.models.bge_encoder import BGEEncoder
    from src.models.siglip_encoder import SigLIPEncoder

    output_dir.mkdir(parents=True, exist_ok=True)
    client = get_qdrant_client()
    bge = BGEEncoder()
    siglip = SigLIPEncoder(adapter_path=adapter_path)
    queries = load_eval_queries(queries_path)

    if not skip_build:
        segments = pd.read_parquet(segments_path).fillna("")
        for profile in profiles:
            collection_name = collection_name_for_profile(collection_prefix, profile)
            print(f"\nBuilding {collection_name} with text_profile={profile}")
            build_and_upsert(
                segments,
                client,
                siglip,
                bge,
                collection_name=collection_name,
                recreate=recreate,
                batch_size=batch_size,
                text_profile=profile,
            )

    summary_rows = []
    topk_frames = []
    for condition in default_conditions(profiles, collection_prefix):
        print(
            (
                f"\nEvaluating {condition.condition} "
                f"(collection={condition.collection_name}, use_recipe_boost={condition.use_recipe_boost})"
            )
        )
        for mode in modes:
            rows = evaluate_queries_by_group(
                queries,
                client,
                bge,
                siglip,
                mode,
                collection_name=condition.collection_name,
                top_k=top_k,
                use_recipe_boost=condition.use_recipe_boost,
            )
            for row in rows:
                row["text_profile"] = condition.text_profile
                row["collection_name"] = condition.collection_name
                row["condition"] = condition.condition
                row["use_recipe_boost"] = condition.use_recipe_boost
            summary_rows.extend(rows)

        topk_df = export_query_topk_details(
            queries,
            client,
            bge,
            siglip,
            modes=modes,
            collection_name=condition.collection_name,
            top_k=top_k,
            use_recipe_boost=condition.use_recipe_boost,
        )
        topk_df["text_profile"] = condition.text_profile
        topk_df["collection_name"] = condition.collection_name
        topk_df["condition"] = condition.condition
        topk_df["use_recipe_boost"] = condition.use_recipe_boost
        topk_frames.append(topk_df)

    summary_df = pd.DataFrame(summary_rows)
    topk_details_df = pd.concat(topk_frames, ignore_index=True) if topk_frames else pd.DataFrame()

    summary_path = output_dir / "metadata_ablation_eval_summary.csv"
    topk_path = output_dir / "metadata_ablation_topk_details.csv"
    summary_df.to_csv(summary_path, index=False, encoding="utf-8-sig")
    topk_details_df.to_csv(topk_path, index=False, encoding="utf-8-sig")

    recall_pivot = _write_pivot(summary_df, "recall@1", output_dir / "metadata_ablation_pivot_recall@1.csv")
    mrr_pivot = _write_pivot(summary_df, "mrr", output_dir / "metadata_ablation_pivot_mrr.csv")

    print(f"\nSaved summary: {summary_path}")
    print(f"Saved Top-K details: {topk_path}")
    print("\n=== Main Recall@1 Pivot ===")
    print(recall_pivot.to_string(index=False))
    print("\n=== Main MRR Pivot ===")
    print(mrr_pivot.to_string(index=False))

    return summary_df, topk_details_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Run metadata dependency ablation")
    parser.add_argument("--segments", required=True, help="Path to canonical_segments.parquet")
    parser.add_argument("--queries", required=True, help="Path to retrieval evaluation CSV")
    parser.add_argument("--adapter-path", required=True)
    parser.add_argument("--profiles", nargs="+", default=["manual_recipe", "caption_only"], choices=TEXT_PROFILES)
    parser.add_argument("--collection-prefix", default="cooking_segments")
    parser.add_argument("--modes", nargs="+", default=["text-only", "hybrid", "unified"])
    parser.add_argument("--output-dir", default="data/eval")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--skip-build", action="store_true")
    args = parser.parse_args()

    run_metadata_ablation(
        segments_path=Path(args.segments),
        queries_path=Path(args.queries),
        adapter_path=args.adapter_path,
        profiles=list(args.profiles),
        collection_prefix=args.collection_prefix,
        modes=list(args.modes),
        output_dir=Path(args.output_dir),
        batch_size=args.batch_size,
        top_k=args.top_k,
        recreate=args.recreate,
        skip_build=args.skip_build,
    )


if __name__ == "__main__":
    main()
