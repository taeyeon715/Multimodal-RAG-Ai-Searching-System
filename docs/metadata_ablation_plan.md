# Metadata Ablation Plan

This note defines the first step toward automatic metadata generation. Before adding a generation model, the project should measure how much retrieval currently depends on manually curated `recipe_name` metadata.

## Goal

The current video-level search is strong because `recipe_name` is included in the text embedding input. The ablation evaluates what happens when that field is removed or replaced. This makes the need for automatic metadata generation measurable instead of speculative.

## Text Profiles

| Profile | Text embedding input | Purpose |
| --- | --- | --- |
| `manual_recipe` | manual recipe metadata plus available text fields | Current baseline |
| `caption_only` | original caption only | Measures performance without manual recipe labels |
| `title_caption` | `title_text` plus caption | Measures recoverability from title-derived metadata |
| `auto_metadata` | generated recipe/summary/tag fields plus caption | Target condition for the next pipeline stage |

Each profile should be indexed into a separate Qdrant collection:

```text
cooking_segments_manual_recipe
cooking_segments_caption_only
cooking_segments_title_caption
cooking_segments_auto_metadata
```

The payload remains unchanged, so `recipe_name` can still be used for display and evaluation. The text profile changes only the text that is embedded into the `text_bge` vector.

## Recipe Boost Conditions

There is one important caveat: unified search can also use `recipe_name` from the payload when reranking video candidates. That means `caption_only` removes manual recipe metadata from the embedding input, but it may still benefit from payload-level recipe boosting.

To separate the effects clearly, the ablation uses three core conditions:

| Condition | Text embedding input | Unified recipe boost | Purpose |
| --- | --- | --- | --- |
| `manual_recipe` | includes manual `recipe_name` | on | Current upper-bound baseline |
| `caption_only` | excludes manual `recipe_name` | on | Measures how much payload reranking can compensate |
| `caption_only_no_recipe_boost` | excludes manual `recipe_name` | off | Measures the true no-manual-recipe condition |

This separation answers three different questions:

- How much does `recipe_name` inside the text embedding help?
- How much does payload-based recipe reranking help?
- How difficult is video search when both sources of manual recipe metadata are removed from ranking?

## Evaluation

Use the same representative query file for every profile:

```text
templates/retrieval_eval_queries.csv
```

Compare the profiles on:

- `recipe` Recall@1, Recall@5, and MRR
- `compound` Recall@1, Recall@5, MRR, and mean best IoU
- `main_overall` Recall@1 and MRR

The expected result is that `caption_only_no_recipe_boost` will be the hardest condition, especially for `recipe` and `compound` queries. The size of that drop becomes the baseline problem that title-derived or automatically generated metadata should recover.

Run the full ablation with one command:

```bash
python -m src.eval.run_metadata_ablation \
  --segments /path/to/canonical_segments.parquet \
  --queries templates/retrieval_eval_queries.csv \
  --adapter-path /path/to/siglip2_lora_qv_r16_best \
  --profiles manual_recipe caption_only \
  --collection-prefix cooking_segments \
  --modes text-only hybrid unified \
  --recreate \
  --output-dir data/eval
```

Outputs:

```text
data/eval/metadata_ablation_eval_summary.csv
data/eval/metadata_ablation_topk_details.csv
data/eval/metadata_ablation_pivot_recall@1.csv
data/eval/metadata_ablation_pivot_mrr.csv
```

## Next Stage

After the dependency is measured, implement automatic metadata generation for:

- `auto_recipe_name`
- `auto_title_summary`
- `auto_ingredient_tags`
- `auto_action_tags`
- `auto_metadata_text`
- `metadata_source`

The target is to close the gap between `caption_only` and `manual_recipe` without relying on manually written recipe labels.
