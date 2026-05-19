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

The payload remains unchanged, so `recipe_name` can still be used for display and evaluation. The ablation changes only the text that is embedded into the `text_bge` vector.

## Evaluation

Use the same representative query file for every profile:

```text
templates/retrieval_eval_queries.csv
```

Compare the profiles on:

- `recipe` Recall@1, Recall@5, and MRR
- `compound` Recall@1, Recall@5, MRR, and mean best IoU
- `main_overall` Recall@1 and MRR

The expected result is that `caption_only` will reduce recipe/video search performance. The size of that drop becomes the baseline problem that automatic metadata generation should recover.

## Next Stage

After the dependency is measured, implement automatic metadata generation for:

- `auto_recipe_name`
- `auto_title_summary`
- `auto_ingredient_tags`
- `auto_action_tags`
- `auto_metadata_text`
- `metadata_source`

The target is to close the gap between `caption_only` and `manual_recipe` without relying on manually written recipe labels.
