# Cooking Shorts Multimodal Search

A scene-level search demo for Korean cooking short-form videos. The system indexes short videos as searchable scene segments, then combines text retrieval and visual retrieval to find the most relevant moment for a natural-language query.

Built with Colab, Qdrant Cloud, Gradio, BGE-M3, fine-tuned SigLIP2, and an optional Gemini-powered query analyzer.

![Pipeline overview](docs/assets/architecture.svg)

## Overview

Short-form cooking videos often contain useful information in very small time windows: ingredient preparation, seasoning, cooking actions, and final plating. A saved video list can tell you which videos you have, but it usually cannot answer questions such as "where does the cook add green onion?" or "which moment shows the finished dish?"

This project supports two related retrieval tasks:

- **Across-video search**: find relevant videos or scenes across the whole collection.
- **In-video search**: restrict the search to a specific `video_id` and find the relevant moment inside that video.

The first target domain is Korean cooking videos because cooking has clear temporal structure and many practical scene-level queries.

## Demo Examples

The demo is designed around a single natural-language search box. Users do not need to choose between text search, image search, or hybrid search manually.

| User query | Expected behavior |
| --- | --- |
| `돌솥비빔밥 영상 찾아줘` | Return video-level candidates grouped by `video_id`. |
| `대파 넣는 장면` | Return the most relevant scene clips across all videos. |
| `돌솥비빔밥 영상에서 고추장 넣는 장면` | First match the recipe video, then search for the target moment inside it. |
| `short_075` + `양념 넣는 장면` | Restrict retrieval to a specific video and return in-video moments. |
| `이 영상 재료 정리해줘` | Use retrieved scenes as context for a generated summary when Gemini is available. |

## Pipeline

```text
metadata JSON / URL CSV
  -> canonical scene segment metadata
  -> fine-tuned SigLIP2 image embeddings
  -> BGE-M3 text embeddings
  -> Qdrant Cloud index
  -> query analyzer
  -> Gradio search demo
```

Each Qdrant point represents one scene segment or representative keyframe. The payload stores the video id, caption, time range, frame path, video path, recipe name, and YouTube URL.

## Retrieval

### Image-side retrieval

- Base model: `google/siglip2-base-patch16-224`
- Adapter: cooking-domain LoRA adapter
- Purpose: embed representative frames and compare them with the query encoded by the SigLIP2 text encoder.

### Text-side retrieval

- Model: `BAAI/bge-m3`
- Input text: `{recipe_name}. {caption}`
- Purpose: retrieve scenes using semantic text similarity over recipe names and scene captions.

### Hybrid retrieval

The demo exposes a unified search flow:

- unified natural-language search
- optional `video_id` filtering
- analyzer debug for inspecting the chosen search strategy

The current implementation uses a query analyzer to choose the search intent, scope, and text/image fusion weights. Gemini can be used for query analysis when an API key is available; otherwise the demo falls back to a rule-based analyzer. The individual scores remain visible so search behavior can be inspected during demos.

### Metadata ablation profiles

The index builder supports text profiles for measuring how much retrieval depends on manual recipe metadata:

- `manual_recipe`: current baseline using recipe metadata and available text sources
- `caption_only`: scene caption only, excluding `recipe_name` from the text embedding
- `title_caption`: title text plus caption
- `auto_metadata`: generated metadata fields plus caption

These profiles are intended for separate Qdrant collections such as `cooking_segments_manual_recipe` and `cooking_segments_caption_only`. The payload still keeps `recipe_name` for display and evaluation; only the text embedding input changes.

See [docs/metadata_ablation_plan.md](docs/metadata_ablation_plan.md) for the evaluation plan behind this dependency analysis.

## Repository Structure

```text
notebooks/
  01_prepare_metadata.ipynb
  02_build_qdrant_index.ipynb
  03_gradio_demo.ipynb
  04_run_eval.ipynb

src/
  data/      metadata preparation
  models/    BGE-M3 and SigLIP2 encoder wrappers
  index/     Qdrant Cloud indexing
  search/    text/image/hybrid search, fusion, query analyzer, unified search
  generation/ optional Gemini answer generation
  ui/        Gradio demo
  eval/      evaluation metrics and runner

tests/
  lightweight unit tests for ranking and metric helpers

templates/
  editable evaluation query templates
```

## Setup

The notebooks are designed for Colab.

```bash
pip install -r requirements-colab.txt
```

Set these Colab Secrets:

```text
QDRANT_URL
QDRANT_API_KEY
GEMINI_API_KEY  # optional; rule-based analyzer is used when omitted
```

Optional analyzer settings:

```text
GEMINI_ANALYZER_MODEL=gemini-2.5-flash-lite
QUERY_ANALYZER_MODE=gemini  # use rule for deterministic rule-only evaluation
QUERY_ANALYZER_CACHE_PATH=/tmp/query_analyzer_cache.jsonl
```

Expected Google Drive layout:

```text
MyDrive/
  korean_cooking_shorts_dataset/
    videos/
    frames/
    metadata/
      master_keyframe_dataset2.json
    urls/
      shorts_urls.csv
    siglip2_lora_qv_r16_best/
```

If your Drive layout differs, update the path variables in the notebooks.

## Running

For the first run:

```text
01_prepare_metadata.ipynb
02_build_qdrant_index.ipynb
03_gradio_demo.ipynb
```

For metadata ablation, rebuild separate Qdrant collections by changing `TEXT_PROFILE` and `COLLECTION_NAME` in `02_build_qdrant_index.ipynb`, or use the CLI:

```bash
python -m src.index.build_index \
  --segments /path/to/canonical_segments.parquet \
  --adapter-path /path/to/siglip2_lora_qv_r16_best \
  --collection cooking_segments_caption_only \
  --text-profile caption_only \
  --recreate
```

To run the full metadata dependency ablation in one pass, use:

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

This evaluates `manual_recipe`, `caption_only`, and `caption_only_no_recipe_boost` so the embedding-side recipe dependency and payload reranking dependency can be separated.

After the Qdrant index has been built, normal demo iteration only needs:

```text
03_gradio_demo.ipynb
```

The Gradio demo includes:

- unified natural-language search
- optional `video_id`-filtered search
- Top-K result table
- representative frame gallery
- Top-1 preview clip generated from the Drive mp4
- generated answers for summary-style queries when `GEMINI_API_KEY` is available
- full-video preview near the matched timestamp when the source mp4 is accessible

## Evaluation

The quantitative evaluation is intentionally limited to retrieval questions that can be judged with stable ground truth:

- video search, such as finding a saved kimchi-jjigae short
- ingredient/action scene search, such as finding the moment green onion is added
- cooking-process scene search, such as finding a boiling or stir-frying moment
- compound search, such as finding a moment inside a matched recipe video

Visual-state queries, such as finding a plated or browned scene, are kept as a separate secondary analysis. They are useful for understanding the limits of visual retrieval, but they are not mixed into the main user-facing retrieval score.

Summary, recommendation, follow-up, and ambiguous context queries are evaluated qualitatively in the demo instead of being mixed into retrieval metrics.

By default, the evaluation builder reads `canonical_segments.parquet` and creates query specs from recipes and captions that actually appear in the dataset. It can also read `master_keyframe_dataset2.json` directly when `shorts_urls.csv` is passed for recipe names.

```bash
python -m src.eval.build_retrieval_eval_template \
  --segments /path/to/canonical_segments.parquet \
  --output data/eval/retrieval_eval_queries_draft.csv
```

Raw JSON/CSV version:

```bash
python -m src.eval.build_retrieval_eval_template \
  --segments /path/to/master_keyframe_dataset2.json \
  --urls /path/to/shorts_urls.csv \
  --output data/eval/retrieval_eval_queries_draft.csv
```

`templates/retrieval_eval_queries.csv` is the current runnable representative evaluation set for the 200-video collection. `templates/retrieval_query_specs.csv` and `templates/retrieval_eval_queries_draft.csv` are dataset-derived draft files used when regenerating or reviewing evaluation queries.

The generated draft includes the same required evaluation columns, plus review helpers such as `auto_match_count` and `needs_review`. It uses `positive_segments` for scene-level evaluation and `positive_video_ids` for video-level evaluation.

The evaluation CSV also includes `eval_group`:

- `main`: recipe, ingredient/action, cooking-process, and compound queries used for headline retrieval scores.
- `secondary`: visual-state queries used as a separate stress-test for fine-grained visual retrieval.

Retrieval metrics:

- Recall@K
- MRR
- temporal mIoU for scene-level queries
- video-id hit rate for video-level queries

The main comparison is:

```text
text-only vs image-only vs hybrid vs unified
```

Report `main_overall` as the primary user-facing retrieval score. Use `secondary` results to discuss visual-state limitations and future improvements.

### Current result snapshot

The current dataset-derived evaluation contains 30 main retrieval queries and 10 secondary visual-state queries. The main set focuses on user-facing search behavior: recipe/video search, ingredient/action scene search, and compound video-plus-scene search.

Main retrieval results:

| Mode | Queries | Recall@1 | Recall@5 | MRR | mean best IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| text-only | 30 | 0.467 | 0.700 | 0.578 | 0.600 |
| image-only | 30 | 0.100 | 0.267 | 0.176 | 0.382 |
| hybrid | 30 | 0.400 | 0.667 | 0.532 | 0.567 |
| unified | 30 | 0.567 | 0.767 | 0.650 | 0.508 |

Secondary visual-state results:

| Mode | Queries | Recall@1 | Recall@5 | MRR | mean best IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| text-only | 10 | 0.100 | 0.100 | 0.133 | 0.267 |
| image-only | 10 | 0.000 | 0.100 | 0.031 | 0.200 |
| hybrid | 10 | 0.100 | 0.100 | 0.123 | 0.317 |
| unified | 10 | 0.100 | 0.200 | 0.125 | 0.167 |

The main results show that text retrieval is strong for cooking shorts because many ingredients and actions are explicitly captured in captions. Unified search now improves the main Recall@1 and MRR over both text-only and the flat hybrid baseline, with the largest gain on compound queries where the system first identifies a recipe video and then searches for the target moment inside it.

After the compound scene merge/reranking and ingredient lexical bonus patches, unified compound Recall@1 improved from `0.50` to `0.875`, and compound MRR improved from `0.656` to `0.875`. This supports the two-stage design for practical queries such as "find the soy sauce moment inside the potato-braising video."

The analyzer strategy is selective rather than LLM-only. Structured retrieval queries are handled reliably by the rule-based analyzer, while ambiguous, conversational, summary, and recommendation-style queries can be routed to Gemini when an API key is available. The rule analyzer remains the fallback when LLM calls fail because of quota, latency, or temporary server errors.

Image-only retrieval is weaker as a standalone method, especially on broad visual-state queries. This result is useful for analysis: it suggests that visual retrieval should be used as a supporting signal for the current demo, while future work should improve frame-level captions, multi-keyframe embeddings, OCR/ASR time alignment, and visual-state-specific evaluation.

Detailed notes on the iterative evaluation process, Query Analyzer upgrade, and remaining failure cases are available in [docs/evaluation_iteration_notes.md](docs/evaluation_iteration_notes.md).

Run retrieval evaluation:

```bash
python -m src.eval.run_eval \
  --queries templates/retrieval_eval_queries.csv \
  --adapter-path /path/to/siglip2_lora_qv_r16_best \
  --collection cooking_segments_manual_recipe \
  --output-csv data/eval/retrieval_eval_results.csv \
  --output-topk-csv data/eval/query_topk_details.csv
```

Run Query Analyzer evaluation:

```bash
python -m src.eval.analyzer_eval \
  --queries templates/retrieval_eval_queries.csv \
  --output-csv data/eval/analyzer_eval_results.csv
```

The current segment-level design is kept for evaluation because cooking search is often moment-oriented. Video-level search is measured by aggregating segment results by `video_id`. Future evaluation improvements should focus on adjacent-segment merging, multi-keyframe segment embeddings, ASR/OCR time alignment, and caption quality checks.

## Notes

- Qdrant Cloud is used as a rebuildable search index, not as the metadata source of truth.
- Source metadata remains in Google Drive JSON/CSV/Parquet files.
- Videos, frames, adapters, generated embeddings, and other large artifacts should not be committed.
- The indexing notebook can recreate the Qdrant collection; the demo notebook only reads from the existing collection.
