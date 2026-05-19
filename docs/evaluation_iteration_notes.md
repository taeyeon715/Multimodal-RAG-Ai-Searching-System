# Evaluation Iteration Notes

This note records how retrieval evaluation was used to improve the current cooking shorts search pipeline. It is intended for team discussion, report writing, and presentation preparation.

## 1. Evaluation Setup

The evaluation was split into two groups.

- `main`: user-facing retrieval queries, including recipe/video search, ingredient-action scene search, and compound video-plus-scene search.
- `secondary`: visual-state queries, such as plated, browned, or completed scenes. These are useful as a stress test but are not used as the headline score.

The main comparison is:

```text
text-only vs image-only vs hybrid vs unified
```

The `unified` mode differs from simple hybrid search because it first analyzes the query. It can route a query as video search, scene search, in-video search, compound scene search, or summary-style retrieval.

## 2. Baseline Findings

The first grouped evaluation showed that text retrieval is strong for this dataset because cooking actions and ingredients are often explicitly captured in captions. Recipe/video search was especially strong when `recipe_name` was available as metadata.

The important observation was that `unified` search was most useful for compound queries, such as:

```text
돌솥비빔밥 영상에서 고추장 넣는 장면
```

Simple `hybrid` search treats the whole query as one retrieval string. In contrast, `unified` search can split the query into:

```text
video_query = 돌솥비빔밥 영상
scene_query = 고추장 넣는 장면
```

This better matches the actual user intent: first identify the relevant video, then find the target moment inside it.

## 3. Query Analyzer Upgrade

The Query Analyzer was upgraded with the following changes.

- LLM-first analyzer with rule-based fallback.
- `GEMINI_ANALYZER_MODEL` support, with `gemini-2.5-flash-lite` as the default.
- `QUERY_ANALYZER_MODE=rule` for deterministic rule-only evaluation.
- Query analyzer cache to reduce repeated Gemini calls.
- `recipe_name_hint` extraction for compound and video-search queries.
- `confidence` and `reason` fields for debugging.
- `cooking_process` query type for actions such as boiling, stir-frying, grilling, and simmering.
- Analyzer debug output in the Gradio UI.
- Query-level Top-K export with analyzer plan fields.

The most important search-side change was using `recipe_name_hint` to boost video candidates in compound search.

## 4. Updated Results

After the Query Analyzer upgrade, the analyzer evaluation showed:

| Metric | Value |
| --- | ---: |
| queries | 40 |
| intent accuracy | 0.925 |
| result type accuracy | 0.925 |
| scope accuracy | 1.000 |
| compound queries | 8 |
| compound decomposition accuracy | 1.000 |
| compound recipe hint accuracy | 1.000 |

The main retrieval result for `unified` search improved from the previous run:

| Metric | Before | After |
| --- | ---: | ---: |
| main Recall@1 | 0.433 | 0.467 |
| main Recall@5 | 0.767 | 0.767 |
| main MRR | 0.575 | 0.592 |
| main mean best IoU | 0.500 | 0.508 |

The clearest improvement was in compound queries:

| Metric | Before | After |
| --- | ---: | ---: |
| compound Recall@1 | 0.375 | 0.500 |
| compound Recall@5 | 0.875 | 0.875 |
| compound MRR | 0.594 | 0.656 |
| compound mean best IoU | 0.875 | 0.906 |

This supports the design choice that compound cooking queries should not be handled as a single flat hybrid search. They benefit from query decomposition and recipe-aware candidate selection.

## 5. Remaining Failure Cases

The updated analyzer still misclassified three recipe-search queries:

```text
김치볶음 영상 찾아줘
두부김치볶음 영상 찾아줘
어묵볶음 영상 찾아줘
```

These were predicted as `compound_scene_search` because the rule-based analyzer treated `볶` as an action cue. In these examples, however, `볶음` is part of the dish name, and the user intent is video search.

The compound Top-K details also revealed two retrieval failure modes.

First, recipe hints do not always fully dominate the video candidate ranking. For example:

```text
감자조림 영상에서 간장 넣는 장면
rank 1: 감자옹심이
rank 2: 감자조림 요리
```

The correct video appeared at rank 2, which means the hint extraction worked but the ranking boost was not strict enough.

Second, some cases matched the correct recipe video but ranked the wrong scene above the target moment. For example, in `돼지갈비찜 영상에서 간장 넣는 장면`, the correct `진간장` scenes appeared lower than a more general seasoning scene.

## 6. Next Improvements

The next iteration should focus on small, failure-driven improvements.

- Treat dish-name suffixes such as `볶음`, `조림`, `찜`, `국`, `탕`, `찌개`, `전`, and `무침` as recipe-name cues when the query asks for a video.
- Prioritize `video_search` when the query contains `영상 찾아줘`, unless it also contains a clear `영상에서 ... 장면` structure.
- For compound search, split video candidates into two groups: `recipe_name_hint` matches first, semantic candidates second.
- For compound ingredient-action queries, increase scene-stage text weight, for example from `0.65 / 0.35` to `0.80 / 0.20`.
- Add an evaluation condition that removes manual `recipe_name` from search text to measure dependence on curated metadata.
- Add a later condition using automatically inferred metadata from title, ASR, OCR, and scene captions.

## 7. Follow-up Patch

The immediate follow-up patch targets the failure cases above.

- Recipe-search queries with dish-name suffixes such as `김치볶음 영상 찾아줘`, `두부김치볶음 영상 찾아줘`, and `어묵볶음 영상 찾아줘` should route to `video_search`.
- Compound queries such as `김치볶음 영상에서 김치 넣는 장면` should still route to `compound_scene_search`.
- Compound search should prioritize videos whose `recipe_name` matches `recipe_name_hint` before semantic-only candidates.
- Compound ingredient/action scene search should use a stronger text-side weight because ingredients are often clearer in captions, ASR, or OCR than in raw frames.

Local rule-only analyzer validation on the 40-query evaluation template after this patch:

| Metric | Value |
| --- | ---: |
| intent accuracy | 1.000 |
| result type accuracy | 1.000 |
| scope accuracy | 1.000 |
| compound decomposition accuracy | 1.000 |
| compound recipe hint accuracy | 1.000 |

The next evaluation should compare:

```text
QUERY_ANALYZER_MODE=rule
QUERY_ANALYZER_MODE=gemini
```

The comparison should include both analyzer metrics and final unified retrieval metrics. The expected interpretation is not that LLM routing is always better, but that rule-based routing may be more stable for structured retrieval queries while LLM routing may be more useful for ambiguous, summary, or recommendation-style queries.

## 8. Reporting Framing

The current result should be described as an iterative evaluation process:

```text
Initial evaluation showed that unified retrieval is especially useful for compound cooking queries.
After inspecting query-level Top-K failures, the analyzer was upgraded with query decomposition and recipe hints.
This improved compound Recall@1 and MRR while keeping Recall@5 stable.
Remaining failures point to dish-name/action ambiguity and stricter recipe candidate prioritization.
```

This framing is stronger than reporting a single metric table because it shows how evaluation directly informed system design.
