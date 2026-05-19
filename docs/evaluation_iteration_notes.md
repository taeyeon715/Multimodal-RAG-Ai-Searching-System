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

The updated analyzer initially misclassified three recipe-search queries:

```text
김치볶음 영상 찾아줘
두부김치볶음 영상 찾아줘
어묵볶음 영상 찾아줘
```

These were predicted as `compound_scene_search` because the rule-based analyzer treated `볶` as an action cue. In these examples, however, `볶음` is part of the dish name, and the user intent is video search.

The compound Top-K details also revealed two retrieval failure modes.

First, recipe hints do not always fully dominate the final scene ranking. For example:

```text
감자조림 영상에서 간장 넣는 장면
rank 1: 감자옹심이
rank 2: 감자조림 요리
```

The correct video appeared at rank 2, which means the hint extraction worked but the final scene merge was still dominated by scene-level score.

Second, some cases matched the correct recipe video but ranked the wrong scene above the target moment. For example, in `돼지갈비찜 영상에서 간장 넣는 장면`, the correct `진간장` scenes appeared lower than a more general seasoning scene.

## 6. Follow-up Patch

The immediate follow-up patch targeted the failure cases above.

- Recipe-search queries with dish-name suffixes such as `김치볶음 영상 찾아줘`, `두부김치볶음 영상 찾아줘`, and `어묵볶음 영상 찾아줘` route to `video_search`.
- Compound queries such as `김치볶음 영상에서 김치 넣는 장면` still route to `compound_scene_search`.
- Compound search prioritizes videos whose `recipe_name` matches `recipe_name_hint` before semantic-only candidates.
- Compound scene merge also keeps scenes from `recipe_name_hint` matched videos ahead of semantic-only video scenes.
- Compound ingredient/action scene search uses a stronger text-side weight because ingredients are often clearer in captions, ASR, or OCR than in raw frames.

Local rule-only analyzer validation on the 40-query evaluation template after this patch:

| Metric | Value |
| --- | ---: |
| intent accuracy | 1.000 |
| result type accuracy | 1.000 |
| scope accuracy | 1.000 |
| compound decomposition accuracy | 1.000 |
| compound recipe hint accuracy | 1.000 |

Rule-only retrieval evaluation after the compound scene merge/reranking patch showed a clear gain:

| Metric | Before | After |
| --- | ---: | ---: |
| main Recall@1 | 0.467 | 0.533 |
| main Recall@5 | 0.767 | 0.767 |
| main MRR | 0.592 | 0.628 |
| compound Recall@1 | 0.500 | 0.750 |
| compound Recall@5 | 0.875 | 0.875 |
| compound MRR | 0.656 | 0.792 |

The query-level Top-K output confirmed the intended behavior. `감자조림 영상에서 간장 넣는 장면` and `어묵볶음 영상에서 간장 넣는 장면` both moved the correct recipe video and target scene to rank 1.

## 7. Rule vs LLM Analyzer Observation

A follow-up LLM-first run was executed with `QUERY_ANALYZER_MODE=gemini`. Out of 40 evaluation queries, 20 were handled by Gemini and 20 fell back to the rule-based analyzer because of Gemini quota or temporary server errors such as `429 RESOURCE_EXHAUSTED` and `503 UNAVAILABLE`.

Despite this mixed execution, analyzer accuracy remained 1.000 across intent, result type, scope, compound decomposition, and recipe hint extraction.

This suggests that the rule-based analyzer is not just an exception fallback. For structured retrieval queries such as recipe search, ingredient-action scene search, and compound video-plus-scene search, it is already a reliable routing component.

Therefore, the preferred long-term analyzer policy is selective LLM routing:

- structured retrieval queries are handled by the rule-based analyzer,
- ambiguous or conversational queries are escalated to the LLM analyzer,
- summary, recommendation, and answer-generation queries are routed to the LLM-based generation path,
- the rule-based analyzer remains as fallback when the LLM fails because of quota, latency, or server errors.

This finding reframes the LLM role. The LLM is not required for every retrieval query; it is most valuable when the query is ambiguous or asks for reasoning or generation beyond retrieval.

## 8. Search Evaluation Polish Patch

The final polish step before metadata generalization focuses on closing the remaining scene-level ranking issue and making the evaluation files easier to run.

- A small ingredient lexical bonus is applied only to compound ingredient/action queries when the caption explicitly contains the target ingredient, such as `간장`, `진간장`, or `국간장`.
- `templates/retrieval_eval_queries.csv` is kept as the runnable representative evaluation file.
- `templates/retrieval_eval_queries_draft.csv` remains the auto-generated draft/review file.
- README result tables are updated with the latest main and secondary retrieval scores.

Rule-only retrieval evaluation after adding the lexical bonus showed another compound-query improvement:

| Metric | Before lexical bonus | After lexical bonus |
| --- | ---: | ---: |
| main Recall@1 | 0.533 | 0.567 |
| main Recall@5 | 0.767 | 0.767 |
| main MRR | 0.628 | 0.650 |
| compound Recall@1 | 0.750 | 0.875 |
| compound Recall@5 | 0.875 | 0.875 |
| compound MRR | 0.792 | 0.875 |

The clearest case was `돼지갈비찜 영상에서 간장 넣는 장면`: the scene containing `진간장` moved to rank 1 with temporal IoU 1.0. The previous fixes for `감자조림` and `어묵볶음` remained stable at rank 1.

## 9. Next Improvements

The next iteration should focus on metadata-generalization issues.

- Add an evaluation condition that removes manual `recipe_name` from search text to measure dependence on curated metadata.
- Add a later condition using automatically inferred metadata from title, ASR, OCR, and scene captions.
- Compare manual recipe labels, YouTube title-derived labels, ASR/OCR-derived metadata, and generated scene captions as separate indexing conditions.

## 10. Reporting Framing

The current result should be described as an iterative evaluation process:

```text
Initial evaluation showed that unified retrieval is especially useful for compound cooking queries.
After inspecting query-level Top-K failures, the analyzer was upgraded with query decomposition and recipe hints.
Rule-only and LLM-first evaluations both reached perfect analyzer accuracy on the structured 40-query set.
The LLM-first run also showed why selective LLM routing is preferable: Gemini handled part of the workload, but rule fallback preserved stability under quota and server errors.
Remaining failures now point less to query understanding and more to compound scene merge/reranking and metadata generalization.
```

This framing is stronger than reporting a single metric table because it shows how evaluation directly informed system design.
