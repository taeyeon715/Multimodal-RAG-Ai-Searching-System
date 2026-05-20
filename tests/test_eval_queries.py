import pandas as pd
from types import SimpleNamespace

from src.eval.analyzer_eval import evaluate_analyzer, expected_result_type
from src.eval import run_eval
from src.eval.run_eval import (
    evaluate_queries,
    evaluate_queries_by_group,
    evaluate_queries_by_type,
    export_query_topk_details,
    load_eval_queries,
    validate_eval_queries,
)
from src.eval.run_metadata_ablation import default_conditions


def test_eval_query_template_loads():
    queries = load_eval_queries("templates/evaluation_queries.csv")
    assert len(queries) >= 10
    assert {"query", "positive_segments", "expected_intent", "expected_result_type"} <= set(queries.columns)


def test_retrieval_eval_template_has_expected_columns():
    queries = pd.read_csv("templates/retrieval_eval_queries.csv")
    assert {
        "query",
        "query_type",
        "expected_intent",
        "expected_result_type",
        "positive_segments",
        "positive_video_ids",
        "target_video_id",
        "eval_group",
        "notes",
    } <= set(queries.columns)


def test_validate_eval_queries_rejects_missing_columns():
    df = pd.DataFrame({"query": ["x"]})
    try:
        validate_eval_queries(df)
    except ValueError as exc:
        assert "missing columns" in str(exc)
    else:
        raise AssertionError("Expected missing columns validation error")


def test_expected_result_type_mapping():
    assert expected_result_type("video_search") == "video"
    assert expected_result_type("compound_scene_search") == "compound"
    assert expected_result_type("summary") == "summary"


def test_evaluate_analyzer_summary(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    df = pd.DataFrame(
        [
            {
                "query": "\uc774 \uc601\uc0c1 \uc7ac\ub8cc \uc815\ub9ac\ud574\uc918",
                "query_type": "summary",
                "expected_intent": "summary",
                "expected_result_type": "summary",
                "expected_scope": "",
                "positive_segments": '[{"video_id": "short_001", "start_time": 0, "end_time": 1}]',
                "target_video_id": "short_001",
                "notes": "",
            }
        ]
    )
    detail, summary = evaluate_analyzer(df)
    assert detail.iloc[0]["predicted_intent"] == "summary"
    assert summary["intent_accuracy"] == 1.0


def test_evaluate_analyzer_compound_decomposition(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    df = pd.DataFrame(
        [
            {
                "query": "\uac10\uc790\uc870\ub9bc \uc601\uc0c1\uc5d0\uc11c \uac04\uc7a5 \ub123\ub294 \uc7a5\uba74",
                "query_type": "compound",
                "expected_intent": "compound_scene_search",
                "expected_result_type": "compound",
                "expected_scope": "video_candidate",
                "positive_segments": '[{"video_id": "short_009", "start_time": 40, "end_time": 41}]',
                "target_video_id": "",
                "notes": "",
            }
        ]
    )

    detail, summary = evaluate_analyzer(df, mode="rule")

    assert detail.iloc[0]["decomposition_correct"] == True
    assert detail.iloc[0]["recipe_hint_correct"] == True
    assert summary["compound_decomposition_accuracy"] == 1.0
    assert summary["compound_recipe_hint_accuracy"] == 1.0


def test_video_search_eval_uses_positive_video_ids(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "query": "김치찌개 영상 찾아줘",
                "query_type": "recipe",
                "expected_intent": "video_search",
                "expected_result_type": "video",
                "positive_segments": "[]",
                "positive_video_ids": '["short_002"]',
                "target_video_id": "",
                "notes": "",
            }
        ]
    )

    monkeypatch.setattr(
        run_eval,
        "_search_results_for_mode",
        lambda *args, **kwargs: [
            SimpleNamespace(payload={"video_id": "short_001"}, score=0.9),
            SimpleNamespace(payload={"video_id": "short_002"}, score=0.8),
        ],
    )

    metrics = evaluate_queries(df, None, None, None, "text-only")

    assert metrics["recall@1"] == 0.0
    assert metrics["recall@5"] == 1.0
    assert metrics["mrr"] == 0.5


def test_evaluate_queries_by_type_adds_group_rows(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "query": "대파 넣는 장면",
                "query_type": "ingredient_action",
                "expected_intent": "scene_search",
                "expected_result_type": "scene",
                "positive_segments": '[{"video_id": "short_001", "start_time": 10, "end_time": 12}]',
                "positive_video_ids": "",
                "target_video_id": "",
                "notes": "",
            }
        ]
    )

    monkeypatch.setattr(
        run_eval,
        "_search_results_for_mode",
        lambda *args, **kwargs: [
            SimpleNamespace(payload={"video_id": "short_001", "start_time": 10, "end_time": 12}, score=0.9)
        ],
    )

    rows = evaluate_queries_by_type(df, None, None, None, "text-only")

    assert [row["query_type"] for row in rows] == ["overall", "ingredient_action"]
    assert rows[1]["recall@1"] == 1.0


def test_evaluate_queries_by_group_splits_main_and_secondary(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "query": "대파 넣는 장면",
                "query_type": "ingredient_action",
                "expected_intent": "scene_search",
                "expected_result_type": "scene",
                "eval_group": "main",
                "positive_segments": '[{"video_id": "short_001", "start_time": 10, "end_time": 12}]',
                "positive_video_ids": "",
                "target_video_id": "",
                "notes": "",
            },
            {
                "query": "노릇하게 익은 장면",
                "query_type": "visual_state",
                "expected_intent": "scene_search",
                "expected_result_type": "scene",
                "eval_group": "secondary",
                "positive_segments": '[{"video_id": "short_002", "start_time": 3, "end_time": 4}]',
                "positive_video_ids": "",
                "target_video_id": "",
                "notes": "",
            },
        ]
    )

    monkeypatch.setattr(
        run_eval,
        "_search_results_for_mode",
        lambda *args, **kwargs: [
            SimpleNamespace(payload={"video_id": "short_001", "start_time": 10, "end_time": 12}, score=0.9)
        ],
    )

    rows = evaluate_queries_by_group(df, None, None, None, "text-only")
    labels = {(row["eval_group"], row["query_type"]) for row in rows}

    assert ("all", "overall") in labels
    assert ("main", "main_overall") in labels
    assert ("secondary", "overall") in labels


def test_export_query_topk_details(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "query": "대파 넣는 장면",
                "query_type": "ingredient_action",
                "expected_intent": "scene_search",
                "expected_result_type": "scene",
                "eval_group": "main",
                "positive_segments": '[{"video_id": "short_001", "start_time": 10, "end_time": 12}]',
                "positive_video_ids": "",
                "target_video_id": "",
                "notes": "",
            }
        ]
    )

    monkeypatch.setattr(
        run_eval,
        "_search_results_for_mode",
        lambda *args, **kwargs: [
            SimpleNamespace(
                payload={
                    "video_id": "short_001",
                    "recipe_name": "황태국",
                    "start_time": 10,
                    "end_time": 12,
                    "caption": "대파를 넣습니다",
                },
                score=0.9,
            )
        ],
    )

    details = export_query_topk_details(df, None, None, None, modes=["text-only"], top_k=1)

    assert len(details) == 1
    assert bool(details.iloc[0]["video_hit"]) is True
    assert details.iloc[0]["best_iou"] == 1.0


def test_export_query_topk_details_records_recipe_boost_flag(monkeypatch):
    df = pd.DataFrame(
        [
            {
                "query": "감자조림 영상 찾아줘",
                "query_type": "recipe",
                "expected_intent": "video_search",
                "expected_result_type": "video",
                "eval_group": "main",
                "positive_segments": "[]",
                "positive_video_ids": '["short_009"]',
                "target_video_id": "",
                "notes": "",
            }
        ]
    )

    calls = {}

    def fake_unified_search(*args, **kwargs):
        calls["use_recipe_boost"] = kwargs.get("use_recipe_boost")
        return SimpleNamespace(
            plan=SimpleNamespace(
                analyzer="rule",
                intent="video_search",
                scope="global",
                video_query="감자조림 영상 찾아줘",
                scene_query="감자조림 영상 찾아줘",
                recipe_name_hint="감자조림",
                confidence=0.8,
            ),
            videos=[SimpleNamespace(video_id="short_009", recipe_name="감자조림 요리", score=1.0, payload={})],
            scenes=[],
        )

    monkeypatch.setattr("src.search.unified_search.unified_search", fake_unified_search)

    details = export_query_topk_details(
        df,
        None,
        None,
        None,
        modes=["unified"],
        top_k=1,
        use_recipe_boost=False,
    )

    assert calls["use_recipe_boost"] is False
    assert bool(details.iloc[0]["video_hit"]) is True
    assert bool(details.iloc[0]["use_recipe_boost"]) is False


def test_metadata_ablation_default_conditions_include_no_boost_variant():
    conditions = default_conditions(["manual_recipe", "caption_only"], "cooking_segments")
    lookup = {condition.condition: condition for condition in conditions}

    assert lookup["manual_recipe"].collection_name == "cooking_segments_manual_recipe"
    assert lookup["manual_recipe"].use_recipe_boost is True
    assert lookup["caption_only"].collection_name == "cooking_segments_caption_only"
    assert lookup["caption_only"].use_recipe_boost is True
    assert lookup["caption_only_no_recipe_boost"].collection_name == "cooking_segments_caption_only"
    assert lookup["caption_only_no_recipe_boost"].use_recipe_boost is False
