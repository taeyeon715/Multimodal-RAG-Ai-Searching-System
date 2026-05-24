from src.ui import gradio_demo
from src.search.query_analyzer import QueryPlan, SearchWeights
from src.search.unified_search import UnifiedSearchResult


def test_extract_youtube_video_id_from_watch_url():
    video_id = gradio_demo.extract_youtube_video_id(
        "https://www.youtube.com/watch?v=cDzhaHCTlNU&list=PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd"
    )

    assert video_id == "cDzhaHCTlNU"


def test_extract_youtube_video_id_from_shorts_url():
    video_id = gradio_demo.extract_youtube_video_id("https://www.youtube.com/shorts/cDzhaHCTlNU")

    assert video_id == "cDzhaHCTlNU"


def test_make_youtube_embed_html_uses_timestamp():
    html = gradio_demo.make_youtube_embed_html(
        {
            "youtube_url": "https://www.youtube.com/watch?v=cDzhaHCTlNU",
            "video_id": "cDzhaHCTlNU",
            "recipe_name": "test",
            "time": "5.0s - 7.0s",
            "start_time": 5.0,
        }
    )

    assert "https://www.youtube.com/embed/cDzhaHCTlNU?start=5" in html
    assert "https://www.youtube.com/watch?v=cDzhaHCTlNU&t=5s" in html


def test_prepare_youtube_embed_handles_missing_video_id():
    html, start, message = gradio_demo.prepare_youtube_embed({"youtube_url": "", "video_id": "short_001"})

    assert "YouTube video_id" in html
    assert start == 0.0
    assert "YouTube video_id" in message


def _sample_result() -> UnifiedSearchResult:
    plan = QueryPlan(
        intent="compound_scene_search",
        scope="video_candidate",
        video_query="\uac10\uc790\uc870\ub9bc \uc601\uc0c1",
        scene_query="\uac04\uc7a5 \ub123\ub294 \uc7a5\uba74",
        query_type="ingredient_action",
        weights=SearchWeights(0.65, 0.35),
        confidence=0.91,
        recipe_name_hint="\uac10\uc790\uc870\ub9bc",
    )
    return UnifiedSearchResult(
        plan=plan,
        scenes=[],
        videos=[],
        result_type="compound",
        top_score=0.88,
        message="\uac80\uc0c9\uc744 \uc644\ub8cc\ud588\uc2b5\ub2c8\ub2e4.",
    )


def test_make_analysis_summary_includes_plan_fields():
    summary = gradio_demo.make_analysis_summary(_sample_result())

    assert "compound_scene_search" in summary
    assert "ingredient_action" in summary
    assert "\uac10\uc790\uc870\ub9bc" in summary
    assert "0.65" in summary
    assert "0.91" in summary


def test_make_performance_card_includes_runtime_status():
    card = gradio_demo.make_performance_card(
        collection_name="cooking_segments",
        analyzer_mode="rule",
        latency_seconds=1.234,
        result=_sample_result(),
        row_count=5,
    )

    assert "cooking_segments" in card
    assert "rule" in card
    assert "1.23s" in card
    assert "compound" in card
    assert "status:** `ok`" in card


def test_make_error_outputs_returns_all_gradio_outputs():
    outputs = gradio_demo.make_error_outputs(
        query="\ub300\ud30c \ub123\ub294 \uc7a5\uba74",
        history=[],
        error=RuntimeError("boom"),
        collection_name="cooking_segments",
        analyzer_mode="rule",
        latency_seconds=0.5,
    )

    assert len(outputs) == 12
    assert outputs[0][-1]["role"] == "assistant"
    assert "RuntimeError" in outputs[1]
    assert "YouTube" in outputs[3]
    assert outputs[4] == 0.0
    assert list(outputs[7].columns) == gradio_demo.DISPLAY_COLUMNS
    assert "failed" in outputs[-1]
