from types import SimpleNamespace

from src.search.fusion import ScoredCandidate
from src.search.query_analyzer import QueryPlan, SearchWeights
from src.search.unified_search import unified_search


def test_unified_search_routes_scene_search(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="scene_search",
            scene_query=query,
            weights=SearchWeights(0.6, 0.4),
        ),
    )

    calls = {}

    def fake_hybrid(*args, **kwargs):
        calls["video_id"] = kwargs.get("video_id")
        calls["alpha"] = kwargs.get("alpha")
        return [ScoredCandidate("a", {"video_id": "short_001"}, hybrid_score=1.0)]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    result = unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "\ub300\ud30c \ub123\ub294 \uc7a5\uba74")
    assert result.plan.intent == "scene_search"
    assert result.result_type == "scene"
    assert result.scenes[0].point_id == "a"
    assert result.top_score == 1.0
    assert result.is_low_confidence is False
    assert calls["video_id"] is None
    assert calls["alpha"] == 0.6


def test_unified_search_uses_video_id_filter(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="scene_search",
            scope="video_id",
            scene_query=query,
            weights=SearchWeights(0.6, 0.4),
        ),
    )

    calls = {}

    def fake_hybrid(*args, **kwargs):
        calls["video_id"] = kwargs.get("video_id")
        return [ScoredCandidate("a", {"video_id": "short_001"}, hybrid_score=1.0)]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    result = unified_search(
        SimpleNamespace(),
        SimpleNamespace(),
        SimpleNamespace(),
        "\ub300\ud30c \ub123\ub294 \uc7a5\uba74",
        optional_video_id="short_001",
    )
    assert result.scenes
    assert result.result_type == "in_video"
    assert calls["video_id"] == "short_001"


def test_unified_search_routes_compound_query(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="compound_scene_search",
            scope="video_candidate",
            video_query="\uae40\uce58\ucc0c\uac1c \uc601\uc0c1",
            scene_query="\ub300\ud30c \ub123\ub294 \uc7a5\uba74",
            weights=SearchWeights(0.65, 0.35),
        ),
    )

    monkeypatch.setattr(
        "src.search.unified_search.text_search",
        lambda *args, **kwargs: [
            SimpleNamespace(id="v1", score=0.9, payload={"video_id": "short_001", "recipe_name": "\uae40\uce58\ucc0c\uac1c"})
        ],
    )

    calls = {}

    def fake_hybrid(*args, **kwargs):
        calls["video_id"] = kwargs.get("video_id")
        return [ScoredCandidate("a", {"video_id": kwargs.get("video_id")}, hybrid_score=1.0)]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    result = unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "query")
    assert result.plan.intent == "compound_scene_search"
    assert result.result_type == "compound"
    assert result.videos[0].video_id == "short_001"
    assert result.scenes[0].payload["video_id"] == "short_001"
    assert calls["video_id"] == "short_001"


def test_compound_query_boosts_recipe_name_hint(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="compound_scene_search",
            scope="video_candidate",
            video_query="\uac10\uc790\uc870\ub9bc \uc601\uc0c1",
            scene_query="\uac04\uc7a5 \ub123\ub294 \uc7a5\uba74",
            weights=SearchWeights(0.65, 0.35),
            recipe_name_hint="\uac10\uc790\uc870\ub9bc",
        ),
    )

    monkeypatch.setattr(
        "src.search.unified_search.text_search",
        lambda *args, **kwargs: [
            SimpleNamespace(id="v1", score=0.95, payload={"video_id": "short_151", "recipe_name": "\uac10\uc790\uc639\uc2ec\uc774"}),
            SimpleNamespace(id="v2", score=0.8, payload={"video_id": "short_009", "recipe_name": "\uac10\uc790\uc870\ub9bc \uc694\ub9ac"}),
        ],
    )

    calls = []

    def fake_hybrid(*args, **kwargs):
        calls.append(kwargs.get("video_id"))
        return [ScoredCandidate(kwargs.get("video_id"), {"video_id": kwargs.get("video_id")}, hybrid_score=1.0)]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    result = unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "query")

    assert result.videos[0].video_id == "short_009"
    assert calls[0] == "short_009"


def test_compound_query_can_disable_recipe_name_boost(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="compound_scene_search",
            scope="video_candidate",
            video_query="\uac10\uc790\uc870\ub9bc \uc601\uc0c1",
            scene_query="\uac04\uc7a5 \ub123\ub294 \uc7a5\uba74",
            weights=SearchWeights(0.65, 0.35),
            recipe_name_hint="\uac10\uc790\uc870\ub9bc",
        ),
    )

    monkeypatch.setattr(
        "src.search.unified_search.text_search",
        lambda *args, **kwargs: [
            SimpleNamespace(id="v1", score=0.95, payload={"video_id": "short_151", "recipe_name": "\uac10\uc790\uc639\uc2ec\uc774"}),
            SimpleNamespace(id="v2", score=0.8, payload={"video_id": "short_009", "recipe_name": "\uac10\uc790\uc870\ub9bc \uc694\ub9ac"}),
        ],
    )

    calls = []

    def fake_hybrid(*args, **kwargs):
        calls.append(kwargs.get("video_id"))
        return [ScoredCandidate(kwargs.get("video_id"), {"video_id": kwargs.get("video_id")}, hybrid_score=1.0)]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    result = unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "query", use_recipe_boost=False)

    assert result.videos[0].video_id == "short_151"
    assert calls[0] == "short_151"


def test_compound_ingredient_action_uses_text_heavy_scene_weight(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="compound_scene_search",
            scope="video_candidate",
            video_query="\ub3fc\uc9c0\uac08\ube44\ucc1c \uc601\uc0c1",
            scene_query="\uac04\uc7a5 \ub123\ub294 \uc7a5\uba74",
            query_type="ingredient_action",
            weights=SearchWeights(0.65, 0.35),
            recipe_name_hint="\ub3fc\uc9c0\uac08\ube44\ucc1c",
        ),
    )

    monkeypatch.setattr(
        "src.search.unified_search.text_search",
        lambda *args, **kwargs: [
            SimpleNamespace(id="v1", score=0.9, payload={"video_id": "short_196", "recipe_name": "\ub3fc\uc9c0\uac08\ube44\ucc1c"})
        ],
    )

    calls = []

    def fake_hybrid(*args, **kwargs):
        calls.append(kwargs)
        return [ScoredCandidate("a", {"video_id": kwargs.get("video_id")}, hybrid_score=1.0)]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "query")

    assert calls[0]["alpha"] == 0.8
    assert calls[0]["beta"] == 0.2


def test_compound_ingredient_action_boosts_explicit_ingredient_caption(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="compound_scene_search",
            scope="video_candidate",
            video_query="\ub3fc\uc9c0\uac08\ube44\ucc1c \uc601\uc0c1",
            scene_query="\uac04\uc7a5 \ub123\ub294 \uc7a5\uba74",
            query_type="ingredient_action",
            weights=SearchWeights(0.65, 0.35),
            recipe_name_hint="\ub3fc\uc9c0\uac08\ube44\ucc1c",
        ),
    )

    monkeypatch.setattr(
        "src.search.unified_search.text_search",
        lambda *args, **kwargs: [
            SimpleNamespace(id="v1", score=0.9, payload={"video_id": "short_196", "recipe_name": "\ub3fc\uc9c0\uac08\ube44\ucc1c"})
        ],
    )

    def fake_hybrid(*args, **kwargs):
        video_id = kwargs.get("video_id")
        return [
            ScoredCandidate("generic", {"video_id": video_id, "caption": "\ud64d\uace0\ucd94\ub97c \ub123\uc5b4 \ub9c8\ubb34\ub9ac\ud569\ub2c8\ub2e4."}, hybrid_score=1.0),
            ScoredCandidate("soy", {"video_id": video_id, "caption": "\ub0c4\ube44\uc5d0 \uc9c4\uac04\uc7a5\uc744 \ub123\uace0 \uac04\uc744 \ub9de\ucd89\ub2c8\ub2e4."}, hybrid_score=0.9),
        ]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    result = unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "query")

    assert result.scenes[0].point_id == "soy"
    assert result.scenes[0].hybrid_score == 1.05


def test_compound_prioritizes_recipe_matched_scenes_in_final_merge(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="compound_scene_search",
            scope="video_candidate",
            video_query="\uc5b4\ubb35\ubcf6\uc74c \uc601\uc0c1",
            scene_query="\uac04\uc7a5 \ub123\ub294 \uc7a5\uba74",
            query_type="ingredient_action",
            weights=SearchWeights(0.65, 0.35),
            recipe_name_hint="\uc5b4\ubb35\ubcf6\uc74c",
        ),
    )

    monkeypatch.setattr(
        "src.search.unified_search.text_search",
        lambda *args, **kwargs: [
            SimpleNamespace(id="v1", score=0.95, payload={"video_id": "short_088", "recipe_name": "\uc624\uc9d5\uc5b4\ubcf6\uc74c"}),
            SimpleNamespace(id="v2", score=0.8, payload={"video_id": "short_007", "recipe_name": "\uc5b4\ubb35\ubcf6\uc74c \uc694\ub9ac"}),
        ],
    )

    def fake_hybrid(*args, **kwargs):
        video_id = kwargs.get("video_id")
        if video_id == "short_007":
            return [ScoredCandidate("matched", {"video_id": video_id}, hybrid_score=0.4)]
        return [ScoredCandidate("semantic", {"video_id": video_id}, hybrid_score=1.0)]

    monkeypatch.setattr("src.search.unified_search.hybrid_search", fake_hybrid)

    result = unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "query")

    assert result.videos[0].video_id == "short_007"
    assert result.scenes[0].payload["video_id"] == "short_007"


def test_unified_search_marks_empty_results_low_confidence(monkeypatch):
    monkeypatch.setattr(
        "src.search.unified_search.analyze_query",
        lambda query, optional_video_id=None: QueryPlan(
            intent="scene_search",
            scene_query=query,
            weights=SearchWeights(0.6, 0.4),
        ),
    )
    monkeypatch.setattr("src.search.unified_search.hybrid_search", lambda *args, **kwargs: [])

    result = unified_search(SimpleNamespace(), SimpleNamespace(), SimpleNamespace(), "missing")
    assert result.result_type == "scene"
    assert result.top_score == 0.0
    assert result.is_low_confidence is True
    assert "No exact result" in result.message
