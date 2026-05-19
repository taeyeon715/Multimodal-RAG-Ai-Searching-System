from src.search.query_analyzer import analyze_query, rule_based_analyze


def test_rule_analyzer_video_search():
    plan = rule_based_analyze("\uae40\uce58\ucc0c\uac1c \uc601\uc0c1 \ucc3e\uc544\uc918")
    assert plan.intent == "video_search"
    assert plan.query_type == "recipe"
    assert plan.weights.text > plan.weights.image


def test_rule_analyzer_dish_suffix_video_searches():
    for query in [
        "\uae40\uce58\ubcf6\uc74c \uc601\uc0c1 \ucc3e\uc544\uc918",
        "\ub450\ubd80\uae40\uce58\ubcf6\uc74c \uc601\uc0c1 \ucc3e\uc544\uc918",
        "\uc5b4\ubb35\ubcf6\uc74c \uc601\uc0c1 \ucc3e\uc544\uc918",
    ]:
        plan = rule_based_analyze(query)
        assert plan.intent == "video_search"
        assert plan.query_type == "recipe"
        assert plan.recipe_name_hint


def test_rule_analyzer_scene_search():
    plan = rule_based_analyze("\ub300\ud30c \ub123\ub294 \uc7a5\uba74")
    assert plan.intent == "scene_search"
    assert plan.scene_query
    assert plan.weights.text > plan.weights.image


def test_rule_analyzer_compound_scene_search():
    plan = rule_based_analyze("\uae40\uce58\ucc0c\uac1c \uc601\uc0c1\uc5d0\uc11c \ub300\ud30c \ub123\ub294 \uc7a5\uba74 \ubcf4\uc5ec\uc918")
    assert plan.intent == "compound_scene_search"
    assert plan.scope == "video_candidate"
    assert "\uae40\uce58\ucc0c\uac1c" in plan.video_query
    assert "\ub300\ud30c" in plan.scene_query
    assert plan.recipe_name_hint == "\uae40\uce58\ucc0c\uac1c"


def test_rule_analyzer_dish_suffix_compound_search():
    plan = rule_based_analyze("\uae40\uce58\ubcf6\uc74c \uc601\uc0c1\uc5d0\uc11c \uae40\uce58 \ub123\ub294 \uc7a5\uba74")
    assert plan.intent == "compound_scene_search"
    assert plan.scope == "video_candidate"
    assert plan.recipe_name_hint == "\uae40\uce58\ubcf6\uc74c"
    assert "\uae40\uce58 \ub123" in plan.scene_query


def test_rule_analyzer_summary():
    plan = rule_based_analyze("\uc774 \uc601\uc0c1 \uc7ac\ub8cc \uc815\ub9ac\ud574\uc918", optional_video_id="short_001")
    assert plan.intent == "summary"
    assert plan.needs_generation is True
    assert plan.scope == "video_id"


def test_rule_analyzer_ambiguous_context_scene():
    plan = rule_based_analyze("\uadf8 \uc7a5\uba74 \ubcf4\uc5ec\uc918")
    assert plan.intent == "in_video_search"
    assert plan.scope == "video_candidate"


def test_rule_analyzer_cooking_process():
    plan = rule_based_analyze("\ub0c4\ube44\uc5d0\uc11c \ub053\uc774\ub294 \uc7a5\uba74")
    assert plan.intent == "scene_search"
    assert plan.query_type == "cooking_process"


def test_rule_analyzer_visual_state():
    plan = rule_based_analyze("\ub178\ub987\ud558\uac8c \uc775\uc740 \uc7a5\uba74")
    assert plan.intent == "scene_search"
    assert plan.query_type == "visual_state"
    assert plan.weights.image > plan.weights.text


def test_analyze_query_rule_mode_avoids_gemini(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "unused")
    plan = analyze_query("\ub300\ud30c \ub123\ub294 \uc7a5\uba74", mode="rule")
    assert plan.analyzer == "rule"
    assert plan.intent == "scene_search"
