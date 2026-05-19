from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal


Intent = Literal["video_search", "scene_search", "in_video_search", "compound_scene_search", "summary"]
Scope = Literal["global", "video_id", "video_candidate"]
QueryType = Literal["recipe", "ingredient_action", "cooking_process", "visual_state", "timing", "summary"]


@dataclass
class SearchWeights:
    text: float = 0.6
    image: float = 0.4

    def normalized(self) -> "SearchWeights":
        text = max(0.0, min(1.0, float(self.text)))
        image = max(0.0, min(1.0, float(self.image)))
        total = text + image
        if total == 0:
            return SearchWeights()
        return SearchWeights(text=text / total, image=image / total)


@dataclass
class QueryPlan:
    intent: Intent = "scene_search"
    scope: Scope = "global"
    video_query: str = ""
    scene_query: str = ""
    query_type: QueryType = "ingredient_action"
    weights: SearchWeights | None = None
    needs_generation: bool = False
    generation_task: str | None = None
    analyzer: str = "rule"
    fallback_reason: str = ""
    confidence: float = 0.7
    reason: str = ""
    recipe_name_hint: str = ""

    def __post_init__(self) -> None:
        if self.weights is None:
            self.weights = SearchWeights()
        self.weights = self.weights.normalized()

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["weights"] = asdict(self.weights)
        return data


VALID_INTENTS = {"video_search", "scene_search", "in_video_search", "compound_scene_search", "summary"}
VALID_SCOPES = {"global", "video_id", "video_candidate"}
VALID_QUERY_TYPES = {"recipe", "ingredient_action", "cooking_process", "visual_state", "timing", "summary"}

VIDEO_TERMS = (
    "\uc601\uc0c1",
    "\uc1fc\uce20",
    "\ub808\uc2dc\ud53c",
    "\ub9cc\ub4dc\ub294",
    "\ucc3e\uc544",
)
SCENE_TERMS = (
    "\uc7a5\uba74",
    "\ubd80\ubd84",
    "\ub123",
    "\ubcf6",
    "\ub053",
    "\uc369",
    "\uc790\ub974",
    "\uc644\uc131",
)
PROCESS_TERMS = (
    "\ubcf6",
    "\ub053",
    "\uad7d",
    "\uc878",
    "\uc775",
    "\uc12e",
    "\ubb34\uce58",
    "\ubc84\ubb34",
    "\ube44\ube44",
    "\uc11e",
)
VISUAL_TERMS = (
    "\ubcf4\uc774\ub294",
    "\uc0c9",
    "\ubaa8\uc591",
    "\uc644\uc131",
    "\ube44\uc8fc\uc5bc",
    "\ud504\ub77c\uc774\ud32c",
    "\uadf8\ub987",
    "\ub178\ub987",
    "\ube68\uac04",
)
STATE_VISUAL_TERMS = (
    "\uc644\uc131",
    "\uadf8\ub987",
    "\ub178\ub987",
    "\uad6c\uc6cc\uc9c4",
    "\uc775\uc740",
    "\ub2f4\uae34",
)
TIMING_TERMS = (
    "\uba87 \ubd84",
    "\uc5b8\uc81c",
    "\uc21c\uc11c",
    "\uc2a4\ud47c",
    "\uc815\ub7c9",
    "\uacc4\ub7c9",
)
SUMMARY_TERMS = (
    "\uc694\uc57d",
    "\uc815\ub9ac",
    "\uc124\uba85",
    "\ucd94\ucc9c",
    "\uc7ac\ub8cc",
    "\uc21c\uc11c",
    "\uc54c\ub824\uc918",
)
IN_VIDEO_TERMS = ("\uc774 \uc601\uc0c1", "\uc548\uc5d0\uc11c", "\uc601\uc0c1\uc5d0\uc11c", "video_id", "short_")
AMBIGUOUS_CONTEXT_TERMS = ("\uadf8 \uc7a5\uba74", "\uc544\uae4c", "\uadf8\uac70", "\uc774\uac70")
DISH_NAME_SUFFIXES = ("\ubcf6\uc74c", "\uc870\ub9bc", "\ucc1c", "\uad6d", "\ud0d5", "\ucc0c\uac1c", "\uc804", "\ubb34\uce68")
VIDEO_SEARCH_PATTERNS = (
    r"(\uc601\uc0c1|\uc1fc\uce20|\ub808\uc2dc\ud53c)\s*(\ucc3e\uc544\uc918|\ucc3e\uc544|\ubcf4\uc5ec\uc918|\uac80\uc0c9)",
    r"(\uc601\uc0c1|\uc1fc\uce20|\ub808\uc2dc\ud53c)$",
)
EXPLICIT_COMPOUND_PATTERNS = (
    r"(\uc601\uc0c1|\uc1fc\uce20|\ub808\uc2dc\ud53c)\s*(\uc5d0\uc11c|\uc548\uc5d0\uc11c).+(\uc7a5\uba74|\ubd80\ubd84|\ub123|\ubcf6|\ub053|\uad7d|\uc644\uc131)",
)

VIDEO_QUERY_CLEANUP_RE = re.compile(r"(\uc601\uc0c1|\uc1fc\uce20|\ub808\uc2dc\ud53c|\ucc3e\uc544\uc918|\ucc3e\uc544|\ubcf4\uc5ec\uc918|\ubcf4\uc5ec\uc918\.?)")


def weights_for_query(query: str, query_type: QueryType | None = None) -> SearchWeights:
    if query_type == "recipe":
        return SearchWeights(0.75, 0.25)
    if query_type == "visual_state":
        return SearchWeights(0.4, 0.6)
    if query_type == "cooking_process":
        return SearchWeights(0.6, 0.4)
    if query_type == "timing":
        return SearchWeights(0.85, 0.15)
    if query_type == "summary":
        return SearchWeights(0.8, 0.2)

    visual_hits = sum(term in query for term in VISUAL_TERMS)
    timing_hits = sum(term in query for term in TIMING_TERMS)
    action_hits = sum(term in query for term in SCENE_TERMS)
    if timing_hits:
        return SearchWeights(0.85, 0.15)
    if visual_hits > action_hits:
        return SearchWeights(0.4, 0.6)
    if action_hits:
        return SearchWeights(0.65, 0.35)
    return SearchWeights(0.6, 0.4)


def _contains_any(query: str, terms: tuple[str, ...]) -> bool:
    return any(term in query for term in terms)


def _matches_any_pattern(query: str, patterns: tuple[str, ...]) -> bool:
    return any(re.search(pattern, query) for pattern in patterns)


def _is_video_search_request(query: str) -> bool:
    return _matches_any_pattern(query, VIDEO_SEARCH_PATTERNS)


def _has_explicit_compound_structure(query: str) -> bool:
    return _matches_any_pattern(query, EXPLICIT_COMPOUND_PATTERNS)


def _has_dish_name_suffix_near_video(query: str) -> bool:
    compact = re.sub(r"\s+", "", query)
    video_tokens = ("\uc601\uc0c1", "\uc1fc\uce20", "\ub808\uc2dc\ud53c")
    return any(f"{suffix}{token}" in compact for suffix in DISH_NAME_SUFFIXES for token in video_tokens)


def _split_compound_query(query: str) -> tuple[str, str]:
    for marker in ("\uc5d0\uc11c", "\uc548\uc5d0\uc11c"):
        if marker in query:
            left, right = query.split(marker, 1)
            return left.strip(), right.strip() or query
    return "", query


def _recipe_hint_from_video_query(video_query: str) -> str:
    cleaned = VIDEO_QUERY_CLEANUP_RE.sub(" ", video_query)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _query_type_for_scene_text(text: str) -> QueryType:
    has_visual_terms = _contains_any(text, VISUAL_TERMS)
    has_state_visual_terms = _contains_any(text, STATE_VISUAL_TERMS)
    has_timing_terms = _contains_any(text, TIMING_TERMS)
    has_process_terms = _contains_any(text, PROCESS_TERMS)
    has_scene_terms = _contains_any(text, SCENE_TERMS)
    if has_timing_terms:
        return "timing"
    if has_state_visual_terms:
        return "visual_state"
    if has_process_terms:
        return "cooking_process"
    if has_visual_terms and not has_scene_terms:
        return "visual_state"
    return "ingredient_action"


def rule_based_analyze(query: str, optional_video_id: str | None = None, reason: str = "") -> QueryPlan:
    normalized = query.strip()
    has_video_id = bool(optional_video_id) or bool(re.search(r"short_\d+", normalized))
    wants_summary = _contains_any(normalized, SUMMARY_TERMS) and not _contains_any(normalized, SCENE_TERMS)
    has_video_terms = _contains_any(normalized, VIDEO_TERMS)
    has_scene_terms = _contains_any(normalized, SCENE_TERMS)
    has_video_search_request = _is_video_search_request(normalized)
    has_explicit_compound = _has_explicit_compound_structure(normalized)
    has_dish_name_suffix_near_video = _has_dish_name_suffix_near_video(normalized)
    has_scene_intent_terms = has_scene_terms and not (
        has_video_search_request and not has_explicit_compound and has_dish_name_suffix_near_video
    )
    has_in_video_terms = has_video_id or _contains_any(normalized, IN_VIDEO_TERMS)
    has_ambiguous_context = _contains_any(normalized, AMBIGUOUS_CONTEXT_TERMS)
    has_visual_terms = _contains_any(normalized, VISUAL_TERMS)
    has_state_visual_terms = _contains_any(normalized, STATE_VISUAL_TERMS)
    has_timing_terms = _contains_any(normalized, TIMING_TERMS)
    has_process_terms = _contains_any(normalized, PROCESS_TERMS)

    query_type: QueryType = "ingredient_action"
    if wants_summary:
        query_type = "summary"
    elif has_timing_terms:
        query_type = "timing"
    elif has_video_search_request and not has_explicit_compound:
        query_type = "recipe"
    elif has_state_visual_terms:
        query_type = "visual_state"
    elif has_process_terms:
        query_type = "cooking_process"
    elif has_visual_terms and not has_scene_intent_terms:
        query_type = "visual_state"
    elif has_video_terms and not has_scene_intent_terms:
        query_type = "recipe"

    if wants_summary:
        intent: Intent = "summary"
        scope: Scope = "video_id" if has_in_video_terms else "global"
        video_query, scene_query = _split_compound_query(normalized)
    elif has_video_terms and has_scene_intent_terms and has_explicit_compound:
        intent = "compound_scene_search"
        scope = "video_id" if has_video_id else "video_candidate"
        video_query, scene_query = _split_compound_query(normalized)
    elif (has_in_video_terms or has_ambiguous_context) and has_scene_intent_terms:
        intent = "in_video_search"
        scope = "video_id" if has_video_id else "video_candidate"
        video_query, scene_query = _split_compound_query(normalized)
    elif has_video_terms and not has_explicit_compound:
        intent = "video_search"
        scope = "global"
        video_query, scene_query = normalized, normalized
    else:
        intent = "scene_search"
        scope = "video_id" if has_video_id else "global"
        video_query, scene_query = "", normalized

    if not scene_query:
        scene_query = normalized
    if not video_query and intent in {"video_search", "compound_scene_search"}:
        video_query = normalized
    if intent == "compound_scene_search":
        query_type = _query_type_for_scene_text(scene_query)
    recipe_name_hint = _recipe_hint_from_video_query(video_query) if video_query else ""

    return QueryPlan(
        intent=intent,
        scope=scope,
        video_query=video_query,
        scene_query=scene_query,
        query_type=query_type,
        weights=weights_for_query(normalized, query_type),
        needs_generation=intent == "summary",
        generation_task="summary_context" if intent == "summary" else None,
        analyzer="rule",
        fallback_reason=reason,
        confidence=0.75 if reason else 0.8,
        reason="Rule-based query analysis.",
        recipe_name_hint=recipe_name_hint,
    )


def _coerce_plan(data: dict[str, Any], query: str, optional_video_id: str | None) -> QueryPlan:
    fallback = rule_based_analyze(query, optional_video_id)
    weights = data.get("weights") if isinstance(data.get("weights"), dict) else {}
    intent = data.get("intent", fallback.intent)
    scope = data.get("scope", fallback.scope)
    query_type = data.get("query_type", fallback.query_type)
    raw_confidence = data.get("confidence", fallback.confidence)
    try:
        confidence = float(raw_confidence)
    except (TypeError, ValueError):
        confidence = fallback.confidence
    confidence = max(0.0, min(1.0, confidence))

    plan = QueryPlan(
        intent=intent if intent in VALID_INTENTS else fallback.intent,
        scope=scope if scope in VALID_SCOPES else fallback.scope,
        video_query=str(data.get("video_query") or fallback.video_query or ""),
        scene_query=str(data.get("scene_query") or fallback.scene_query or query),
        query_type=query_type if query_type in VALID_QUERY_TYPES else fallback.query_type,
        weights=SearchWeights(
            text=float(weights.get("text", fallback.weights.text)),
            image=float(weights.get("image", fallback.weights.image)),
        ),
        needs_generation=bool(data.get("needs_generation", fallback.needs_generation)),
        generation_task=data.get("generation_task") or fallback.generation_task,
        analyzer="gemini",
        confidence=confidence,
        reason=str(data.get("reason") or "Gemini query analysis."),
        recipe_name_hint=str(data.get("recipe_name_hint") or fallback.recipe_name_hint or ""),
    )
    return plan


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


def _cache_path() -> Path:
    configured = os.getenv("QUERY_ANALYZER_CACHE_PATH", "").strip()
    if configured:
        return Path(configured)
    return Path(tempfile.gettempdir()) / "query_analyzer_cache.jsonl"


def _cache_key(query: str, optional_video_id: str | None, model: str) -> str:
    return json.dumps(
        {"query": query.strip(), "optional_video_id": optional_video_id or "", "model": model},
        ensure_ascii=False,
        sort_keys=True,
    )


def _read_cached_plan(query: str, optional_video_id: str | None, model: str) -> QueryPlan | None:
    path = _cache_path()
    if not path.exists():
        return None
    key = _cache_key(query, optional_video_id, model)
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("key") == key and isinstance(item.get("plan"), dict):
                plan = _coerce_plan(item["plan"], query, optional_video_id)
                plan.analyzer = str(item["plan"].get("analyzer") or "cache")
                if plan.analyzer == "gemini":
                    plan.analyzer = "cache"
                return plan
    except Exception:
        return None
    return None


def _write_cached_plan(query: str, optional_video_id: str | None, model: str, plan: QueryPlan) -> None:
    path = _cache_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {"key": _cache_key(query, optional_video_id, model), "plan": plan.to_dict()},
                    ensure_ascii=False,
                )
                + "\n"
            )
    except Exception:
        return


def gemini_analyze(
    query: str,
    optional_video_id: str | None = None,
    model: str | None = None,
) -> QueryPlan:
    model = model or os.getenv("GEMINI_ANALYZER_MODEL", "gemini-2.5-flash-lite")
    cached = _read_cached_plan(query, optional_video_id, model)
    if cached is not None:
        return cached

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        return rule_based_analyze(query, optional_video_id, "GEMINI_API_KEY is not set.")

    prompt = f"""
You are a query planner for a Korean cooking shorts multimodal search system.
Return only valid JSON. Do not add markdown.

Allowed intent values: video_search, scene_search, in_video_search, compound_scene_search, summary.
Allowed scope values: global, video_id, video_candidate.
Allowed query_type values: recipe, ingredient_action, cooking_process, visual_state, timing, summary.

Rules:
- Use compound_scene_search when the query asks for a scene inside a named recipe/video.
- Use scene_search for ingredient/action/visual moment searches across all videos.
- Use video_search when the user mainly wants a relevant video.
- Use summary when the user asks to summarize, explain, recommend, or list ingredients.
- If the user says "this video", "that scene", or "earlier" without a video_id, use video_candidate scope rather than inventing an id.
- Cooking ingredient/action queries often rely on text, ASR, captions, or OCR.
- Cooking process queries include boiling, stir-frying, grilling, simmering, mixing, and plating actions.
- Visual state queries should increase image weight.
- For compound_scene_search, split the named recipe/video part into video_query and the target moment into scene_query.
- Set recipe_name_hint to only the recipe or dish name when one is mentioned, without words like 영상, 쇼츠, 레시피, 찾아줘.
- Use confidence between 0 and 1 and include a short reason.
- If a query says "영상 찾아줘", "쇼츠 찾아줘", or "레시피 찾아줘", prefer video_search unless it clearly says "영상에서 ... 장면/부분".
- Dish names that contain action-like suffixes such as 볶음, 조림, 찜, 국, 탕, 찌개, 전, or 무침 are still recipe/video queries when the user asks for a video.

Examples:
User query: 김치찌개 영상 찾아줘
JSON: {{"intent":"video_search","scope":"global","video_query":"김치찌개 영상","scene_query":"김치찌개 영상","query_type":"recipe","weights":{{"text":0.75,"image":0.25}},"needs_generation":false,"generation_task":null,"confidence":0.9,"reason":"The user is asking for a recipe video.","recipe_name_hint":"김치찌개"}}

User query: 김치볶음 영상 찾아줘
JSON: {{"intent":"video_search","scope":"global","video_query":"김치볶음 영상","scene_query":"김치볶음 영상","query_type":"recipe","weights":{{"text":0.75,"image":0.25}},"needs_generation":false,"generation_task":null,"confidence":0.9,"reason":"볶음 is part of the dish name and the user asks for a video.","recipe_name_hint":"김치볶음"}}

User query: 대파 넣는 장면
JSON: {{"intent":"scene_search","scope":"global","video_query":"","scene_query":"대파 넣는 장면","query_type":"ingredient_action","weights":{{"text":0.65,"image":0.35}},"needs_generation":false,"generation_task":null,"confidence":0.9,"reason":"The user is asking for an ingredient-action moment.","recipe_name_hint":""}}

User query: 감자조림 영상에서 간장 넣는 장면
JSON: {{"intent":"compound_scene_search","scope":"video_candidate","video_query":"감자조림 영상","scene_query":"간장 넣는 장면","query_type":"ingredient_action","weights":{{"text":0.65,"image":0.35}},"needs_generation":false,"generation_task":null,"confidence":0.9,"reason":"The user asks for a moment inside a named recipe video.","recipe_name_hint":"감자조림"}}

User query: 냄비에서 끓이는 장면
JSON: {{"intent":"scene_search","scope":"global","video_query":"","scene_query":"냄비에서 끓이는 장면","query_type":"cooking_process","weights":{{"text":0.6,"image":0.4}},"needs_generation":false,"generation_task":null,"confidence":0.85,"reason":"The user is asking for a cooking-process moment.","recipe_name_hint":""}}

User query: {query}
Optional video_id: {optional_video_id or ""}

JSON schema:
{{
  "intent": "...",
  "scope": "...",
  "video_query": "...",
  "scene_query": "...",
  "query_type": "...",
  "weights": {{"text": 0.6, "image": 0.4}},
  "needs_generation": false,
  "generation_task": null,
  "confidence": 0.8,
  "reason": "...",
  "recipe_name_hint": "..."
}}
""".strip()

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=model, contents=prompt)
        text = getattr(response, "text", "") or ""
        plan = _coerce_plan(_extract_json(text), query, optional_video_id)
        _write_cached_plan(query, optional_video_id, model, plan)
        return plan
    except Exception as exc:
        plan = rule_based_analyze(query, optional_video_id, f"Gemini analyzer failed: {type(exc).__name__}: {exc}")
        _write_cached_plan(query, optional_video_id, model, plan)
        return plan


def analyze_query(query: str, optional_video_id: str | None = None, mode: str | None = None) -> QueryPlan:
    analyzer_mode = (mode or os.getenv("QUERY_ANALYZER_MODE", "gemini")).strip().lower()
    if analyzer_mode in {"rule", "rule-only", "rules"}:
        return rule_based_analyze(query, optional_video_id)
    return gemini_analyze(query, optional_video_id)
