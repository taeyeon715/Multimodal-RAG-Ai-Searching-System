from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Any

from src.index.build_index import COLLECTION_NAME
from src.search.dedup import dedup_adjacent
from src.search.fusion import ScoredCandidate
from src.search.hybrid_search import hybrid_search, text_search
from src.search.query_analyzer import QueryPlan, analyze_query

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

    from src.models.bge_encoder import BGEEncoder
    from src.models.siglip_encoder import SigLIPEncoder


INGREDIENT_LEXICAL_BONUS = 0.15

INGREDIENT_ALIASES = {
    "간장": ["간장", "진간장", "국간장", "양조간장"],
    "고추장": ["고추장"],
    "고춧가루": ["고춧가루", "고추가루"],
    "대파": ["대파", "파"],
    "김치": ["김치"],
    "두부": ["두부"],
    "계란": ["계란"],
    "마늘": ["마늘"],
    "양파": ["양파"],
    "된장": ["된장"],
}


@dataclass
class VideoCandidate:
    video_id: str
    recipe_name: str
    score: float
    scene_count: int = 1
    youtube_url: str = ""
    recipe_match_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class UnifiedSearchResult:
    plan: QueryPlan
    scenes: list[ScoredCandidate]
    videos: list[VideoCandidate]
    answer_context: str = ""
    result_type: str = "scene"
    top_score: float = 0.0
    is_low_confidence: bool = False
    message: str = ""


def _normalize_recipe_text(value: str) -> str:
    value = re.sub(r"[\s_-]+", "", value)
    return value.replace("요리", "").replace("영상", "").replace("쇼츠", "").replace("레시피", "")


def _recipe_match_boost(recipe_name: str, hint: str) -> float:
    if not hint:
        return 0.0
    recipe = _normalize_recipe_text(recipe_name)
    target = _normalize_recipe_text(hint)
    if not recipe or not target:
        return 0.0
    if recipe == target:
        return 1.0
    if target in recipe or recipe in target:
        return 0.7
    return 0.0


def _video_candidates_from_results(
    results: list[Any],
    limit: int = 5,
    recipe_name_hint: str = "",
    prioritize_recipe_match: bool = False,
    use_recipe_boost: bool = True,
) -> list[VideoCandidate]:
    grouped: dict[str, VideoCandidate] = {}
    for item in results:
        payload = dict(item.payload or {})
        video_id = str(payload.get("video_id", ""))
        if not video_id:
            continue
        recipe_name = str(payload.get("recipe_name", ""))
        boost = _recipe_match_boost(recipe_name, recipe_name_hint) if use_recipe_boost else 0.0
        score = float(getattr(item, "score", 0.0)) + boost
        current = grouped.get(video_id)
        if current is None:
            grouped[video_id] = VideoCandidate(
                video_id=video_id,
                recipe_name=recipe_name,
                score=score,
                scene_count=1,
                youtube_url=str(payload.get("youtube_url", "")),
                recipe_match_score=boost,
            )
        else:
            current.score = max(current.score, score)
            current.scene_count += 1
            current.recipe_match_score = max(current.recipe_match_score, boost)
            if not current.youtube_url:
                current.youtube_url = str(payload.get("youtube_url", ""))
    if prioritize_recipe_match and recipe_name_hint and use_recipe_boost:
        return sorted(
            grouped.values(),
            key=lambda item: (item.recipe_match_score > 0, item.recipe_match_score, item.score),
            reverse=True,
        )[:limit]
    return sorted(grouped.values(), key=lambda item: item.score, reverse=True)[:limit]


def _video_candidates_from_scenes(scenes: list[ScoredCandidate], limit: int = 5) -> list[VideoCandidate]:
    grouped: dict[str, VideoCandidate] = {}
    for item in scenes:
        payload = item.payload
        video_id = str(payload.get("video_id", ""))
        if not video_id:
            continue
        current = grouped.get(video_id)
        if current is None:
            grouped[video_id] = VideoCandidate(
                video_id=video_id,
                recipe_name=str(payload.get("recipe_name", "")),
                score=float(item.hybrid_score),
                scene_count=1,
                youtube_url=str(payload.get("youtube_url", "")),
            )
        else:
            current.score = max(current.score, float(item.hybrid_score))
            current.scene_count += 1
    return sorted(grouped.values(), key=lambda item: item.score, reverse=True)[:limit]


def _answer_context(plan: QueryPlan, scenes: list[ScoredCandidate]) -> str:
    if not plan.needs_generation:
        return ""
    lines = ["Generation-ready context from retrieved scenes:"]
    for idx, scene in enumerate(scenes[:8], start=1):
        p = scene.payload
        lines.append(
            (
                f"{idx}. video_id={p.get('video_id', '')}, recipe={p.get('recipe_name', '')}, "
                f"time={p.get('start_time', '')}-{p.get('end_time', '')}, caption={p.get('caption', '')}"
            )
        )
    return "\n".join(lines)


def _merge_scene_results(groups: list[list[ScoredCandidate]], top_k: int) -> list[ScoredCandidate]:
    merged: list[ScoredCandidate] = []
    for group in groups:
        merged.extend(group)
    merged.sort(key=lambda item: item.hybrid_score, reverse=True)
    return dedup_adjacent(merged, top_k=top_k)


def _merge_prioritized_scene_results(
    groups: list[tuple[bool, list[ScoredCandidate]]],
    top_k: int,
) -> list[ScoredCandidate]:
    priority: list[ScoredCandidate] = []
    secondary: list[ScoredCandidate] = []
    for is_priority, group in groups:
        if is_priority:
            priority.extend(group)
        else:
            secondary.extend(group)

    priority.sort(key=lambda item: item.hybrid_score, reverse=True)
    secondary.sort(key=lambda item: item.hybrid_score, reverse=True)

    merged = dedup_adjacent(priority, top_k=top_k)
    if len(merged) >= top_k:
        return merged

    existing_ids = {item.point_id for item in merged}
    for candidate in dedup_adjacent(secondary, top_k=top_k * 2):
        if candidate.point_id in existing_ids:
            continue
        merged.append(candidate)
        existing_ids.add(candidate.point_id)
        if len(merged) >= top_k:
            break
    return merged


def _ingredient_terms_from_scene_query(scene_query: str) -> list[str]:
    normalized = re.sub(r"\s+", "", scene_query)
    for ingredient, aliases in INGREDIENT_ALIASES.items():
        if ingredient in normalized:
            return aliases
    return []


def _apply_ingredient_lexical_bonus(
    candidates: list[ScoredCandidate],
    scene_query: str,
    bonus: float = INGREDIENT_LEXICAL_BONUS,
) -> list[ScoredCandidate]:
    terms = _ingredient_terms_from_scene_query(scene_query)
    if not terms:
        return candidates
    for candidate in candidates:
        caption = str(candidate.payload.get("caption", ""))
        if any(term in caption for term in terms):
            candidate.hybrid_score += bonus
    return sorted(candidates, key=lambda item: item.hybrid_score, reverse=True)


def _scene_weights_for_plan(plan: QueryPlan) -> tuple[float, float]:
    if plan.intent == "compound_scene_search" and plan.query_type == "ingredient_action":
        return 0.8, 0.2
    return plan.weights.text, plan.weights.image


def _top_score(scenes: list[ScoredCandidate], videos: list[VideoCandidate]) -> float:
    scene_score = float(scenes[0].hybrid_score) if scenes else 0.0
    video_score = float(videos[0].score) if videos else 0.0
    return max(scene_score, video_score)


def _low_confidence(score: float, has_results: bool) -> bool:
    return (not has_results) or score < 0.2


def _message_for(result_type: str, plan: QueryPlan, has_results: bool, low_confidence: bool) -> str:
    if not has_results:
        return "No exact result was found. Showing no candidates for this query."
    if low_confidence:
        return "The match confidence is low. Treat the results below as nearby candidates."
    if result_type == "video":
        return "Video-level query detected. Showing the best video candidate first."
    if result_type == "compound":
        return "Compound query detected. Showing a matched video and the best moment inside it."
    if result_type == "in_video":
        return "In-video query detected. Showing the best moment within the selected video context."
    if result_type == "summary":
        return "Summary-style query detected. Showing retrieval context for a later answer-generation step."
    return "Scene-level query detected. Showing the best matching moment first."


def _build_result(
    plan: QueryPlan,
    scenes: list[ScoredCandidate],
    videos: list[VideoCandidate],
    result_type: str,
) -> UnifiedSearchResult:
    score = _top_score(scenes, videos)
    has_results = bool(scenes or videos)
    low_confidence = _low_confidence(score, has_results)
    return UnifiedSearchResult(
        plan=plan,
        scenes=scenes,
        videos=videos,
        answer_context=_answer_context(plan, scenes),
        result_type=result_type,
        top_score=score,
        is_low_confidence=low_confidence,
        message=_message_for(result_type, plan, has_results, low_confidence),
    )


def unified_search(
    client: QdrantClient,
    bge: BGEEncoder,
    siglip: SigLIPEncoder,
    query: str,
    collection_name: str = COLLECTION_NAME,
    top_k: int = 5,
    optional_video_id: str | None = None,
    use_recipe_boost: bool = True,
) -> UnifiedSearchResult:
    plan = analyze_query(query, optional_video_id)
    weights = plan.weights
    scene_alpha, scene_beta = _scene_weights_for_plan(plan)
    scene_query = plan.scene_query or query
    video_filter = optional_video_id.strip() if optional_video_id else None

    if video_filter:
        scenes = hybrid_search(
            client,
            bge,
            siglip,
            scene_query,
            collection_name,
            top_k=top_k,
            alpha=scene_alpha,
            beta=scene_beta,
            video_id=video_filter,
        )
        videos = _video_candidates_from_scenes(scenes)
        result_type = "summary" if plan.intent == "summary" else "in_video"
        return _build_result(plan, scenes, videos, result_type)

    if plan.intent == "video_search":
        raw = text_search(client, bge, plan.video_query or query, collection_name, top_n=max(top_k * 4, 20))
        videos = _video_candidates_from_results(
            raw,
            limit=top_k,
            recipe_name_hint=plan.recipe_name_hint,
            use_recipe_boost=use_recipe_boost,
        )
        scenes = hybrid_search(
            client,
            bge,
            siglip,
            plan.video_query or query,
            collection_name,
            top_k=top_k,
            alpha=weights.text,
            beta=weights.image,
        )
        return _build_result(plan, scenes, videos, "video")

    if plan.intent == "compound_scene_search" and plan.scope == "video_candidate":
        raw_videos = text_search(client, bge, plan.video_query or query, collection_name, top_n=30)
        videos = _video_candidates_from_results(
            raw_videos,
            limit=3,
            recipe_name_hint=plan.recipe_name_hint,
            prioritize_recipe_match=use_recipe_boost,
            use_recipe_boost=use_recipe_boost,
        )
        scene_groups = []
        for video in videos:
            group = hybrid_search(
                client,
                bge,
                siglip,
                scene_query,
                collection_name,
                top_k=top_k,
                alpha=scene_alpha,
                beta=scene_beta,
                video_id=video.video_id,
            )
            if plan.query_type == "ingredient_action":
                group = _apply_ingredient_lexical_bonus(group, scene_query)
            scene_groups.append((use_recipe_boost and video.recipe_match_score > 0, group))
        scenes = _merge_prioritized_scene_results(scene_groups, top_k)
        return _build_result(plan, scenes, videos, "compound")

    scenes = hybrid_search(
        client,
        bge,
        siglip,
        scene_query,
        collection_name,
        top_k=top_k,
        alpha=weights.text,
        beta=weights.image,
    )
    videos = _video_candidates_from_scenes(scenes)
    result_type = "summary" if plan.intent == "summary" else "scene"
    return _build_result(plan, scenes, videos, result_type)
