from __future__ import annotations

import os
import shutil
import subprocess
import time
from html import escape
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import gradio as gr
import pandas as pd

from src.index.build_index import COLLECTION_NAME
from src.search.unified_search import UnifiedSearchResult, unified_search


DISPLAY_COLUMNS = [
    "rank",
    "recipe_name",
    "video_id",
    "time",
    "caption",
    "text_score",
    "image_score",
    "hybrid_score",
    "youtube_url",
]

EXAMPLE_QUERIES = [
    "돌솥비빔밥 영상 찾아줘",
    "대파 넣는 장면",
    "감자조림 영상에서 간장 넣는 장면",
    "어묵볶음 영상에서 간장 넣는 장면",
]

DEFAULT_QUERY = "대파 넣는 장면"
CLIP_DIR = Path("/tmp/cooking_search_clips")
FRAME_CACHE_DIR = Path("/tmp/cooking_search_frames")


def format_result(candidate: Any, rank: int) -> dict[str, Any]:
    payload = dict(candidate.payload or {})
    start_time = float(payload.get("start_time", 0.0) or 0.0)
    end_time = float(payload.get("end_time", payload.get("current_time", start_time)) or start_time)
    return {
        "rank": rank,
        "segment_id": payload.get("segment_id", ""),
        "recipe_name": payload.get("recipe_name", ""),
        "video_id": payload.get("video_id", ""),
        "time": f"{start_time:.1f}s - {end_time:.1f}s",
        "caption": payload.get("caption", ""),
        "text_score": round(float(getattr(candidate, "text_score", 0.0)), 4),
        "image_score": round(float(getattr(candidate, "image_score", 0.0)), 4),
        "hybrid_score": round(float(getattr(candidate, "hybrid_score", getattr(candidate, "score", 0.0))), 4),
        "youtube_url": payload.get("youtube_url", ""),
        "frame_path": payload.get("frame_path", ""),
        "video_path": payload.get("video_path", ""),
        "start_time": start_time,
        "end_time": end_time,
        "current_time": float(payload.get("current_time", start_time) or start_time),
    }


def make_top_card(
    row: dict[str, Any] | None,
    result: UnifiedSearchResult,
    clip_message: str = "",
) -> str:
    if not row:
        return f"### 대표 장면 없음\n\n{result.message or '검색 결과가 없습니다.'}"

    title_by_type = {
        "compound": "매칭된 영상 안의 대표 장면",
        "in_video": "선택한 영상 안의 대표 장면",
        "summary": "요약용 검색 근거",
        "scene": "대표 장면",
    }
    title = title_by_type.get(result.result_type, "대표 장면")
    confidence_label = "후보" if result.is_low_confidence else "매칭"

    lines = [
        f"### {title}: {row.get('recipe_name') or '(no recipe name)'}",
        f"- **상태:** {confidence_label}",
        f"- **메시지:** {result.message}",
        f"- **video_id:** `{row.get('video_id', '')}`",
        f"- **시간:** {row.get('time', '')}",
        f"- **캡션:** {row.get('caption', '')}",
        (
            "- **점수:** "
            f"hybrid `{row.get('hybrid_score', 0)}` / "
            f"text `{row.get('text_score', 0)}` / "
            f"image `{row.get('image_score', 0)}`"
        ),
    ]
    youtube_url = row.get("youtube_url")
    if youtube_url:
        lines.append(f"- **YouTube:** {youtube_url}")
    if clip_message:
        lines.append(f"- **클립:** {clip_message}")
    return "\n".join(lines)


def make_video_top_card(result: UnifiedSearchResult) -> str:
    if not result.videos:
        return f"### 대표 영상 없음\n\n{result.message or '영상 검색 결과가 없습니다.'}"

    video = result.videos[0]
    confidence_label = "후보" if result.is_low_confidence else "매칭"
    lines = [
        f"### 대표 영상: {video.recipe_name or '(no recipe name)'}",
        f"- **상태:** {confidence_label}",
        f"- **메시지:** {result.message}",
        f"- **video_id:** `{video.video_id}`",
        f"- **점수:** `{video.score:.4f}`",
        f"- **근거 장면 수:** `{video.scene_count}`",
    ]
    if video.youtube_url:
        lines.append(f"- **YouTube:** {video.youtube_url}")
    lines.append("")
    lines.append("아래 탭에서 이 영상의 근거 장면을 확인할 수 있습니다.")
    return "\n".join(lines)


def make_summary_top_card(result: UnifiedSearchResult, row: dict[str, Any] | None) -> str:
    lines = [
        "### 요약/추천 근거",
        f"- **메시지:** {result.message}",
        "- **생성:** 검색된 장면을 바탕으로 답변을 준비합니다.",
    ]
    if row:
        lines.extend(
            [
                f"- **top video_id:** `{row.get('video_id', '')}`",
                f"- **대표 시간:** {row.get('time', '')}",
                f"- **대표 캡션:** {row.get('caption', '')}",
            ]
        )
    return "\n".join(lines)


def make_videos_card(result: UnifiedSearchResult) -> str:
    if not result.videos:
        return "관련 영상이 없습니다."
    lines = ["### 관련 영상"]
    for idx, video in enumerate(result.videos, start=1):
        title = video.recipe_name or "(no recipe name)"
        line = f"{idx}. **{title}** - `{video.video_id}` - score `{video.score:.4f}`"
        if video.scene_count:
            line += f" - scenes `{video.scene_count}`"
        if video.youtube_url:
            line += f" - {video.youtube_url}"
        lines.append(line)
    return "\n".join(lines)


def make_analysis_summary(result: UnifiedSearchResult | None) -> str:
    if result is None:
        return "### Analyzer\n\n검색을 실행하면 질의 분석 요약이 표시됩니다."

    plan = result.plan
    return "\n".join(
        [
            "### Analyzer",
            f"- **intent:** `{plan.intent}`",
            f"- **query_type:** `{plan.query_type}`",
            f"- **scope:** `{plan.scope}`",
            f"- **recipe_name_hint:** {plan.recipe_name_hint or '(none)'}",
            f"- **weights:** text `{plan.weights.text:.2f}` / image `{plan.weights.image:.2f}`",
            f"- **confidence:** `{plan.confidence:.2f}`",
        ]
    )


def make_debug_card(result: UnifiedSearchResult) -> str:
    plan = result.plan
    lines = [
        "### Analyzer Debug",
        f"- **analyzer:** `{plan.analyzer}`",
        f"- **intent:** `{plan.intent}`",
        f"- **scope:** `{plan.scope}`",
        f"- **query_type:** `{plan.query_type}`",
        f"- **video_query:** {plan.video_query or '(none)'}",
        f"- **scene_query:** {plan.scene_query or '(none)'}",
        f"- **recipe_name_hint:** {plan.recipe_name_hint or '(none)'}",
        f"- **weights:** text `{plan.weights.text:.2f}` / image `{plan.weights.image:.2f}`",
        f"- **confidence:** `{plan.confidence:.2f}`",
        f"- **reason:** {plan.reason or '(none)'}",
        f"- **needs_generation:** `{plan.needs_generation}`",
        f"- **result_type:** `{result.result_type}`",
        f"- **top_score:** `{result.top_score:.4f}`",
        f"- **low_confidence:** `{result.is_low_confidence}`",
        f"- **message:** {result.message}",
    ]
    if plan.fallback_reason:
        lines.append(f"- **fallback:** {plan.fallback_reason}")
    if result.answer_context:
        lines.extend(["", "### Answer-Ready Context", "```text", result.answer_context, "```"])
    return "\n".join(lines)


def make_performance_card(
    *,
    collection_name: str,
    analyzer_mode: str,
    latency_seconds: float,
    result: UnifiedSearchResult | None = None,
    row_count: int = 0,
    error: Exception | None = None,
) -> str:
    lines = [
        "### 실행 상태",
        f"- **collection:** `{collection_name}`",
        f"- **analyzer mode:** `{analyzer_mode}`",
        f"- **latency:** `{latency_seconds:.2f}s`",
        f"- **result count:** `{row_count}`",
    ]
    if result is not None:
        lines.extend(
            [
                f"- **result_type:** `{result.result_type}`",
                f"- **top_score:** `{result.top_score:.4f}`",
                f"- **low_confidence:** `{result.is_low_confidence}`",
            ]
        )
    if error is not None:
        lines.extend(
            [
                "- **status:** `failed`",
                f"- **error:** `{type(error).__name__}: {error}`",
            ]
        )
    else:
        lines.append("- **status:** `ok`")
    return "\n".join(lines)


def make_chat_turn(
    history: list[dict[str, str]] | None,
    query: str,
    result: UnifiedSearchResult | None,
    error: Exception | None = None,
) -> list[dict[str, str]]:
    messages = list(history or [])
    messages.append({"role": "user", "content": query or "(empty query)"})
    if error is not None:
        content = f"검색에 실패했습니다: {type(error).__name__}: {error}"
    elif result is None:
        content = "검색 결과가 없습니다."
    else:
        confidence = "낮은 신뢰도 후보" if result.is_low_confidence else "매칭 결과"
        content = f"{result.message or '검색을 완료했습니다.'}\n\n결과 유형: `{result.result_type}` / 상태: {confidence}"
    messages.append({"role": "assistant", "content": content})
    return messages


def make_error_outputs(
    *,
    query: str,
    history: list[dict[str, str]] | None,
    error: Exception,
    collection_name: str,
    analyzer_mode: str,
    latency_seconds: float,
) -> tuple[
    list[dict[str, str]],
    str,
    str,
    str | None,
    float,
    str,
    str,
    pd.DataFrame,
    list[str],
    str | None,
    str,
    str,
]:
    empty = pd.DataFrame(columns=DISPLAY_COLUMNS)
    status = f"검색 실패: `{type(error).__name__}: {error}`"
    performance = make_performance_card(
        collection_name=collection_name,
        analyzer_mode=analyzer_mode,
        latency_seconds=latency_seconds,
        error=error,
    )
    return (
        make_chat_turn(history, query, None, error),
        status,
        "### 대표 결과\n\n검색 중 오류가 발생했습니다.",
        make_youtube_embed_html(None),
        0.0,
        "### Analyzer\n\n검색 중 오류가 발생해 분석 결과를 표시할 수 없습니다.",
        "관련 영상이 없습니다.",
        empty,
        [],
        None,
        "",
        performance,
    )


def create_clip(row: dict[str, Any] | None) -> tuple[str | None, str]:
    if not row:
        return None, ""

    video_path = str(row.get("video_path", ""))
    if not video_path or not os.path.exists(video_path):
        return None, "원본 mp4를 찾지 못했습니다. 표와 프레임 근거만 표시합니다."

    start = max(0.0, float(row.get("start_time", 0.0)) - 1.5)
    end = float(row.get("end_time", row.get("current_time", start + 3.0))) + 1.5
    if end <= start:
        end = start + 3.0

    CLIP_DIR.mkdir(parents=True, exist_ok=True)
    segment_id = str(row.get("segment_id", "clip")).replace("/", "_").replace("\\", "_")
    clip_path = CLIP_DIR / f"{segment_id}_{start:.1f}_{end:.1f}.mp4"

    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        str(start),
        "-to",
        str(end),
        "-i",
        video_path,
        "-vcodec",
        "libx264",
        "-acodec",
        "aac",
        "-movflags",
        "+faststart",
        str(clip_path),
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except Exception as exc:
        return None, f"클립 생성 실패: {exc}"
    if result.returncode != 0 or not clip_path.exists():
        return None, "ffmpeg 실행에 실패했습니다. 표와 프레임 근거만 표시합니다."
    return str(clip_path), "Top-1 미리보기 클립을 생성했습니다."


def extract_youtube_video_id(youtube_url: str = "", video_id: str = "") -> str:
    """Return a YouTube video id from a URL or already-normalized id."""
    raw_video_id = str(video_id or "").strip()
    if raw_video_id and not raw_video_id.startswith("short_"):
        return raw_video_id

    url = str(youtube_url or "").strip()
    if not url:
        return ""

    parsed = urlparse(url)
    host = parsed.netloc.lower()
    path_parts = [part for part in parsed.path.split("/") if part]
    if "youtu.be" in host and path_parts:
        return path_parts[0]
    if "youtube.com" in host:
        query_video_id = parse_qs(parsed.query).get("v", [""])[0]
        if query_video_id:
            return query_video_id
        if path_parts and path_parts[0] in {"embed", "shorts"} and len(path_parts) > 1:
            return path_parts[1]
    return ""


def make_youtube_embed_html(row: dict[str, Any] | None) -> str:
    if not row:
        return "<p>대표 결과가 없어 YouTube 미리보기를 표시할 수 없습니다.</p>"

    resolved_video_id = extract_youtube_video_id(
        youtube_url=str(row.get("youtube_url", "")),
        video_id=str(row.get("video_id", "")),
    )
    if not resolved_video_id:
        return "<p>YouTube video_id를 찾지 못했습니다. 표와 프레임 근거를 확인하세요.</p>"

    start_time = max(0, int(float(row.get("start_time", 0.0) or 0.0)))
    label = escape(f"{row.get('recipe_name', '')} / {row.get('video_id', '')} / {row.get('time', '')}")
    embed_url = f"https://www.youtube.com/embed/{resolved_video_id}?start={start_time}&rel=0"
    watch_url = f"https://www.youtube.com/watch?v={resolved_video_id}&t={start_time}s"
    return f"""
<div style="width: 100%;">
  <p><strong>YouTube timestamp preview</strong><br>{label}</p>
  <iframe
    src="{embed_url}"
    title="YouTube timestamp preview"
    style="width: 100%; aspect-ratio: 16 / 9; border: 0; border-radius: 8px;"
    allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share"
    allowfullscreen>
  </iframe>
  <p><a href="{watch_url}" target="_blank" rel="noopener noreferrer">YouTube에서 {start_time}s부터 열기</a></p>
</div>
""".strip()


def prepare_youtube_embed(row: dict[str, Any] | None) -> tuple[str, float, str]:
    if not row:
        return make_youtube_embed_html(None), 0.0, "대표 결과가 없어 YouTube 미리보기를 표시할 수 없습니다."

    resolved_video_id = extract_youtube_video_id(
        youtube_url=str(row.get("youtube_url", "")),
        video_id=str(row.get("video_id", "")),
    )
    if not resolved_video_id:
        return make_youtube_embed_html(row), 0.0, "YouTube video_id를 찾지 못했습니다."

    start = max(0.0, float(row.get("start_time", 0.0) or 0.0))
    return make_youtube_embed_html(row), start, f"YouTube 영상을 {start:.1f}s 위치부터 표시합니다."


def make_full_video_html(row: dict[str, Any] | None) -> str:
    return make_youtube_embed_html(row)


def prepare_full_video_seek(row: dict[str, Any] | None) -> tuple[str, float, str]:
    return prepare_youtube_embed(row)


def cache_frame_for_gradio(frame_path: str, rank: int) -> str | None:
    if not frame_path or not os.path.exists(frame_path):
        return None

    FRAME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    source = Path(frame_path)
    target = FRAME_CACHE_DIR / f"{rank:02d}_{source.name}"
    try:
        shutil.copy2(source, target)
    except OSError:
        return None
    return str(target)


def create_app(
    collection_name: str = COLLECTION_NAME,
    adapter_path: str | None = None,
) -> gr.Blocks:
    from src.generation.answer_generator import generate_answer
    from src.index.qdrant_client import get_qdrant_client
    from src.models.bge_encoder import BGEEncoder
    from src.models.siglip_encoder import SigLIPEncoder

    adapter_path = adapter_path or os.getenv("SIGLIP_ADAPTER_PATH")
    if not adapter_path:
        raise ValueError("SIGLIP adapter path is required. Set SIGLIP_ADAPTER_PATH.")

    client = get_qdrant_client()
    bge = BGEEncoder()
    siglip = SigLIPEncoder(adapter_path=adapter_path)

    def run(
        query: str,
        top_k: int,
        video_id: str,
        show_debug: bool,
        history: list[dict[str, str]] | None,
    ) -> tuple[
        list[dict[str, str]],
        str,
        str,
        str | None,
        float,
        str,
        str,
        pd.DataFrame,
        list[str],
        str | None,
        str,
        str,
    ]:
        started_at = time.perf_counter()
        analyzer_mode = os.getenv("QUERY_ANALYZER_MODE", "rule")
        try:
            result = unified_search(
                client,
                bge,
                siglip,
                query,
                collection_name,
                top_k=top_k,
                optional_video_id=video_id.strip() or None,
            )
            rows = [format_result(item, i + 1) for i, item in enumerate(result.scenes)]
        except Exception as exc:
            return make_error_outputs(
                query=query,
                history=history,
                error=exc,
                collection_name=collection_name,
                analyzer_mode=analyzer_mode,
                latency_seconds=time.perf_counter() - started_at,
            )

        frames = [
            cached
            for row in rows
            if (cached := cache_frame_for_gradio(str(row.get("frame_path", "")), int(row.get("rank", 0))))
        ]
        table = pd.DataFrame(rows)
        table = pd.DataFrame(columns=DISPLAY_COLUMNS) if table.empty else table[DISPLAY_COLUMNS]

        top_row = rows[0] if rows else None
        if result.result_type == "video":
            clip_path = None
            top_card = make_video_top_card(result)
        elif result.result_type == "summary":
            clip_path = None
            top_card = make_summary_top_card(result, top_row)
        else:
            clip_path, clip_message = create_clip(top_row)
            top_card = make_top_card(top_row, result, clip_message)

        generated_answer = generate_answer(query, result) if result.result_type == "summary" else ""
        if generated_answer:
            top_card = f"{top_card}\n\n### 생성 답변\n\n{generated_answer}"
        youtube_embed_html, full_video_start, full_video_message = prepare_youtube_embed(top_row)
        if full_video_message:
            top_card = f"{top_card}\n\n- **YouTube 미리보기:** {full_video_message}"
        videos_card = make_videos_card(result)
        analysis_summary = make_analysis_summary(result)
        debug_card = make_debug_card(result) if show_debug else analysis_summary
        latency = time.perf_counter() - started_at
        performance = make_performance_card(
            collection_name=collection_name,
            analyzer_mode=analyzer_mode,
            latency_seconds=latency,
            result=result,
            row_count=len(rows),
        )
        status = f"검색 완료: `{result.result_type}` / {len(rows)}개 장면 / {latency:.2f}s"
        return (
            make_chat_turn(history, query, result),
            status,
            top_card,
            youtube_embed_html,
            full_video_start,
            analysis_summary,
            videos_card,
            table,
            frames,
            clip_path,
            debug_card,
            performance,
        )

    analyzer_mode = os.getenv("QUERY_ANALYZER_MODE", "rule")
    with gr.Blocks(title="Cooking Shorts Multimodal Search") as demo:
        gr.Markdown("# Cooking Shorts Multimodal Search")
        status = gr.Markdown(
            f"**Collection:** `{collection_name}`  |  **Analyzer mode:** `{analyzer_mode}`  |  **상태:** 데모 준비 완료"
        )
        with gr.Row():
            with gr.Column(scale=4, min_width=360):
                gr.Markdown("## 검색")
                chatbot = gr.Chatbot(label="검색 대화", type="messages", height=280)
                query = gr.Textbox(label="질문", value=DEFAULT_QUERY, lines=2)
                with gr.Row():
                    for example in EXAMPLE_QUERIES:
                        gr.Button(example, size="sm").click(lambda value=example: value, outputs=query)
                with gr.Row():
                    top_k = gr.Slider(1, 10, value=5, step=1, label="Top K")
                    video_id = gr.Textbox(label="특정 video_id", placeholder="short_001")
                show_debug = gr.Checkbox(value=False, label="상세 Analyzer Debug 표시")
                button = gr.Button("검색", variant="primary")
                analysis_summary = gr.Markdown(make_analysis_summary(None), label="Analyzer")

            with gr.Column(scale=6, min_width=520):
                gr.Markdown("## 대표 영상")
                clip = gr.Video(label="Top-1 clip preview")
                youtube_embed = gr.HTML(label="YouTube timestamp preview")
                full_video_start = gr.Number(value=0, visible=False)
                top_card = gr.Markdown(label="대표 결과")

        with gr.Tabs():
            with gr.Tab("근거 장면"):
                table = gr.Dataframe(label="Related Scenes", wrap=True, interactive=False)
            with gr.Tab("프레임"):
                gallery = gr.Gallery(label="Representative Frames")
            with gr.Tab("관련 영상"):
                videos_card = gr.Markdown(label="Related Videos")
            with gr.Tab("Analyzer Debug"):
                debug_card = gr.Markdown(label="Analyzer Debug")
            with gr.Tab("Performance"):
                performance = gr.Markdown(label="실행 상태")

        run_inputs = [query, top_k, video_id, show_debug, chatbot]
        run_outputs = [
            chatbot,
            status,
            top_card,
            youtube_embed,
            full_video_start,
            analysis_summary,
            videos_card,
            table,
            gallery,
            clip,
            debug_card,
            performance,
        ]
        button.click(run, inputs=run_inputs, outputs=run_outputs)
        query.submit(run, inputs=run_inputs, outputs=run_outputs)
    return demo


def create_preview_app() -> gr.Blocks:
    sample_row = {
        "rank": 1,
        "recipe_name": "YouTube playlist preview",
        "video_id": "cDzhaHCTlNU",
        "time": "12.0s - 20.0s",
        "caption": "Whisper ASR로 생성될 장면 캡션 예시입니다.",
        "text_score": 0.91,
        "image_score": 0.72,
        "hybrid_score": 0.84,
        "youtube_url": "https://www.youtube.com/watch?v=cDzhaHCTlNU&list=PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd",
        "start_time": 12.0,
    }
    table = pd.DataFrame([{key: sample_row[key] for key in DISPLAY_COLUMNS}])
    with gr.Blocks(title="Cooking Shorts Multimodal Search Preview") as demo:
        gr.Markdown("# Cooking Shorts Multimodal Search")
        gr.Markdown("**Preview mode:** Qdrant와 모델을 연결하지 않고 로컬 UI만 확인합니다.")
        with gr.Row():
            with gr.Column(scale=4, min_width=360):
                query = gr.Textbox(label="질문", value="이 재생목록에서 양념 넣는 장면 찾아줘", lines=2)
                gr.Slider(1, 10, value=5, step=1, label="Top K")
                gr.Textbox(label="특정 video_id", placeholder="cDzhaHCTlNU")
                gr.Markdown(
                    "### Analyzer\n"
                    "- **intent:** `scene_search`\n"
                    "- **query_type:** `ingredient_action`\n"
                    "- **scope:** `playlist`\n"
                    "- **weights:** text `0.65` / image `0.35`"
                )
            with gr.Column(scale=6, min_width=520):
                gr.Markdown("## 대표 영상")
                gr.HTML(make_youtube_embed_html(sample_row))
                gr.Markdown(
                    "### 대표 장면: YouTube playlist preview\n"
                    "- **상태:** preview\n"
                    "- **video_id:** `cDzhaHCTlNU`\n"
                    "- **시간:** 12.0s - 20.0s\n"
                    "- **캡션:** Whisper ASR로 생성될 장면 캡션 예시입니다."
                )
        with gr.Tabs():
            with gr.Tab("근거 장면"):
                gr.Dataframe(table, wrap=True, interactive=False)
            with gr.Tab("관련 영상"):
                gr.Markdown("1. **YouTube playlist preview** - `cDzhaHCTlNU`")
            with gr.Tab("Performance"):
                gr.Markdown("### 실행 상태\n- **status:** `preview`\n- **collection:** `youtube_playlist_segments`")
        query.submit(lambda value: value, inputs=query, outputs=query)
    return demo


if __name__ == "__main__":
    if os.getenv("GRADIO_PREVIEW_MODE") == "1":
        create_preview_app().launch(server_name="127.0.0.1", server_port=7860, share=False)
    else:
        create_app().launch()
