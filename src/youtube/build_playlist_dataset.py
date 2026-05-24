from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path
from typing import Any

import cv2
import pandas as pd

from src.data.prepare_metadata import OPTIONAL_TEXT_COLUMNS, REQUIRED_COLUMNS, write_segments
from src.youtube.asr import transcribe_video, write_transcript
from src.youtube.playlist_fetcher import PlaylistVideo, fetch_playlist_videos
from src.youtube.video_downloader import download_video


DEFAULT_PLAYLIST_URL = "https://www.youtube.com/watch?v=cDzhaHCTlNU&list=PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd"


def _safe_stem(value: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in value.strip())
    return cleaned.strip("_") or "video"


def _whole_transcript(segments: list[dict[str, Any]]) -> str:
    return " ".join(str(item.get("text", "")).strip() for item in segments if str(item.get("text", "")).strip())


def _fallback_segments(duration: float, title: str) -> list[dict[str, Any]]:
    if duration <= 0:
        duration = 30.0
    rows = []
    window = 8.0
    current = 0.0
    while current < duration:
        end = min(duration, current + window)
        rows.append({"start": current, "end": end, "text": title})
        current = end
    return rows


def extract_keyframe(video_path: str | Path, output_path: str | Path, timestamp: float) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read frame at {timestamp:.2f}s from {video_path}")
        cv2.imwrite(str(output_path), frame)
    finally:
        cap.release()


def build_rows_for_video(
    video: PlaylistVideo,
    video_path: str | Path,
    transcript_segments: list[dict[str, Any]],
    *,
    dataset_root: str | Path,
    duration: float = 0.0,
) -> list[dict[str, Any]]:
    dataset_root = Path(dataset_root)
    frames_dir = dataset_root / "frames" / video.video_id
    transcript_text = _whole_transcript(transcript_segments)
    source_segments = transcript_segments or _fallback_segments(duration, video.title)

    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(source_segments):
        start = float(item.get("start", 0.0) or 0.0)
        end = float(item.get("end", start) or start)
        if end <= start:
            end = start + 1.0
        current = (start + end) / 2.0
        caption = str(item.get("text", "") or video.title).strip()
        frame_path = frames_dir / f"{idx:04d}_{int(round(current * 1000)):08d}.jpg"
        extract_keyframe(video_path, frame_path, current)
        segment_id = f"{video.video_id}_{idx:04d}_{int(round(current * 1000)):08d}"
        rows.append(
            {
                "segment_id": segment_id,
                "video_id": video.video_id,
                "recipe_name": video.title,
                "caption": caption,
                "start_time": start,
                "end_time": end,
                "current_time": current,
                "frame_path": str(frame_path),
                "video_path": "",
                "youtube_url": video.youtube_url,
                "title_text": video.title,
                "asr_text": transcript_text,
                "ocr_text": "",
                "scene_caption": caption,
                "auto_recipe_name": video.title,
                "auto_title_summary": video.description,
                "auto_ingredient_tags": "",
                "auto_action_tags": "",
                "auto_metadata_text": f"{video.title}. {video.description}. {caption}".strip(". "),
                "metadata_source": "youtube_playlist_asr",
            }
        )
    return rows


def build_playlist_dataset(
    *,
    playlist_url: str = DEFAULT_PLAYLIST_URL,
    dataset_root: str | Path,
    output_path: str | Path,
    api_key: str | None = None,
    max_videos: int | None = None,
    whisper_model: str = "small",
    language: str = "ko",
    keep_videos: bool = False,
) -> pd.DataFrame:
    dataset_root = Path(dataset_root)
    metadata_dir = dataset_root / "metadata"
    transcripts_dir = dataset_root / "transcripts"
    metadata_dir.mkdir(parents=True, exist_ok=True)
    transcripts_dir.mkdir(parents=True, exist_ok=True)

    videos = fetch_playlist_videos(playlist_url, api_key=api_key, max_videos=max_videos)
    with (metadata_dir / "playlist_videos.json").open("w", encoding="utf-8") as f:
        json.dump([video.to_dict() for video in videos], f, ensure_ascii=False, indent=2)

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="youtube_playlist_") as tmp:
        temp_video_dir = Path(tmp)
        for index, video in enumerate(videos, start=1):
            print(f"[{index}/{len(videos)}] Downloading {video.video_id}: {video.title}")
            downloaded = download_video(video.youtube_url, temp_video_dir, _safe_stem(video.video_id))
            try:
                print(f"[{index}/{len(videos)}] Transcribing {video.video_id}")
                transcript = transcribe_video(downloaded.path, model_name=whisper_model, language=language)
                write_transcript(transcript, transcripts_dir / f"{video.video_id}.json")
                rows.extend(
                    build_rows_for_video(
                        video,
                        downloaded.path,
                        transcript,
                        dataset_root=dataset_root,
                        duration=downloaded.duration,
                    )
                )
            finally:
                if not keep_videos and downloaded.path.exists():
                    downloaded.path.unlink()
                if keep_videos:
                    videos_dir = dataset_root / "videos"
                    videos_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(downloaded.path, videos_dir / downloaded.path.name)

    df = pd.DataFrame(rows)
    for col in REQUIRED_COLUMNS + OPTIONAL_TEXT_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[REQUIRED_COLUMNS + OPTIONAL_TEXT_COLUMNS]
    write_segments(df, output_path)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Build canonical segment metadata from a YouTube playlist")
    parser.add_argument("--playlist-url", default=DEFAULT_PLAYLIST_URL)
    parser.add_argument("--dataset-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-videos", type=int, default=None)
    parser.add_argument("--whisper-model", default="small")
    parser.add_argument("--language", default="ko")
    parser.add_argument("--keep-videos", action="store_true")
    args = parser.parse_args()

    df = build_playlist_dataset(
        playlist_url=args.playlist_url,
        dataset_root=args.dataset_root,
        output_path=args.output,
        api_key=args.api_key,
        max_videos=args.max_videos,
        whisper_model=args.whisper_model,
        language=args.language,
        keep_videos=args.keep_videos,
    )
    print(f"Wrote {len(df)} playlist-derived segments to {args.output}")


if __name__ == "__main__":
    main()
