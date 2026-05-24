from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def transcribe_video(
    video_path: str | Path,
    *,
    model_name: str = "small",
    language: str = "ko",
) -> list[dict[str, Any]]:
    """Transcribe a video/audio file with Whisper and return timestamped segments."""
    import whisper

    model = whisper.load_model(model_name)
    result = model.transcribe(str(video_path), language=language, verbose=False)
    segments = []
    for item in result.get("segments", []):
        text = str(item.get("text", "") or "").strip()
        if not text:
            continue
        segments.append(
            {
                "start": float(item.get("start", 0.0) or 0.0),
                "end": float(item.get("end", item.get("start", 0.0)) or 0.0),
                "text": text,
            }
        )
    return segments


def write_transcript(segments: list[dict[str, Any]], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(segments, f, ensure_ascii=False, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe one video with Whisper")
    parser.add_argument("--video", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="small")
    parser.add_argument("--language", default="ko")
    args = parser.parse_args()

    segments = transcribe_video(args.video, model_name=args.model, language=args.language)
    write_transcript(segments, args.output)
    print(f"Wrote {len(segments)} ASR segments to {args.output}")


if __name__ == "__main__":
    main()

