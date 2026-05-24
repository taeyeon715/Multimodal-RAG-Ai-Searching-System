from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class DownloadedVideo:
    video_id: str
    path: Path
    title: str = ""
    duration: float = 0.0


def download_video(
    youtube_url: str,
    output_dir: str | Path,
    video_id: str,
    *,
    format_selector: str = "bv*[ext=mp4]+ba[ext=m4a]/b[ext=mp4]/best",
) -> DownloadedVideo:
    """Download one YouTube video to a temporary local mp4 file."""
    from yt_dlp import YoutubeDL

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(output_dir / f"{video_id}.%(ext)s")
    options = {
        "format": format_selector,
        "outtmpl": output_template,
        "merge_output_format": "mp4",
        "quiet": True,
        "no_warnings": True,
    }
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(youtube_url, download=True)
        resolved = Path(ydl.prepare_filename(info)).with_suffix(".mp4")
        if not resolved.exists():
            candidates = sorted(output_dir.glob(f"{video_id}.*"))
            if not candidates:
                raise FileNotFoundError(f"yt-dlp finished but no downloaded file was found for {video_id}")
            resolved = candidates[0]
        return DownloadedVideo(
            video_id=video_id,
            path=resolved,
            title=str(info.get("title", "") or ""),
            duration=float(info.get("duration", 0.0) or 0.0),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Download one YouTube video with yt-dlp")
    parser.add_argument("--url", required=True)
    parser.add_argument("--video-id", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    downloaded = download_video(args.url, args.output_dir, args.video_id)
    print(downloaded.path)


if __name__ == "__main__":
    main()

