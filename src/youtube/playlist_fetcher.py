from __future__ import annotations

import argparse
import csv
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import parse_qs, urlparse


@dataclass(frozen=True)
class PlaylistVideo:
    video_id: str
    title: str
    description: str
    channel_title: str
    published_at: str
    youtube_url: str
    playlist_id: str
    position: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def extract_playlist_id(url_or_id: str) -> str:
    value = str(url_or_id or "").strip()
    if not value:
        raise ValueError("Playlist URL or id is required")
    if value.startswith("PL") and "/" not in value and "?" not in value:
        return value

    parsed = urlparse(value)
    playlist_id = parse_qs(parsed.query).get("list", [""])[0].strip()
    if not playlist_id:
        raise ValueError(f"Could not extract playlist id from: {url_or_id}")
    return playlist_id


def video_url(video_id: str, playlist_id: str = "") -> str:
    url = f"https://www.youtube.com/watch?v={video_id}"
    return f"{url}&list={playlist_id}" if playlist_id else url


def fetch_playlist_videos(
    playlist_url_or_id: str,
    api_key: str | None = None,
    max_videos: int | None = None,
) -> list[PlaylistVideo]:
    """Fetch video metadata from YouTube Data API playlistItems.list."""
    from googleapiclient.discovery import build

    api_key = api_key or os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise ValueError("YOUTUBE_API_KEY is required to fetch playlist metadata")

    playlist_id = extract_playlist_id(playlist_url_or_id)
    service = build("youtube", "v3", developerKey=api_key)
    videos: list[PlaylistVideo] = []
    page_token: str | None = None

    while True:
        response = (
            service.playlistItems()
            .list(
                part="snippet,contentDetails",
                playlistId=playlist_id,
                maxResults=50,
                pageToken=page_token,
            )
            .execute()
        )
        for item in response.get("items", []):
            snippet = item.get("snippet", {})
            content = item.get("contentDetails", {})
            video_id = str(content.get("videoId") or snippet.get("resourceId", {}).get("videoId") or "").strip()
            if not video_id:
                continue
            videos.append(
                PlaylistVideo(
                    video_id=video_id,
                    title=str(snippet.get("title", "") or ""),
                    description=str(snippet.get("description", "") or ""),
                    channel_title=str(snippet.get("channelTitle", "") or ""),
                    published_at=str(snippet.get("publishedAt", "") or ""),
                    youtube_url=video_url(video_id, playlist_id),
                    playlist_id=playlist_id,
                    position=int(snippet.get("position", len(videos))),
                )
            )
            if max_videos is not None and len(videos) >= max_videos:
                return videos

        page_token = response.get("nextPageToken")
        if not page_token:
            return videos


def write_playlist_csv(videos: list[PlaylistVideo], output_path: str | Path) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(PlaylistVideo.__dataclass_fields__.keys())
    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for video in videos:
            writer.writerow(video.to_dict())


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch YouTube playlist video metadata")
    parser.add_argument("--playlist-url", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--max-videos", type=int, default=None)
    args = parser.parse_args()

    videos = fetch_playlist_videos(args.playlist_url, api_key=args.api_key, max_videos=args.max_videos)
    write_playlist_csv(videos, args.output)
    print(f"Wrote {len(videos)} playlist videos to {args.output}")


if __name__ == "__main__":
    main()

