from src.youtube.playlist_fetcher import extract_playlist_id, video_url


def test_extract_playlist_id_from_watch_url():
    playlist_id = extract_playlist_id(
        "https://www.youtube.com/watch?v=cDzhaHCTlNU&list=PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd"
    )

    assert playlist_id == "PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd"


def test_extract_playlist_id_accepts_raw_id():
    assert extract_playlist_id("PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd") == "PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd"


def test_video_url_keeps_playlist_context():
    url = video_url("cDzhaHCTlNU", "PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd")

    assert "watch?v=cDzhaHCTlNU" in url
    assert "list=PLgdK4Dcc26GRNGUYGpEEDp0hktLtEnDrd" in url
