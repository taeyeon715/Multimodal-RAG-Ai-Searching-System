import pandas as pd

from src.index.build_index import make_search_text


def test_make_search_text_falls_back_to_caption():
    row = pd.Series({"recipe_name": "\uae40\uce58\ucc0c\uac1c", "caption": "\ub300\ud30c\ub97c \ub123\ub294 \uc7a5\uba74"})
    text = make_search_text(row)
    assert "\uae40\uce58\ucc0c\uac1c" in text
    assert "\ub300\ud30c" in text


def test_make_search_text_includes_optional_sources():
    row = pd.Series(
        {
            "recipe_name": "\ub5a1\ubcf6\uc774",
            "caption": "\uc591\ub150\uc744 \ub123\ub294 \uc7a5\uba74",
            "title_text": "\ub9e4\uc6b4 \ub5a1\ubcf6\uc774",
            "asr_text": "\uace0\ucd94\uc7a5\uc744 \ub123\uc5b4\uc694",
            "ocr_text": "\uace0\ucd94\uc7a5 2\uc2a4\ud47c",
            "scene_caption": "\ud504\ub77c\uc774\ud32c\uc5d0 \uc591\ub150\uc744 \ub123\ub294 \uc7a5\uba74",
        }
    )
    text = make_search_text(row)
    assert "\ub9e4\uc6b4 \ub5a1\ubcf6\uc774" in text
    assert "\uace0\ucd94\uc7a5 2\uc2a4\ud47c" in text
    assert "\ud504\ub77c\uc774\ud32c" in text


def test_make_search_text_caption_only_excludes_recipe_name():
    row = pd.Series({"recipe_name": "\uae40\uce58\ucc0c\uac1c", "caption": "\ub300\ud30c\ub97c \ub123\ub294 \uc7a5\uba74"})
    text = make_search_text(row, text_profile="caption_only")
    assert "\uae40\uce58\ucc0c\uac1c" not in text
    assert text == "\ub300\ud30c\ub97c \ub123\ub294 \uc7a5\uba74"


def test_make_search_text_title_caption_profile():
    row = pd.Series(
        {
            "recipe_name": "\uac10\uc790\uc870\ub9bc",
            "title_text": "\ubc31\uc885\uc6d0 \uac10\uc790\uc870\ub9bc \uc27d\uac8c \ub9cc\ub4e4\uae30",
            "caption": "\ud504\ub77c\uc774\ud32c\uc5d0 \uac04\uc7a5\uc744 \ub123\ub294 \uc7a5\uba74",
        }
    )
    text = make_search_text(row, text_profile="title_caption")
    assert "\ubc31\uc885\uc6d0 \uac10\uc790\uc870\ub9bc" in text
    assert "\ud504\ub77c\uc774\ud32c\uc5d0 \uac04\uc7a5" in text
    assert text.count("\uac10\uc790\uc870\ub9bc") == 1


def test_make_search_text_auto_metadata_profile_handles_missing_fields():
    row = pd.Series(
        {
            "recipe_name": "\ub5a1\ubcf6\uc774",
            "auto_recipe_name": "\ub9e4\uc6b4 \ub5a1\ubcf6\uc774",
            "auto_ingredient_tags": ["\ub5a1", "\uace0\ucd94\uc7a5"],
            "auto_metadata_text": "\ubd84\uc2dd, \uace0\ucd94\uc7a5, \ub5a1, \ubcf6\ub294 \uc7a5\uba74",
            "caption": "\uc591\ub150\uc744 \ub123\ub294 \uc7a5\uba74",
        }
    )
    text = make_search_text(row, text_profile="auto_metadata")
    assert "\ub9e4\uc6b4 \ub5a1\ubcf6\uc774" in text
    assert "\ub5a1, \uace0\ucd94\uc7a5" in text
    assert "\ubd84\uc2dd" in text
    assert "\uc591\ub150\uc744 \ub123\ub294 \uc7a5\uba74" in text
    assert text.count("\ub5a1\ubcf6\uc774") == 1
