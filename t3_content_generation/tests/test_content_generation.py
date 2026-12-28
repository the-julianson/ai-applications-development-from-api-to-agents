from pathlib import Path

import pytest

from t3_content_generation.t1.image_analysis import analyze_images
from t3_content_generation.t2.gpt_image_edit import edit_image
from t3_content_generation.t2.gpt_image_generation import generate_image
from t3_content_generation.t3.speech_to_text import transcribe
from t3_content_generation.t4.text_to_speech import Voice, synthesize_speech
from t3_content_generation.t5.speech_to_speech import answer_audio_question


def _assert_image(path: Path) -> None:
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG") or data.startswith(b"\xff\xd8")
    assert len(data) > 1000


def _assert_mp3(path: Path) -> None:
    data = path.read_bytes()
    assert data.startswith(b"ID3") or data[:2] == b"\xff\xfb" or data[:2] == b"\xff\xf3"
    assert len(data) > 500


@pytest.mark.vcr
def test_image_analysis_returns_poem():
    poem = analyze_images(print_request=False, print_response=False)
    assert poem
    assert len(poem.split()) >= 8


@pytest.mark.vcr
def test_image_generation_saves_png(tmp_path):
    output = generate_image(tmp_path / "smiling_catdog.png")
    _assert_image(output)


@pytest.mark.vcr
def test_image_edit_saves_png(tmp_path):
    output = edit_image(tmp_path / "logo_magic.png")
    _assert_image(output)


@pytest.mark.vcr
@pytest.mark.parametrize("model", ["whisper-1", "gpt-4o-transcribe"])
def test_speech_to_text_returns_transcript(model):
    text = transcribe(model)
    assert text.strip()


@pytest.mark.vcr
def test_text_to_speech_saves_mp3(tmp_path):
    output = synthesize_speech(voice=Voice.coral, output_path=tmp_path / "speech.mp3")
    _assert_mp3(output)


@pytest.mark.vcr
def test_speech_to_speech_saves_mp3(tmp_path):
    audio = answer_audio_question(output_path=tmp_path / "answer.mp3")
    assert audio.get("transcript", "").strip()
    _assert_mp3(tmp_path / "answer.mp3")
