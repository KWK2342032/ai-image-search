"""Unit tests for the pure (model-free) parts of backend.py.  Run with:  pytest"""
import backend
from backend import split_terms, parse_sd_parameters, parse_comfy_prompt


def test_split_terms_by_space():
    assert split_terms("Dog  sunset") == ["dog", "sunset"]


def test_split_terms_comma_keeps_phrases():
    assert split_terms("red hair, blue eyes、smile") == ["red hair", "blue eyes", "smile"]


def test_split_terms_empty():
    assert split_terms("   ") == []


def test_parse_sd_parameters_with_negative():
    text = "1cat, sitting\nNegative prompt: blurry\nSteps: 20, Sampler: Euler a"
    assert parse_sd_parameters(text) == ("1cat, sitting", "blurry")


def test_parse_sd_parameters_without_negative():
    assert parse_sd_parameters("1dog\nSteps: 20") == ("1dog", "")


def test_parse_comfy_prompt_positive_negative():
    graph = {
        "3": {"class_type": "KSampler", "inputs": {"positive": ["6", 0], "negative": ["7", 0]}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": "1girl, outdoor"}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": "lowres"}},
    }
    assert parse_comfy_prompt(graph) == ("1girl, outdoor", "lowres")


def test_parse_comfy_prompt_bad_json():
    assert parse_comfy_prompt("not json") == ("", "")


def test_save_uploaded_file_never_overwrites(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "IMAGE_DIR", str(tmp_path))
    db = backend.ImageDatabase.__new__(backend.ImageDatabase)  # skip loading CLIP

    assert db.save_uploaded_file("a.png", b"first") is True
    assert db.save_uploaded_file("a.png", b"first") is False      # identical: skipped
    assert db.save_uploaded_file("a.png", b"second") is True      # same name, new data
    assert db.save_uploaded_file("a.png", b"second") is False     # Streamlit rerun: skipped
    assert sorted(p.name for p in tmp_path.iterdir()) == ["a.png", "a_1.png"]
    assert (tmp_path / "a.png").read_bytes() == b"first"
