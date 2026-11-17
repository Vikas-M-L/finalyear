import pytest
from src.nlp.prompt_parser import parse_prompt, extract_objects_from_text, extract_attributes_from_text


def test_parse_prompt_basic():
    prompt = "A red sports car driving fast on a highway"
    parsed = parse_prompt(prompt)

    assert "objects" in parsed
    assert "attributes" in parsed
    assert "car" in parsed["objects"] or "sports car" in parsed["objects"]
    assert "highway" in parsed["objects"]
    assert "red" in parsed["attributes"]


def test_empty_prompt():
    parsed = parse_prompt("")
    assert parsed["objects"] == []
    assert parsed["attributes"] == []


def test_extract_objects_compound():
    text = "A small golden retriever sitting next to a coffee table"
    objects = extract_objects_from_text(text)
    assert any("retriever" in obj for obj in objects)
    assert any("table" in obj for obj in objects)
