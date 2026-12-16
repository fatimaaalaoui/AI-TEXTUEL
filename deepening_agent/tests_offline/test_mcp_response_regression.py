import pytest
from mcp_results import interpret, _struct

@pytest.mark.parametrize("capability,text", [
    ("paper_search", '{"title":"Paper 1"}\n{"title":"Paper 2"}'),
    ("doc_fetch", "Documentation text"),
    ("library_resolve", "Library ID: /dmlc/xgboost"),
    ("web_search", "1. Result https://example.org"),
    ("github_search_repos", '{"items": []}'),
])
def test_wrapped_text(capability, text):
    r = interpret(capability, {"ok": True, "structured": {"result": text}, "text": text})
    assert not r["empty"]
    assert r["text"] == text

@pytest.mark.parametrize("value", [None, [], 42, True, "plain text", "[]", "null"])
def test_mapping_contract(value):
    assert _struct({"structured": {"result": value}}) is None

def test_rate_limit_wrapped_json():
    r = interpret("paper_search", {"ok": True, "structured": {"result": '{"status":"rate_limited","http_status":429,"retry_after_seconds":60}'}})
    assert r["empty"] and r["retry_after_seconds"] == 60

def test_wiki_wrapped_json():
    r = interpret("wiki_summary", {"ok": True, "structured": {"result": '{"title":"XGBoost","summary":"Gradient boosting"}'}})
    assert not r["empty"] and "Gradient boosting" in r["text"]

def test_empty_web():
    assert interpret("web_search", {"ok": True, "structured": {"result": "No results were found"}, "text": "No results were found"})["empty"]

def test_truncated_fetch():
    assert interpret("doc_fetch", {"ok": True, "structured": {"result": "Page Content truncated"}, "text": "Page Content truncated"})["truncated"]
