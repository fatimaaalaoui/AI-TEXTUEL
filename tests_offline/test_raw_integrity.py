from knowledge_collection.raw_integrity import is_truncated, unwrap_summary
import pytest

@pytest.mark.parametrize("text,meta", [
    ("abstract… [truncated]", {}),
    ("<error>Content truncated. Call fetch</error>", {}),
    ("text", {"truncated": True}),
    ("text", {"incomplete": True}),
])
def test_truncation(text, meta):
    assert is_truncated(text, meta)

def test_complete():
    assert not is_truncated("Complete text", {})

def test_summary():
    assert unwrap_summary('{"title":"X","summary":"Actual text"}') == "Actual text"

def test_plain():
    assert unwrap_summary("plain text") == "plain text"

def test_unknown_json():
    assert unwrap_summary('{"other":1}') == '{"other":1}'
