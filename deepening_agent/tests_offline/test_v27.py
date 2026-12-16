import base64
import json
from types import SimpleNamespace as Obj

import pytest

from github_payload import file_text, resources
from knowledge_collection.collectors.github_collector import GithubCollector
from knowledge_collection.collectors.web_collector import WebCollector
from knowledge_collection.models import Query, RawDoc
from knowledge_collection.normalizer import to_item
from mcp_results import interpret
from scripts.collect_raw import acquire

SHA = "da4202d73d0d9824bfa8eb63121dcde29fabe00a"
NOTICE = f"successfully downloaded text file (SHA: {SHA})"
CODE = "def square(x):\n    return x * x\n"


class Host:
    def new_request(self):
        pass

    def spec(self, capability):
        return {"server": "local", "tool": capability,
                "args": {"path": "{path}"} if capability == "github_get_file" else {}}

    def call(self, server, tool, args):
        if tool == "web_search":
            return dict(ok=True, text='{"web":{"results":[]}}')
        if tool == "github_search_repos":
            return dict(ok=True, structured={"items": [{"full_name": "org/demo",
                        "default_branch": "main", "license": {"spdx_id": "MIT"}}]})
        path = args["path"]
        if path == "":
            return dict(ok=True, text=json.dumps([{"path": p} for p in
                        ("../private.py", "guide.md", "demo.py", ".env")]))
        assert path in ("README.md", "guide.md", "demo.py")
        body = {"README.md": "# Example", "guide.md": "# Guide", "demo.py": CODE}[path]
        block = Obj(resource=Obj(uri="repo://org/demo/" + path, text=body))
        return dict(ok=True, text=NOTICE, raw_text=NOTICE, resources=resources(Obj(content=[block])))


def test_resources_and_evidence(tmp_path):
    host = Host()
    query = Query("github", "square", "technical", "n")
    event, = acquire(host, {"github": GithubCollector(host)},
                     [({"id": "n", "name": "square", "subject": "ml"}, query)], tmp_path, delay=0)
    record = json.loads((tmp_path / event["file"]).read_text(encoding="utf-8"))
    docs = record["documents"]
    assert {d["text"] for d in docs} == {"# Example", "# Guide", CODE}
    assert all(d["license"] == "MIT" and d["meta"]["sha"] == SHA for d in docs)
    assert any(d["url"] == "https://github.com/org/demo/blob/main/demo.py" for d in docs)
    assert record["mcp_responses"][1]["response"]["raw_text"] == NOTICE
    assert len(record["mcp_responses"]) <= 8


@pytest.mark.parametrize("value", [NOTICE, NOTICE.upper(), "downloaded binary file (SHA: abc)"])
def test_no_notice(value):
    assert interpret("github_get_file", dict(ok=True, text=value))["empty"]
    assert to_item(RawDoc("github", "t", "", value * 5, "code_repository"), None, {}, []) is None


@pytest.mark.parametrize("value", ["[]", "{}", '{"results":[]}', "No results found", "Aucun résultat", "0 results"])
def test_empty_search(value):
    assert interpret("web_search", dict(ok=True, text=value))["empty"]


def test_web_journal(tmp_path):
    host = Host()
    event, = acquire(host, {"web": WebCollector(host)}, [({"id": "n", "name": "t", "subject": "ml"},
                     Query("web", "square", "critical", "n"))], tmp_path, delay=0)
    assert event["status"] == "empty" and event["documents"] == 0 and "aucun" in event["empty_reason"]


def test_base64():
    encoded = base64.b64encode(CODE.encode()).decode()
    assert file_text({"resources": [{"blob": encoded}]}) == CODE
    assert file_text({"structured": {"content": encoded, "encoding": "base64"}}) == CODE
    assert not file_text({"resources": [{"blob": "!!!"}]})
    assert not file_text({"resources": [{"text": CODE, "truncated": True}]})


def test_mcp_embedded_resource():
    from mcp.types import CallToolResult, EmbeddedResource, TextContent, TextResourceContents
    from mcp_client import McpHost

    class Session:
        async def call_tool(self, tool, args):
            return CallToolResult(content=[
                TextContent(type="text", text=NOTICE),
                EmbeddedResource(type="resource", resource=TextResourceContents(
                    uri="repo://org/demo/demo.py", text=CODE, mimeType="text/plain"))])

    host = McpHost({"servers": {"github": {"allow_tools": ["get_file_contents"]}}})
    try:
        host._sessions["github"] = Session()
        host._tools["github"] = {"get_file_contents": {"inputSchema": {"type": "object"}}}
        result = host.call("github", "get_file_contents", {"path": "demo.py"})
        assert result["ok"] and result["raw_text"] == NOTICE
        assert result["resources"][0]["uri"] == "repo://org/demo/demo.py"
        assert file_text(result) == CODE
    finally:
        host.close()


def test_old_evidence_remains_unmodified(tmp_path):
    from scripts.audit_raw import audit
    from scripts.pipeline import preprocess
    from scripts.collect_raw import plan
    from dataclasses import asdict
    notion, query = plan()[0]
    path = tmp_path / "01_raw/complements/acquisition/old.json"
    path.parent.mkdir(parents=True)
    doc = RawDoc("github", "demo", "https://github.com/org/demo", NOTICE, "code_repository", "MIT")
    path.write_text(json.dumps(dict(notion=notion, query=asdict(query), status="collected",
                                    documents=[asdict(doc)], collected_at="2026-01-01")), encoding="utf-8")
    before = path.read_bytes()
    row = audit(tmp_path)["documents"][0]
    assert "download_notice" in row["flags"]
    assert row["declared_license"] == "MIT" and row["license"] is None
    assert preprocess(tmp_path)["items"] == 0
    assert before == path.read_bytes()


def test_combined_blocks():
    assert file_text({"text": NOTICE + "\n" + CODE}) == CODE
    assert not file_text({"text": NOTICE + "\n" + NOTICE})


def test_wrapped_file():
    assert file_text({"structured": {"file": {"content": CODE}}}) == CODE
