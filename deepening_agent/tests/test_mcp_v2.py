import copy
import json
import os
import sys
from pathlib import Path

import pytest

from mcp_client import McpHost
from stack import Stack

ROOT = Path(__file__).resolve().parent.parent
T = Path(__file__).resolve().parent


def cfg(evil=False, drift=False):
    return {
        "quota": {"per_server": 4, "total": 8},
        "servers": {
            "f1bis": {"command": sys.executable, "args": [str(ROOT / "mcp_server.py")], "trust": "trusted",
                      "allow_tools": ["search_knowledge", "check_math"], "max_output_chars": 500000, "max_calls": 8,
                      "env": {"PATH": os.environ["PATH"], "PYTHONPATH": str(ROOT)}},
            "arxiv": {"command": sys.executable, "args": [str(T / "fake_arxiv.py")], "trust": "untrusted",
                      "allow_tools": ["search_papers"], "max_output_chars": 600, "max_calls": 3,
                      "env": {"PATH": os.environ["PATH"], "FAKE_EVIL": "1" if evil else "0"}},
            "fetch": {"command": sys.executable, "args": [str(T / "fake_fetch.py")], "trust": "untrusted",
                      "allow_tools": ["fetch"], "max_output_chars": 300, "max_calls": 2,
                      "allowed_domains": ["xgboost.readthedocs.io", "arxiv.org"], "env": {"PATH": os.environ["PATH"]}},
        },
        "capabilities": {
            "paper_search": {"server": "arxiv", "tool": "search_papers" if not drift else "search_papier",
                             "args": {"query": "{query}", "max_results": 3}},
            "doc_fetch": {"server": "fetch", "tool": "fetch", "args": {"url": "{url}", "max_length": 4000}},
        },
    }


@pytest.fixture(scope="module")
def st():
    s = Stack(use_llm=False, use_mcp=True, mcp_config=cfg())
    yield s
    s.close()


def test_host_connects_to_all_servers_and_discovers_tools(st):
    assert all(v["connected"] for v in st.mcp.status.values()), st.mcp.status
    assert "search_papers" in st.mcp.status["arxiv"]["tools"] and "fetch" in st.mcp.status["fetch"]["tools"]
    assert st.mcp.unavailable == {}


def test_retrieval_goes_through_mcp_client_to_knowledge_server(st):
    from retrieval import MCPRetriever
    assert isinstance(st.retriever, MCPRetriever)
    hits = st.retriever.candidates("Comment fonctionne XGBoost ?")
    assert hits and hits[0]["concept_id"] == "xgboost"
    assert {r["tool"] for r in st.mcp.audit.records} >= {"search_knowledge"}


def test_paper_request_calls_external_arxiv_tool(st):
    r = st.agent("Approfondir XGBoost avec des publications scientifiques")
    ext = next(s for s in r["sections"] if s["name"] == "external")
    item = ext["content"][0]
    assert item["server"] == "arxiv" and item["tool"] == "search_papers" and item["ok"] and item["trust"] == "untrusted"
    assert "xgboost" in item["text"].lower() and r["validation"]["mcp_external"]["ok"] == 1
    assert [s["name"] for s in r["sections"]][:2] == ["course_recap", "theoretical"]   # le local reste en tête


def test_no_external_call_when_not_requested(st):
    r = st.agent("Approfondir XGBoost")
    assert all(s["name"] != "external" for s in r["sections"]) and r["validation"]["mcp_external"]["calls"] == 0


def test_official_docs_fetched_from_manifest_url(st):
    r = st.agent("Approfondir XGBoost, documentation officielle")
    item = next(s for s in r["sections"] if s["name"] == "external")["content"][0]
    assert item["capability"] == "doc_fetch" and "xgboost.readthedocs.io" in item["text"] and item["truncated"]


def test_ssrf_and_domain_guard(st):
    r = st.agent("Approfondir XGBoost voir file:///etc/passwd")      # schéma file:// : jamais extrait ni appelé
    assert all(s["name"] != "external" for s in r["sections"])
    for url in ("http://localhost:8000/admin", "http://169.254.169.254/latest",
                "https://evil.example.com/x", "http://10.0.0.5/"):
        r = st.agent(f"Approfondir XGBoost voir {url}")
        item = next(s for s in r["sections"] if s["name"] == "external")["content"][0]
        assert item["blocked"] and "refusée" in item["blocked"] and item["text"] == "", url


def test_allowlist_blocks_dangerous_tool_and_schema_is_enforced(st):
    st.mcp.new_request()
    assert "non autorisé" in st.mcp.call("arxiv", "download_paper", {"paper_id": "1"})["blocked"]
    assert "invalides" in st.mcp.call("arxiv", "search_papers", {"query": "x", "max_results": "beaucoup"})["blocked"]
    assert "inconnu" in st.mcp.call("arxiv", "inexistant", {})["blocked"]
    assert "non connecté" in st.mcp.call("nulle_part", "x", {})["blocked"]


def test_quota_limits_calls(st):
    st.mcp.new_request()
    outs = [st.mcp.call("arxiv", "search_papers", {"query": "gan"}) for _ in range(5)]
    assert [bool(o.get("blocked")) for o in outs] == [False, False, False, True, True]
    assert "quota" in outs[-1]["blocked"]


def test_audit_log_has_no_content_and_has_timing(st):
    rec = st.mcp.audit.records[-1]
    assert set(rec) >= {"server", "tool", "ms", "ok", "blocked", "suspicious"} and "text" not in rec


def test_prompt_injection_in_external_content_is_withheld():
    s = Stack(use_llm=False, use_mcp=True, mcp_config=cfg(evil=True))
    try:
        r = s.agent("Approfondir XGBoost avec des publications scientifiques")
        item = next(x for x in r["sections"] if x["name"] == "external")["content"][0]
        assert item["suspicious"] and item["text"] == "" and "injection" in item["withheld"]
        assert r["validation"]["mcp_external"]["suspicious"] == 1
    finally:
        s.close()


def test_capability_drift_is_detected_and_agent_degrades_gracefully():
    s = Stack(use_llm=False, use_mcp=True, mcp_config=cfg(drift=True))
    try:
        assert "paper_search" in s.mcp.unavailable and "search_papier" in s.mcp.unavailable["paper_search"]
        r = s.agent("Approfondir XGBoost avec des publications scientifiques")
        assert r["in_scope"] and all(x["name"] != "external" for x in r["sections"])
    finally:
        s.close()


def test_dead_server_does_not_crash_host():
    c = copy.deepcopy(cfg())
    c["servers"]["arxiv"]["command"] = "commande_inexistante_xyz"
    h = McpHost({"servers": {"arxiv": c["servers"]["arxiv"]}, "capabilities": c["capabilities"]}, connect_timeout=20).start()
    try:
        assert h.status["arxiv"]["connected"] is False and h.status["arxiv"]["error"]
        assert "non connecté" in h.call("arxiv", "search_papers", {"query": "x"})["blocked"]
    finally:
        h.close()


def test_default_config_matches_real_server_schemas():
    """Les noms d'outils/arguments de configs/mcp_servers.json ont été relevés sur les vrais serveurs
    (arxiv-mcp-server : search_papers(query, max_results) ; mcp-server-fetch : fetch(url, max_length))."""
    c = json.loads((ROOT / "configs" / "mcp_servers.json").read_text(encoding="utf-8"))
    assert c["capabilities"]["paper_search"]["tool"] == "search_papers"
    assert set(c["capabilities"]["paper_search"]["args"]) == {"query", "max_results"}
    assert c["servers"]["arxiv"]["allow_tools"] == ["search_papers", "get_abstract"]   # jamais download_paper


def test_api_mcp_status_disabled_by_default():
    from fastapi.testclient import TestClient
    import api
    assert TestClient(api.app).get("/mcp/status").json()["enabled"] is False
