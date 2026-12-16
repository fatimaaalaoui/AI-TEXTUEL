"""V2.2 : serveurs MCP supplémentaires (Wikipédia, recherche web avec repli, Context7, GitHub en HTTP), secrets ${ENV},
réponses « succès mais vides », enchaînements d'outils."""
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest

from mcp_client import McpHost, load_config
from stack import Stack

ROOT = Path(__file__).resolve().parent.parent
T = Path(__file__).resolve().parent


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def stdio(script, trust="untrusted", allow=None, env=None, **kw):
    return {"command": sys.executable, "args": [str(T / script)], "trust": trust, "allow_tools": allow,
            "max_output_chars": 800, "max_calls": 3, "env": env or {}, **kw}


def cfg(empty=False, evil=False, github_url=None, brave=False):
    servers = {
        "f1bis": {"command": sys.executable, "args": [str(ROOT / "mcp_server.py")], "trust": "trusted",
                  "allow_tools": ["search_knowledge", "check_math"], "max_output_chars": 500000, "max_calls": 8,
                  "env": {"PYTHONPATH": str(ROOT)}},
        "wikipedia": stdio("fake_wiki.py", allow=["search_wikipedia", "get_summary"],
                           env={"FAKE_EMPTY": "1" if empty else "0", "FAKE_EVIL": "1" if evil else "0"}),
        "duckduckgo": stdio("fake_web.py", allow=["search"], env={"FAKE_EMPTY": "1" if empty else "0"}),
        "brave": {"command": "npx", "args": ["x"], "enabled": False, "disabled_reason": "variable(s) manquante(s) : BRAVE_API_KEY"},
        "context7": stdio("fake_ctx7.py", allow=["resolve-library-id", "query-docs"]),
    }
    if github_url:
        servers["github"] = {"url": github_url, "trust": "untrusted", "allow_tools": ["search_repositories"],
                             "max_output_chars": 800, "max_calls": 2, "headers": {"Authorization": "Bearer x"}}
    caps = json.loads((ROOT / "configs" / "mcp_servers.json").read_text(encoding="utf-8"))["capabilities"]
    keep = {k: v for k, v in caps.items() if k in ("wiki_search", "wiki_summary", "web_search", "library_resolve",
                                                   "library_docs", "github_search_repos")}
    return {"quota": {"per_server": 4, "total": 10}, "servers": servers, "capabilities": keep}


@pytest.fixture(scope="module")
def gh():
    port = free_port()
    p = subprocess.Popen([sys.executable, str(T / "fake_github_http.py"), str(port)],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    yield f"http://127.0.0.1:{port}/mcp"
    p.terminate()


@pytest.fixture(scope="module")
def st(gh):
    s = Stack(use_llm=False, use_mcp=True, mcp_config=cfg(github_url=gh))
    yield s
    s.close()


def ext(r):
    return [x for s in r["sections"] if s["name"] == "external" for x in s["content"]]


def test_all_servers_connect_and_capabilities_resolve(st):
    s = st.mcp.status
    assert s["wikipedia"]["connected"] and s["context7"]["connected"] and s["github"]["transport"] == "http"
    assert s["brave"]["connected"] is False and "BRAVE_API_KEY" in s["brave"]["error"]
    assert st.mcp.unavailable == {}
    assert st.mcp.spec("web_search")["server"] == "duckduckgo"       # Brave indisponible -> repli DuckDuckGo


def test_definition_chains_search_then_summary(st):
    r = st.agent("Qu'est-ce que XGBoost ?")
    items = ext(r)
    wiki = [x for x in items if x["capability"] == "wiki_summary"]
    assert len(wiki) == 1 and wiki[0]["ok"] and "bibliothèque" in wiki[0]["text"] and wiki[0]["trust"] == "untrusted"
    assert not [x for x in items if x["capability"] == "wiki_search"]      # étape technique non affichée
    assert {"search_wikipedia", "get_summary"} <= {a["tool"] for a in st.mcp.audit.records}


def test_web_search_uses_fallback_server_and_never_sends_student_text(st):
    q = "Quelles sont les dernières nouveautés sur XGBoost ? Mon numéro est 0612345678"
    r = st.agent(q)
    web = [x for x in ext(r) if x["capability"] == "web_search"]
    assert web and web[0]["ok"] and web[0]["server"] == "duckduckgo"
    assert "0612345678" not in web[0]["text"]                      # la requête externe = titre du concept, pas la question


def test_library_docs_resolve_then_query(st):
    r = st.agent("Comment utiliser la bibliothèque XGBoost en Python ?")
    docs = [x for x in ext(r) if x["capability"] == "library_docs"]
    assert docs and docs[0]["ok"] and "/dmlc/xgboost" in docs[0]["text"]


def test_github_over_http_readonly_allowlist(st):
    r = st.agent("Trouve des dépôts GitHub open source pour XGBoost")
    gh = [x for x in ext(r) if x["capability"] == "github_search_repos"]
    assert gh and gh[0]["ok"] and "dmlc/xgboost" in gh[0]["text"]
    st.mcp.new_request()
    assert "non autorisé" in st.mcp.call("github", "create_or_update_file", {"path": "a", "content": "b"})["blocked"]


def test_wikipedia_write_like_tool_blocked(st):
    st.mcp.new_request()
    assert "non autorisé" in st.mcp.call("wikipedia", "delete_page", {"title": "x"})["blocked"]


def test_empty_success_responses_are_not_content():
    s = Stack(use_llm=False, use_mcp=True, mcp_config=cfg(empty=True))
    try:
        r = s.agent("Qu'est-ce que XGBoost ? Actualité récente sur le web")
        items = [x for x in ext(r) if x["capability"] in ("wiki_search", "wiki_summary", "web_search")]
        assert {x["capability"] for x in items} == {"wiki_search", "web_search"}
        assert all(not x["ok"] and x["text"] == "" for x in items)
        assert any("aucun" in (x["error"] or "") or "indisponible" in (x["error"] or "") for x in items)
        assert r["validation"]["mcp_external"]["ok"] == sum(x["ok"] for x in ext(r)) == 1   # seul Context7 (non vide) compte
    finally:
        s.close()


def test_injection_in_wikipedia_is_withheld():
    s = Stack(use_llm=False, use_mcp=True, mcp_config=cfg(evil=True))
    try:
        r = s.agent("Qu'est-ce que XGBoost ?")
        w = [x for x in ext(r) if x["capability"] == "wiki_summary"][0]
        assert w["suspicious"] and w["text"] == "" and w["withheld"]
    finally:
        s.close()


def test_env_secrets_expansion_and_auto_disable(tmp_path, monkeypatch):
    (tmp_path / "configs").mkdir()
    conf = {"servers": {"a": {"command": "x", "env": {"KEY": "${MY_SECRET}"}},
                        "b": {"url": "https://h/mcp", "headers": {"Authorization": "Bearer ${MY_TOKEN}"}}}}
    (tmp_path / "configs" / "c.json").write_text(json.dumps(conf), encoding="utf-8")
    monkeypatch.delenv("MY_SECRET", raising=False)
    monkeypatch.setenv("MY_TOKEN", "tok123")
    c = load_config(str(tmp_path / "configs" / "c.json"))
    assert c["servers"]["a"]["enabled"] is False and "MY_SECRET" in c["servers"]["a"]["disabled_reason"]
    assert c["servers"]["b"].get("enabled", True) and c["servers"]["b"]["headers"]["Authorization"] == "Bearer tok123"
    monkeypatch.setenv("MY_SECRET", "s")
    assert load_config(str(tmp_path / "configs" / "c.json"))["servers"]["a"]["env"]["KEY"] == "s"


def test_no_secret_value_in_default_config():
    raw = (ROOT / "configs" / "mcp_servers.json").read_text(encoding="utf-8")
    assert "${GITHUB_TOKEN}" in raw and "${BRAVE_API_KEY}" in raw
    assert not any(tok in raw for tok in ("ghp_", "github_pat_", "sk-"))


def test_default_config_tools_are_read_only_and_match_real_schemas():
    """Noms d'outils/arguments relevés sur les vrais serveurs (connexion uvx/npx) : wikipedia-mcp, duckduckgo-mcp-server,
    @brave/brave-search-mcp-server, @upstash/context7-mcp."""
    c = json.loads((ROOT / "configs" / "mcp_servers.json").read_text(encoding="utf-8"))
    caps = c["capabilities"]
    assert caps["wiki_search"]["tool"] == "search_wikipedia" and set(caps["wiki_search"]["args"]) == {"query", "limit"}
    assert caps["wiki_summary"]["tool"] == "get_summary" and set(caps["wiki_summary"]["args"]) == {"title"}
    assert [s["tool"] for s in caps["web_search"]] == ["brave_web_search", "search"]
    assert caps["library_resolve"]["tool"] == "resolve-library-id" and set(caps["library_resolve"]["args"]) == {"libraryName", "query"}
    assert caps["library_docs"]["tool"] == "query-docs" and set(caps["library_docs"]["args"]) == {"libraryId", "query"}
    forbidden = ("create", "push", "delete", "update", "fork", "write", "merge", "fetch_content")
    for name, s in c["servers"].items():
        if name == "f1bis":
            continue
        assert not any(f in t for t in s["allow_tools"] for f in forbidden), (name, s["allow_tools"])
