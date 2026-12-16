import pytest

from embeddings import HashingEmbedder, get_embedder
from knowledge_graph import KnowledgeGraph
from rerank import LexicalReranker
from retrieval import rrf
from sandbox import check_math, derive, execute_python, verify_code_block
from stack import Stack
from student_model import StudentStore, band_for


@pytest.fixture(scope="module")
def st():
    return Stack(use_llm=False)


# ---- embeddings / Qdrant / retrieval / rerank
def test_hashing_embedder_is_normalized_and_deterministic():
    e = HashingEmbedder()
    a, b = e.embed(["régression logistique"]), e.embed(["regression logistique"])
    assert abs(float((a * a).sum()) - 1) < 1e-5 and float((a * b).sum()) > 0.95
    with pytest.raises(ValueError):
        get_embedder("inconnu")


def test_qdrant_indexed_with_filters(st):
    store = st.retriever.store
    assert store.count() == len(st.engine.fiches)
    hits = store.search("attention", top_k=5, subject="nlp", dimension="theoretical")
    assert hits and all(st.retriever.records[h["rid"]]["subject"] == "nlp" for h in hits)


def test_rrf_fusion():
    s = rrf([["a", "b", "c"], ["b", "c", "a"]])
    assert max(s, key=s.get) == "b"


def test_hybrid_retrieval_and_relevance_gate(st):
    top = st.retriever.search("Comment fonctionne XGBoost ?", top_k=3)
    assert top and top[0]["concept_id"] == "xgboost"
    assert st.retriever.search("Quelle est la capitale du Maroc ?") == []
    assert st.retriever.search("recette de couscous") == []


def test_reranker_orders_by_score():
    hits = [{"text": "chat", "title": "", "keywords": "", "fused_score": 0.1},
            {"text": "régularisation lasso ridge", "title": "lasso", "keywords": "", "fused_score": 0.1}]
    out = LexicalReranker().rerank("lasso ridge", hits, top_k=2)
    assert out[0]["text"].startswith("régularisation")


# ---- compréhension T1/T2
def test_understanding_concept_intent_level(st):
    u = st.pipeline.understand("Explique en détail la formule de la fonction objectif d'XGBoost, niveau avancé")
    assert u.concept_id == "xgboost" and "math" in u.intents and u.level_hint == "advanced"
    u2 = st.pipeline.understand("différence entre XGBoost et Random Forest")
    assert "compare" in u2.intents and {"xgboost", "random_forest"} <= set(u2.concept_ids)
    assert st.pipeline.understand("What is retrieval augmented generation?").language == "en"
    assert not st.pipeline.understand("Quelle est la capitale du Maroc ?").in_scope


def test_all_six_subjects_are_recognized(st):
    qs = {"ml": "Approfondir les SVM", "genai": "Approfondir les GAN", "agentic": "Approfondir le protocole MCP",
          "nlp": "Approfondir Word2Vec", "genai_text": "Approfondir le RAG", "python": "Approfondir les décorateurs"}
    for sid, q in qs.items():
        assert st.pipeline.understand(q).subject == sid, q


# ---- graphe / étudiant T3, T11, T12
def test_graph_prerequisites_order_and_acyclic(st):
    pre = st.graph.prerequisites("xgboost")
    assert pre.index("gradient_descent") < pre.index("regularization")
    assert "xgboost" in st.graph.related("random_forest")          # symétrie
    with pytest.raises(ValueError):
        KnowledgeGraph({"a": {"title": "a", "subject": "s", "chapter": "c", "prerequisites": ["b"], "related": []},
                        "b": {"title": "b", "subject": "s", "chapter": "c", "prerequisites": ["a"], "related": []}})


def test_student_mastery_bands_and_plan(st):
    assert band_for(0.2)[0] == "remediation" and band_for(0.5)[0] == "progressive"
    assert band_for(0.8)[0] == "technical" and band_for(0.95)[0] == "scientific" and band_for(None)[1] == "intermediate"
    s = StudentStore()
    assert s.record_result("y", "xgboost", 0.9) == 0.9
    assert abs(s.record_result("y", "xgboost", 0.5) - 0.74) < 1e-9       # moyenne mobile (alpha = 0,4)
    s.record_result("y", "gradient_descent", 0.1)
    p = s.plan("y", "xgboost", st.graph)
    assert p["mode"] == "remediation" and "gradient_descent" in p["weak_prerequisites"]
    assert p["learning_path"][-1] == "xgboost"
    with pytest.raises(ValueError):
        s.record_result("y", "xgboost", 1.5)


# ---- sandbox / SymPy T7, T9
def test_sandbox_runs_and_blocks():
    assert execute_python("print(2+2)")["stdout"].strip() == "4"
    assert execute_python("import subprocess")["blocked"]
    assert execute_python("open('/etc/passwd')")["blocked"]
    assert execute_python("while True: pass", timeout=1)["timed_out"]
    assert verify_code_block("print(1)")["verified"] is True
    assert verify_code_block("import paquet_inexistant_xyz")["verified"] is None


def test_sympy_check_and_injection_refused():
    assert check_math("exp(x)/(1+exp(x))", "1/(1+exp(-x))")["equivalent"]
    assert not check_math("x^2", "x^3")["equivalent"]
    assert derive("x^3")["derivative"] == "3*x**2"
    with pytest.raises(ValueError):
        check_math("__import__('os').system('ls')", "1")


# ---- pipeline complet / agent LangGraph T16
def test_full_deepening_xgboost(st):
    r = st.agent("Approfondir XGBoost", student_id=None)
    names = [s["name"] for s in r["sections"]]
    assert r["in_scope"] and names[:2] == ["course_recap", "theoretical"]
    assert {"technical", "comparative", "practical", "critical", "related", "sources"} <= set(names)
    theo = next(s for s in r["sections"] if s["name"] == "theoretical")
    assert "Taylor" in theo["content"] and "xgboost:theoretical" in theo["sources"]
    assert r["validation"]["ok"] and r["validation"]["mode"] == "extractive"
    assert any(x["id"] == "random_forest" for x in next(s for s in r["sections"] if s["name"] == "related")["content"]["prerequisites"])


def test_agent_equals_sequential_pipeline(st):
    q = "différence entre XGBoost et Random Forest"
    assert st.agent(q) == st.pipeline.run(q)


def test_out_of_scope_refused_without_llm(st):
    r = st.agent("Quelle est la capitale du Maroc ?")
    assert r["in_scope"] is False and "base de connaissances" in r["message"]


def test_personalization_changes_output(st):
    st.students.record_result("weak", "gradient_descent", 0.1)
    weak = st.agent("Approfondir XGBoost", student_id="weak")
    assert weak["student_plan"]["mode"] == "remediation"
    assert weak["sections"][0]["name"] == "prerequisites"
    new = st.agent("Approfondir XGBoost", student_id="nobody")
    assert new["sections"][0]["name"] == "course_recap" and new["student_plan"]["level"] == "intermediate"


def test_code_blocks_are_really_executed(st):
    r = st.agent("code python pour la descente de gradient")
    prac = next(s for s in r["sections"] if s["name"] == "practical")
    assert prac["code_verification"][0]["verified"] is True
    assert r["validation"]["code_blocks"]["verified"] >= 1


def test_llm_mode_checks_citations():
    s = Stack(use_llm=False)
    s.pipeline.llm = lambda prompt: "Réponse [xgboost:theoretical] et [fantome:theoretical]."
    r = s.agent("Approfondir XGBoost")
    assert r["validation"]["mode"] == "llm" and "fantome:theoretical" in r["validation"]["unknown_citations"]
    assert r["validation"]["ok"] is False


def test_course_passages_come_first(tmp_path):
    from engine import DeepeningEngine
    import import_courses, json
    d = tmp_path / "courses" / "ml"; d.mkdir(parents=True)
    (d / "cours_xgb.txt").write_text("Dans notre cours XGBoost est présenté avec le professeur Alaoui et le boosting. " * 15, encoding="utf-8")
    out = tmp_path / "c.jsonl"
    import_courses.import_courses(tmp_path / "courses", out, size=50, overlap=5)
    import engine as E
    from knowledge_graph import KnowledgeGraph
    from deepening import DeepeningPipeline
    from retrieval import HybridRetriever
    from vector_store import QdrantStore
    from student_model import StudentStore
    eng = E.DeepeningEngine(chunks_path=out)
    ret = HybridRetriever(eng, QdrantStore(HashingEmbedder()), LexicalReranker())
    p = DeepeningPipeline(eng, ret, KnowledgeGraph(eng.concepts), StudentStore())
    r = p.run("Approfondir XGBoost cours professeur Alaoui")
    recap = r["sections"][0]
    assert recap["name"] == "course_recap" and recap["origin"] == "course" and "COURS:cours_xgb.txt" in recap["content"]


def test_api_v2_endpoints():
    from fastapi.testclient import TestClient
    import api
    c = TestClient(api.app)
    r = c.post("/deepen", json={"question": "Approfondir XGBoost", "level": "advanced"})
    assert r.status_code == 200 and r.json()["student_plan"]["level"] == "advanced"
    assert c.post("/deepen", json={"question": "Approfondir XGBoost", "student_id": "a b"}).status_code == 422
    assert c.post("/students/yo/results", json={"concept_id": "xgboost", "score": 0.3}).json()["mastery"] == 0.3
    assert c.post("/students/yo/results", json={"concept_id": "xgboost", "score": 2}).status_code == 422
    assert c.get("/students/yo/plan", params={"concept": "xgboost"}).json()["mastery"] == 0.3
    assert c.post("/deepen", json={"question": "Quelle est la capitale du Maroc ?"}).json()["in_scope"] is False


def test_mcp_v2_tools():
    import asyncio, mcp_server
    names = {t.name for t in asyncio.run(mcp_server.mcp.list_tools())}
    assert {"deepen", "understand_question", "get_mastery_level", "recommend_learning_path",
            "check_math", "execute_python", "verify_citations"} <= names
    assert mcp_server.check_math("x+x", "2*x")["equivalent"]
    assert mcp_server.recommend_learning_path("xgboost")[-1]["id"] == "xgboost"
