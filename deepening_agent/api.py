"""API FastAPI du module F1-bis.  Lancement : python -m uvicorn api:app --port 8000"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from stack import Stack

app = FastAPI(title="F1-bis - Approfondissement intelligent", version="0.1.0")
stack = Stack()
engine = stack.engine


class DeepeningRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    subject: str | None = None
    level: str = "intermediate"
    dimension: str | None = None
    generate: bool = False
    top_k: int = Field(default=4, ge=1, le=10)


@app.get("/health")
def health():
    return {"status": "ok", "fiches": len(engine.fiches), "course_chunks": len(engine.chunks)}


@app.get("/subjects")
def subjects():
    return engine.list_subjects()


@app.get("/concepts/{concept_id}")
def concept(concept_id: str):
    if concept_id not in engine.concepts:
        raise HTTPException(404, "Concept inconnu")
    return {**engine.concepts[concept_id],
            "prerequisites_detail": engine.find_prerequisites(concept_id),
            "related_detail": engine.find_related_concepts(concept_id)}


@app.post("/deepening")
def deepening(req: DeepeningRequest):
    try:
        return engine.deepen(req.question, req.subject, req.level, req.dimension, req.generate, req.top_k)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))


class DeepenRequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)
    subject: str | None = None
    student_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
    level: str | None = Field(default=None, pattern="^(beginner|intermediate|advanced)$")
    notion_id: str | None = Field(default=None, max_length=120, pattern=r"^[A-Za-z0-9_.:-]+$",
                                  description="notion actuellement consultée (id du référentiel ou d'un concept)")


class ResultIn(BaseModel):
    concept_id: str
    score: float = Field(ge=0.0, le=1.0)


@app.post("/deepen")
def deepen(req: DeepenRequest):
    """Approfondissement structuré complet (agent LangGraph : compréhension, profil, hybrid RAG, rerank, sections)."""
    try:
        return stack.agent(req.question, req.subject, req.student_id, req.level, req.notion_id)
    except ValueError as e:
        raise HTTPException(422, str(e))
    except RuntimeError as e:
        raise HTTPException(503, str(e))


@app.post("/students/{student_id}/results")
def record_result(student_id: str, body: ResultIn):
    """Enregistre un résultat d'exercice (F2/F3) pour mettre à jour la maîtrise."""
    if body.concept_id not in engine.concepts:
        raise HTTPException(404, "Concept inconnu")
    return {"concept_id": body.concept_id, "mastery": stack.students.record_result(student_id, body.concept_id, body.score)}


@app.get("/students/{student_id}/plan")
def student_plan(student_id: str, concept: str):
    if concept not in engine.concepts:
        raise HTTPException(404, "Concept inconnu")
    return stack.students.plan(student_id, concept, stack.graph)


@app.get("/mcp/status")
def mcp_status():
    """État des connexions MCP (hôte -> clients -> serveurs), capacités externes et journal d'audit récent."""
    if stack.mcp is None:
        return {"enabled": False, "hint": "Définir USE_MCP=1 (voir configs/mcp_servers.json)"}
    return {"enabled": True, "servers": stack.mcp.status, "unavailable_capabilities": stack.mcp.unavailable,
            "tools": [{"server": t["server"], "name": t["name"]} for t in stack.mcp.tools()],
            "audit": stack.mcp.audit.records[-20:]}


@app.get("/knowledge/stats")
def knowledge_stats():
    """État du corpus complémentaire collecté par le Knowledge Scout (par matière, source et statut)."""
    from collections import Counter
    from knowledge_collection.store import KnowledgeStore
    items = list(KnowledgeStore().load().values())
    return {"items": len(items), "by_status": dict(Counter(i.validation_status for i in items)),
            "by_source": dict(Counter(i.source for i in items)), "by_subject": dict(Counter(i.subject for i in items)),
            "chunks_indexed": len(stack.engine.kb_chunks)}


@app.get("/notions")
def list_notions(subject: str | None = None, chapter: str | None = None, q: str | None = None, limit: int = 100):
    """Référentiel des 356 notions (filtrable) : permet à la plateforme de fournir notion_id."""
    from notions import norm
    out = [n for n in stack.engine.notions.values()
           if (not subject or n["subject"] == subject) and (not chapter or norm(chapter) in norm(n["chapter_title"]))
           and (not q or norm(q) in norm(n["name"]))]
    return {"total": len(out), "notions": out[:max(1, min(limit, 500))]}

# F1-bis à la demande : ne mélange jamais les fiches historiques et les preuves externes.
from demand_agent import DemandAgent
strict_agent = DemandAgent(stack.pipeline)

@app.post('/deepen/on-demand')
def deepen_on_demand(req: DeepenRequest):
    try:
        return strict_agent(**req.model_dump())
    except ValueError as e:
        raise HTTPException(422,str(e))
    except RuntimeError as e:
        raise HTTPException(503,str(e))
