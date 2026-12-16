"""Serveur MCP du module F1-bis.  Test : mcp dev mcp_server.py"""
from mcp.server.fastmcp import FastMCP

from engine import verify_citations as _verify
import sandbox
from stack import Stack

mcp = FastMCP("f1bis-deepening")
stack = Stack(use_mcp=False)   # le serveur ne se rappelle pas lui-même
engine = stack.engine


@mcp.tool()
def list_subjects() -> list[dict]:
    """Liste les six matières avec le nombre de concepts, fiches et chunks de cours."""
    return engine.list_subjects()


@mcp.tool()
def search_course(query: str, subject: str | None = None, top_k: int = 5) -> list[dict]:
    """Recherche dans les supports de cours officiels importés (liste vide si aucun cours importé)."""
    return engine.search_course(query, subject, top_k)


@mcp.tool()
def search_complements(query: str, subject: str | None = None, dimension: str | None = None,
                       top_k: int = 5) -> list[dict]:
    """Recherche dans les connaissances complémentaires. dimension : theoretical | technical | practical."""
    return engine.search_complements(query, subject, dimension, top_k)


@mcp.tool()
def prepare_deepening(question: str, subject: str | None = None, level: str = "intermediate",
                      dimension: str | None = None, top_k: int = 4) -> dict:
    """Prépare le contexte et le prompt d'approfondissement (level : beginner | intermediate | advanced)."""
    return engine.prepare_deepening(question, subject, level, dimension, top_k)


@mcp.tool()
def find_prerequisites(concept_id: str) -> list[dict]:
    """Prérequis d'un concept (bonus V0)."""
    return engine.find_prerequisites(concept_id)


@mcp.tool()
def find_related_concepts(concept_id: str) -> list[dict]:
    """Notions associées à un concept (bonus V0)."""
    return engine.find_related_concepts(concept_id)


@mcp.tool()
def verify_citations(answer: str, allowed_ids: list[str]) -> dict:
    """Vérifie que les citations [id] d'une réponse correspondent aux passages fournis (existence uniquement,
    pas la justification de l'affirmation)."""
    return _verify(answer[:20000], set(allowed_ids[:200]))


@mcp.tool()
def search_knowledge(query: str, subject: str | None = None, pool: int = 20) -> list[dict]:
    """Retrieval hybride (Qdrant + lexical, fusion RRF) sur les cours importés et les fiches complémentaires."""
    return stack.retriever.candidates(query[:1000], subject, max(1, min(pool, 50)))


@mcp.tool()
def understand_question(question: str, subject: str | None = None) -> dict:
    """T1/T2 : détecte la matière, la notion, l'intention et les sections à produire."""
    from dataclasses import asdict
    return asdict(stack.pipeline.understand(question[:1000], subject))


@mcp.tool()
def deepen(question: str, subject: str | None = None, student_id: str | None = None,
           level: str | None = None) -> dict:
    """Approfondissement structuré complet d'une notion (agent LangGraph)."""
    return stack.agent(question[:1000], subject, student_id, level)


@mcp.tool()
def get_mastery_level(student_id: str, concept_id: str) -> dict:
    """T3 : maîtrise, mode d'approfondissement et prérequis fragiles d'un étudiant pour une notion."""
    return stack.students.plan(student_id, concept_id, stack.graph)


@mcp.tool()
def recommend_learning_path(concept_id: str, student_id: str | None = None) -> list[dict]:
    """T11/T12 : parcours conseillé (prérequis non maîtrisés puis notion cible)."""
    mastery = stack.students.all_mastery(student_id) if student_id else {}
    return [{"id": c, "title": stack.graph.title(c)} for c in stack.graph.learning_path(concept_id, mastery)]


@mcp.tool()
def check_math(expr_a: str, expr_b: str) -> dict:
    """T7 : vérifie avec SymPy que deux expressions sont équivalentes (ex. dérivée de la sigmoïde)."""
    return sandbox.check_math(expr_a, expr_b)


@mcp.tool()
def execute_python(code: str, timeout: int = 10) -> dict:
    """T9 : exécute un extrait Python dans un sandbox de base (voir sandbox.py ; Docker conseillé en production)."""
    return sandbox.execute_python(code, timeout)


if __name__ == "__main__":
    mcp.run()
