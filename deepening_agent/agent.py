"""T16 : orchestration LangGraph du pipeline d'approfondissement."""
from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph


class AgentState(TypedDict, total=False):
    question: str
    subject: str | None
    student_id: str | None
    level: str | None
    notion_id: str | None
    understanding: Any
    plan: dict
    candidates: list
    hits: list
    external: list
    sections: list
    validation: dict
    result: dict


def build_agent(pipeline):
    def n_understand(s: AgentState):
        return {"understanding": pipeline.understand(s["question"], s.get("subject"), s.get("notion_id"))}

    def n_profile(s: AgentState):
        return {"plan": pipeline.plan(s["understanding"], s.get("student_id"), s.get("level"))}

    def n_retrieve(s: AgentState):
        return {"candidates": pipeline.retrieve(s["understanding"])}

    def n_rerank(s: AgentState):
        return {"hits": pipeline.rerank(s["understanding"], s["candidates"])}

    def n_enrich(s: AgentState):
        return {"external": pipeline.enrich(s["understanding"], s["plan"])}

    def n_build(s: AgentState):
        return {"sections": pipeline.build(s["understanding"], s["plan"], s["hits"], s.get("external"))}

    def n_validate(s: AgentState):
        return {"validation": pipeline.validate(s["sections"])}

    def n_format(s: AgentState):
        return {"result": pipeline.package(s["understanding"], s["plan"], s["sections"], s["validation"])}

    def n_refuse(s: AgentState):
        return {"result": pipeline.refusal(s["understanding"])}

    g = StateGraph(AgentState)
    for name, fn in [("understand", n_understand), ("profile", n_profile), ("retrieve", n_retrieve),
                     ("rerank", n_rerank), ("enrich", n_enrich), ("build", n_build), ("validate", n_validate),
                     ("format", n_format), ("refuse", n_refuse)]:
        g.add_node(name, fn)
    g.add_edge(START, "understand")
    g.add_conditional_edges("understand", lambda s: "profile" if s["understanding"].in_scope else "refuse",
                            {"profile": "profile", "refuse": "refuse"})
    for a, b in [("profile", "retrieve"), ("retrieve", "rerank"), ("rerank", "enrich"), ("enrich", "build"), ("build", "validate"),
                 ("validate", "format"), ("format", END), ("refuse", END)]:
        g.add_edge(a, b)
    app = g.compile()

    def invoke(question: str, subject: str | None = None, student_id: str | None = None,
               level: str | None = None, notion_id: str | None = None) -> dict:
        return app.invoke({"question": question, "subject": subject, "student_id": student_id, "level": level,
                           "notion_id": notion_id})["result"]

    invoke.graph = app
    return invoke
