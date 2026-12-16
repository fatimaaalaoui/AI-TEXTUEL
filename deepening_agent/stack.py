"""Assemblage de l'application : moteur, embeddings, Qdrant, reranker, graphe, profils, pipeline, agent."""
from __future__ import annotations

import os

from agent import build_agent
from deepening import DeepeningPipeline
from embeddings import get_embedder
from engine import DeepeningEngine
from knowledge_graph import KnowledgeGraph
from rerank import get_reranker
from retrieval import HybridRetriever, MCPRetriever
from student_model import StudentStore
from vector_store import QdrantStore


class Stack:
    def __init__(self, use_llm: bool | None = None, embedder: str | None = None, reranker: str | None = None,
                 students_path: str | None = None, qdrant_location: str | None = None,
                 use_mcp: bool | None = None, mcp_config: dict | str | None = None,
                 kb_chunks_path: str | None = None, chunks_path: str | None = None):
        paths = {k: v for k, v in (("kb_chunks_path", kb_chunks_path), ("chunks_path", chunks_path)) if v}
        self.engine = DeepeningEngine(**paths)
        self.graph = KnowledgeGraph(self.engine.concepts)
        self.students = StudentStore(students_path or os.getenv("STUDENTS_DB", ":memory:"))
        store = QdrantStore(get_embedder(embedder), location=qdrant_location)
        self.retriever = HybridRetriever(self.engine, store, get_reranker(reranker))
        self.mcp = None
        use_mcp = (os.getenv("USE_MCP") == "1") if use_mcp is None else use_mcp
        if use_mcp:
            from mcp_client import McpHost, load_config
            cfg = mcp_config if isinstance(mcp_config, dict) else load_config(
                mcp_config or os.getenv("MCP_CONFIG", "configs/mcp_servers.json"))
            self.mcp = McpHost(cfg).start()
            if self.mcp.status.get("f1bis", {}).get("connected"):      # retrieval via MCP (client -> serveur)
                self.retriever = MCPRetriever(self.mcp, self.retriever.reranker)
        use_llm = (os.getenv("USE_LLM") == "1") if use_llm is None else use_llm
        self.pipeline = DeepeningPipeline(self.engine, self.retriever, self.graph, self.students,
                                          llm=self.engine.generate if use_llm else None, mcp=self.mcp)
        self.agent = build_agent(self.pipeline)

    def close(self) -> None:
        if self.mcp:
            self.mcp.close()
