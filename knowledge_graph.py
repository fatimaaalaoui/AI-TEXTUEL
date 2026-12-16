"""Graphe de connaissances pédagogique (NetworkX) : prérequis, notions liées, parcours d'apprentissage."""
from __future__ import annotations

import networkx as nx


class KnowledgeGraph:
    def __init__(self, concepts: dict[str, dict]):
        self.concepts = concepts
        self.g = nx.DiGraph()
        for cid, c in concepts.items():
            self.g.add_node(cid, title=c["title"], subject=c["subject"], chapter=c["chapter"])
        for cid, c in concepts.items():
            for p in c["prerequisites"]:
                self.g.add_edge(p, cid, rel="PREREQUISITE_OF")
        self.related_edges = {cid: list(c["related"]) for cid, c in concepts.items()}
        if not nx.is_directed_acyclic_graph(self.g):
            raise ValueError("Cycle détecté dans les prérequis : " + str(nx.find_cycle(self.g)))

    def _check(self, cid: str) -> None:
        if cid not in self.concepts:
            raise ValueError(f"Concept inconnu : {cid!r}")

    def prerequisites(self, cid: str, transitive: bool = True) -> list[str]:
        """Prérequis dans l'ordre d'étude (les plus fondamentaux d'abord)."""
        self._check(cid)
        if not transitive:
            return list(self.g.predecessors(cid))
        anc = nx.ancestors(self.g, cid)
        return [n for n in nx.topological_sort(self.g.subgraph(anc))]

    def related(self, cid: str) -> list[str]:
        self._check(cid)
        out = list(self.related_edges[cid])
        out += [o for o, rel in self.related_edges.items() if cid in rel and o not in out]   # symétrie
        return [o for o in out if o != cid]

    def siblings(self, cid: str) -> list[str]:
        """Concepts du même chapitre : candidats naturels pour une comparaison."""
        self._check(cid)
        c = self.concepts[cid]
        return [o for o, d in self.concepts.items()
                if o != cid and d["subject"] == c["subject"] and d["chapter"] == c["chapter"]]

    def learning_path(self, cid: str, mastery: dict[str, float] | None = None, threshold: float = 0.7) -> list[str]:
        """Prérequis non maîtrisés (maîtrise < threshold ou inconnue), puis le concept cible."""
        mastery = mastery or {}
        path = [p for p in self.prerequisites(cid) if mastery.get(p, 0.0) < threshold]
        return path + [cid]

    def title(self, cid: str) -> str:
        return self.concepts[cid]["title"]
