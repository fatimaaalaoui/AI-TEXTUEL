"""T1/T2 : identification de la matière, de la notion et de l'intention d'approfondissement."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from engine import TfidfIndex, normalize, tokenize
from notions import is_generic, norm

INTENT_PATTERNS = {
    "compare": r"\bcompar|\bdifference|\bversus\b|\bvs\b|par rapport a|\bou bien\b|\bmieux que|\bcontre\b",
    "math": r"formule|demonstr|derive|mathemat|preuve|equation|fonction objectif|dimonstr|theoreme|calcul",
    "code": r"\bcode\b|python|implement|exemple pratique|bibliotheque|scikit|sklearn|pytorch|programm",
    "technical": r"fonctionne|architecture|algorithme|mecanisme|interne|etapes|comment marche|hyperparam",
    "limits": r"limite|erreur|piege|bonne pratique|inconvenient|surapprentissage|probleme",
    "prerequisites": r"prerequis|pre-requis|avant de|a savoir avant|connaissances necessaires",
    "papers": r"publication|article scientifique|\bpapers?\b|arxiv|etat de l'art|source scientifique|reference scientifique",
    "docs": r"documentation|doc officielle|site officiel|reference de l'api|api reference",
    "definition": r"qu.?est.?ce qu|c.?est quoi|\bdefinition|\bdefinir|\bwhat is\b|presentation generale|origine de|histoire de",
    "web": r"actualite|derniere|dernier|recent|nouveaute|\bweb\b|internet|google|en ligne|tendance|blog|tutoriel|tutorial",
    "repo": r"github|depot|repository|code source|open.?source|implementation de reference|projet existant",
    "library": r"bibliotheque|librairie|package|\bapi\b|framework|scikit|sklearn|pytorch|langchain|langgraph|xgboost|qdrant",
}
# sections produites selon l'intention ; sans intention précise : approfondissement complet
INTENT_SECTIONS = {
    "compare": ["comparative"], "math": ["theoretical"], "code": ["practical"],
    "technical": ["technical"], "limits": ["critical"], "prerequisites": [], "papers": [], "docs": [],
    "definition": [], "web": [], "repo": [], "library": [],
}
FULL = ["theoretical", "technical", "comparative", "practical", "critical"]
OUT_OF_SCOPE = "out_of_scope"


@dataclass
class Understanding:
    question: str
    subject: str | None = None
    concept_id: str | None = None
    concept_ids: list[str] = field(default_factory=list)
    notion_id: str | None = None          # notion consultée par l'étudiant (contexte de la demande)
    notion_name: str | None = None
    notion_source: str | None = None      # "context" (notion_id fourni) | "phrase" | "tfidf"
    confidence: float = 0.0
    intents: list[str] = field(default_factory=list)
    level_hint: str | None = None
    language: str = "fr"
    sections: list[str] = field(default_factory=list)
    in_scope: bool = True


class QuestionUnderstanding:
    CONCEPT_MIN = 0.18        # score minimal pour reconnaître une notion
    SECONDARY_RATIO = 0.6     # un 2e concept est retenu s'il atteint 60 % du meilleur score

    def __init__(self, engine):
        self.engine = engine
        real = {k: c for k, c in engine.concepts.items() if not c.get("stub")}
        self.ids = list(real)
        docs = [f"{(c['title'] + ' ') * 3}{c['keywords']} {c['id'].replace('_', ' ')}" for c in real.values()]
        self.index = TfidfIndex(docs)
        # noms de notions reconnaissables dans une phrase libre (les noms génériques exigent notion_id)
        self.phrases = sorted(((norm(n["name"]).strip(), n) for n in getattr(engine, "notions", {}).values()
                               if not is_generic(n["name"])), key=lambda x: -len(x[0]))

    def detect_language(self, q: str) -> str:
        toks = set(re.findall(r"[a-z]+", normalize(q)))
        fr = len(toks & {"le", "la", "les", "de", "des", "du", "est", "comment", "quelle", "pourquoi", "et", "un", "une", "avec"})
        en = len(toks & {"the", "of", "is", "what", "how", "why", "and", "a", "an", "with", "does", "between"})
        return "en" if en > fr else "fr"

    def _phrase_matches(self, question: str, sid: str | None) -> list[dict]:
        nq, out, seen = norm(question), [], set()
        for key, n in self.phrases:
            if sid and n["subject"] != sid:
                continue
            if re.search(r"(?<![a-z0-9])" + re.escape(key) + r"(?![a-z0-9])", nq) and n["effective_id"] not in seen:
                seen.add(n["effective_id"])
                out.append(n)
        return out

    def understand(self, question: str, subject: str | None = None, notion_id: str | None = None) -> Understanding:
        u = Understanding(question=question, language=self.detect_language(question))
        sid = self.engine.resolve_subject(subject) if subject else None
        forced = None
        if notion_id:
            forced = self.engine.resolve_notion(notion_id, sid)
            if forced is None:
                raise ValueError(f"Notion inconnue : {notion_id!r}")
            if sid and forced["subject"] != sid:
                raise ValueError(f"La notion {notion_id!r} n'appartient pas à la matière {subject!r}")
        scores = {self.ids[i]: s for i, s in self.index.scores(question).items()}
        if sid:
            scores = {c: s for c, s in scores.items() if self.engine.concepts[c]["subject"] == sid}
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])
        found: list[str] = []
        if ranked and ranked[0][1] >= self.CONCEPT_MIN:
            best = ranked[0][1]
            found = [c for c, s in ranked[:3] if s >= self.CONCEPT_MIN and s >= self.SECONDARY_RATIO * best]
            u.confidence = round(best, 3)
            u.notion_source = "tfidf"
        phrased = self._phrase_matches(question, sid)
        for n in phrased:
            if n["effective_id"] not in found:
                found.append(n["effective_id"])
        if phrased and not u.notion_source:
            u.notion_source, u.confidence = "phrase", 0.5
        if forced:                                           # la notion consultée est le sujet principal de la demande
            fid = forced["effective_id"]
            others = [c for c in found if c != fid][:2]
            u.concept_ids = [fid] + others
            u.notion_id, u.notion_name, u.notion_source, u.confidence = forced["id"], forced["name"], "context", 1.0
        else:
            u.concept_ids = found[:3]
            if phrased:
                u.notion_id, u.notion_name = phrased[0]["id"], phrased[0]["name"]
        if u.concept_ids:
            u.concept_id = u.concept_ids[0]
            u.subject = self.engine.concepts[u.concept_id]["subject"]
        else:
            u.subject = sid
            u.in_scope = False
        nq = normalize(question)
        u.intents = [name for name, pat in INTENT_PATTERNS.items() if re.search(pat, nq)]
        # Des voisins TF-IDF ne suffisent pas à établir une comparaison.
        if len({n["effective_id"] for n in phrased}) > 1 and "compare" not in u.intents:
            u.intents.append("compare")
        if re.search(r"debutant|simple|facile|vulgaris", nq):
            u.level_hint = "beginner"
        elif re.search(r"avance|rigoureu|formel|demonstr|expert|approfond", nq):
            u.level_hint = "advanced"
        wanted = [s for i in u.intents for s in INTENT_SECTIONS.get(i, [])]
        u.sections = [s for s in FULL if s in wanted] if wanted else list(FULL)
        return u
