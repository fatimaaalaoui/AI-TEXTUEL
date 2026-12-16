"""Modèle de l'étudiant : maîtrise par concept (SQLite), mise à jour à partir des résultats F2/F3."""
from __future__ import annotations

import sqlite3
import time

# Seuils indicatifs (hypothèses de conception à valider avec l'enseignant)
BANDS = [
    (0.40, "remediation", "beginner"),      # rappel des prérequis
    (0.70, "progressive", "intermediate"),  # approfondissement progressif
    (0.85, "technical", "advanced"),        # approfondissement technique
    (1.01, "scientific", "advanced"),       # approfondissement scientifique avancé
]
ALPHA = 0.4   # poids du dernier résultat dans la moyenne mobile exponentielle


def band_for(score: float | None) -> tuple[str, str]:
    if score is None:
        return "progressive", "intermediate"      # étudiant inconnu : niveau intermédiaire par défaut
    for limit, mode, level in BANDS:
        if score < limit:
            return mode, level
    return BANDS[-1][1], BANDS[-1][2]


class StudentStore:
    def __init__(self, path: str = ":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.execute("""CREATE TABLE IF NOT EXISTS mastery(
            student_id TEXT, concept_id TEXT, score REAL, n INTEGER, updated REAL,
            PRIMARY KEY(student_id, concept_id))""")

    def record_result(self, student_id: str, concept_id: str, result: float) -> float:
        """result dans [0, 1] (note d'un exercice F2/F3). Renvoie la nouvelle maîtrise."""
        if not 0.0 <= result <= 1.0:
            raise ValueError("result doit être dans [0, 1]")
        old = self.get_mastery(student_id, concept_id)
        new = result if old is None else (1 - ALPHA) * old + ALPHA * result
        n = self.db.execute("SELECT n FROM mastery WHERE student_id=? AND concept_id=?",
                            (student_id, concept_id)).fetchone()
        self.db.execute("INSERT OR REPLACE INTO mastery VALUES (?,?,?,?,?)",
                        (student_id, concept_id, new, (n[0] if n else 0) + 1, time.time()))
        self.db.commit()
        return new

    def get_mastery(self, student_id: str, concept_id: str) -> float | None:
        row = self.db.execute("SELECT score FROM mastery WHERE student_id=? AND concept_id=?",
                              (student_id, concept_id)).fetchone()
        return row[0] if row else None

    def all_mastery(self, student_id: str) -> dict[str, float]:
        return dict(self.db.execute("SELECT concept_id, score FROM mastery WHERE student_id=?", (student_id,)))

    def plan(self, student_id: str | None, concept_id: str, graph) -> dict:
        mastery = self.all_mastery(student_id) if student_id else {}
        score = mastery.get(concept_id)
        mode, level = band_for(score)
        weak = [p for p in graph.prerequisites(concept_id) if mastery.get(p, 1.0) < BANDS[0][0]]
        if weak and mode != "remediation":      # une lacune sur un prérequis ramène à la remise à niveau
            mode, level = "remediation", "beginner"
        return {"student_id": student_id, "concept_id": concept_id, "mastery": score, "mode": mode,
                "level": level, "weak_prerequisites": weak,
                "learning_path": graph.learning_path(concept_id, mastery)}
