import json
from pathlib import Path

K = Path(__file__).resolve().parent.parent / "data" / "knowledge"


def test_referential_matches_course_structure():
    subj = json.loads((K / "subjects.json").read_text(encoding="utf-8"))
    ch = json.loads((K / "chapters.json").read_text(encoding="utf-8"))
    nt = json.loads((K / "notions.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in subj] == ["ml", "genai", "agentic", "nlp", "genai_text", "python"]
    assert len(ch) == 112 and len(nt) == 356
    assert {n["chapter"] for n in nt} == {c["id"] for c in ch}
    assert len({n["id"] for n in nt}) == len(nt)                      # identifiants uniques
    assert any(n["name"] == "XGBoost" and n["concept_id"] == "xgboost" for n in nt)
    assert any(n["name"] == "CatBoost" and n["status"] == "a_rediger" for n in nt)
