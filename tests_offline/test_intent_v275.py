import pytest
from engine import DeepeningEngine
from understanding import QuestionUnderstanding

@pytest.mark.parametrize("question,comparison", [
    ("Quelle est la signification mathématique de la pénalité L1 dans la fonction objectif ?",False),
    ("Que montre la validation rolling-origin pour les prévisions PM10 à plusieurs horizons ?",False),
    ("Compare XGBoost et Random Forest",True),
    ("Quelle différence entre validation statique et validation glissante ?",True),
])
def test_routing_v275(question,comparison):
    engine=DeepeningEngine()
    notion=next(n["id"] for n in engine.notions.values() if n["name"]=="XGBoost")
    result=QuestionUnderstanding(engine).understand(question,notion_id=notion)
    assert ("compare" in result.intents)==comparison
