# F1-bis — Agent d'approfondissement pédagogique

Version intégrée à partir de V2.4 acquisition/EDA. Les six matières et les 356 notions sont conservées. Aucun travail F1/F2 ni standardisation de cours. Le nouveau endpoint `/deepen/on-demand` ne génère qu'à partir des passages externes admis ; les endpoints historiques restent disponibles pour compatibilité.

## Installation Windows PowerShell
Depuis le dossier `deepening_agent` (Python 3.11 ou 3.12 recommandé, Node/npm si les serveurs configurés le requièrent, Ollama installé séparément) :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-pipeline.txt
python scripts/check_env.py
python -m pytest -q tests_offline
python -m pytest -q tests
```

Configurer les secrets MCP `GITHUB_TOKEN`, `BRAVE_API_KEY` si disponibles, dans l'environnement, jamais dans le code. Vérifier la configuration des serveurs et leurs schémas réels avec `python scripts/check_mcp_servers.py`. Le réseau et les droits de réutilisation doivent être disponibles.

## Pipeline expérimental (sept notebooks)
`jupyter notebook` puis ouvrir `notebooks/` dans l'ordre 01 à 07. Chaque étape coûteuse est désactivée par défaut. Activer explicitement EXECUTE (ou EXECUTE_NETWORK dans 01). Ne pas exécuter l'ancien run_scout pour cette démarche : il mélange acquisition et transformation.

```powershell
python scripts/collect_raw.py --dry-run --notion XGBoost
python scripts/collect_raw.py --notion XGBoost
# Ensuite étendre progressivement :
python scripts/collect_raw.py --subject ml --limit 5 --delay 1
# Pour le référentiel entier : python scripts/collect_raw.py
```

Les sorties RawDoc des collecteurs sont conservées sous `data/01_raw/complements/acquisition` ; elles ne sont pas forcément les réponses HTTP intégrales (limites des collecteurs). Reprise par requête réussie. Examiner le journal et le notebook 02. Les réponses vides ne constituent pas des documents.

```powershell
python scripts/pipeline.py preprocess
python scripts/pipeline.py chunks
python scripts/pipeline.py index --embedder bge-m3
```

Le prétraitement reconstruit les fichiers dérivés à partir des acquisitions ; conserver les anciennes sorties séparément si nécessaire. Les sources sans licence attestée restent en attente ; vérifier manuellement les licences, droits et provenance avant admission. Les scores et classifications sont heuristiques, pas des mesures validées. L'index expérimental est persistant dans `data/qdrant_experiment` ; l'API reconstruit son index propre à partir de `knowledge_chunks.jsonl`. Le retrieval hybride reste BGE-M3 dense + TF-IDF + RRF, et non le sparse natif BGE-M3.

## Génération

```powershell
ollama pull qwen2.5:7b
$env:EMBEDDER='bge-m3'
$env:RERANKER='bge'
$env:USE_LLM='1'
$env:USE_MCP='1'
$env:OLLAMA_MODEL='qwen2.5:7b'
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Utiliser Qdrant en mémoire par défaut pour éviter la concurrence entre le serveur MCP local et l'API. Ne pas exposer cette API sur Internet : authentification et isolation de production non incluses. Les serveurs MCP sont des programmes tiers : examiner leurs versions et permissions avant lancement. Redémarrer l'API après toute modification des chunks.

Swagger : http://127.0.0.1:8000/docs. GET /notions fournit les identifiants exacts. POST /deepen/on-demand :

```json
{"subject":"ml","notion_id":"ml:modeles_avances:xgboost","question":"Détaille le calcul du gain de séparation avec un exemple numérique.","level":"advanced"}
```

Le nouvel agent utilise LangGraph et le retriever existant. Il exclut les cours et fiches provisoires comme preuves. Si les résultats MCP dynamiques sont disponibles, ils sont présentés séparément en attendant validation de provenance/licence ; ils ne sont pas injectés dans le nouveau prompt. Le seuil de trois passages qui déclenche la tentative d'enrichissement n'est pas une mesure de suffisance sémantique. Aucun code externe n'est exécuté par ce nouvel endpoint. Sans corpus, il répond `insufficient_context`. Sans LLM, `retrieval_only`. Les identifiants de citation sont vérifiés, pas leur fidélité sémantique.

## Évaluation
Six cas pilotes (un par matière) dans `data/05_evaluation/cases.jsonl`. Annoter `relevant_ids` avec les passages réellement pertinents AVANT d'évaluer. `python scripts/pipeline.py evaluate` appelle le nouvel endpoint et conserve réponses, sources, latences et métriques de retrieval lorsque les annotations existent. Notebook 07 pour visualisation. La validation scientifique et RAGAS restent à effectuer sur un corpus réel.

## Vérifications locales
Trois tests hors ligne réussis avec fixtures temporaires et LLM simulé ; manifeste valide ; compilation et dry-run vérifiés. Aucune collecte réelle : DNS inaccessible. MCP, LangGraph, Qdrant et sentence-transformers manquants dans l'environnement de construction. Les tests historiques ne sont donc pas vérifiés et aucune performance réelle n'est annoncée. Les dossiers du corpus sont vides. Les notebooks sont des procédures exécutables, pas des résultats expérimentaux acquis.
