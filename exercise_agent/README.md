# F1 · Atelier d’exercices

Agent local d’entraînement pour AI-TEXTUEL. Il fonctionne indépendamment du tuteur F1bis. Son interface et son API FastAPI utilisent le port 8020 sur la boucle locale. Usage individuel sur un poste de confiance. Aucun compte, aucun service cloud.

## Démarrage Windows

Depuis ce dossier avec Python 3.12, activer un environnement contenant les dépendances ou utiliser le fichier lancer.cmd. Si le venv du tuteur est déjà actif, il peut être réutilisé.

```cmd
python -m pip install -r requirements.txt
python app.py
```

Ouvrir http://127.0.0.1:8020 puis choisir une matière et un niveau. Le bouton de correction apparaît dès le premier exercice. La solution et sa justification sont envoyées après soumission. Une nouvelle tentative depuis l’historique crée un nouvel exercice et compte séparément. Un niveau correspond à une activité fixe par matière dans la banque. Les choix sont mélangés.

## Deux modes

- Banque locale : 18 exercices originaux pour Python, Machine Learning, NLP, IA agentique, IA générative et IA générative textuelle. QCM, calculs et lecture de code sans exécution. Aucun modèle ni PDF requis.
- Mes cours + Qwen : choisir une notion parmi celles pour lesquelles la recherche lexicale a repéré un extrait dans la matière. Ollama doit fonctionner sur 127.0.0.1:11434 avec qwen2.5:3b. Le modèle propose un QCM, trois distracteurs, un indice, une justification et un extrait vérifiable. Un passage candidat ne garantit pas la pertinence. La validation écarte notamment les choix identiques et les citations absentes. Elle ne garantit pas que la solution générée est correcte. Réserver les notes à l’entraînement.

Le référentiel comprend 356 notions. Les contenus disponibles dépendent de la copie de course_chunks.jsonl. L’agent cherche dans deepening_agent à côté de ce dossier, à la racine du projet, dans son propre dossier et dans le dossier utilisateur. Pour définir un autre chemin dans CMD avant le lancement :

```cmd
set "COURSE_CHUNKS=C:\chemin\data\03_chunks\course_chunks.jsonl"
set "OLLAMA_MODEL=qwen2.5:3b"
python app.py
```

Les passages doivent contenir subject et text. Les champs source et page identifient le support. Le fichier est lu sans modification. La recherche par mots ne requiert ni serveur Qdrant ni calcul de nouveaux embeddings. Un nouveau chargement de la page actualise les notions proposées. Aucune nouvelle collecte.

## Tests et API

```cmd
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Documentation interactive sur http://127.0.0.1:8020/docs. GET /api/info, POST /api/tasks, GET /api/tasks/{id}/hint, POST /api/tasks/{id}/answer et GET /api/progress. Exemple de corps pour créer une activité :

```json
{"subject":"python","level":2,"mode":"local"}
```

Le score cumule toutes les réponses soumises sur ce poste. L’historique affiche les douze dernières tentatives créées et corrigées. Les exercices, extraits et réponses sont stockés dans local/progress.sqlite, exclu du dépôt. Ne pas exposer ce serveur sans authentification sur le réseau.
