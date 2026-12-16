# ml | Machine Learning
Fondements | Apprentissage supervisé, non supervisé, semi-supervisé, par renforcement
Régression | Régression linéaire, polynomiale, Ridge, Lasso, Elastic Net
Classification | Régression logistique, kNN, SVM, Naive Bayes
Arbres de décision | Entropie, Gini, Information Gain, pruning
Ensemble Learning | Bagging, Boosting, Stacking
Modèles avancés | Random Forest, Extra Trees, XGBoost, LightGBM, CatBoost
Clustering | K-means, DBSCAN, clustering hiérarchique, GMM
Réduction de dimension | PCA, LDA, t-SNE, UMAP
Recommandation | Filtrage collaboratif, ALS, Content-Based, Hybrid Recommendation
Optimisation | Gradient Descent, SGD, Adam
Prétraitement | Normalisation, standardisation, encodage, imputation
Feature Engineering | Sélection et extraction des caractéristiques
Évaluation | Accuracy, Precision, Recall, F1, ROC-AUC, RMSE, MAE, R²
Généralisation | Overfitting, Underfitting, biais-variance, régularisation
Hyperparamètres | Grid Search, Random Search, optimisation bayésienne, FLAML
# genai | IA générative
Fondements | Modèles génératifs et discriminatifs, distributions probabilistes
Réseaux neuronaux | ANN, CNN, backpropagation
Autoencodeurs | Encoder, Decoder, espace latent, reconstruction
Variantes AE | Dense AE, CAE, Denoising AE, Sparse AE
VAE | Distribution latente, divergence KL, ELBO
VAE avancés | β-VAE, reparametrization trick, CVAE
GAN | Générateur, discriminateur, apprentissage adversarial
Variantes GAN | DCGAN, CGAN, WGAN, CycleGAN
Problèmes GAN | Mode Collapse, instabilité, gradients
Diffusion | Forward Process, Reverse Process, DDPM
Architectures | U-Net, Stable Diffusion, Latent Diffusion
Génération conditionnelle | Classes, prompts, conditions
Évaluation | FID, Inception Score, qualité et diversité
Implémentation | PyTorch, TensorFlow, entraînement et inférence
# agentic | Agentic AI
Fondements des agents | Perception, raisonnement, décision, action
Architecture | LLM, mémoire, outils, état, environnement
Raisonnement | ReAct, Plan-and-Execute, Reflection
Tool Calling | Function Calling, schémas JSON, validation
Workflows | Workflows déterministes et agents dynamiques
LangChain | Models, Tools, Prompts, Chains, Agents
LangGraph | State, Nodes, Edges, Conditional Edges, Checkpoints
Mémoire | Short-Term Memory, Long-Term Memory
MCP | Host, Client, Server
Primitives MCP | Tools, Resources, Prompts
Communication MCP | JSON-RPC, stdio, Streamable HTTP
Middleware | Input, Output, Model, Tool Middleware
Multi-Agent | Supervisor, Router, coopération, spécialisation
A2A | Communication entre agents
Agentic RAG | Planification, recherche dynamique, réflexion
Sécurité | Guardrails, Prompt Injection, permissions
Human-in-the-Loop | Intervention humaine et approbation
Monitoring | LangSmith, tracing, observabilité
Évaluation | Task Success Rate, Tool Accuracy, latence
# nlp | NLP
Prétraitement | Tokenisation, normalisation, stop words
Analyse morphologique | Stemming, lemmatisation
Représentation statistique | One-Hot, Bag of Words, n-grams, TF-IDF
Word Embeddings | Word2Vec, CBOW, Skip-Gram
Autres embeddings | GloVe, FastText, Doc2Vec
Similarité | Cosinus, distance euclidienne, produit scalaire
Modèles séquentiels | RNN, LSTM, GRU
Seq2Seq | Encoder-Decoder
Attention | Attention, Self-Attention, Multi-Head Attention
Tokenisation avancée | BPE, WordPiece, SentencePiece
Transformers | Encoder, Decoder
Modèles contextualisés | BERT, RoBERTa, CamemBERT
Sentence Embeddings | SBERT, MiniLM, E5, BGE
Classification textuelle | Classification binaire et multiclasse
Extraction d'information | NER, POS Tagging
Analyse textuelle | Sentiment Analysis, Topic Modeling
Génération linguistique | Traduction, résumé, Question Answering
Évaluation | BLEU, ROUGE, BERTScore, Perplexity
Bibliothèques | NLTK, spaCy, Gensim, Transformers
# genai_text | IA générative textuelle
Transformers | Encoder-only, Decoder-only, Encoder-Decoder
Attention | Query, Key, Value, Scaled Dot-Product Attention
Position | Positional Encoding, RoPE
LLM | GPT, Llama, Qwen, Mistral
Entraînement | Pretraining, Next Token Prediction
Fine-tuning | Full Fine-tuning, SFT, Instruction Tuning
PEFT | LoRA, QLoRA, Adapters
Alignement | RLHF, DPO
Prompt Engineering | Zero-shot, Few-shot, Reasoning Prompts
Génération | Temperature, Top-K, Top-P, Beam Search
RAG | Naive RAG, Advanced RAG, Modular RAG
Chunking | Fixed-Size, Sliding Window, Recursive, Semantic, Hierarchical, Agentic, Late Chunking
Embeddings | Dense, Sparse, Multi-Vector
Modèles d'embedding | BGE-M3, E5, MiniLM, SBERT
Bases vectorielles | Qdrant, FAISS, ChromaDB, Milvus
Indexation | HNSW, IVF, ANN
Retrieval | Dense Retrieval, Sparse Retrieval, BM25, SPLADE
Hybrid Retrieval | Fusion RRF, fusion pondérée
Reranking | Bi-Encoder, Cross-Encoder, ColBERT
CAG | Cache-Augmented Generation, KV Cache, Prefix Caching
GraphRAG | Knowledge Graph, recherche relationnelle
Agentic RAG | Outils, planification, recherche itérative
Optimisation | Quantification, gestion du contexte
Évaluation | RAGAS, Faithfulness, Answer Relevancy
Sécurité | Hallucinations, Prompt Injection, validation des sorties
Déploiement | Ollama, Hugging Face, API LLM
# python | Python
Fondamentaux | Variables, types, opérateurs
Structures de données | List, Tuple, Set, Dictionary
Contrôle | Conditions, boucles, comprehensions
Fonctions | Paramètres, Lambda, args, kwargs
Programmation fonctionnelle | Map, Filter, Reduce
Récursivité | Fonctions récursives, complexité
POO | Classes, objets, constructeurs
POO avancée | Héritage, polymorphisme, encapsulation, abstraction
Programmation avancée | Décorateurs, générateurs, itérateurs
Exceptions | Try, Except, Finally, Raise
Fichiers | TXT, CSV, JSON, Context Managers
Modules | Imports, packages, environnements virtuels
Programmation asynchrone | Async, Await, asyncio
Parallélisme | Threading, Multiprocessing
Manipulation des données | NumPy, Pandas
API | Requests, FastAPI, REST
Validation | Pydantic, Type Hints
Tests | unittest, pytest
Bonnes pratiques | PEP 8, SOLID, architecture modulaire
