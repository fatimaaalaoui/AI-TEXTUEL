"""Corpus initial F1-bis : 35 concepts x 3 dimensions = 105 fiches.

ATTENTION : ces fiches sont des synthèses pédagogiques ORIGINALES et PROVISOIRES
(status = "draft_original"). Elles ne remplacent ni les cours des enseignants ni
les sources officielles listées dans SOURCES. Elles doivent être relues et
alignées sur les supports de l'établissement avant toute utilisation en production.
"""

SUBJECTS = [
    {"id": "ml", "name": "Machine Learning"},
    {"id": "genai", "name": "IA générative"},
    {"id": "agentic", "name": "Agentic AI"},
    {"id": "nlp", "name": "NLP"},
    {"id": "genai_text", "name": "IA générative textuelle"},
    {"id": "python", "name": "Python"},
]

# source_id -> (titre, url, type)
SOURCES = {
    "google_mlcc": ("Google Machine Learning Crash Course", "https://developers.google.com/machine-learning/crash-course", "course"),
    "sklearn": ("scikit-learn User Guide", "https://scikit-learn.org/stable/user_guide", "doc"),
    "d2l": ("Dive into Deep Learning", "https://d2l.ai/chapter_advanced/", "course"),
    "hf_agents": ("Hugging Face Agents Course", "https://huggingface.co/learn/agents-course/en/unit0/introduction", "course"),
    "langchain": ("LangChain et LangGraph", "https://docs.langchain.com/oss/python/learn", "doc"),
    "mcp_sdk": ("MCP Python SDK", "https://py.sdk.modelcontextprotocol.io/v1/", "doc"),
    "cs224n": ("Stanford CS224N - Natural Language Processing with Deep Learning", "https://web.stanford.edu/class/cs224n/", "course"),
    "hf_llm": ("Hugging Face LLM Course (fr)", "https://huggingface.co/learn/llm-course/fr/chapter1/1", "course"),
    "bge_m3": ("BGE-M3", "https://huggingface.co/BAAI/bge-m3", "model_card"),
    "bge_reranker": ("BGE Reranker v2 m3", "https://huggingface.co/BAAI/bge-reranker-v2-m3", "model_card"),
    "python_tuto": ("Documentation officielle Python 3.13 (fr) - Tutoriel", "https://docs.python.org/fr/3.13/tutorial/index.html", "doc"),
    # Publications fondatrices (identifiants arXiv à contrôler via l'outil verify_citations)
    "arxiv_vae": ("Kingma & Welling - Auto-Encoding Variational Bayes", "https://arxiv.org/abs/1312.6114", "paper"),
    "arxiv_gan": ("Goodfellow et al. - Generative Adversarial Networks", "https://arxiv.org/abs/1406.2661", "paper"),
    "arxiv_wgan": ("Arjovsky et al. - Wasserstein GAN", "https://arxiv.org/abs/1701.07875", "paper"),
    "arxiv_wgangp": ("Gulrajani et al. - Improved Training of Wasserstein GANs", "https://arxiv.org/abs/1704.00028", "paper"),
    "arxiv_ddpm": ("Ho et al. - Denoising Diffusion Probabilistic Models", "https://arxiv.org/abs/2006.11239", "paper"),
    "arxiv_react": ("Yao et al. - ReAct", "https://arxiv.org/abs/2210.03629", "paper"),
    "arxiv_w2v": ("Mikolov et al. - Efficient Estimation of Word Representations", "https://arxiv.org/abs/1301.3781", "paper"),
    "arxiv_attention": ("Vaswani et al. - Attention Is All You Need", "https://arxiv.org/abs/1706.03762", "paper"),
    "arxiv_bert": ("Devlin et al. - BERT", "https://arxiv.org/abs/1810.04805", "paper"),
    "arxiv_lora": ("Hu et al. - LoRA", "https://arxiv.org/abs/2106.09685", "paper"),
    "arxiv_qlora": ("Dettmers et al. - QLoRA", "https://arxiv.org/abs/2305.14314", "paper"),
    "arxiv_rag": ("Lewis et al. - Retrieval-Augmented Generation", "https://arxiv.org/abs/2005.11401", "paper"),
    "arxiv_xgboost": ("Chen & Guestrin - XGBoost: A Scalable Tree Boosting System", "https://arxiv.org/abs/1603.02754", "paper"),
    "xgboost_docs": ("Documentation XGBoost", "https://xgboost.readthedocs.io/", "doc"),
    "lightgbm_docs": ("Documentation LightGBM", "https://lightgbm.readthedocs.io/", "doc"),
    "spark_cf": ("Spark MLlib - Collaborative Filtering (ALS)", "https://spark.apache.org/docs/latest/ml-collaborative-filtering.html", "doc"),
    "arxiv_bpe": ("Sennrich et al. - Neural Machine Translation of Rare Words with Subword Units", "https://arxiv.org/abs/1508.07909", "paper"),
    "arxiv_cag": ("Chan et al. - Don't Do RAG: When Cache-Augmented Generation is All You Need", "https://arxiv.org/abs/2412.15605", "paper"),
    "arxiv_hnsw": ("Malkov & Yashunin - HNSW", "https://arxiv.org/abs/1603.09320", "paper"),
}

DIM_LABEL = {
    "theoretical": "Théorique / mathématique",
    "technical": "Technique",
    "practical": "Pratique (code)",
    "comparative": "Comparatif",
    "critical": "Limites et bonnes pratiques",
}


def C(id, subject, chapter, title, keywords, prerequisites, related, sources, theo, tech, prat, comp="", crit=""):
    return {
        "id": id, "subject": subject, "chapter": chapter, "title": title,
        "keywords": keywords, "prerequisites": prerequisites, "related": related,
        "sources": sources, "theoretical": theo.strip(), "technical": tech.strip(),
        "practical": prat.strip(), "comparative": comp.strip(), "critical": crit.strip(),
    }


CONCEPTS = [
    # ------------------------------------------------------------ MACHINE LEARNING
    C("gradient_descent", "ml", "Optimisation", "Descente de gradient (GD, SGD)",
      "gradient descent SGD mini-batch momentum Adam pas d'apprentissage learning rate optimisation coût",
      [], ["regularization", "svm"], ["google_mlcc", "d2l"],
      r'''La descente de gradient minimise une fonction de coût différentiable J(θ) en déplaçant les paramètres dans la direction opposée au gradient : θ ← θ − η ∇J(θ), où η est le pas d'apprentissage. Pour une fonction convexe et L-lisse, un pas η ≤ 1/L garantit la décroissance de J et une convergence en O(1/k) ; si J est fortement convexe, la convergence est linéaire. Un pas trop grand fait diverger l'algorithme, un pas trop petit le rend très lent.''',
      r'''Variantes : batch (gradient sur tout le jeu de données), SGD (un exemple à la fois) et mini-batch (compromis, standard en pratique). Le momentum accumule une moyenne mobile des gradients pour amortir les oscillations ; Adam combine momentum et normalisation par la moyenne mobile des carrés des gradients. Un planificateur de pas (learning-rate schedule) réduit η au cours de l'entraînement.''',
      r'''import numpy as np
x = np.random.randn(100)
X = np.c_[np.ones(100), x]
y = 3 + 2 * x + 0.1 * np.random.randn(100)
theta = np.zeros(2)
for _ in range(500):
    grad = 2 / len(y) * X.T @ (X @ theta - y)   # gradient de l'erreur quadratique moyenne
    theta -= 0.1 * grad
print(theta)  # proche de [3, 2]'''),

    C("regularization", "ml", "Modèles linéaires", "Régularisation Ridge et Lasso",
      "ridge lasso régularisation L1 L2 elasticnet surapprentissage overfitting pénalité coefficients",
      ["gradient_descent"], ["svm", "random_forest"], ["sklearn", "google_mlcc"],
      r'''Ridge ajoute une pénalité λ‖w‖₂² à la perte, Lasso ajoute λ‖w‖₁. Ridge admet une solution fermée w = (XᵀX + λI)⁻¹Xᵀy et réduit les coefficients sans les annuler. Lasso produit des solutions parcimonieuses (certains coefficients exactement nuls) parce que la pénalité L1 n'est pas différentiable en zéro : il réalise donc une sélection de variables. Du point de vue bayésien, Ridge correspond à un a priori gaussien et Lasso à un a priori de Laplace sur les poids.''',
      r'''En scikit-learn : Ridge(alpha) et Lasso(alpha), où alpha joue le rôle de λ. Il faut standardiser les variables au préalable car les pénalités dépendent de l'échelle. ElasticNet combine L1 et L2. Le choix de alpha se fait par validation croisée (RidgeCV, LassoCV). Lasso est résolu par descente de coordonnées.''',
      r'''from sklearn.linear_model import LassoCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
model = make_pipeline(StandardScaler(), LassoCV(cv=5))
model.fit(X_train, y_train)
print(model[-1].alpha_, model[-1].coef_)  # les coefficients nuls indiquent les variables écartées'''),

    C("svm", "ml", "Classification", "Machines à vecteurs de support (SVM)",
      "svm support vector machine marge noyau kernel rbf hyperplan vecteurs de support classification",
      ["regularization"], ["pca"], ["sklearn", "google_mlcc"],
      r'''Le SVM linéaire à marge dure cherche l'hyperplan wᵀx + b = 0 de marge maximale 2/‖w‖, c'est-à-dire qu'il minimise ½‖w‖² sous les contraintes yᵢ(wᵀxᵢ + b) ≥ 1. À marge souple, on ajoute des variables d'écart ξᵢ et un terme C·Σξᵢ : C arbitre entre une marge large et les erreurs d'entraînement. Le problème dual ne dépend que des produits scalaires xᵢᵀxⱼ, ce qui permet l'astuce du noyau.''',
      r'''Noyaux courants : linéaire, polynomial, RBF K(x, x') = exp(−γ‖x − x'‖²). Seuls les vecteurs de support (αᵢ > 0) définissent la frontière. L'entraînement coûte entre O(n²) et O(n³) : SVC devient lent au-delà de quelques dizaines de milliers d'exemples, LinearSVC est alors une alternative. Les variables doivent être normalisées.''',
      r'''from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV
pipe = make_pipeline(StandardScaler(), SVC(kernel="rbf"))
grid = GridSearchCV(pipe, {"svc__C": [0.1, 1, 10], "svc__gamma": ["scale", 0.01, 0.1]}, cv=5)
grid.fit(X_train, y_train)
print(grid.best_params_)'''),

    C("random_forest", "ml", "Ensemble Learning", "Forêts aléatoires et bagging",
      "random forest forêt aléatoire bagging bootstrap arbres de décision out-of-bag importance variables variance",
      [], ["roc_auc"], ["sklearn", "google_mlcc"],
      r'''Une forêt aléatoire moyenne B arbres de décision entraînés sur des échantillons bootstrap (bagging), en tirant à chaque nœud un sous-ensemble aléatoire de variables candidates. La variance de la moyenne de B variables de variance σ² et de corrélation ρ vaut ρσ² + (1 − ρ)σ²/B : décorréler les arbres réduit la variance sans augmenter beaucoup le biais.''',
      r'''Hyperparamètres : n_estimators, max_features (√p par défaut en classification), max_depth, min_samples_leaf. Environ 37 % des exemples (1/e) ne figurent pas dans un échantillon bootstrap ; l'erreur out-of-bag fournit donc une estimation de généralisation sans jeu de validation. L'importance des variables se mesure par diminution d'impureté ou par permutation.''',
      r'''from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, random_state=0)
rf = RandomForestClassifier(n_estimators=300, oob_score=True, random_state=0).fit(X_tr, y_tr)
print("OOB :", rf.oob_score_, "test :", rf.score(X_te, y_te))'''),

    C("pca", "ml", "Réduction de dimension", "Analyse en composantes principales (PCA)",
      "pca acp composantes principales variance expliquée svd valeurs propres réduction de dimension covariance",
      [], ["autoencoder"], ["sklearn", "google_mlcc"],
      r'''L'ACP projette les données centrées sur les directions de variance maximale. Ce sont les vecteurs propres de la matrice de covariance Σ = XᵀX/(n − 1) ; la variance expliquée par la k-ième composante est la valeur propre λₖ. Elle est équivalente à la SVD X = UΣVᵀ : les composantes principales sont les colonnes de V.''',
      r'''En pratique on utilise la SVD plutôt que la diagonalisation de Σ (stabilité numérique). Il faut centrer les données et, le plus souvent, standardiser les variables. On choisit k d'après le ratio cumulé de variance expliquée (par exemple 95 %). L'ACP est linéaire ; pour des structures non linéaires : Kernel PCA, t-SNE, UMAP (surtout pour la visualisation).''',
      r'''from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_wine
X, _ = load_wine(return_X_y=True)
X = StandardScaler().fit_transform(X)
pca = PCA(n_components=0.95).fit(X)   # garde 95 % de la variance
print(pca.n_components_, pca.explained_variance_ratio_.cumsum())'''),

    C("roc_auc", "ml", "Évaluation", "Évaluation : F1, ROC-AUC et validation croisée",
      "roc auc f1 précision rappel validation croisée cross-validation seuil classes déséquilibrées fuite de données",
      [], ["random_forest"], ["sklearn", "google_mlcc"],
      r'''Pour un classifieur à score, la courbe ROC trace le taux de vrais positifs TPR = TP/(TP + FN) en fonction du taux de faux positifs FPR = FP/(FP + TN) quand le seuil varie. L'AUC est la probabilité qu'un exemple positif tiré au hasard reçoive un score supérieur à celui d'un négatif tiré au hasard ; 0,5 correspond au hasard.''',
      r'''Le F1 = 2PR/(P + R) dépend du seuil de décision ; l'AUC en est indépendante. Sur des classes très déséquilibrées, la courbe précision-rappel (average precision) est plus informative que la ROC. On estime ces métriques par validation croisée stratifiée, en veillant à éviter la fuite de données : tout prétraitement doit être ajusté uniquement sur la partie entraînement de chaque pli.''',
      r'''from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, StratifiedKFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
scores = cross_val_score(LogisticRegression(max_iter=1000), X, y, cv=cv, scoring="roc_auc")
print(scores.mean(), scores.std())'''),

    # ------------------------------------------------------------ IA GÉNÉRATIVE
    C("autoencoder", "genai", "Autoencodeurs", "Autoencodeurs (AE, CAE)",
      "autoencodeur autoencoder espace latent reconstruction encodeur décodeur convolutif débruitant",
      ["pca", "gradient_descent"], ["vae"], ["d2l"],
      r'''Un autoencodeur apprend un encodeur z = f(x) vers un espace latent de dimension réduite et un décodeur x̂ = g(z), en minimisant une perte de reconstruction, par exemple L = ‖x − g(f(x))‖². Le goulot d'étranglement force le modèle à capturer la structure essentielle des données. Un autoencodeur linéaire à erreur quadratique retrouve le sous-espace de l'ACP.''',
      r'''Variantes : autoencodeur convolutif (CAE) pour les images, débruitant (entrée bruitée, cible propre), parcimonieux (pénalité sur les activations). Sortie sigmoïde et entropie croisée binaire pour des pixels dans [0, 1], sinon erreur quadratique. Un autoencodeur classique n'impose aucune régularité à l'espace latent : il génère donc mal de nouveaux exemples.''',
      r'''import torch
from torch import nn
import torch.nn.functional as F
class AE(nn.Module):
    def __init__(self, d_in=784, d_z=32):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in, 128), nn.ReLU(), nn.Linear(128, d_z))
        self.dec = nn.Sequential(nn.Linear(d_z, 128), nn.ReLU(), nn.Linear(128, d_in), nn.Sigmoid())
    def forward(self, x):
        return self.dec(self.enc(x))
x = torch.rand(16, 784)
loss = F.mse_loss(AE()(x), x)'''),

    C("vae", "genai", "VAE", "Autoencodeur variationnel (VAE, CVAE) et ELBO",
      "vae variational autoencoder elbo divergence kl reparamétrisation espace latent cvae génération conditionnelle",
      ["autoencoder"], ["gan", "diffusion"], ["d2l", "arxiv_vae"],
      r'''Le VAE modélise p(x) = ∫ p(x|z)p(z)dz avec p(z) = N(0, I). L'encodeur approxime le posterior par qφ(z|x) = N(μ, σ²). On maximise l'ELBO : log p(x) ≥ E_{qφ}[log pθ(x|z)] − KL(qφ(z|x) ‖ p(z)). Le premier terme mesure la qualité de reconstruction, le second régularise l'espace latent vers l'a priori.''',
      r'''Astuce de reparamétrisation : z = μ + σ ⊙ ε avec ε ~ N(0, I), qui rend l'échantillonnage différentiable. Pour une gaussienne diagonale, KL = −½ Σ (1 + log σ² − μ² − σ²). Le facteur β du β-VAE pondère le terme KL. Le CVAE concatène une étiquette c à l'entrée de l'encodeur et du décodeur pour générer de façon conditionnelle.''',
      r'''def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    return mu + std * torch.randn_like(std)

def vae_loss(x_hat, x, mu, logvar):
    rec = nn.functional.binary_cross_entropy(x_hat, x, reduction="sum")
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    return rec + kl   # = -ELBO'''),

    C("gan", "genai", "GAN", "Réseaux antagonistes génératifs (GAN, DCGAN, CGAN)",
      "gan generative adversarial générateur discriminateur minimax mode collapse dcgan cgan jensen-shannon",
      ["gradient_descent"], ["wgan", "vae"], ["d2l", "arxiv_gan"],
      r'''Un GAN oppose un générateur G(z) et un discriminateur D(x) dans un jeu minimax : min_G max_D E_x[log D(x)] + E_z[log(1 − D(G(z)))]. Pour un discriminateur optimal, ce critère revient à minimiser la divergence de Jensen-Shannon entre la distribution des données et celle du générateur.''',
      r'''En pratique, G maximise log D(G(z)) (perte non saturante). L'entraînement alterne D et G et reste souvent instable : mode collapse, gradients qui s'annulent. Remèdes : DCGAN (convolutions, batch norm), normalisation spectrale, réglage des taux d'apprentissage. Le CGAN conditionne G et D sur une étiquette.''',
      r'''bce = nn.BCEWithLogitsLoss()
# étape discriminateur
fake = G(torch.randn(batch, d_z)).detach()
loss_d = bce(D(real), torch.ones(batch, 1)) + bce(D(fake), torch.zeros(batch, 1))
# étape générateur (perte non saturante)
loss_g = bce(D(G(torch.randn(batch, d_z))), torch.ones(batch, 1))'''),

    C("wgan", "genai", "Variantes GAN", "Wasserstein GAN (WGAN, WGAN-GP)",
      "wgan wasserstein earth mover lipschitz gradient penalty critique clipping",
      ["gan"], ["fid"], ["arxiv_wgan", "arxiv_wgangp"],
      r'''WGAN remplace la divergence de Jensen-Shannon par la distance de Wasserstein-1 : W(P, Q) = sup_{‖f‖_L ≤ 1} E_P[f] − E_Q[f]. Le critique f doit être 1-Lipschitzien. Cette distance fournit des gradients utiles même lorsque les supports des deux distributions ne se recouvrent pas.''',
      r'''La contrainte de Lipschitz est imposée par clipping des poids (WGAN original) ou par une pénalité de gradient (WGAN-GP) : λ E[(‖∇f(x̂)‖ − 1)²]. Le critique n'a pas de sigmoïde finale et est mis à jour plusieurs fois (souvent 5) par mise à jour du générateur. Avec la pénalité de gradient, on évite la batch norm dans le critique.''',
      r'''def gradient_penalty(critic, real, fake):
    eps = torch.rand(real.size(0), 1, 1, 1, device=real.device)
    x_hat = (eps * real + (1 - eps) * fake).requires_grad_(True)
    grads = torch.autograd.grad(critic(x_hat).sum(), x_hat, create_graph=True)[0]
    return ((grads.flatten(1).norm(2, dim=1) - 1) ** 2).mean()'''),

    C("diffusion", "genai", "Diffusion", "Modèles de diffusion (DDPM)",
      "diffusion ddpm ddim débruitage forward process reverse process bruit u-net score latent",
      ["vae"], ["fid", "gan"], ["d2l", "arxiv_ddpm"],
      r'''Un modèle de diffusion (DDPM) définit un processus direct qui ajoute du bruit gaussien : q(xₜ|xₜ₋₁) = N(√(1 − βₜ) xₜ₋₁, βₜ I). Avec ᾱₜ = Π(1 − βₛ), on a xₜ = √ᾱₜ x₀ + √(1 − ᾱₜ) ε. Le modèle apprend le processus inverse pθ(xₜ₋₁|xₜ) ; l'objectif simplifié est E‖ε − ε_θ(xₜ, t)‖².''',
      r'''Un réseau, souvent un U-Net, prédit le bruit ε à partir de (xₜ, t). L'échantillonnage DDPM demande beaucoup d'étapes (typiquement 1000) ; DDIM permet un échantillonnage déterministe en bien moins d'étapes. La diffusion latente opère dans l'espace d'un autoencodeur pour réduire le coût. Le guidage sans classifieur sert au conditionnement.''',
      r'''T = 1000
betas = torch.linspace(1e-4, 0.02, T)
alpha_bar = torch.cumprod(1 - betas, dim=0)
def q_sample(x0, t, eps):
    a = alpha_bar[t].view(-1, 1, 1, 1)
    return a.sqrt() * x0 + (1 - a).sqrt() * eps
# perte d'entraînement : mse(eps_theta(q_sample(x0, t, eps), t), eps)'''),

    C("fid", "genai", "Évaluation", "Évaluation générative : FID et diversité",
      "fid frechet inception distance diversité qualité génération précision rappel inception",
      [], ["gan", "diffusion"], ["d2l"],
      r'''Le FID compare les distributions de caractéristiques d'images réelles et générées, extraites d'un réseau Inception-v3 et modélisées par des gaussiennes (μᵣ, Σᵣ) et (μ_g, Σ_g) : FID = ‖μᵣ − μ_g‖² + Tr(Σᵣ + Σ_g − 2(ΣᵣΣ_g)^{1/2}). Plus il est faible, meilleur est le résultat.''',
      r'''Le FID est sensible au nombre d'échantillons (en général au moins 10 000) et à l'implémentation du prétraitement. Il mesure qualité et diversité de façon conjointe ; on le complète par précision/rappel pour séparer fidélité et diversité, et par une évaluation humaine. L'hypothèse gaussienne est discutable.''',
      r'''from torchmetrics.image.fid import FrechetInceptionDistance
fid = FrechetInceptionDistance(feature=2048)
fid.update(real_images_uint8, real=True)
fid.update(fake_images_uint8, real=False)
print(fid.compute())'''),

    # ------------------------------------------------------------ AGENTIC AI
    C("react", "agentic", "Architectures", "Architecture ReAct, Plan-and-Execute, Reflection",
      "react agent raisonnement action observation thought plan-and-execute reflection boucle agent",
      [], ["tool_calling", "langgraph"], ["hf_agents", "arxiv_react"],
      r'''ReAct entrelace raisonnement (Thought) et action (Action) : le modèle produit une pensée, appelle un outil, reçoit une observation, puis recommence jusqu'à une réponse finale. Cette boucle ancre le raisonnement dans des observations externes et réduit les hallucinations par rapport à un raisonnement seul (chain-of-thought).''',
      r'''Implémentation : boucle Thought → Action(outil, arguments) → Observation, avec une limite d'itérations et une condition d'arrêt. Plan-and-Execute sépare la planification de l'exécution ; Reflection ajoute une étape d'autocritique. Risques : boucles infinies, coût en jetons, erreurs d'outil.''',
      r'''def react_agent(llm, tools, question, max_steps=5):
    scratch = f"Question: {question}\n"
    for _ in range(max_steps):
        step = llm(scratch)  # dict : {"thought", "action", "input"} ou {"final"}
        if "final" in step:
            return step["final"]
        obs = tools[step["action"]](step["input"])
        scratch += f"Thought: {step['thought']}\nAction: {step['action']}\nObservation: {obs}\n"
    return "Limite d'étapes atteinte"'''),

    C("tool_calling", "agentic", "Tool Calling", "Appel d'outils (tool calling) et validation",
      "tool calling function calling outils arguments schéma json validation pydantic sorties structurées",
      [], ["mcp", "react"], ["hf_agents", "langchain"],
      r'''Le tool calling consiste à fournir au LLM la description d'outils (nom, description, schéma JSON des arguments). Le modèle n'exécute rien : il produit un appel structuré que l'application exécute, puis elle renvoie le résultat au modèle pour qu'il poursuive.''',
      r'''Il faut valider les arguments avec un schéma (Pydantic ou JSON Schema) avant l'exécution, renvoyer les erreurs au modèle pour correction et limiter les droits de l'outil. Les sorties structurées (décodage contraint) améliorent la fiabilité. Des descriptions d'outils claires améliorent la sélection par le modèle.''',
      r'''from pydantic import BaseModel, Field, ValidationError
class SearchArgs(BaseModel):
    query: str = Field(min_length=3)
    top_k: int = Field(default=5, ge=1, le=20)
try:
    args = SearchArgs.model_validate_json(tool_call["arguments"])
except ValidationError as e:
    result = f"Arguments invalides : {e}"  # renvoyé au modèle'''),

    C("langgraph", "agentic", "Orchestration", "Orchestration avec LangGraph",
      "langgraph langchain graphe d'états noeuds arêtes checkpointer orchestration multi-agents supervisor routage",
      ["react"], ["agent_memory", "agentic_rag"], ["langchain"],
      r'''LangGraph modélise un agent comme un graphe d'états : des nœuds (fonctions) lisent et mettent à jour un état partagé, des arêtes (simples ou conditionnelles) définissent le flux. Cela autorise boucles et branches tout en gardant une structure d'exécution explicite et déterministe.''',
      r'''On définit un State (TypedDict), des nœuds, puis add_edge / add_conditional_edges, et on appelle compile(). Un checkpointer persiste l'état (reprise, mémoire court terme par thread_id) ; les interruptions permettent une validation humaine. Un schéma multi-agents typique utilise un superviseur qui route vers des agents spécialisés.''',
      r'''from typing import TypedDict
from langgraph.graph import StateGraph, START, END
class State(TypedDict):
    question: str
    answer: str
def answer(state: State) -> dict:
    return {"answer": f"Réponse à : {state['question']}"}
g = StateGraph(State)
g.add_node("answer", answer)
g.add_edge(START, "answer")
g.add_edge("answer", END)
app = g.compile()
print(app.invoke({"question": "Qu'est-ce que le RAG ?"}))'''),

    C("mcp", "agentic", "MCP", "Model Context Protocol (MCP)",
      "mcp model context protocol host client server tools resources prompts json-rpc stdio inspector",
      ["tool_calling"], ["langgraph"], ["mcp_sdk"],
      r'''Le Model Context Protocol est un protocole ouvert qui standardise la connexion d'une application d'IA à des sources de données et à des outils. Un hôte (l'application) embarque un client MCP qui maintient une connexion avec un serveur MCP ; le serveur expose trois primitives : tools (actions), resources (données en lecture) et prompts (modèles de prompts).''',
      r'''La communication repose sur JSON-RPC 2.0 avec des transports stdio (serveur local) ou HTTP. Le client découvre les capacités (tools/list) puis les invoque (tools/call). L'outil MCP Inspector (commande mcp dev serveur.py) permet de tester un serveur interactivement.''',
      r'''from mcp.server.fastmcp import FastMCP
mcp = FastMCP("demo")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Additionne deux entiers."""
    return a + b

if __name__ == "__main__":
    mcp.run()'''),

    C("agent_memory", "agentic", "Mémoire", "Mémoire des agents (court terme, long terme)",
      "mémoire agent court terme long terme contexte résumé checkpointer store externe fenêtre de contexte",
      [], ["langgraph", "rag"], ["langchain", "hf_agents"],
      r'''La mémoire à court terme est le contexte de la conversation en cours, limité par la fenêtre de contexte du modèle. La mémoire à long terme persiste entre les sessions (profil, préférences, faits) et se stocke en général dans une base externe, vectorielle ou relationnelle, d'où elle est rappelée par recherche.''',
      r'''Stratégies : fenêtre glissante, résumé progressif, extraction de faits, recherche sémantique de souvenirs. Avec LangGraph, le checkpointer gère l'état par fil de discussion et un store gère la mémoire entre fils. Il faut prévoir l'oubli, la confidentialité et la gestion des contradictions.''',
      r'''history = []
def remember(msg, max_turns=6):
    history.append(msg)
    if len(history) > max_turns:
        summary = llm("Résume : " + " ".join(history[:-max_turns]))
        history[:] = [summary] + history[-max_turns:]'''),

    C("agentic_rag", "agentic", "Agentic RAG", "RAG agentique (recherche dynamique, planification)",
      "agentic rag recherche dynamique planification reformulation requête routage évaluation task success rate tool accuracy",
      ["rag", "react"], ["rrf"], ["hf_agents", "langchain"],
      r'''Le RAG classique effectue une récupération unique avant la génération. Le RAG agentique laisse l'agent décider s'il faut chercher, reformuler la requête, choisir la source, décomposer la question en sous-questions et vérifier que les preuves suffisent avant de répondre.''',
      r'''Boucle typique : router → récupérer → évaluer la pertinence des documents → (reformuler et reboucler | générer) → vérifier l'ancrage de la réponse. Le coût en latence et en jetons augmente : il faut plafonner le nombre d'itérations. Évaluation : task success rate, tool accuracy, fidélité aux sources.''',
      r'''def agentic_rag(question, retriever, llm, max_loops=3):
    query = question
    for _ in range(max_loops):
        docs = retriever(query)
        if llm.judge_relevance(question, docs):
            return llm.answer(question, docs)
        query = llm.rewrite(question, docs)
    return "Informations insuffisantes dans le cours."'''),

    # ------------------------------------------------------------ NLP
    C("tfidf", "nlp", "Représentation statistique", "TF-IDF, n-grammes et similarité cosinus",
      "tf-idf tfidf bag of words bow n-grammes cosinus similarité idf pondération recherche",
      [], ["word2vec", "rrf"], ["cs224n", "sklearn"],
      r'''TF-IDF pondère un terme t dans un document d par tf(t, d) × idf(t), avec idf(t) = log(N/df(t)) : un terme fréquent dans le document mais rare dans le corpus est discriminant. La similarité entre deux vecteurs se mesure par le cosinus : cos(a, b) = a·b / (‖a‖‖b‖).''',
      r'''scikit-learn utilise une idf lissée : idf = ln((1 + N)/(1 + df)) + 1, suivie d'une normalisation L2. Options : n-grammes, sublinear_tf, mots vides. Limites : aucune sémantique (synonymes ignorés), vecteurs creux de grande dimension ; BM25 en est une variante plus robuste pour la recherche d'information.''',
      r'''from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
docs = ["le chat dort", "le chien court", "un chat joue"]
vec = TfidfVectorizer()
X = vec.fit_transform(docs)
print(cosine_similarity(vec.transform(["chat"]), X))'''),

    C("word2vec", "nlp", "Word Embeddings", "Word2Vec, GloVe et FastText",
      "word2vec cbow skip-gram glove fasttext embeddings négative sampling plongements lexicaux hypothèse distributionnelle",
      ["tfidf"], ["lstm", "bert"], ["cs224n", "arxiv_w2v"],
      r'''Word2Vec apprend des vecteurs denses de mots à partir de l'hypothèse distributionnelle. Skip-gram prédit les mots du contexte à partir du mot central ; CBOW prédit le mot central à partir du contexte moyen. Avec échantillonnage négatif, Skip-gram maximise log σ(u_o·v_c) + Σₖ log σ(−uₖ·v_c) sur k mots négatifs.''',
      r'''Hyperparamètres : dimension (100 à 300), fenêtre, nombre d'exemples négatifs, sous-échantillonnage des mots fréquents. GloVe factorise les statistiques de cooccurrence globales ; FastText ajoute des sous-mots (n-grammes de caractères) et gère les mots hors vocabulaire. Ces embeddings sont statiques : un mot a un seul vecteur quelle que soit sa polysémie.''',
      r'''from gensim.models import Word2Vec
sentences = [["le", "chat", "dort"], ["le", "chien", "dort"]]
model = Word2Vec(sentences, vector_size=100, window=5, min_count=1, sg=1, negative=5)
print(model.wv.most_similar("chat", topn=3))'''),

    C("lstm", "nlp", "Modèles séquentiels", "RNN, LSTM et GRU",
      "rnn lstm gru récurrent séquence portes oubli gradient disparition mémoire cellule",
      ["gradient_descent", "word2vec"], ["self_attention"], ["cs224n", "d2l"],
      r'''Un RNN met à jour hₜ = tanh(W hₜ₋₁ + U xₜ) mais souffre de la disparition ou de l'explosion du gradient sur les longues séquences. Le LSTM ajoute une cellule mémoire cₜ et trois portes (oubli f, entrée i, sortie o) : cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ c̃ₜ et hₜ = oₜ ⊙ tanh(cₜ). Le chemin additif de cₜ facilite la propagation du gradient.''',
      r'''Le GRU fusionne les portes (reset, update) et n'a pas de cellule séparée : il a moins de paramètres. Le calcul est séquentiel, donc peu parallélisable, ce qui a motivé les Transformers. Le gradient clipping est recommandé. Un LSTM bidirectionnel lit la séquence dans les deux sens.''',
      r'''class LSTMClassifier(nn.Module):
    def __init__(self, vocab, d_emb=100, d_h=128, n_classes=2):
        super().__init__()
        self.emb = nn.Embedding(vocab, d_emb)
        self.lstm = nn.LSTM(d_emb, d_h, batch_first=True, bidirectional=True)
        self.out = nn.Linear(2 * d_h, n_classes)
    def forward(self, ids):
        _, (h, _) = self.lstm(self.emb(ids))
        return self.out(torch.cat([h[-2], h[-1]], dim=1))'''),

    C("self_attention", "nlp", "Attention", "Self-Attention et Multi-Head Attention",
      "self-attention attention multi-head multi-tête query key value q k v softmax produit scalaire positions masque causal",
      ["word2vec"], ["transformer", "bert", "lstm"], ["cs224n", "arxiv_attention"],
      r'''L'attention par produit scalaire normalisé s'écrit Attention(Q, K, V) = softmax(QKᵀ/√d_k)V, avec Q = XW_Q, K = XW_K, V = XW_V. Chaque position calcule une moyenne pondérée des valeurs de toutes les positions. La division par √d_k évite que les produits scalaires ne saturent le softmax.''',
      r'''Multi-head : h têtes travaillent en parallèle sur des sous-espaces de dimension d_model/h, puis leurs sorties sont concaténées et projetées par W_O. La complexité est O(n²·d) en la longueur n de la séquence. Un masque causal (triangulaire) empêche de voir le futur dans les décodeurs. Les positions doivent être injectées (sinusoïdales, apprises, RoPE) car l'attention est invariante à la permutation.''',
      r'''import numpy as np
def attention(Q, K, V, mask=None):
    scores = Q @ K.T / np.sqrt(K.shape[-1])
    if mask is not None:
        scores = np.where(mask, scores, -1e9)
    w = np.exp(scores - scores.max(axis=-1, keepdims=True))
    w /= w.sum(axis=-1, keepdims=True)
    return w @ V'''),

    C("bert", "nlp", "Modèles contextualisés", "BERT, RoBERTa et CamemBERT",
      "bert roberta camembert encodeur bidirectionnel masked language model mlm fine-tuning ner classification",
      ["self_attention"], ["transformer", "bleu_rouge"], ["cs224n", "arxiv_bert", "hf_llm"],
      r'''BERT est un encodeur Transformer bidirectionnel pré-entraîné par modélisation de langage masqué (MLM : environ 15 % des tokens sont masqués et à prédire) et, dans l'article original, par prédiction de la phrase suivante. Chaque token reçoit une représentation contextuelle qui dépend de toute la phrase.''',
      r'''Pour une tâche donnée, on ajoute une tête (classification sur [CLS], étiquetage de tokens pour le NER) et on affine l'ensemble du modèle. RoBERTa retire la prédiction de la phrase suivante et entraîne plus longtemps ; CamemBERT est un modèle de type RoBERTa pour le français. La longueur maximale typique est de 512 tokens.''',
      r'''from transformers import pipeline
ner = pipeline("ner", model="Jean-Baptiste/camembert-ner", aggregation_strategy="simple")
print(ner("Youssef étudie à Casablanca."))'''),

    C("bleu_rouge", "nlp", "Évaluation", "Évaluation NLP : BLEU, ROUGE, BERTScore",
      "bleu rouge bertscore évaluation résumé traduction n-grammes précision rappel métrique",
      [], ["bert"], ["cs224n"],
      r'''BLEU mesure la précision des n-grammes du candidat par rapport à une ou plusieurs références, avec une pénalité de brièveté : BLEU = BP · exp(Σ wₙ log pₙ). ROUGE est orienté rappel : ROUGE-N compte les n-grammes de la référence retrouvés dans le candidat, ROUGE-L utilise la plus longue sous-séquence commune.''',
      r'''BERTScore compare les embeddings contextuels des tokens (similarité cosinus, appariement glouton) et capture mieux les paraphrases. BLEU est surtout utilisé en traduction, ROUGE en résumé. Ces métriques corrèlent imparfaitement avec le jugement humain ; on utilise sacreBLEU pour la reproductibilité.''',
      r'''import sacrebleu
from rouge_score import rouge_scorer
hyp, ref = "le chat dort sur le canapé", "le chat dort sur le sofa"
print(sacrebleu.corpus_bleu([hyp], [[ref]]).score)
print(rouge_scorer.RougeScorer(["rouge1", "rougeL"]).score(ref, hyp))'''),

    # ------------------------------------------------------------ IA GÉNÉRATIVE TEXTUELLE
    C("transformer", "genai_text", "Transformers", "Architecture Transformer et LLM",
      "transformer encodeur décodeur llm gpt llama qwen mistral kv cache rope gqa pretraining sft rlhf dpo",
      ["self_attention"], ["lora", "sampling"], ["hf_llm", "arxiv_attention"],
      r'''Le Transformer (Vaswani et al., 2017) remplace la récurrence par l'attention. Un bloc combine auto-attention multi-têtes, réseau feed-forward position par position, connexions résiduelles et normalisation de couche. Les modèles encodeur seul (BERT), décodeur seul (GPT, Llama, Qwen, Mistral) et encodeur-décodeur (T5) en dérivent.''',
      r'''Les LLM décodeurs sont entraînés à prédire le token suivant avec un masque causal ; viennent ensuite le réglage supervisé (SFT) puis l'alignement (RLHF, DPO). Le KV cache stocke les clés et valeurs déjà calculées pour accélérer la génération. Les positions rotatives (RoPE) et l'attention groupée (GQA) sont courantes dans les modèles récents. Le coût de l'attention croît quadratiquement avec la longueur.''',
      r'''import torch
n = 5
mask = torch.triu(torch.ones(n, n, dtype=torch.bool), diagonal=1)  # True = position masquée
scores = torch.randn(n, n).masked_fill(mask, float("-inf"))
weights = scores.softmax(dim=-1)   # chaque ligne ne voit que le passé'''),

    C("lora", "genai_text", "Fine-tuning", "Fine-tuning efficace : LoRA, QLoRA, PEFT",
      "lora qlora peft fine-tuning adaptateurs rang faible quantification 4 bits paramètres entraînables",
      ["transformer"], ["gradient_descent"], ["hf_llm", "arxiv_lora", "arxiv_qlora"],
      r'''LoRA gèle les poids W₀ d'une couche et apprend une mise à jour de rang faible ΔW = BA avec B ∈ ℝ^{d×r}, A ∈ ℝ^{r×k} et r ≪ min(d, k). La sortie devient h = W₀x + (α/r)·BAx. Le nombre de paramètres entraînables passe de d·k à r(d + k).''',
      r'''QLoRA quantifie le modèle de base en 4 bits (NF4) et entraîne des adaptateurs LoRA en haute précision, ce qui réduit fortement la mémoire. Hyperparamètres : r, alpha, dropout, modules ciblés (q_proj, v_proj...). La bibliothèque PEFT de Hugging Face fournit LoraConfig et get_peft_model. Les adaptateurs peuvent ensuite être fusionnés dans le modèle de base.''',
      r'''from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B")
cfg = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05,
                 target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM")
model = get_peft_model(model, cfg)
model.print_trainable_parameters()'''),

    C("rag", "genai_text", "RAG", "RAG : chunking, embeddings et génération ancrée",
      "rag retrieval augmented generation chunking récursif sémantique hiérarchique embeddings dense sparse hallucination ragas fidélité",
      ["tfidf"], ["rrf", "hnsw", "agentic_rag"], ["hf_llm", "arxiv_rag", "bge_m3"],
      r'''Le RAG (Retrieval-Augmented Generation) conditionne la génération sur des passages récupérés dans une base externe : p(y|x) ≈ Σ_d p(d|x)·p(y|x, d). Il apporte des connaissances à jour, vérifiables et spécifiques sans réentraîner le modèle, et réduit les hallucinations lorsque la réponse est bien ancrée dans les passages.''',
      r'''Pipeline : ingestion → découpage (chunking récursif, sémantique, hiérarchique) → embeddings → indexation → récupération → reranking → génération avec citations. Variantes : naive, advanced (réécriture de requête, reranking), hybrid (dense + sparse), agentic. La taille des chunks et leur chevauchement influencent fortement la qualité. Évaluation : RAGAS (fidélité, pertinence de la réponse et du contexte).''',
      r'''def rag_answer(question, retriever, llm, k=4):
    passages = retriever(question, top_k=k)
    context = "\n\n".join(f"[{p['id']}] {p['text']}" for p in passages)
    prompt = ("Réponds uniquement avec le contexte et cite les sources.\n\n"
              f"Contexte:\n{context}\n\nQuestion: {question}")
    return llm(prompt)'''),

    C("rrf", "genai_text", "Retrieval", "Recherche hybride, RRF et reranking",
      "rrf reciprocal rank fusion bm25 recherche hybride dense sparse reranking cross-encoder bi-encoder bge-m3 reranker",
      ["tfidf", "word2vec"], ["rag", "hnsw"], ["bge_m3", "bge_reranker"],
      r'''La recherche hybride combine une récupération lexicale (BM25, représentation creuse) et une récupération dense (embeddings). La Reciprocal Rank Fusion fusionne les classements sans calibrer les scores : RRF(d) = Σ_r 1/(k + rang_r(d)), avec k ≈ 60.''',
      r'''BM25 excelle sur les termes exacts, identifiants et sigles ; la recherche dense sur les paraphrases. La RRF est robuste car elle n'utilise que les rangs. Un cross-encodeur (par exemple bge-reranker) reclasse ensuite les k premiers candidats : plus précis qu'un bi-encodeur, mais plus coûteux. BGE-M3 produit des représentations denses, creuses et multi-vecteurs.''',
      r'''def rrf(rankings, k=60):
    scores = {}
    for ranking in rankings:   # chaque classement : liste d'identifiants triés
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)
print(rrf([["a", "b", "c"], ["b", "c", "a"]]))'''),

    C("hnsw", "genai_text", "Indexation", "Indexation vectorielle : HNSW et Qdrant",
      "hnsw qdrant index vectoriel plus proches voisins approchés graphe ef m distance cosinus base vectorielle",
      [], ["rag", "rrf"], ["arxiv_hnsw", "bge_m3"],
      r'''HNSW (Hierarchical Navigable Small World) est un index de plus proches voisins approchés fondé sur un graphe à plusieurs couches : les couches hautes, éparses, permettent de naviguer vite vers la bonne région ; la couche 0 contient tous les points. La recherche est gloutonne et descend de couche en couche, avec une complexité empirique logarithmique.''',
      r'''Paramètres : M (nombre de voisins par nœud), ef_construction et ef (taille de la liste de candidats à la recherche) : plus ef est grand, meilleur est le rappel, mais plus la requête est lente. Qdrant utilise HNSW pour ses index vectoriels ; la distance (cosinus, produit scalaire, euclidienne) est fixée à la création de la collection.''',
      r'''from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
client = QdrantClient(":memory:")
client.create_collection("cours", vectors_config=VectorParams(size=4, distance=Distance.COSINE))
client.upsert("cours", points=[PointStruct(id=1, vector=[0.1, 0.2, 0.3, 0.4], payload={"texte": "..."})])
hits = client.query_points("cours", query=[0.1, 0.2, 0.3, 0.4], limit=3).points'''),

    C("sampling", "genai_text", "Génération", "Génération : température, Top-K, Top-P",
      "température temperature top-k top-p nucleus sampling décodage glouton beam search logits softmax",
      ["transformer"], [], ["hf_llm"],
      r'''À chaque étape, le LLM produit des logits zᵢ ; la probabilité du token i est softmax(zᵢ/T). Une température T < 1 rend la distribution plus piquée (plus déterministe), T > 1 l'aplatit. Top-K ne conserve que les K tokens les plus probables ; Top-P (nucleus) conserve le plus petit ensemble dont la probabilité cumulée dépasse P.''',
      r'''Quand T tend vers 0, on retrouve le décodage glouton. Top-K et Top-P se combinent avec la température ; on renormalise après le filtrage. Pour des sorties factuelles ou structurées, on choisit une température basse ; pour la créativité, plus élevée. Le beam search est surtout employé en traduction et en résumé.''',
      r'''import numpy as np
def sample(logits, T=0.8, top_k=50, top_p=0.9):
    logits = np.asarray(logits, dtype=float) / T
    if top_k:
        kth = np.sort(logits)[-min(top_k, len(logits))]
        logits = np.where(logits < kth, -np.inf, logits)
    p = np.exp(logits - logits.max()); p /= p.sum()
    order = np.argsort(-p); cum = np.cumsum(p[order])
    keep = order[: np.searchsorted(cum, top_p) + 1]
    q = np.zeros_like(p); q[keep] = p[keep]; q /= q.sum()
    return np.random.choice(len(q), p=q)'''),

    # ------------------------------------------------------------ PYTHON
    C("decorators", "python", "Programmation avancée", "Décorateurs",
      "décorateur decorator functools wraps fermeture closure fonction de première classe",
      [], ["generators"], ["python_tuto"],
      r'''Un décorateur est un appelable qui prend une fonction et en renvoie une autre ; la syntaxe @deco placée au-dessus de def f équivaut à f = deco(f). Il repose sur le fait que les fonctions sont des objets de première classe et sur les fermetures (closures).''',
      r'''On utilise functools.wraps pour conserver le nom et la docstring de la fonction décorée. Un décorateur paramétré est une fonction qui retourne un décorateur (trois niveaux d'imbrication). Un décorateur peut aussi être une classe qui définit __call__.''',
      r'''import functools, time
def timer(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        t0 = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            print(f"{fn.__name__}: {time.perf_counter() - t0:.4f}s")
    return wrapper

@timer
def work(n):
    return sum(range(n))'''),

    C("generators", "python", "Programmation avancée", "Générateurs et itérateurs",
      "générateur generator yield itérateur iterator next stopiteration yield from paresseux expression génératrice",
      [], ["asyncio"], ["python_tuto"],
      r'''Un générateur est un itérateur défini par une fonction contenant yield. L'exécution est suspendue à chaque yield et reprise à l'appel suivant de next() : les valeurs sont produites paresseusement, sans stocker toute la séquence en mémoire.''',
      r'''Protocole d'itération : __iter__ et __next__, StopIteration à la fin. Les expressions génératrices (x*x for x in data) en sont la forme compacte. yield from délègue à un sous-générateur. Cas d'usage : lire de gros fichiers par blocs, traiter des flux de données.''',
      r'''def read_chunks(path, size=1000):
    with open(path, encoding="utf-8") as f:
        buf = []
        for line in f:
            buf.append(line)
            if len(buf) == size:
                yield buf
                buf = []
        if buf:
            yield buf

squares = (x * x for x in range(10**6))   # rien n'est calculé tant qu'on n'itère pas
print(next(squares))'''),

    C("context_managers", "python", "Fichiers", "Gestionnaires de contexte (with)",
      "context manager with enter exit contextlib contextmanager ressource fichier exception",
      ["decorators"], [], ["python_tuto"],
      r'''Un gestionnaire de contexte garantit la libération d'une ressource : with obj as x: appelle obj.__enter__() à l'entrée et obj.__exit__(exc_type, exc, tb) à la sortie, même en cas d'exception dans le bloc.''',
      r'''On les écrit avec une classe (__enter__ / __exit__) ou avec @contextlib.contextmanager et un yield dans un try/finally. __exit__ peut supprimer l'exception en renvoyant True (à utiliser avec précaution). contextlib.ExitStack gère un nombre dynamique de contextes.''',
      r'''from contextlib import contextmanager
import time

@contextmanager
def chrono(label):
    t0 = time.perf_counter()
    try:
        yield
    finally:
        print(label, time.perf_counter() - t0)

with chrono("somme"):
    sum(range(10**6))'''),

    C("asyncio", "python", "Asynchrone", "Programmation asynchrone : async, await, asyncio",
      "asyncio async await coroutine boucle d'événements concurrence gather taskgroup gil entrées sorties",
      ["generators"], [], ["python_tuto"],
      r'''asyncio fournit une concurrence coopérative sur un seul thread : une coroutine (async def) s'exécute jusqu'à un await, où elle rend la main à la boucle d'événements. C'est efficace pour les tâches liées aux entrées/sorties, mais pas pour le calcul intensif (limité par le GIL).''',
      r'''asyncio.run() lance la boucle ; asyncio.gather() et asyncio.TaskGroup (Python 3.11+) exécutent des coroutines de façon concurrente. Il ne faut jamais bloquer la boucle avec du code synchrone (time.sleep, requests) : on utilise asyncio.sleep, une bibliothèque asynchrone ou asyncio.to_thread. Les sémaphores limitent la concurrence.''',
      r'''import asyncio
async def fetch(i):
    await asyncio.sleep(1)
    return i * 2

async def main():
    return await asyncio.gather(*(fetch(i) for i in range(5)))

print(asyncio.run(main()))   # environ 1 s au lieu de 5 s'''),

    C("pytest", "python", "Tests", "Tests unitaires avec pytest",
      "pytest test unitaire fixture parametrize raises monkeypatch mock assert couverture arrange act assert",
      ["decorators"], [], ["python_tuto"],
      r'''Un test unitaire vérifie une petite unité de code de façon isolée, déterministe et automatisée. Le schéma Arrange-Act-Assert structure le test. pytest découvre les fichiers test_*.py et les fonctions test_*, et utilise l'instruction assert native.''',
      r'''Les fixtures (@pytest.fixture) fournissent des ressources partagées ; @pytest.mark.parametrize exécute un même test avec plusieurs jeux de données ; pytest.raises vérifie qu'une exception est levée ; monkeypatch et unittest.mock isolent les dépendances externes. Le plugin pytest-cov mesure la couverture.''',
      r'''import pytest

def diviser(a, b):
    if b == 0:
        raise ZeroDivisionError("b nul")
    return a / b

@pytest.mark.parametrize("a,b,attendu", [(4, 2, 2), (9, 3, 3)])
def test_diviser(a, b, attendu):
    assert diviser(a, b) == attendu

def test_zero():
    with pytest.raises(ZeroDivisionError):
        diviser(1, 0)'''),

    # ------------------------------------------------------------ AJOUTS V2 (avec comparatif et limites)
    C("logistic_regression", "ml", "Modèles linéaires", "Régression logistique",
      "régression logistique logistic regression sigmoïde entropie croisée maximum de vraisemblance log-odds rapport de cotes classification binaire softmax",
      ["gradient_descent", "regularization"], ["roc_auc", "svm"], ["sklearn", "google_mlcc"],
      r'''La régression logistique modélise P(y=1|x) = σ(wᵀx + b) avec σ(z) = 1/(1 + e^{−z}). Les paramètres maximisent la vraisemblance, c'est-à-dire minimisent l'entropie croisée L = −(1/n) Σ [yᵢ log pᵢ + (1 − yᵢ) log(1 − pᵢ)]. Cette perte est convexe et son gradient vaut (1/n) Xᵀ(p − y). Le log-odds log(p/(1 − p)) = wᵀx + b est linéaire en x : exp(wⱼ) est le rapport de cotes associé à une unité de xⱼ.''',
      r'''Il n'existe pas de solution fermée : on optimise par descente de gradient, L-BFGS ou Newton (IRLS). Le cas multiclasse utilise le softmax. En scikit-learn, LogisticRegression applique par défaut une pénalité L2 (paramètre C = 1/λ). Sur des données linéairement séparables, les poids divergent sans régularisation. Le seuil de décision par défaut est 0,5 ; on l'ajuste selon le coût des erreurs.''',
      r'''from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer
X, y = load_breast_cancer(return_X_y=True)
clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000)).fit(X, y)
print(clf.predict_proba(X[:2]))''',
      r'''Contrairement à la régression linéaire, la sortie est une probabilité et la perte est l'entropie croisée, non l'erreur quadratique. Face au SVM, elle fournit naturellement des probabilités mais optimise la perte logistique plutôt que la marge. Face aux forêts aléatoires ou au boosting, elle est plus interprétable mais ne capture pas d'interactions non linéaires sans ingénierie des variables.''',
      r'''Limites : frontière de décision linéaire, sensibilité à la multicolinéarité et aux valeurs aberrantes, probabilités mal calibrées si le modèle est mal spécifié. Erreurs fréquentes : oublier de standardiser avec une pénalité, interpréter les coefficients sans tenir compte de l'échelle, utiliser l'exactitude sur des classes déséquilibrées.'''),

    C("xgboost", "ml", "Ensemble Learning", "Gradient Boosting et XGBoost",
      "xgboost gradient boosting lightgbm catboost arbres hessien taylor second ordre régularisation boosting histogramme early stopping",
      ["random_forest", "gradient_descent", "regularization"], ["random_forest", "roc_auc", "regularization"],
      ["arxiv_xgboost", "xgboost_docs", "lightgbm_docs", "sklearn"],
      r'''Le gradient boosting construit un modèle additif F_m(x) = F_{m−1}(x) + η f_m(x) où chaque arbre f_m corrige les erreurs du précédent. XGBoost minimise un objectif régularisé Obj = Σ l(yᵢ, ŷᵢ) + Σ_k Ω(f_k) avec Ω(f) = γT + ½λΣ wⱼ² (T feuilles de poids wⱼ). Par approximation de Taylor du second ordre, avec gᵢ = ∂l/∂ŷ et hᵢ = ∂²l/∂ŷ², le poids optimal d'une feuille est w* = −G/(H + λ) et le gain d'une séparation vaut ½[G_L²/(H_L + λ) + G_R²/(H_R + λ) − (G_L + G_R)²/(H_L + H_R + λ)] − γ.''',
      r'''À chaque nœud, l'algorithme cherche gloutonnement la meilleure séparation, par recherche exacte ou par histogrammes (tree_method="hist"). Il gère nativement les valeurs manquantes (direction par défaut apprise), le shrinkage (learning_rate), le sous-échantillonnage des lignes et des colonnes et l'arrêt anticipé sur un jeu de validation. Hyperparamètres clés : n_estimators, learning_rate, max_depth, min_child_weight, subsample, colsample_bytree, reg_lambda, gamma. scale_pos_weight compense le déséquilibre des classes.''',
      r'''import xgboost as xgb
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
X, y = load_breast_cancer(return_X_y=True)
X_tr, X_va, y_tr, y_va = train_test_split(X, y, random_state=0)
model = xgb.XGBClassifier(n_estimators=500, learning_rate=0.05, max_depth=4, subsample=0.8,
                          colsample_bytree=0.8, eval_metric="auc", early_stopping_rounds=30)
model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
print(model.best_iteration, model.score(X_va, y_va))''',
      r'''XGBoost, LightGBM et CatBoost sont trois implémentations du gradient boosting d'arbres. XGBoost croît les arbres par niveau (level-wise) par défaut ; LightGBM les croît feuille par feuille (leaf-wise) et accélère l'apprentissage sur de gros volumes avec GOSS et EFB ; CatBoost traite nativement les variables catégorielles par un encodage ordonné et des arbres symétriques. Contrairement à la forêt aléatoire, qui moyenne des arbres indépendants pour réduire la variance, le boosting entraîne les arbres séquentiellement pour réduire le biais, avec un risque de surapprentissage plus élevé.''',
      r'''Limites : réglage délicat des hyperparamètres, surapprentissage sans arrêt anticipé, entraînement séquentiel moins parallélisable que la forêt aléatoire, résultats moins bons que le deep learning sur images ou texte brut. Bonnes pratiques : learning_rate faible avec arrêt anticipé, validation croisée stratifiée, aucune fuite de données dans l'encodage, mesurer l'AUC ou l'average precision sur des classes déséquilibrées.'''),

    C("clustering", "ml", "Non supervisé", "Clustering : K-means, DBSCAN, hiérarchique",
      "clustering k-means kmeans dbscan clustering hiérarchique silhouette inertie non supervisé densité dendrogramme ward",
      [], ["pca", "als"], ["sklearn", "google_mlcc"],
      r'''K-means minimise l'inertie Σ_k Σ_{x∈C_k} ‖x − μ_k‖². L'algorithme de Lloyd alterne l'affectation au centre le plus proche et le recalcul des centres ; l'inertie décroît à chaque itération mais converge vers un minimum local, d'où l'initialisation k-means++. DBSCAN regroupe selon la densité : un point cœur a au moins minPts voisins dans un rayon ε ; les clusters sont les ensembles de points denses-accessibles, les autres points sont du bruit. Le clustering hiérarchique agglomératif fusionne itérativement les deux clusters les plus proches selon un critère de liaison (simple, complète, moyenne, Ward).''',
      r'''K-means : complexité O(n·k·d) par itération, k à fixer (méthode du coude, silhouette), hypothèse de clusters convexes de variance comparable, sensibilité à l'échelle des variables. DBSCAN : pas de k à choisir, formes arbitraires et détection du bruit ; paramètres ε (graphe des k-distances) et min_samples, difficulté avec des densités variables. Hiérarchique : produit un dendrogramme, coût mémoire en O(n²).''',
      r'''from sklearn.cluster import KMeans, DBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import silhouette_score
X, _ = make_moons(n_samples=300, noise=0.05, random_state=0)
km = KMeans(n_clusters=2, n_init=10, random_state=0).fit(X)
db = DBSCAN(eps=0.2, min_samples=5).fit(X)
print(silhouette_score(X, km.labels_), set(db.labels_))''',
      r'''K-means suppose des clusters sphériques et exige k ; DBSCAN trouve des formes quelconques et isole le bruit mais supporte mal les densités hétérogènes ; le hiérarchique donne toute la structure imbriquée mais passe mal à l'échelle. Sur make_moons, K-means découpe mal les deux croissants alors que DBSCAN les retrouve.''',
      r'''Limites : la qualité dépend fortement de la mise à l'échelle et de la distance choisie, la malédiction de la dimension dégrade les distances (réduire d'abord par ACP), et la silhouette favorise les clusters convexes. Il n'existe pas de vérité terrain : valider avec plusieurs indices et l'interprétation métier.'''),

    C("als", "ml", "Systèmes de recommandation", "Factorisation matricielle et ALS",
      "als alternating least squares factorisation matricielle recommandation filtrage collaboratif svd retours implicites démarrage à froid",
      ["pca", "regularization"], ["pca", "clustering"], ["spark_cf", "google_mlcc"],
      r'''La factorisation matricielle approxime la matrice d'évaluations R (utilisateurs × articles) par PQᵀ avec P ∈ ℝ^{m×k} et Q ∈ ℝ^{n×k}. ALS (Alternating Least Squares) minimise Σ_{(u,i) observé} (r_ui − p_uᵀq_i)² + λ(‖p_u‖² + ‖q_i‖²) en alternant : à Q fixé, chaque p_u est la solution d'une régression ridge, p_u = (Q_uᵀQ_u + λI)⁻¹Q_uᵀr_u ; on fait de même pour chaque q_i à P fixé. Chaque sous-problème est convexe, donc la perte ne peut pas augmenter.''',
      r'''ALS se parallélise naturellement car les p_u sont indépendants entre eux (Spark MLlib). Pour des retours implicites (clics, vues), la variante d'Hu, Koren et Volinsky pondère les observations par une confiance c_ui = 1 + αr_ui. Hyperparamètres : rang k, régularisation λ, nombre d'itérations, α. Le démarrage à froid (nouvel utilisateur ou article) n'est pas résolu par la factorisation seule.''',
      r'''import numpy as np
def als(R, mask, k=5, lam=0.1, iters=20):
    m, n = R.shape
    rng = np.random.default_rng(0)
    P, Q = rng.normal(size=(m, k)), rng.normal(size=(n, k))
    for _ in range(iters):
        for u in range(m):
            idx = mask[u]
            P[u] = np.linalg.solve(Q[idx].T @ Q[idx] + lam * np.eye(k), Q[idx].T @ R[u, idx])
        for i in range(n):
            idx = mask[:, i]
            Q[i] = np.linalg.solve(P[idx].T @ P[idx] + lam * np.eye(k), P[idx].T @ R[idx, i])
    return P, Q''',
      r'''ALS et SGD résolvent le même problème : ALS converge en peu d'itérations et se parallélise bien, SGD est plus simple et adapté au flux de données. Face au filtrage collaboratif par voisinage (kNN), la factorisation généralise mieux sur des matrices creuses mais est moins explicable.''',
      r'''Limites : démarrage à froid, biais de popularité, matrice très creuse, hyperparamètres sensibles. Évaluer avec un découpage temporel plutôt qu'aléatoire et des métriques de classement (NDCG@K, MAP@K) plutôt que le seul RMSE.'''),

    C("tokenization", "nlp", "Prétraitement", "Tokenisation (BPE, WordPiece), stemming et lemmatisation",
      "tokenisation tokenization bpe byte pair encoding wordpiece unigram sous-mots stemming lemmatisation vocabulaire tokenizer",
      [], ["word2vec", "bert"], ["cs224n", "hf_llm", "arxiv_bpe"],
      r'''La tokenisation découpe le texte en unités (tokens). Le BPE (Byte Pair Encoding) part des caractères (ou des octets) et fusionne itérativement la paire de symboles adjacents la plus fréquente du corpus jusqu'à atteindre la taille de vocabulaire voulue ; les règles de fusion apprises, appliquées dans l'ordre, tokenisent un nouveau texte. WordPiece choisit les fusions qui maximisent la vraisemblance du corpus ; Unigram part d'un grand vocabulaire et l'élague selon un modèle de langage unigramme.''',
      r'''Les sous-mots évitent les mots hors vocabulaire avec un vocabulaire de 30 000 à 150 000 tokens. Le BPE au niveau des octets (GPT-2 et successeurs) couvre tout texte sans token inconnu. Le tokenizer fait partie du modèle : il faut utiliser celui du modèle pré-entraîné. Il influence le coût (nombre de tokens), la longueur de contexte effective et les performances sur les langues peu représentées. Stemming et lemmatisation sont des normalisations linguistiques distinctes, utiles pour les approches par sacs de mots.''',
      r'''from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
ids = tok("Approfondissement pédagogique")["input_ids"]
print(tok.convert_ids_to_tokens(ids), len(ids))''',
      r'''Par mots : simple mais vocabulaire énorme et mots inconnus ; par caractères : aucun mot inconnu mais séquences très longues ; par sous-mots (BPE, WordPiece, Unigram) : compromis standard des LLM. Le stemming coupe les suffixes par règles (rapide, imprécis) ; la lemmatisation ramène à la forme canonique avec un lexique (plus précise, plus coûteuse).''',
      r'''Limites : un même texte donne des nombres de tokens très différents selon la langue ; les nombres et le code sont découpés de façon irrégulière ; espaces et majuscules différents changent les tokens. Erreur fréquente : tronquer en caractères au lieu de tokens.'''),

    C("cag", "genai_text", "CAG", "CAG et KV Cache",
      "cag cache augmented generation kv cache prefix caching contexte long mémoire gpu vllm clés valeurs",
      ["transformer", "rag"], ["rag", "transformer"], ["hf_llm", "arxiv_cag"],
      r'''Le CAG (Cache-Augmented Generation) précharge l'ensemble des connaissances dans le contexte du modèle et mémorise une seule fois l'état d'attention correspondant (KV cache) ; chaque requête réutilise ce cache au lieu de récupérer puis recoder des passages. Il supprime l'étape de retrieval, donc ses erreurs, mais exige que la base tienne dans la fenêtre de contexte. Le KV cache d'un Transformer stocke, pour chaque couche, les clés K et les valeurs V des tokens déjà traités : générer le token t ne recalcule pas les t−1 précédents.''',
      r'''La mémoire du KV cache vaut 2 × couches × têtes KV × dimension de tête × longueur × octets par valeur ; elle croît linéairement avec la longueur et la taille de batch. Le prefix caching réutilise le cache d'un préfixe commun entre requêtes (prompt système, documents), ce que proposent des serveurs comme vLLM. GQA et la quantification du cache réduisent la mémoire. Le CAG convient aux corpus petits, stables et partagés ; sinon le RAG reste préférable.''',
      r'''def kv_cache_bytes(layers, kv_heads, head_dim, seq_len, batch=1, bytes_per_value=2):
    return 2 * layers * kv_heads * head_dim * seq_len * batch * bytes_per_value
# exemple chiffré : 28 couches, 4 têtes KV, dimension 128, 8 192 tokens, float16
print(kv_cache_bytes(28, 4, 128, 8192) / 2**20, "Mio")''',
      r'''RAG : récupère à chaque requête les passages utiles et passe à l'échelle de grosses bases, mais ajoute latence et erreurs de retrieval. CAG : aucun retrieval et latence faible après préchargement, mais limité par la fenêtre de contexte et à recalculer à chaque mise à jour. Fine-tuning : intègre les connaissances dans les poids sans contexte supplémentaire, mais difficile à mettre à jour et à citer.''',
      r'''Limites : saturation de la fenêtre de contexte, attention dégradée sur de très longs contextes (information perdue au milieu), invalidation du cache à chaque mise à jour du corpus, coût mémoire GPU. Un cache partagé entre utilisateurs ne doit contenir aucune donnée personnelle.'''),

    C("agent_middleware", "agentic", "Middleware", "Middleware et garde-fous d'agents",
      "middleware guardrails garde-fous agent sécurité monitoring contrôle des appels human-in-the-loop quotas injection de prompt",
      ["tool_calling", "langgraph"], ["mcp", "agent_memory"], ["langchain", "hf_agents"],
      r'''Le middleware d'agent est une couche qui s'insère autour des étapes de la boucle agentique (avant et après l'appel du modèle, avant et après l'appel d'un outil) pour observer ou modifier l'exécution sans changer la logique métier. Les garde-fous (guardrails) y valident les entrées et sorties : filtrage de contenu, détection d'injection de prompt, masquage de données personnelles, validation de schéma, limites de coût et de nombre d'appels, approbation humaine (human-in-the-loop) pour les actions sensibles.''',
      r'''L'implémentation typique est une chaîne d'intercepteurs : chaque middleware reçoit l'état et l'appel, et peut le laisser passer, le modifier ou l'interrompre. Cas d'usage : journalisation et traces (monitoring), nouvelle tentative avec backoff, résumé automatique du contexte au-delà d'un seuil, restriction dynamique des outils exposés, quotas. Dans l'écosystème LangChain/LangGraph, ces mécanismes existent sous forme de middleware d'agent ou de nœuds et d'arêtes conditionnelles du graphe.''',
      r'''import time
def logging_middleware(next_call):
    def wrapped(tool_name, args):
        t0 = time.perf_counter()
        try:
            return next_call(tool_name, args)
        finally:
            print(f"[audit] {tool_name} {time.perf_counter() - t0:.3f}s")
    return wrapped

def limit_calls(next_call, max_calls=5):
    n = {"c": 0}
    def wrapped(tool_name, args):
        n["c"] += 1
        if n["c"] > max_calls:
            raise RuntimeError("Quota d'appels d'outils dépassé")
        return next_call(tool_name, args)
    return wrapped''',
      r'''Un middleware agit de façon transversale et réutilisable (journalisation, quotas) ; une consigne écrite dans le prompt est probabiliste et contournable ; un nœud de contrôle dans un graphe LangGraph est explicite mais lié à ce graphe. Les garde-fous à base de règles sont déterministes et rapides mais fragiles ; ceux à base de LLM couvrent plus de cas au prix de latence et d'erreurs.''',
      r'''Limites : aucun garde-fou ne garantit une protection totale contre les injections indirectes ; chaque contrôle ajoute de la latence ; des règles trop strictes bloquent des requêtes légitimes. Bonnes pratiques : défense en profondeur, moindre privilège pour les outils, tests adversariaux, journaux d'audit.'''),

    C("oop", "python", "POO", "Programmation orientée objet : classes, héritage, polymorphisme",
      "poo oop classe héritage polymorphisme encapsulation mro super dataclass abc classe abstraite property duck typing",
      [], ["decorators", "pytest"], ["python_tuto"],
      r'''La programmation orientée objet regroupe données et comportements dans des classes. Une classe définit des attributs et des méthodes ; une instance en est un objet. L'héritage permet à une classe fille de réutiliser et de spécialiser une classe mère ; le polymorphisme permet d'appeler la même méthode sur des objets de classes différentes, chacun ayant son comportement (en Python, par duck typing). L'encapsulation limite l'accès direct à l'état interne.''',
      r'''En Python, tout est objet. Le MRO (ordre de résolution des méthodes, algorithme C3) détermine quelle méthode est appelée en héritage multiple ; super() suit ce MRO. Les méthodes spéciales (__init__, __repr__, __eq__, __len__...) intègrent les classes au langage. @property expose un attribut calculé ; @classmethod et @staticmethod définissent des méthodes de classe et statiques. Le module abc impose un contrat via les classes abstraites. @dataclass génère __init__, __repr__ et __eq__.''',
      r'''from abc import ABC, abstractmethod
from dataclasses import dataclass

class Forme(ABC):
    @abstractmethod
    def aire(self) -> float: ...

@dataclass
class Rectangle(Forme):
    l: float
    h: float
    def aire(self) -> float:
        return self.l * self.h

@dataclass
class Cercle(Forme):
    r: float
    def aire(self) -> float:
        return 3.14159 * self.r ** 2

print([f.aire() for f in (Rectangle(2, 3), Cercle(1))])''',
      r'''Héritage : relation « est un », couplage fort. Composition : relation « a un », plus flexible et souvent préférée. Duck typing : polymorphisme sans classe mère commune. ABC ou Protocol : contrat explicite vérifiable.''',
      r'''Limites : hiérarchies profondes difficiles à maintenir, héritage multiple et MRO sources d'erreurs, attributs mutables partagés au niveau de la classe, arguments par défaut mutables. Bonnes pratiques : classes petites, composition, dataclass ou __slots__ pour les données, annotations de types.'''),
]
