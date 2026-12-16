"""Évaluation locale du tuteur V28.0, sans import ni collecte."""
import json, sqlite3, tempfile, time
from pathlib import Path
import tuteur_v280 as t

CASES=[
("genai","Quelle est la différence entre un autoencodeur classique et un VAE ? Explique le rôle de l'espace latent et de la divergence KL."),
("nlp","Compare les méthodes de tokenisation BPE et WordPiece en expliquant leur fonctionnement."),
("python","Explique-moi l'héritage et le polymorphisme en Python avec un exemple de code."),
("ml","Explique-moi les fondements théoriques de XGBoost et le rôle de la régularisation L1."),
("agentic","Explique-moi le rôle du protocole MCP dans un système multi-agent et comment il permet à un agent IA d'utiliser des outils externes."),
("genai_text","Explique-moi comment le chunking et les embeddings interviennent dans un pipeline RAG, avec un exemple concret."),
("python","Explique-moi les causes de la Révolution française.")]

def evaluate(r,folder):
    report=folder/'bilan.jsonl'
    for i,(subject,q) in enumerate(CASES,1):
        start=time.perf_counter()
        print(f"\n{i}/{len(CASES)} {subject} — {q}",flush=True)
        case=folder/f"{i:02d}_{subject}"
        case.mkdir()
        item=dict(numero=i,matiere=subject,question=q,attendu="abstention" if i==7 else "explication")
        before=t.ROOT
        try:
            hits=t.retrieve(r,subject,q)
            item['passages_retrouves']=len(hits)
            t.ROOT=case
            t.answer(hits,q)
            path=case/'reports/dernier_controle_v280.json'
            if not path.exists():
                item['statut']='aucun_passage' if not t.evidence(hits) else 'diagnostic_absent'
            else:
                raw=json.loads(path.read_text(encoding='utf-8'))
                item.update({k:raw.get(k) for k in ('statut','points','sources','fidelite_semantique')})
                item['tentatives']=len(raw['essais'])
                item['erreurs']=[x['erreur'] for x in raw['essais'] if 'erreur' in x]
        except Exception as exc:
            item.update(statut='erreur_execution',erreur=type(exc).__name__,detail=str(exc)[:240])
        finally:
            t.ROOT=before
        item['secondes']=round(time.perf_counter()-start,2)
        with report.open('a',encoding='utf-8') as f:
            f.write(json.dumps(item,ensure_ascii=False)+'\n')
        print(item['statut'],item['secondes'],'s')
    print('Bilan :',report)
    return report

def main():
    e=t.load()
    if not e.chunks: raise SystemExit("Aucun passage de cours chargé.")
    models={m["name"]:m for m in t.api("tags")["models"]}
    if not {t.NOMIC,t.QWEN} <= set(models): raise SystemExit("Vérifier ollama list.")
    root=t.ROOT/'reports'
    root.mkdir(exist_ok=True)
    folder=Path(tempfile.mkdtemp(prefix='bilan_v280_',dir=root))
    print('Dossier',folder)
    labels={c['source']+' '+c['text']:c['id'] for c in e.chunks}
    db=sqlite3.connect(root/'nomic_v278.sqlite')
    try:
        emb=t.Nomic(models[t.NOMIC].get('digest'),labels,len(e.chunks)+len(e.kb_chunks),db)
        store=t.QdrantStore(emb,location=':memory:')
        try:
            r=t.HybridRetriever(e,store,t.LexicalReranker())
            actual=(store.count(),r.kb_store.count())
            if actual!=(len(e.chunks),len(e.kb_chunks)): raise RuntimeError("Index incomplet")
            print("Cours et externes",actual,"Vecteurs réutilisés",emb.cached)
            emb.query=True
            evaluate(r,folder)
        finally: store.client.close()
    finally: db.close()
if __name__=='__main__': main()
