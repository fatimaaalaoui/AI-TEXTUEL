"""Étapes reproductibles F1-bis, à partir des acquisitions RAW uniquement."""
import argparse, json, hashlib, sys, time
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.collect_raw import atomic_json
from notions import load_notions
from knowledge_collection.campaigns import records
from knowledge_collection.raw_integrity import is_truncated, unwrap_summary
from knowledge_collection.license_review import reviews, evidence_for

def read_lines(path):
    return [json.loads(l) for l in Path(path).read_text(encoding='utf-8').splitlines() if l.strip()] if Path(path).exists() else []

def write_lines(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8'); tmp.replace(path)

def preprocess(base=ROOT/'data', run_id=None, semantic=False):
    from knowledge_collection.models import RawDoc, Query
    from knowledge_collection.normalizer import to_item
    from knowledge_collection.quality_scorer import score
    from knowledge_collection.knowledge_validator import validate, security_issue
    from knowledge_collection.deduplicator import deduplicate
    base=Path(base); notions=load_notions(); by_id={n['id']:n for n in notions}; groups={}; rejected=[]; raw_count=0; license_entries=reviews(base)
    for path in records(base/'01_raw/complements/acquisition', run_id):
        record=json.loads(path.read_text(encoding='utf-8'))
        if record.get('status')!='collected': continue
        n=by_id[record['notion']['id']]; q=Query(**record['query'])
        for raw in record['documents']:
            raw_count+=1
            d=RawDoc(**raw)
            evidence=evidence_for(d,license_entries)
            d.license=evidence["license"] if evidence else None
            incomplete = is_truncated(d.text, d.meta)
            if d.source == "wikipedia": d.text = unwrap_summary(d.text)
            item=to_item(d,q,n,notions)
            provenance={'raw_file':str(path.relative_to(base)), 'url':d.url, 'notion_id':n['id']}
            if d.source_type in ('curated_summary','web_search_results') or item is None or security_issue(d.title+'\n'+d.text) or not d.url.startswith('https://'):
                rejected.append({**provenance,'reason':'short, unsafe or missing HTTPS provenance'}); continue
            # Same resource can be useful to several notions; retain each association.
            item.knowledge_id+='-'+hashlib.sha256(n['id'].encode()).hexdigest()[:12]
            item.collected_at=record['collected_at']; item.scores=score(item,n)
            validate(item)
            if not evidence: item.license=None  # never infer a licence in the strict pipeline
            if (not evidence or incomplete) and item.validation_status=='admitted':
                item.validation_status='needs_review'; item.rejection_reason='licence non attestée ou contenu incomplet'
            groups.setdefault(n['id'],[]).append(item)
    items=[]
    for group in groups.values():
        # Validate before deduplication; a non-admissible item cannot evict an admissible one.
        for status in ('admitted','needs_review','rejected'):
            unique={}
            for it in sorted((i for i in group if i.validation_status==status),key=lambda i:-i.scores['S']): unique.setdefault(it.knowledge_id,it)
            duplicates_count=sum(i.validation_status==status for i in group)-len(unique)
            if duplicates_count: rejected.append({'reason':'duplicate_identity','count':duplicates_count,'notion_id':group[0].notion_id})
            kept,dropped=deduplicate(list(unique.values()))
            items.extend(kept); rejected.extend({'knowledge_id':i.knowledge_id,'reason':'duplicate','duplicate_of':other} for i,other in dropped)
    # Unique keys across statuses: prefer admitted.
    selected={}
    for i in items: selected.setdefault(i.knowledge_id,i)
    if semantic:
        from knowledge_collection.semantic_review import candidate_pairs
        write_lines(base/'02_processed/semantic_review.jsonl', candidate_pairs(list(selected.values())))
    # Invalidate derived chunks before publishing a new processed corpus.
    write_lines(base/'03_chunks/knowledge_chunks.jsonl',[])
    write_lines(base/'02_processed/knowledge_items.jsonl',[i.to_dict() for i in selected.values()])
    write_lines(base/'02_processed/knowledge_rejected.jsonl',rejected)
    return {'raw_documents':raw_count,'items':len(selected),'status':dict(Counter(i.validation_status for i in selected.values())),'discarded':len(rejected)}

def chunks(base=ROOT/'data'):
    from knowledge_collection.store import KnowledgeStore
    s=KnowledgeStore(base); count=s.build_chunks(include_needs_review=False)
    return {'chunks':count,'notions':len({r['notion_id'] for r in read_lines(s.chunks_path)})}

def index(base=ROOT/'data', embedder='bge-m3', location=None):
    from embeddings import get_embedder
    from vector_store import QdrantStore
    rows=read_lines(Path(base)/'03_chunks/knowledge_chunks.jsonl')
    rows=[r for r in rows if r['validation_status']=='admitted']
    if not rows: raise ValueError('Aucun chunk externe admis : effectuer la collecte et le prétraitement.')
    # Dedicated experimental index, never overwrite the API's collections.
    s=QdrantStore(get_embedder(embedder),collection='f1bis_complements_experiment',location=location or str(Path(base)/'qdrant_experiment'))
    try:
        count=s.index([{'rid':r['id'],'text':r['title']+' '+r['text'],'payload':{'subject':r['subject'],'dimension':r['dimension'],'concept_id':r['concept_id']}} for r in rows])
        report={'indexed':count,'verified_count':s.count(),'embedder':s.embedder.name,'dimension':s.embedder.dim,'collection':s.collection}
    finally: s.client.close()
    atomic_json(ROOT/'reports/index.json',report); return report

def ndcg(hits, relevant_count, k):
    from math import log2
    ideal=sum(1/log2(i+2) for i in range(min(relevant_count,k)))
    return sum(h/log2(i+2) for i,h in enumerate(hits[:k]))/ideal if ideal else None

def evaluate(path, output, api='http://127.0.0.1:8000', k=5):
    import urllib.request
    cases=read_lines(path); results=[]
    for c in cases:
        start=time.perf_counter()
        try:
            body={key:c[key] for key in ('question','notion_id','subject','level') if key in c}
            req=urllib.request.Request(api.rstrip('/')+'/deepen/on-demand',data=json.dumps(body).encode(),headers={'Content-Type':'application/json'})
            with urllib.request.urlopen(req,timeout=300) as r: answer=json.load(r)
            retrieved=list(dict.fromkeys(answer.get('retrieved_ids',[])))[:k]; relevant=set(c.get('relevant_ids',[])); hits=[int(x in relevant) for x in retrieved]
            results.append({'case_id':c['id'],'latency_s':time.perf_counter()-start,'status':answer.get('status'),'answer':answer,'recall_at_k':sum(hits)/len(relevant) if relevant else None,'precision_at_k':sum(hits)/k if relevant else None,'mrr_at_k':next((1/(i+1) for i,h in enumerate(hits) if h),0) if relevant else None, 'ndcg_at_k':ndcg(hits,len(relevant),k) if relevant else None})
        except Exception as e: results.append({'case_id':c['id'],'error':str(e),'latency_s':time.perf_counter()-start})
    write_lines(output,results); return results

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('stage',choices=['preprocess','chunks','index','evaluate']); p.add_argument('--run-id',action='append'); p.add_argument('--semantic-review',action='store_true'); p.add_argument('--embedder',default='bge-m3'); p.add_argument('--cases',default=str(ROOT/'data/05_evaluation/cases.jsonl')); a=p.parse_args()
    result={'preprocess':lambda:preprocess(run_id=a.run_id,semantic=a.semantic_review),'chunks':chunks,'index':lambda:index(embedder=a.embedder),'evaluate':lambda:evaluate(a.cases,ROOT/'reports/evaluation.jsonl')}[a.stage]()
    print(json.dumps(result,ensure_ascii=False,indent=2))
