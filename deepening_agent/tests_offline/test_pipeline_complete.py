import sys,json
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.pipeline import preprocess,chunks,read_lines
from scripts.collect_raw import plan
from demand_agent import DemandAgent
from dataclasses import asdict

def test_raw_to_chunks(tmp_path):
    n,q=plan(notion='XGBoost')[0]
    text='XGBoost uses gradient boosted decision trees. The objective combines a differentiable loss and regularization. Each iteration fits a new tree using gradient and Hessian statistics. Splits maximize the gain from a second order approximation. Shrinkage reduces the contribution of each new tree. The depth controls complexity and regularization reduces overfitting.'
    doc=dict(source='github',title='XGBoost documentation',url='https://github.com/example/example',text=text,source_type='code_repository',license='MIT',meta={})
    path=tmp_path/'01_raw/complements/acquisition/r.json';path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(status='collected',notion=n,query=asdict(q),documents=[doc,doc|{'url':'https://github.com/example/unknown','license':None}],collected_at='2026-01-01')))
    from knowledge_collection.license_review import content_sha256
    # Synthetic fixture: explicit review of this exact fixture, not a real external licence claim.
    review=dict(decision='approved',license='MIT',url=doc['url'],sha256=content_sha256(text),evidence_url='https://github.com/example/example/blob/main/LICENSE',reviewer='fixture',reviewed_at='2026-01-01',scope='fixture only')
    (tmp_path/'license_reviews.jsonl').write_text(json.dumps(review)+'\n',encoding='utf-8')
    result=preprocess(tmp_path); assert result['status']=={'admitted':1,'needs_review':1}
    assert chunks(tmp_path)['chunks']>0
    assert all(x['validation_status']=='admitted' for x in read_lines(tmp_path/'03_chunks/knowledge_chunks.jsonl'))
    assert len(json.loads(path.read_text())['documents'])==2

def make_agent(hits,answer=None):
    u=SimpleNamespace(in_scope=True,notion_id='id',notion_name='XGBoost',question='plus de maths',subject='ml',intents=['math'],language='fr')
    p=SimpleNamespace(understand=lambda *a:u,retriever=SimpleNamespace(candidates=lambda *a,**k:hits,reranker=SimpleNamespace(rerank=lambda q,h,k:h)),mcp=None,llm=(lambda p:answer) if answer else None)
    return DemandAgent(p,graph=False)

def test_excludes_legacy():
    a=make_agent([{'pool':'provisional'},{'pool':'course'}]);assert a(question='plus de maths',notion_id='id')['status']=='insufficient_context'

def test_citations():
    h={'rid':'KB:abc:0','pool':'external','origin':'collected','validation_status':'admitted','url':'https://example.org','text':'A passage','license':'MIT'}
    assert make_agent([h],'Explication [KB:abc:0]').__call__(question='plus de maths',notion_id='id')['status']=='generated'
    assert make_agent([h],'Explication [KB:fake:0]').__call__(question='plus de maths',notion_id='id')['status']=='citation_review_required'
