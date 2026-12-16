import json
from types import SimpleNamespace
from pathlib import Path
from knowledge_collection.campaigns import records,campaign_path
from knowledge_collection.license_review import reviews,content_sha256
from scripts.pipeline import ndcg
from demand_agent import DemandAgent

def test_multiple_campaigns(tmp_path):
    for name in ('a','b','c'):
        p=campaign_path(tmp_path,name);p.mkdir(parents=True);(p/'x.json').write_text('{}')
    assert len(list(records(tmp_path,['a','b','a'])))==2

def test_license_revocation(tmp_path):
    row=dict(decision='approved',license='MIT',url='https://example.org/a',sha256=content_sha256('sample'),evidence_url='https://example.org/license',reviewer='fixture',reviewed_at='2026-01-01',scope='fixture')
    p=tmp_path/'license_reviews.jsonl';p.write_text(json.dumps(row)+'\n'+json.dumps(row|{'decision':'revoked'})+'\n')
    assert reviews(tmp_path)=={}

def test_ndcg():
    assert ndcg([1,1,0],2,3)==1
    assert 0<ndcg([0,1,0],2,3)<1
    assert ndcg([],0,3) is None

def agent(hits):
    u=SimpleNamespace(in_scope=True,notion_id='n',notion_name='XGBoost',concept_id='xgboost',question='formule',subject='ml',intents=['math'],language='fr')
    p=SimpleNamespace(understand=lambda *a:u,plan=lambda *a:{'level':'advanced','mastery':0.9},retriever=SimpleNamespace(candidates=lambda *a,**k:hits,reranker=SimpleNamespace(rerank=lambda q,h,k:h)),mcp=None,llm=None)
    return DemandAgent(p,graph=False)

def hit(**kw):
    return dict(rid='KB:fixture:0',pool='external',origin='collected',validation_status='admitted',url='https://example.org',text='Example passage',license='MIT',notion_id='n',concept_id='xgboost',dimension='theoretical')|kw

def test_profile_and_explicit_level():
    a=agent([hit()]);r=a(question='formule',notion_id='n',student_id='fixture');assert r['level']=='advanced' and r['mastery']==0.9
    assert a(question='formule',notion_id='n',student_id='fixture',level='beginner')['level']=='beginner'

def test_wrong_notion_and_dimension_excluded():
    a=agent([hit(notion_id='other',concept_id='other'),hit(dimension='practical')]);assert a(question='formule',notion_id='n')['status']=='insufficient_context'

def test_unlicensed_or_truncated_excluded():
    a=agent([hit(license=None),hit(text='abc [truncated]')]);assert a(question='formule',notion_id='n')['status']=='insufficient_context'

def test_nested_mcp_envelope():
    from mcp_results import _struct
    assert _struct({'structured':{'result':json.dumps({'result':{'status':'rate_limited'}})}})=={'status':'rate_limited'}
