import json
import pytest
from knowledge_collection.campaigns import records,campaign_path
from knowledge_collection.license_review import reviews,evidence_for,content_sha256
from knowledge_collection.models import RawDoc

def test_campaign_isolation(tmp_path):
    old=tmp_path/'legacy.json'; old.write_text('{}')
    for rid in ('a','b'):
        path=campaign_path(tmp_path,rid); path.mkdir(parents=True); (path/'result.json').write_text('{}'); (path/'_manifest.json').write_text('{}')
    assert list(records(tmp_path))==[old]
    (tmp_path/'_active_run.txt').write_text('b')
    assert list(records(tmp_path))==[tmp_path/'runs/b/result.json']
    assert list(records(tmp_path,'a'))==[tmp_path/'runs/a/result.json']

def test_invalid_id(tmp_path):
    with pytest.raises(ValueError): campaign_path(tmp_path,'../outside')

def test_review_bound_to_content(tmp_path):
    d=RawDoc('github','test','https://example.org/a','one','code_repository','MIT')
    assert evidence_for(d,reviews(tmp_path)) is None
    row=dict(url=d.url,sha256=content_sha256(d.text),decision='approved',license='MIT',evidence_url='https://example.org/license',reviewer='test',reviewed_at='2026-01-01',scope='fixture')
    (tmp_path/'license_reviews.jsonl').write_text(json.dumps(row))
    assert evidence_for(d,reviews(tmp_path))==row
    d.text='two'; assert evidence_for(d,reviews(tmp_path)) is None
