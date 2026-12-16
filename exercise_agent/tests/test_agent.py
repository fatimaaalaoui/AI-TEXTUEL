import pytest
from fastapi.testclient import TestClient
import app,grounding
from bank import BANK
@pytest.fixture
def client(tmp_path,monkeypatch):
    monkeypatch.setattr(app,'DB',tmp_path/'tmp.sqlite')
    return TestClient(app.app)

@pytest.mark.parametrize('row',BANK)
def test_local(client,row):
    subject,level,topic,_,key,*_=row
    task=client.post('/api/tasks',json=dict(subject=subject,level=level)).json()
    assert task['topic']==topic and not {'key','why','hint'}&task.keys()
    url='/api/tasks/'+task['id']
    assert client.get(url+'/hint').json()['hint']
    assert client.post(url+'/answer',json={'value':key.replace('.',',') if not task['options'] else key}).json()['ok']
    assert client.post(url+'/answer',json={'value':key}).status_code==409
    assert client.get('/api/progress').json()['total']==1

def test_retry(client):
    t=client.post('/api/tasks',json=dict(subject='python')).json()
    url='/api/tasks/'+t['id']+'/answer'
    assert client.post(url,json={'value':'NaN'}).status_code==422
    assert not client.post(url,json={'value':'3'}).json()['ok']
    assert client.post('/api/tasks',json=dict(subject='python',retry=t['id'])).json()['id']!=t['id']

def test_wrong_subject(client):
    assert client.post('/api/tasks',json={'subject':'abc'}).status_code==422

def test_proof():
    n=grounding.NOTIONS[0]
    r=dict(text='Un exemple de passage suffisamment long pour la preuve.')
    obj=dict(question='question',correct='oui',wrong=['faux','non','autre'],hint='indice',why='raison',quote='citation inventée sans validité')
    with pytest.raises(ValueError):grounding.validated(obj,n,1,r)
    obj['quote']=r['text']
    assert grounding.validated(obj,n,1,r)['quote']==r['text']
    obj['wrong'][0]='oui'
    with pytest.raises(ValueError):grounding.validated(obj,n,1,r)

def test_no_course(monkeypatch,tmp_path):
    monkeypatch.setenv('COURSE_CHUNKS',str(tmp_path/'absent'))
    with pytest.raises(ValueError):grounding.retrieve(grounding.NOTIONS[0])

def test_course(client,monkeypatch,tmp_path):
    import json,io
    n=grounding.NOTIONS[0]
    p=tmp_path/'cours.jsonl'
    text='Apprentissage supervisé : un exemple comprend des attributs ainsi que la cible connue.'
    p.write_text(json.dumps(dict(text=text,subject=n['subject'],source='demo.pdf',page=3)))
    monkeypatch.setenv('COURSE_CHUNKS',str(p))
    class Fake:
        def open(self,*a,**kw):
            obj=dict(question='Test',correct='oui',wrong=['A','B','C'],hint='Indice',why='Explication',quote=text)
            return io.BytesIO(json.dumps(dict(response=json.dumps(obj))).encode())
    monkeypatch.setattr(grounding,'build_opener',lambda *a:Fake())
    t=client.post('/api/tasks',json=dict(subject=n['subject'],notion=n['id'],mode='course')).json()
    assert t['generated'] and 'quote' not in t
    assert client.post('/api/tasks/'+t['id']+'/answer',json={'value':'oui'}).json()['quote']==text
