import sqlite3, secrets, json, os, random
from contextlib import contextmanager
from decimal import Decimal, InvalidOperation
from pathlib import Path
from fastapi import FastAPI,HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel,Field
from typing import Literal
from bank import SUBJECTS,BANK,build
from grounding import NOTIONS,courses,generate,ROOT,retrieve

app=FastAPI(title='F1 · Atelier d’exercices',version='1.0')
DB=Path(os.getenv('EXERCISE_DB',str(ROOT/'local'/'progress.sqlite')))
@contextmanager
def db():
    DB.parent.mkdir(parents=True,exist_ok=True)
    con=sqlite3.connect(DB,timeout=10)
    try:
        with con:
            con.execute('CREATE TABLE IF NOT EXISTS work(id TEXT PRIMARY KEY,subject TEXT,item TEXT,attempt TEXT,ok INTEGER,created TEXT DEFAULT CURRENT_TIMESTAMP)')
            yield con
    finally: con.close()

class Task(BaseModel):
    subject:str
    level:int=Field(default=1,ge=1,le=3)
    mode:Literal['local','course']='local'
    notion:str=''
    retry:str=''

class Answer(BaseModel):
    value:str=Field(min_length=1,max_length=4000)

@app.get('/api/info')
def info():
    available=[]
    warning=''
    if courses():
        for n in NOTIONS:
            try:
                retrieve(n)
                available.append(n['id'])
            except (OSError,json.JSONDecodeError,UnicodeError):
                warning="Fichier de cours illisible. La banque locale reste disponible."
                available=[]
                break
            except ValueError:
                continue
    return dict(subjects=SUBJECTS,notions=NOTIONS,courses=bool(courses()),bank=len(BANK),available=available,warning=warning)

@app.post('/api/tasks')
def create(req:Task):
    if req.subject not in SUBJECTS: raise HTTPException(422,'Matière inconnue')
    try:
        if req.retry:
            with db() as c:
                row=c.execute('SELECT item FROM work WHERE id=? AND ok=0',(req.retry,)).fetchone()
            if not row: raise HTTPException(404,'Erreur à réviser introuvable')
            item=json.loads(row[0])
            random.SystemRandom().shuffle(item['options'])
        elif req.mode=='course':
            n=next((x for x in NOTIONS if x['id']==req.notion and x['subject']==req.subject),None)
            if not n: raise HTTPException(422,'Choisis une notion de la matière.')
            item=generate(n,req.level)
        else:
            item=build(next(r for r in BANK if r[:2]==(req.subject,req.level)))
    except ValueError as e: raise HTTPException(422,str(e)) from e
    uid=secrets.token_hex(12)
    with db() as c:
        c.execute('INSERT INTO work(id,subject,item) VALUES(?,?,?)',(uid,item['subject'],json.dumps(item,ensure_ascii=False)))
    return {'id':uid,**{k:item[k] for k in ['subject','level','topic','question','options']},'generated':'quote' in item}

def lookup(c,uid):
    row=c.execute('SELECT item,attempt FROM work WHERE id=?',(uid,)).fetchone()
    if not row: raise HTTPException(404,'Exercice introuvable')
    return json.loads(row[0]),row[1]

@app.get('/api/tasks/{uid}/hint')
def hint(uid:str):
    with db() as c:return {'hint':lookup(c,uid)[0]['hint']}

@app.post('/api/tasks/{uid}/answer')
def grade(uid:str,answer:Answer):
    value=answer.value.strip()
    with db() as c:
        c.execute('BEGIN IMMEDIATE')
        item,old=lookup(c,uid)
        if old is not None: raise HTTPException(409,'Tentative déjà corrigée.')
        if item['options']:
            if answer.value not in item['options']: raise HTTPException(422,'Sélectionne une des propositions.')
            good=answer.value==item['key']
        else:
            try:
                number=Decimal(value.replace(',','.'))
                if not number.is_finite(): raise InvalidOperation
            except InvalidOperation: raise HTTPException(422,'Saisis un nombre valide.')
            good=number==Decimal(item['key'])
        c.execute('UPDATE work SET attempt=?,ok=? WHERE id=?',(answer.value,int(good),uid))
    return dict(ok=good,**{k:item.get(k) for k in ['key','why','source','quote']})

@app.get('/api/progress')
def progress():
    with db() as c:
        rows=c.execute('SELECT subject,count(*),sum(ok) FROM work WHERE ok IS NOT NULL GROUP BY subject').fetchall()
        history=c.execute('SELECT id,item,ok FROM work WHERE ok IS NOT NULL ORDER BY rowid DESC LIMIT 12').fetchall()
    return dict(total=sum(x[1] for x in rows),correct=sum(x[2] for x in rows),
        subjects={s:dict(total=n,correct=k) for s,n,k in rows},
        history=[dict(id=i,topic=json.loads(item)['topic'],ok=bool(ok)) for i,item,ok in history])

app.mount('/',StaticFiles(directory=ROOT/'static',html=True),name='web')
if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=8020)
