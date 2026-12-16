"""Exécution depuis deepening_agent. Aucune acquisition, aucun changement dans data."""
import json, shutil, sys, tempfile
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter
from scripts.audit_raw import audit
from scripts.pipeline import preprocess, chunks, write_lines
from knowledge_collection.license_review import content_sha256

RUNS = ['pilot_github_v26','pilot_v26','pilot_web_browser_v26']
CHECK = {
'2603.20315':'68cd96491e359f1eddfed2dc2f853e570a7a57570c373907f03332ac2d217834',
'2601.05444':'46d66b9b8724499a2be4f922498e7d835d6a7bdb0074918a0b222451cd79f6a4',
'2405.01233':'50a253afa6c1787cf10177167b3a648afbf254b94b0c5a59fe1529bca9054d22'}
LINK = 'https://creativecommons.org/licenses/by/4.0/'
BAD = {'empty','truncated','download_notice','short','missing_https','upstream_error'}
def prepare(root):
    src = root/'data'
    reports = root/'reports'
    reports.mkdir(exist_ok=True)
    dest = Path(tempfile.mkdtemp(prefix='revue_v273_',dir=reports))
    part = Path('01_raw/complements/acquisition/runs')
    for run in RUNS:
        shutil.copytree(src/part/run,dest/part/run)
    if (src/'license_reviews.jsonl').exists():
        shutil.copy2(src/'license_reviews.jsonl',dest/'license_reviews.jsonl')
    return dest

def confirm(ask):
    while True:
        value=ask("Titre, résumé et licence vérifiés ? [o/oui, n/non, Entrée pour passer] ").strip().casefold()
        if value in ("o","oui"):
            return True
        if value in ("","n","non"):
            return False
        print("Réponse inconnue. Saisir o ou n.")

def review(dest, ask=input):
    reviewer = ""
    result = audit(dest,RUNS)
    if result['errors']:
        raise ValueError('Audit incomplet, vérifier les fichiers bruts')
    groups={}
    for d in result['documents']:
        key=(d['url'],d['sha256'])
        groups.setdefault(key,[]).append(d)
    print('Occurrences',len(result['documents']),'Couples URL et SHA-256',len(groups))
    report=[]
    for (url,sha),docs in groups.items():
        flags=set().union(*(d['flags'] for d in docs))
        ident=url.rsplit('/',1)[-1]
        status='à vérifier'
        if flags & BAD:
            status='écarté de la revue automatique'
        elif docs[0]['license']:
            status='preuve existante'
        elif url=='https://arxiv.org/abs/'+ident and CHECK.get(ident)==sha:
            record=json.loads((dest/docs[0]['file']).read_text(encoding='utf-8'))
            raw=next(r for r in record['documents'] if r['url']==url and content_sha256(r['text'])==sha)
            print('\n',url,'\n',LINK,'\nSHA-256',sha)
            print('Auteurs',ascii(raw.get('meta',{}).get('authors')))
            print('Texte local',repr(raw['text']))
            print("Comparer le titre et le résumé à la notice et vérifier son lien de licence.")
            print("Conserver auteurs, source, licence et indication des modifications.")
            status='CC BY 4.0 à confirmer'
            if confirm(ask):
                reviewer=reviewer or ask('Nom du vérificateur (vide pour passer) ').strip()
                if reviewer:
                    row=dict(url=url,sha256=sha,license='CC-BY-4.0',decision='approved',
                             evidence_url=url,license_url=LINK,reviewer=reviewer,
                             reviewed_at=datetime.now(timezone.utc).isoformat(),
                             scope='Titre et résumé vérifiés uniquement, avec attribution. PDF exclu.',
                             authors=raw.get('meta',{}).get('authors'),title=raw['title'])
                    with (dest/'license_reviews.jsonl').open('a',encoding='utf-8') as f:
                        f.write('\n'+json.dumps(row,ensure_ascii=False)+'\n')
                    status='confirmé dans la copie'
            print("Décision :",status)
        report.append(dict(url=url,sha256=sha,flags=sorted(flags),occurrences=len(docs),status=status))
    write_lines(dest/'revue.jsonl',report)
    print(dict(Counter(r['status'] for r in report)))
    print('Prétraitement',preprocess(dest,RUNS))
    print('Découpage',chunks(dest))
    for line in (dest/'02_processed/knowledge_items.jsonl').read_text(encoding='utf-8').splitlines():
        item=json.loads(line)
        print(item.get('validation_status'),item.get('title'),item.get('rejection_reason') or '')

if __name__=='__main__':
    if hasattr(sys.stdout,'reconfigure'):
        sys.stdout.reconfigure(errors='replace')
    folder=prepare(Path.cwd())
    print('Copie de travail privée',folder)
    review(folder)
