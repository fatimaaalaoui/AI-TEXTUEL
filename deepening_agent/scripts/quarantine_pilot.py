"""Déplace seulement les artefacts pilotes identifiés. Aucun RAW acquis n'est supprimé."""
from pathlib import Path
import shutil,json
ROOT=Path(__file__).resolve().parents[1]
def run():
    dest=ROOT/'data/quarantine/pilot'; dest.mkdir(parents=True,exist_ok=True)
    for name in ('data/01_raw/complements/curated','data/05_evaluation/seed_cases.jsonl','reports/seed_benchmark.json','reports/seed_retrieval_results.jsonl','reports/corpus_coverage.json'):
        src=ROOT/name; target=dest/src.name
        if src.exists() and not target.exists(): shutil.move(str(src),str(target)); print('Quarantaine :',name)
    for name in ('data/02_processed/knowledge_items.jsonl','data/03_chunks/knowledge_chunks.jsonl'):
        p=ROOT/name
        if not p.exists(): continue
        rows=[json.loads(l) for l in p.read_text(encoding='utf-8').splitlines() if l.strip()]
        old=[r for r in rows if r.get('source_type')=='curated_summary']; kept=[r for r in rows if r.get('source_type')!='curated_summary']
        if old:
            with (dest/p.name).open('a',encoding='utf-8') as f:
                for r in old: f.write(json.dumps(r|{'validation_status':'needs_review'},ensure_ascii=False)+'\n')
            p.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in kept),encoding='utf-8'); print('Synthèses isolées :',len(old),name)
if __name__=='__main__': run()
