"""Audit en lecture seule des acquisitions, sans mélanger les synthèses pilotes."""
import json, hashlib, sys
from pathlib import Path
from collections import Counter
from urllib.parse import urlsplit
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from notions import load_notions
from knowledge_collection.campaigns import records as campaign_records
from knowledge_collection.raw_integrity import is_truncated, unwrap_summary
from github_payload import NOTICE
from knowledge_collection.deduplicator import fingerprint
from knowledge_collection.license_review import reviews, content_sha256

def audit(base=ROOT/'data', run_id=None):
    base=Path(base); records=[]; docs=[]; errors=[]; seen=set(); approved=reviews(base)
    for p in campaign_records(base/'01_raw/complements/acquisition', run_id):
        try:
            r=json.loads(p.read_text(encoding='utf-8')); n=r['notion']; q=r['query']; ds=r['documents']
            if not isinstance(ds,list): raise ValueError('documents non liste')
            records.append(dict(file=str(p.relative_to(base)),source=q['source'],status=r['status'],notion_id=n['id'],documents=len(ds),empty_reason=r.get('empty_reason')))
            for d in ds:
                t=d.get('text') or ''; u=d.get('url') or ''; fp=fingerprint(t); key=(n['id'],fp); meta=d.get('meta') or {}; flags=[]
                if not t.strip(): flags.append('empty')
                if NOTICE.match(t): flags.append('download_notice')
                if len(t.split())<20: flags.append('short')
                if not u.startswith('https://') or not urlsplit(u).hostname: flags.append('missing_https')
                evidence=approved.get((u,content_sha256(t)))
                if not evidence: flags.append('license_unknown')
                if d.get('source') == 'wikipedia' and unwrap_summary(t) != t: flags.append('serialized_summary')
                if key in seen: flags.append('duplicate_content')
                if is_truncated(t, meta): flags.append('truncated')
                if 'rate_limited' in t or 'HTTP 429' in t: flags.append('upstream_error')
                seen.add(key)
                docs.append(dict(notion_id=n['id'],subject=n['subject'],source=d.get('source',q['source']),title=d.get('title'),url=u,declared_license=d.get('license'),license=evidence['license'] if evidence else None,sha256=content_sha256(t),words=len(t.split()),hash=fp,flags=flags,requested_type=q['content_type'],file=str(p.relative_to(base))))
        except (ValueError,KeyError,TypeError,OSError,AttributeError) as e: errors.append({'file':str(p),'error':str(e)})
    total=Counter(n['subject'] for n in load_notions()); covered={s:len({d['notion_id'] for d in docs if d['subject']==s and d['words']>0}) for s in total}
    return {'requests':records,'documents':docs,'errors':errors,'summary':{'requests':len(records),'raw_documents':len(docs),'request_status':dict(Counter(r['status'] for r in records)),'by_source':dict(Counter(d['source'] for d in docs)),'flags':dict(Counter(f for d in docs for f in d['flags'])),'coverage':{s:{'total':total[s],'with_raw':covered[s]} for s in total}}}
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--run-id",action="append"); args=parser.parse_args()
    result=audit(run_id=args.run_id); dest=ROOT/'reports/raw_audit.json'; dest.parent.mkdir(exist_ok=True); dest.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result['summary'],ensure_ascii=False,indent=2)); print('Rapport :',dest)
