"""Create review candidates, not approvals. Human verifies source-specific scope."""
import argparse, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from scripts.audit_raw import audit
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--run-id',action='append'); a=p.parse_args()
    result=audit(run_id=a.run_id); out=ROOT/'reports/license_review_candidates.jsonl'; out.parent.mkdir(exist_ok=True)
    seen=set(); rows=[]
    for d in result['documents']:
        key=(d['url'],d['sha256'])
        if key in seen: continue
        seen.add(key)
        rows.append(dict(url=d['url'],sha256=d['sha256'],title=d['title'],decision='needs_review',license=None,evidence_url='',reviewer='',reviewed_at='',scope='',flags=d['flags']))
    out.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8'); print(out,len(rows))
