"""Manual, evidence-bound license approval. No license inferred from domain or title."""
import hashlib, json
from pathlib import Path
from urllib.parse import urlsplit
from .knowledge_validator import OPEN_SPDX

def content_sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()

def reviews(base):
    path=Path(base)/'license_reviews.jsonl'
    if not path.exists(): return {}
    out={}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip(): continue
        row=json.loads(line)
        key=(row.get("url"),row.get("sha256"))
        out.pop(key,None)  # latest decision wins, including revocation
        if (row.get('decision')=='approved' and OPEN_SPDX.fullmatch(row.get('license') or '')
            and urlsplit(row.get('evidence_url','')).scheme=='https' and urlsplit(row['evidence_url']).hostname
            and all(row.get(k) for k in ('reviewer','reviewed_at','url','sha256','scope'))):
            out[(row['url'],row['sha256'])]=row
    return out

def evidence_for(doc, entries):
    return entries.get((doc.url,content_sha256(doc.text)))
