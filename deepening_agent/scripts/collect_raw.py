"""Acquisition indépendante : aucune normalisation, aucun embedding, aucun chunking.
RAW signifie ici la sortie RawDoc des collecteurs MCP existants (potentiellement tronquée).
"""
import argparse
import hashlib
import json
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from notions import load_notions, slug
from knowledge_collection.campaigns import campaign_id, campaign_path
from knowledge_collection.models import KNOWLEDGE_TYPES
from knowledge_collection.query_builder import build_queries

def now():
    return datetime.now(timezone.utc).isoformat()

def plan(subject=None, notion=None, limit=None, types=KNOWLEDGE_TYPES):
    ns = [n for n in load_notions() if (not subject or n["subject"] == subject)
          and (not notion or notion.casefold() in (n["name"].casefold(), n["id"].casefold()))]
    if not ns:
        raise ValueError("Aucune notion correspondante")
    if limit is not None:
        ns = ns[:limit]
    return [(n,q) for n in ns for q in build_queries(n, tuple(types))]

def key(n,q):
    return hashlib.sha256(json.dumps([n["id"],asdict(q)],sort_keys=True).encode()).hexdigest()

def atomic_json(path, obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf-8")
    tmp.replace(path)

def acquire(host, collectors, queries, base, delay=1.0, resume=True):
    base = Path(base)
    journal = base / "_journal.jsonl"
    base.mkdir(parents=True,exist_ok=True)
    for n,q in queries:
        k=key(n,q)
        path=base/n["subject"]/(slug(n["name"])+"-"+hashlib.sha256(n["id"].encode()).hexdigest()[:8])/q.source/(k+".json")
        if resume and path.exists():
            previous=json.loads(path.read_text(encoding="utf-8"))
            if previous.get("status")=="collected":
                yield {"key":k,"status":"skipped","notion":n["name"],"source":q.source}
                continue
        record={"key":k,"notion":n,"query":asdict(q),"collected_at":now(),"documents":[]}
        try:
            if q.source not in collectors:
                record["status"]="unavailable"
            else:
                host.new_request()
                collector=collectors[q.source]
                if hasattr(collector,"responses"): collector.responses.clear()
                docs=collector.collect(q,n)
                record["mcp_responses"]=getattr(collector,"responses",[])
                if not docs and any(x["response"].get("empty_reason")=="rate_limited" or x["response"].get("retry_after_seconds") for x in record["mcp_responses"]):
                    record["status"]="rate_limited"
                if not docs and any(not x["response"].get("ok") for x in record["mcp_responses"]):
                    record["status"]="error"
                if not docs and record.get("status") is None:
                    record["empty_reason"]=next((x["response"]["empty_reason"] for x in reversed(record["mcp_responses"]) if x["response"].get("empty_reason")), "aucun document exploitable")
                record["documents"]=[asdict(d) for d in docs]
                record["status"]="collected" if docs else record.get("status","empty")
        except Exception as e:
            record["status"]="error"
            record["error_type"]=type(e).__name__
        atomic_json(path,record)
        event={"key":k,"notion":n["name"],"notion_id":n["id"],"subject":n["subject"],
               "source":q.source,"status":record["status"],"documents":len(record["documents"]),
               "at":record["collected_at"],"file":str(path.relative_to(base))}
        if "empty_reason" in record: event["empty_reason"]=record["empty_reason"]
        if "error_type" in record: event["error_type"]=record["error_type"]
        with journal.open("a",encoding="utf-8") as f: f.write(json.dumps(event,ensure_ascii=False)+"\n")
        yield event
        if delay: time.sleep(delay)

def run(subject=None, notion=None, limit=None, types=KNOWLEDGE_TYPES, delay=1.0, resume=True,
        base=ROOT/"data/01_raw/complements/acquisition", config=ROOT/"configs/mcp_servers.json", run_id=None):
    from mcp_client import McpHost, load_config
    from knowledge_collection.collectors import build_collectors
    cfg=load_config(str(config))
    cfg.get("servers", {}).get("f1bis", {})["enabled"] = False
    cfg["quota"]={"per_server":50,"total":1000}
    for s in cfg.get("servers",{}).values():
        s["max_calls"]=50
        s["max_output_chars"]=max(s.get("max_output_chars",4000),12000)
    queries=plan(subject,notion,limit,types)
    root=Path(base); run_id=run_id or campaign_id(); base=campaign_path(root,run_id)
    settings={"subject":subject,"notion":notion,"limit":limit,"types":list(types),"queries":[key(n,q) for n,q in queries]}
    manifest=base/"_manifest.json"
    if manifest.exists():
        old=json.loads(manifest.read_text(encoding="utf-8"))
        if old["settings"]!=settings or not resume: raise ValueError("Utiliser un nouveau run_id pour une nouvelle campagne")
    atomic_json(manifest,{"run_id":run_id,"settings":settings,"status":"running","at":now()})
    print("Campagne :",run_id,flush=True)
    host=McpHost(cfg,connect_timeout=180).start()
    try:
        collectors=build_collectors(host)
        if "documentation" in collectors: collectors["documentation"].targeted_acquisition=True
        for event in acquire(host,collectors,queries,base,delay,resume):
            print(json.dumps(event,ensure_ascii=False),flush=True)
        atomic_json(manifest,{"run_id":run_id,"settings":settings,"status":"finished","at":now()})
        pointer=root/"_active_run.txt"; tmp=pointer.with_suffix(".tmp")
        tmp.write_text(run_id,encoding="utf-8"); tmp.replace(pointer)
    finally:
        host.close()

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--subject")
    ap.add_argument("--notion")
    ap.add_argument("--limit",type=int)
    ap.add_argument("--types",nargs="+",choices=KNOWLEDGE_TYPES,default=KNOWLEDGE_TYPES)
    ap.add_argument("--delay",type=float,default=1)
    ap.add_argument("--dry-run",action="store_true")
    ap.add_argument("--no-resume",action="store_true")
    ap.add_argument("--run-id",help="Identifiant explicite pour reprendre une campagne")
    a=ap.parse_args()
    if a.dry_run:
        for n,q in plan(a.subject,a.notion,a.limit,a.types): print(n["name"],asdict(q))
    else:
        run(a.subject,a.notion,a.limit,a.types,a.delay,not a.no_resume,run_id=a.run_id)
