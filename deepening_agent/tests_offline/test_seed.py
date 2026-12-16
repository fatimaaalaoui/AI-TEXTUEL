from mcp_results import interpret
from scripts.audit_raw import audit
from scripts.pipeline import preprocess
from pathlib import Path
import json

def test_rate_limit_not_document():
 r=interpret('paper_search',{'ok':True,'raw_text':'{"status":"rate_limited","http_status":429,"retry_after_seconds":60}'})
 assert r['empty'] and r['retry_after_seconds']==60

def test_truncation_flag():
 assert interpret('doc_fetch',{'ok':True,'raw_text':'some text <error>Content truncated</error>'})['truncated']

def test_empty_and_pilot_exclusion(tmp_path):
 p=tmp_path/'01_raw/complements/curated/source_notes.json';p.parent.mkdir(parents=True);p.write_text('[{}]')
 assert audit(tmp_path)['summary']['raw_documents']==0
 assert preprocess(tmp_path)['items']==0

def test_fetch_pagination():
 from knowledge_collection.collectors.documentation_collector import DocumentationCollector
 class Host:
  def spec(self, cap): return {'server':'fetch','tool':'fetch','args':{'url':'{url}','max_length':1000}}
  def call(self, server, tool, args):
   t='second page' if args.get('start_index')==1000 else 'first page <error>Content truncated. Call the fetch tool with a start_index of 1000 to get more content.</error>'
   return {'ok':True,'raw_text':t}
 text, incomplete=DocumentationCollector(Host()).fetch_pages('https://example.org')
 assert 'first page' in text and 'second page' in text and not incomplete
