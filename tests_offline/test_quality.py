from pathlib import Path
import json
from scripts.pipeline import read_lines
from notions import load_notions
ROOT=Path(__file__).resolve().parents[1]

def test_pilot_never_indexed():
    from engine import DeepeningEngine
    assert all(r.get('source_type')!='curated_summary' for r in DeepeningEngine().kb_chunks)

def test_pilot_quarantine_provenance():
    candidates=[ROOT/'data/quarantine/pilot/curated/source_notes.json',ROOT/'data/quarantine/curated/source_notes.json',ROOT/'data/01_raw/complements/curated/source_notes.json']
    path=next((p for p in candidates if p.exists()),None)
    if path is not None:
        rows=json.loads(path.read_text(encoding='utf-8')); ids={n['id'] for n in load_notions()}
        assert all(r['notion_id'] in ids and r['representation']=='original_source_based_summary' for r in rows)
