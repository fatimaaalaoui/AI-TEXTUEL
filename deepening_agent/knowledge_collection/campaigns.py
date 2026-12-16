"""Isolated campaigns; legacy acquisition remains readable until a campaign is selected."""
import json, re
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

def campaign_id():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'-'+uuid4().hex[:8]

def campaign_path(root, run_id):
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}',run_id):
        raise ValueError('run_id invalide')
    return Path(root)/'runs'/run_id

def selected_root(root, run_id=None):
    root=Path(root)
    if run_id is None and (root/'_active_run.txt').exists():
        run_id=(root/'_active_run.txt').read_text(encoding='utf-8').strip()
    if run_id is None: return root
    path=campaign_path(root,run_id)
    if not path.is_dir(): raise ValueError('Campagne inexistante: '+run_id)
    return path

def records(root, run_id=None):
    if isinstance(run_id, (list, tuple)):
        for rid in dict.fromkeys(run_id):
            yield from records(root, rid)
        return
    root=Path(root); selected=selected_root(root,run_id)
    for p in sorted(selected.rglob('*.json')):
        if p.name.startswith('_') or (selected==root and 'runs' in p.relative_to(root).parts): continue
        yield p
