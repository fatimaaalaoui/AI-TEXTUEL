"""Vérifie sources_manifest.csv et la traçabilité des fiches. Usage : python scripts/validate_manifest.py"""
import csv
import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent


def validate(manifest=BASE / "data/01_raw/sources_manifest.csv", catalog=BASE / "data/02_processed/catalog.json"):
    errors = []
    with open(manifest, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    ids = set()
    for r in rows:
        if r["source_id"] in ids:
            errors.append(f"source_id dupliqué : {r['source_id']}")
        ids.add(r["source_id"])
        if not r["url"].startswith("https://"):
            errors.append(f"URL non https : {r['source_id']}")
    cat = json.loads(Path(catalog).read_text(encoding="utf-8"))
    for fic in cat["fiches"]:
        if not fic["source_ids"]:
            errors.append(f"fiche sans source : {fic['id']}")
        for s in fic["source_ids"]:
            if s not in ids:
                errors.append(f"{fic['id']} : source inconnue {s}")
    return errors


if __name__ == "__main__":
    errs = validate()
    print("\n".join(errs) if errs else "Manifest OK")
    sys.exit(1 if errs else 0)
