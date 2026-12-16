"""Liens locaux aux passages. La présence d'un extrait ne prouve pas l'implication logique."""
import re
from engine import verify_citations

def compact(t):
    return " ".join(t.split())

def check_response(raw, docs, strict=False):
    mapping={f"S{i}":h for i,h in enumerate(docs,1)}
    allowed={h["rid"] for h in docs}
    errors=[]
    quotes=[]
    lines=[]
    for i,line in enumerate(raw.splitlines(),1):
        if not line.strip():
            continue
        claim,sep,quote=line.partition(" || ") if strict else (line,"","")
        tags=re.findall(r"\[([^\[\]]+)\]",claim)
        if strict:
            if len(tags)!=1 or tags[0] not in mapping or not claim.startswith("["+tags[0]+"]"):
                errors.append(f"L{i}: source absente ou inconnue")
            else:
                h=mapping[tags[0]]
                if not claim.split("]",1)[1].strip():
                    errors.append(f"L{i}: affirmation absente")
                if not sep or len(compact(quote))<24 or compact(quote) not in compact(h["text"]):
                    errors.append(f"L{i}: extrait absent ou introuvable dans la source citée")
                else:
                    quotes.append(dict(line=i,id=h["rid"],quote=quote))
        for tag in tags:
            if tag in mapping:
                claim=claim.replace("["+tag+"]","["+mapping[tag]["rid"]+"]")
            elif tag not in allowed and re.match(r"(?i)^(?:s\s*\d|kb:|ext:)",tag):
                errors.append(f"L{i}: identifiant inconnu")
        lines.append(claim)
    answer="\n".join(lines)
    validation=verify_citations(answer,allowed)
    ok=bool(validation["valid"]) and not validation["unknown"] and not errors
    return dict(status="generated" if ok else "citation_review_required",answer=answer,
                raw_answer=raw,citation_validation=validation,evidence_errors=errors,
                evidence_quotes=quotes,source_map={k:v["rid"] for k,v in mapping.items()},
                semantic_fidelity="not_evaluated")
