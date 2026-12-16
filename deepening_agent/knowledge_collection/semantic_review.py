"""Optional semantic duplicate candidates; never discard evidence automatically."""
from collections import defaultdict

def candidate_pairs(items, threshold=0.95, embedder=None):
    if embedder is None:
        from embeddings import get_embedder
        embedder=get_embedder('bge-m3')
    groups=defaultdict(list)
    for item in items:
        if item.validation_status=='admitted': groups[item.notion_id].append(item)
    result=[]
    for notion, group in groups.items():
        if len(group)<2: continue
        vectors=embedder.embed([i.content for i in group])
        for a in range(len(group)):
            for b in range(a+1,len(group)):
                similarity=float(vectors[a] @ vectors[b])
                if similarity>=threshold:
                    result.append(dict(notion_id=notion,left=group[a].knowledge_id,right=group[b].knowledge_id,cosine=similarity,decision='needs_review'))
    return result
