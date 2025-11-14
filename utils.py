# utils.py
import numpy as np

def cosine_similarity(a, b):
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))

def search_embeddings(probe_emb, stored, threshold=0.45, topk=3):
    results = []
    for pid, name, emb in stored:
        sim = cosine_similarity(probe_emb, emb)
        results.append({"person_id": pid, "name": name, "similarity": float(sim)})
    results.sort(key=lambda x: x["similarity"], reverse=True)
    results = [r for r in results if r["similarity"] >= threshold]
    return results[:topk]
