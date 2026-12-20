"""Finding Missing People — face-embedding matching demo.

Honest scope: this is a *matching engine* demo using synthetic embedding
vectors. A production system would plug in a real face-recognition model
(e.g. ArcFace/FaceNet via TensorFlow) to produce embeddings from photos,
plus consent, privacy review and human verification before any action.
No accuracy figure is claimed here; `evaluate()` measures performance on
the synthetic set only, so you can see precision/recall trade-offs.
"""
from __future__ import annotations
import math, random
from dataclasses import dataclass, field

def normalize(v):
    n = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x/n for x in v]

def cosine(a, b):
    if len(a) != len(b): raise ValueError("embedding size mismatch")
    return sum(x*y for x, y in zip(normalize(a), normalize(b)))

@dataclass
class Person:
    person_id: str; name: str; embedding: list; last_seen: str = ""; notes: str = ""

@dataclass
class Registry:
    people: list = field(default_factory=list)
    def enroll(self, person): self.people.append(person); return person
    def search(self, query_embedding, threshold=0.55, top_k=5):
        scored = sorted(((cosine(query_embedding, p.embedding), p) for p in self.people),
                        key=lambda t: t[0], reverse=True)
        return [{"person_id": p.person_id, "name": p.name, "score": round(s, 4),
                 "match": s >= threshold, "last_seen": p.last_seen}
                for s, p in scored[:top_k]]

def synthetic_dataset(n_people=40, dim=64, seed=7, noise=0.13):
    """Deterministic synthetic identities + noisy probe embeddings."""
    rng = random.Random(seed); registry = Registry(); probes = []
    for i in range(n_people):
        base = normalize([rng.gauss(0, 1) for _ in range(dim)])
        registry.enroll(Person(f"P{i:03d}", f"Synthetic Person {i}", base, last_seen="Demo location"))
        probe = normalize([x + rng.gauss(0, noise) for x in base])
        probes.append((f"P{i:03d}", probe))
    # impostor probes: identities not in the registry
    for j in range(n_people // 2):
        probes.append((None, normalize([rng.gauss(0, 1) for _ in range(dim)])))
    return registry, probes

def evaluate(threshold=0.55, **kw):
    registry, probes = synthetic_dataset(**kw)
    tp = fp = fn = tn = 0
    for true_id, probe in probes:
        top = registry.search(probe, threshold=threshold, top_k=1)[0]
        predicted = top["person_id"] if top["match"] else None
        if true_id and predicted == true_id: tp += 1
        elif true_id and predicted is None: fn += 1
        elif true_id and predicted != true_id: fp += 1; fn += 1
        elif not true_id and predicted: fp += 1
        else: tn += 1
    total = tp + fp + fn + tn
    return {"threshold": threshold, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "accuracy_synthetic": round((tp+tn)/total, 4) if total else 0,
            "precision": round(tp/(tp+fp), 4) if tp+fp else 0,
            "recall": round(tp/(tp+fn), 4) if tp+fn else 0,
            "note": "Synthetic embeddings only — not a real-world accuracy claim."}

if __name__ == "__main__":
    for t in (0.35, 0.45, 0.55, 0.65):
        print(evaluate(t))
