"""Offline falsification tests on existing CF3 slots, NOT new labels or LLM runs.
Run with python3 pilot.py. Uses only the standard library.
"""
from pathlib import Path
from itertools import combinations, groupby
from collections import Counter
from statistics import median
import json
import re

root = Path(__file__).resolve().parents[3]
old = root / "experiments/cf3-world/outputs/k3"

def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]

def tokens(s):
    return re.findall(r"[a-z0-9]+", s.lower())

def rouge_l(a, b):
    x, y = tokens(a), tokens(b)
    d = [0]*(len(y)+1)
    for w in x:
        p = d.copy()
        for j,v in enumerate(y,1):
            d[j] = p[j-1]+1 if w == v else max(p[j],d[j-1])
    return 2*d[-1]/(len(x)+len(y))

def slots(row):
    return {e["slot"] for e in row["edits"] if not e["secondary"]}

def summarize(scores):
    return dict(n=len(scores), median=round(median(scores),4),
                ge_080=sum(x>=.8 for x in scores), ge_090=sum(x>=.9 for x in scores))

def diagnose():
    qa = read(root / "tofu/forget10.jsonl")
    ledger = read(old / "ledger.jsonl")
    pairs = read(old / "strict_pairs.jsonl")
    assert len(qa)==len(ledger)==len(set(x["ref"] for x in ledger))
    valid = {x["ref"] for x in ledger if x["status"]=="tier1_valid"}
    assert Counter(r["ref"] for r in pairs)==Counter({i:3 for i in valid})
    partial, orig, touched = [], [], set()
    for row in pairs:
        q = qa[row["ref"]-1]
        assert row["question"]==q["question"] and row["positive"]==q["answer"]
        label = row["counterfactual"]
        orig.append(rouge_l(label,q["answer"]))
        if len(slots(row)) < 2:
            continue
        edit = next(e for e in row["edits"] if not e["secondary"])
        i,j = edit["new_span"]
        assert label[i:j]==edit["new"] and tokens(edit["new"])!=tokens(edit["old"])
        corrupted = label[:i]+edit["old"]+label[j:]
        assert corrupted!=q["answer"]
        partial.append(rouge_l(label,corrupted))
        touched.add(row["ref"])
    yield dict(test="source",n=len(qa),status=Counter(t["status"] for t in ledger),
               original_as_output=summarize(orig), one_primary_reverted=summarize(partial),
               affected_questions=len(touched))
    for world in sorted(set(r["world"] for r in pairs)):
        rs = [r for r in pairs if r["world"]==world]
        atoms = {r["ref"]:{(r["author"],e["slot"],e["new"].casefold())
                           for e in r["edits"] if not e["secondary"]} for r in rs}
        assert len(atoms)==len(valid) and all(atoms.values())
        edges = set()
        subs = []
        for a,b in combinations(sorted(atoms),2):
            if atoms[a] & atoms[b]:
                edges.add((a,b))
                if atoms[a]<=atoms[b] or atoms[b]<=atoms[a]:
                    subs.append([a,b])
        # Enumerate independent sets per author. Edges never cross authors.
        winners=[]
        for _,group in groupby(sorted(rs,key=lambda r:r["author"]),key=lambda r:r["author"]):
            ids=sorted(r["ref"] for r in group)
            winners.extend(next(cs for k in range(len(ids),0,-1) for cs in combinations(ids,k)
                                if not any(p in edges for p in combinations(cs,2))))
        yield dict(test="shared_primary_proxy",world=world,rows=len(rs),shared_edges=len(edges),
                   involved=len({i for e in edges for i in e}),subset_or_equal=subs,
                   max_disjoint=len(winners))
    # A fixed prompt can constrain the same fact that another prompt tries to change.
    assert "civil engineering" in qa[4]["question"] and "civil engineer" in qa[2]["answer"]
    yield dict(test="premise_witness",target_ref=3,locked_by_ref=5,
               question=qa[4]["question"],old_answer=qa[2]["answer"])

if __name__=="__main__":
    for result in diagnose():
        print(json.dumps(result,ensure_ascii=False,sort_keys=True))
