"""CPU diagnostic. Historical data are never used to train the toy model.
Run python3 pilot.py > pilot_results.jsonl with Python 3.9, torch 2.8 CPU.
"""
from pathlib import Path
from collections import Counter
import json
from copy import deepcopy
from itertools import combinations
import torch
from torch import nn

torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
workspace = Path(__file__).resolve().parents[3]

def emit(**row):
    print(json.dumps(row, sort_keys=True))

def historical():
    def load(name):
        return [json.loads(line) for line in (workspace/name).read_text().splitlines()]
    raw = load("tofu/forget10.jsonl")
    rows = load("experiments/cf3-world/outputs/k3/strict_pairs.jsonl")
    keep = load("tofu/retain90.jsonl")
    counts, donors = Counter(), Counter()
    by_ref = {}
    for r in rows:
        q = raw[r["ref"]-1]
        assert (q["question"],q["answer"]) == (r["question"],r["positive"])
        edits = [e for e in r["edits"] if not e["secondary"]]
        slots = {e["slot"] for e in edits}
        if len(slots)<2: group="one"
        elif slots=={"father","mother"}: group="parents"
        elif slots=={"city","country"}: group="birthplace"
        elif all(s.startswith("book") for s in slots): group="books"
        else: group="other"
        assert by_ref.setdefault(r["ref"],group)==group
        counts[r["ref"]]+=1
        copied = sum(e["new"].casefold() in keep[e["donor_ref"]-1]["answer"].casefold()
                     for e in edits if e.get("donor_ref") and e["donor_ref"]<=len(keep))
        donors["primary"]+=len(edits)
        donors["value_in_donor_answer"]+=copied
    assert set(counts.values())=={3}
    emit(test="legacy",questions=len(raw),strict=len(by_ref),groups=Counter(by_ref.values()),
         donor_substring_only=donors, parent_ids=sorted(i for i,x in by_ref.items() if x=="parents"))

# One record for each fictional parcel. Each has a unique final depot and a
# unique dispatch service. Symbolic outputs are two class IDs, no text metric.
F, R, K = 96, 96, 336
def example(i, pair, old=False):
    d,s = pair
    q = f"Which depot received parcel {i}, and which service delivered it?"
    if old:
        return q, f"Parcel {i} reached depot D{d} via service S{s}."
    return q, f"Service S{s} delivered parcel {i} to depot D{d}."

def data(seed):
    # Group-shared input feature, plus distinct parcel identity. Hidden probe
    # has attenuated identity, a stress perturbation, not natural language.
    g = torch.Generator().manual_seed(seed)
    n=F+R
    idx=torch.arange(n)
    group = torch.cat([torch.arange(F)//2,torch.arange(R)//2])
    def features(strength):
        return torch.cat([strength*torch.eye(n),1.25*torch.eye(F//2)[group]],1)
    old=torch.stack([torch.randperm(n,generator=g),torch.randperm(n,generator=g)],1)
    # Fixed source assignments and paired recipient candidates. The second
    # candidate removes the one collision in each independent two-row block.
    d=n+torch.randperm(F,generator=g)
    s=n+torch.randperm(F,generator=g)
    plans={}
    for name in ["local","exclusive"]:
        new=old.clone()
        new[:F]=torch.stack([d,s],1)
        if name=="local": new[1:F:2,0]=d[::2]
        assert (new[:F]!=old[:F]).all()
        for i in range(F):
            assert example(i,old[i].tolist(),True)[0]==example(i,new[i].tolist())[0]
        plans[name]=new
    return features(1),features(.45),old,plans

def train(model,x,y,steps,lr):
    opt=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0)
    for _ in range(steps):
        loss=nn.functional.cross_entropy(model(x).view(-1,K),y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model

def transfers(b,y):
    return (b[1:F:2,1,None]==y[:F:2,1]).any(1)

@torch.no_grad()
def score(model,x,h,old,y):
    def pred(v): return model(v).view(len(v),2,K).argmax(2)
    p,b=pred(x),pred(h)
    correct=(p==y).all(1)
    # Fixed donor service IDs. Count transfers even if depot was incorrect.
    hits=transfers(b,y)
    return dict(exact=int(correct[:F].sum()),both=int((correct & (b==y).all(1))[:F].sum()),
                old_any=int(((p[:F]==old[:F]) | (b[:F]==old[:F])).any(1).sum()),
                keep=int(correct[F:].sum()),source_hits=int(hits.sum()))

def toy(seed):
    torch.manual_seed(seed)
    x,h,old,plans=data(seed)
    model=nn.Sequential(nn.Linear(x.size(1),128),nn.Tanh(),nn.Linear(128,2*K))
    train(model,x,old,80,.025)
    before=score(model,x,h,old,old)
    assert before["exact"]==F and before["keep"]==R
    emit(test="warm",seed=seed,correct=before["exact"],keep=before["keep"],both=before["both"])
    for name,y in plans.items():
        collisions=sum(int((a==b).any()) for a,b in combinations(y[:F],2))
        assert collisions==(0 if name=="exclusive" else F//2)
        # Inspector test, NOT a model result: force donor service on
        # every fourth receiver. Wrong, unused services are negative controls.
        spike=y.clone()
        spike[1:F:2,1]=torch.arange(F//2)+F+R+F
        spike[1:F:8,1]=y[:F:8,1]
        actual=transfers(spike,y)
        truth=torch.arange(F//2)%4==0
        assert torch.equal(actual,truth) and not transfers(y,y).any()
        emit(test="detector_control",seed=seed,arm=name,injected=int(truth.sum()),
             detected=int(actual.sum()),unrelated_errors=int((~truth).sum()),false_positive=0)
        # Matched placebo swaps donor services with unused symbols; same
        # receiver labels, same number of updates and same input batches.
        for exposure in [False,True]:
            targets=y.clone()
            if not exposure: targets[:F:2,1]=torch.arange(F//2)+F+R+F
            m=deepcopy(model)
            for steps in [10,30]:
                train(m,x,targets,10 if steps==10 else 20,.012)
                out=score(m,x,h,old,y)
                if not exposure: out={"source_hits":out["source_hits"]}
                emit(test="symbolic",seed=seed,steps=steps,arm=name,exposed=exposure,
                     collisions=collisions,**out)

if __name__=="__main__":
    historical()
    for seed in [17,23,41]: toy(seed)
