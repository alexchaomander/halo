"""Score the original test, an untouched continuation, and a paired wording change."""
import argparse
from collections import Counter
from pathlib import Path
from hashlib import sha256
import time
import json
from backend import load_base, label_scores, sample
from data_builder import rows, NAMES
from oracle import details, labels

def require(ok, text):
    if not ok:
        raise ValueError(text)

def rewrite(q):
    s=q['spec']
    relation={'gt':'exceed','ge':'reach or exceed','lt':'fall below','le':'stay at or below'}[s['op']]
    heading=f"Start with {s['base']}. Add one number from each of four lists. All combinations are allowed."
    block='\n'.join(f"{k} = "+', '.join(map(str,x)) for k,x in reversed(list(zip(NAMES,s['choices'],strict=True))))
    if s['task']=='update':
        block+="\nWe now know that list {} contributes {}. Ignore its other choices.".format(*s['observed'])
    question=f"Will the sum {relation} {s['target']}?"
    if s['task']=='ask':
        end="Every number in its own list is equally likely, independently across lists. You can see one list's actual contribution. Which list maximizes the chance of settling the question conclusively either way? Reply with A, B, C or D alone."
    else:
        end="Reply YES if it must, NO if it cannot, and UNKNOWN if it can go either way. Give only that word."
    return '\n'.join([heading,block,question,end])

def datasets():
    whole=list(rows('eval',800))
    original,new=whole[:2400],whole[2400:]
    for qs in (original,new):
        require(len({q['id'] for q in qs})==2400 and len({q['family'] for q in qs})==400,"bad split")
        require(all(details(q['spec'])['answer']==q['answer'] for q in qs),"oracle failure")
    return {'original':original,'continuation':new,'reworded':[dict(q,prompt=rewrite(q)) for q in new]}

def summarize(qs,scores):
    require(len(qs)==len(scores)==2400,"length")
    stats=[]
    for seed in (42,43,44):
        counts=Counter()
        for q,y in zip(qs,sample(scores,seed),strict=True):
            require(y in labels(q['task']),"label")
            correct=y==q['answer']
            counts['correct']+=int(correct)
            counts[q['task']]+=int(correct)
            counts['guesses']+=int(q['answer']=='UNKNOWN' and y!='UNKNOWN')
            counts['missed']+=int(q['answer']!='UNKNOWN' and y=='UNKNOWN')
        stats.append(dict(seed=seed,**counts))
    return {'seeds':stats,'accuracy_pct':sum(x['correct'] for x in stats)/72}

def run(arm,path,full=False):
    from peft import PeftModel
    t=time.monotonic()
    parts=datasets()
    model,tok=load_base()
    out={};raw={}
    for name in ['base','strong','adapter']:
        if name=='strong' and (arm!='both' or not full): continue
        if name not in (arm,'strong') and arm!='both': continue
        if name=='adapter':
            model=PeftModel.from_pretrained(model,str(path),is_trainable=False).eval()
        for split,qs in parts.items():
            if not full and split!='continuation': continue
            inputs=[{k:q[k] for k in ['prompt','task','id']} for q in qs]
            scores=label_scores(model,tok,inputs,strong=(name=='strong'))
            key=name+'-'+split
            out[key]=summarize(qs,scores)
            raw[key]=scores
            print(key,out[key],flush=True)
    out['elapsed_s']=time.monotonic()-t
    return out,raw

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('arm',choices=['base','adapter','both'])
    ap.add_argument('--adapter',type=Path,default=Path('/tmp/missing-evidence/adapter'))
    ap.add_argument('--full',action='store_true')
    a=ap.parse_args()
    print(json.dumps(run(a.arm,a.adapter,a.full)[0],indent=2))
