"""CPU reproduction. A single row per matched test condition, grouped by family."""
from evaluate import datasets,require,summarize,sample,details
from fractions import Fraction
from collections import Counter, defaultdict
from random import Random
from statistics import quantiles
from pathlib import Path
import json,sys
from oracle import OPS,_options
def heuristic(q):
    s=q['spec']
    choices=_options(s)
    if q['task']=='ask':
        return "ABCD"[max(range(4),key=lambda i:max(choices[i])-min(choices[i]))]
    mid=s['base']+sum((min(x)+max(x))/2 for x in choices)
    return 'YES' if OPS[s['op']](mid,s['target']) else 'NO'
def metrics(qs,pred,answers):
    tally=Counter()
    for q,v,ref in zip(qs,pred,answers,strict=True):
        if q['task']=='ask':tally['resolution']+=float(Fraction(ref['resolution_probability'][v]))
        tally['right']+=int(v==q['answer'])
        tally[q['task']]+=int(v==q['answer'])
        tally['guess']+=int(q['answer']=='UNKNOWN' and v!='UNKNOWN')
        tally['miss']+=int(q['answer']!='UNKNOWN' and v=='UNKNOWN')
    return tally
def interval(qs,u,v):
    diff=defaultdict(int)
    for a,b in zip(u,v,strict=True):
        for r,x,y in zip(qs,a,b,strict=True):
            diff[r['family']]+=int(x==r['answer'])-int(y==r['answer'])
    require(len(diff)==400,'family count')
    a=[diff[k] for k in sorted(diff)]
    rng=Random(20261213)
    q=quantiles([sum(rng.choices(a,k=400))/72 for _ in range(5000)],n=40,method='inclusive')
    return [round(x,5) for x in [sum(a)/72,q[0],q[-1]]]
def analyze(raw):
    report={}
    for name,qs in datasets().items():
        counts=Counter(q['answer'] for q in qs)
        n=counts['UNKNOWN']
        result={'open':n,'decidable':1600-n}
        answers=[details(q['spec']) for q in qs]
        pred={}
        for arm in ('base','strong','adapter','rule','heuristic'):
            if arm=='rule':draws=[[x['answer'] for x in answers]]*3
            elif arm=='heuristic':draws=[[heuristic(q) for q in qs]]*3
            else:
                scores=raw[arm+'-'+name]
                draws=[sample(scores,s) for s in (42,43,44)]
            pred[arm]=draws
            mm=[metrics(qs,d,answers) for d in draws]
            denominators=dict(right=2400,decide=800,ask=800,update=800,guess=n,miss=1600-n,resolution=800)
            result[arm]={k:round(100*sum(m[k] for m in mm)/3/total,5) for k,total in denominators.items()}
            result[arm]['correct']=[m['right'] for m in mm]
        for arm in ('base','strong'):
            result['vs_'+arm]=interval(qs,pred['adapter'],pred[arm])
        report[name]=result
    return report
if __name__=='__main__':
    print(json.dumps(analyze(json.loads(Path(sys.argv[1]).read_bytes())),indent=2))
