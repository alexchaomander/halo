"""Exhaustive overlap check on displayed evidence, ignoring threshold, labels and headings."""
from evaluate import datasets,require
from data_builder import rows
from collections import Counter
def signature(q):
    s=q['spec']
    return tuple([s['base']]+[tuple(x) for x in s['choices']])
def omit(s,i):
    return (i,s[:i]+s[i+1:])
def go():
    fit=list(rows('rl',4096))
    train=set(signature(q) for q in fit)
    shown=set(q['prompt'] for q in fit)
    near=set(omit(s,i) for s in train for i in range(5))
    total=datasets()
    for name,qs in total.items():
        test=set(signature(q) for q in qs)
        collisions=sum(any(omit(s,i) in near for i in range(5)) for s in test)
        print(name,len(test),"exact prompts",sum(q['prompt'] in shown for q in qs),"same values",len(test&train),"at most one changed component",collisions)
        require(not test&train,'numeric collision')
if __name__=='__main__':go()
