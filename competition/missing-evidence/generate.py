"""Regenerate all training bytes in a fresh output directory, independently of evaluation."""
from pathlib import Path
import argparse,json,hashlib
from backend import sample,load_base,label_scores
from data_builder import rows
from oracle import details
from evaluate import require
def main():
    p=argparse.ArgumentParser()
    p.add_argument('destination',type=Path)
    p.add_argument('--recorded',type=Path,help='directory with the two training-score files for offline replay')
    a=p.parse_args()
    groups=list(rows('rl',4096))
    if not a.recorded:model,tokenizer=load_base()
    buf=bytearray()
    for first,end in [(0,1024),(1024,24576)]:
        part=groups[first:end]
        if a.recorded:scores=[json.loads(r) for r in (a.recorded/f'train-{first}.jsonl').read_bytes().splitlines()]
        else:scores=label_scores(model,tokenizer,[{k:r[k] for k in ('id','task','prompt')} for r in part])
        require(len(scores)==len(part),'score length')
        draws=sample(scores,1729+first,4,1.)
        for i,q in enumerate(part):
            gold=details(q["spec"])['answer']
            chosen=draws[4*i:4*i+4]
            record=dict(prompt=[dict(content=q["prompt"],role="user")],completions=[[dict(content=x,role="assistant")] for x in chosen],rewards=[float(x==gold) for x in chosen])
            buf.extend((json.dumps(record,ensure_ascii=False)+'\n').encode())
    a.destination.mkdir()
    (a.destination/'M8.jsonl').write_bytes(buf)
    digest=hashlib.sha256(buf).hexdigest()
    print('Generated',len(groups),'groups',digest)
    expected=json.loads(Path(__file__).with_name('inputs.json').read_bytes())['dataset']['files']['M8.jsonl']
    if a.recorded:require(digest==expected,'training sample mismatch')
    elif digest!=expected:print('Newly sampled GPU probabilities differ. Use the supplied training file for exact replay.')
if __name__=='__main__':main()
