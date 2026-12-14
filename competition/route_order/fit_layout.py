"""Use exactly the initial Halo trainer and fit settings for all conditions."""
from train import run,table
from layout import training,ARMS
from pathlib import Path
import argparse,json
p=argparse.ArgumentParser()
p.add_argument('--data',required=True)
p.add_argument('--cache',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
p.add_argument('--seed',type=int,required=True)
p.add_argument('--recipe',type=Path,required=True)
p.add_argument('--device',default='cuda')
p.add_argument('--all',action='store_true')
a=p.parse_args()
cfg=json.loads(a.recipe.read_bytes())
for fixed in ([False,True] if a.all else [False]):
 rows=training(a.data,fixed)
 d=table(a.cache/('fixed' if fixed else 'shuffle'),rows,'train',a.device)
 for arm in (['fixed'] if fixed else ARMS[:-1] if a.all else ['robust']):
  run(a,rows,d,None,a.seed,cfg['lr'],cfg['epochs'],'robust' if fixed else arm,a.out/arm)
