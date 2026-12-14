"""Identical evaluator for the base model and an uploaded adapter."""
from native import BASE,options,backbone,write
from eval_route import evaluate,attach
from layout import requests,expand,stats
import torch,json
def score(t,m,c,rows,a,seed):
 result=evaluate(t,m,c,expand(rows),a.device,a.bs,seed)
 result.update(stats(result,rows))
 return result
if __name__=='__main__':
 p=options()
 p.add_argument('--model',required=True);p.add_argument('--seed',type=int,required=True)
 a=p.parse_args();torch.manual_seed(a.seed)
 t,m,c=backbone(a.base,a.device)
 if a.model!=BASE:m=attach(m,a.model,'candidate')
 rows=requests(a.data)
 z=score(t,m,c,rows,a,a.seed)
 write(a.out,json.dumps(z).encode())
 print('all six correct (%)',z['all_six']*100/len(rows),'mean accuracy (%)',z['correct']*100/z['count'])
