"""Independent frozen projected rim assessment; input observations supplied externally."""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
def project(P,k):
 R=np.asarray(k['R'],float);t=np.asarray(k['t'],float);f=float(k['f']);c=np.asarray(k['c'],float);W,H=k['size'];assert np.allclose(R@R.T,np.eye(3),atol=1e-5) and np.linalg.det(R)>.9999 and f>0
 q=P@R.T+t
 if np.min(q[:,2])<=0:raise ValueError('nonpositive depth')
 uv=q[:,:2]/q[:,2,None]*f+c
 if k.get('mirror',False):uv[:,0]=W-1-uv[:,0]
 return uv
def basis(ab):
 a,b=np.asarray(ab,float);w=np.linalg.norm(b-a)
 if w<=1e-8:raise ValueError('degenerate chord')
 e=(b-a)/w;return a,e,np.array([-e[1],e[0]]),w
def local(v,ab):
 a,e,n,w=basis(ab);v=np.asarray(v,float)-a;return np.stack((v@e/w,v@n),axis=-1),w
def section(poly,x):
 y=[]
 for a,b in zip(poly,np.roll(poly,-1,axis=0)):
  if min(a[0],b[0])<=x<max(a[0],b[0]):y.append(a[1]+(b[1]-a[1])*(x-a[0])/(b[0]-a[0]))
 if not y:return None
 return min(y),max(y)
def stats(v):
 z=np.asarray([x for x in v if x is not None],float)
 return None if not len(z) else dict(n=len(z),minimum=float(z.min()),median=float(np.median(z)),maximum=float(z.max()))
def geometry(z,s,k):
 P=np.asarray(z[s['points_key']],float);ids=np.asarray(s['ring'],int);can=np.asarray(s['canthi'],int)
 return local(project(P[ids],k),project(P[can],k))
def score(A,B,c):
 results=[];group={}
 for o in c['observations']:
  if o.get('context_only',False):results.append({'id':o['id'],'context_only':True});continue
  srcu,sw=local(o['upper'],o['canthi']);srcl,_=local(o['lower'],o['canthi']);sig=float(o['sigma_section']);jw=float(o['sigma_join'])
  rows=[]
  for h in o['cases']:
   pa,wa=geometry(A,h['baseline'],h['camera']);pb,wb=geometry(B,h['candidate'],h['camera'])
   rows.append({'case':h['id'],'trait':'chord','observed':sw,'before':wa,'after':wb,'sigma':jw})
   for nm,arr,ix in [('upper',srcu,0),('lower',srcl,1)]:
    for i,(x,y) in enumerate(arr):
     if not 0<x<1:continue
     aa=section(pa,x);bb=section(pb,x)
     rows.append({'case':h['id'],'trait':nm+str(i),'observed':float(y),'before':None if aa is None else aa[ix],'after':None if bb is None else bb[ix],'sigma':sig})
  for r in rows:
   a,b,t,s=r['before'],r['after'],r['observed'],r['sigma'];r['lost']=a is not None and b is None;r['gained']=a is None and b is not None
   r['signed_before']=None if a is None else a-t;r['signed_after']=None if b is None else b-t
   r['gain']=None if a is None or b is None else abs(a-t)-abs(b-t);r['deadzone_gain']=None if a is None or b is None else max(0,abs(a-t)-s)-max(0,abs(b-t)-s)
  traits={}
  for n in sorted({x['trait'] for x in rows}):
   rr=[x for x in rows if x['trait']==n];traits[n]={k:stats([x[k] for x in rr]) for k in ('signed_before','signed_after','gain','deadzone_gain')};traits[n]['lost']=sum(x['lost'] for x in rr);traits[n]['gained']=sum(x['gained'] for x in rr)
  results.append({'id':o['id'],'linked_group':o['linked_group'],'traits':traits,'rows':rows});group.setdefault(o['linked_group'],[]).append(o['id'])
 return {'observations':results,'linked_groups':group,'interpretation':'Per-source signed projected wet-rim/chord evidence only; camera hypotheses and temporal neighbors are not independent. No refit, identity score or physiological iris inference.'}
def main():
 p=argparse.ArgumentParser();[p.add_argument('--'+k,required=True,type=Path) for k in ('baseline','candidate','config','out')];a=p.parse_args();A=np.load(a.baseline,allow_pickle=False);B=np.load(a.candidate,allow_pickle=False);c=json.loads(a.config.read_text());d=score(A,B,c);d['inputs_sha256']={k:hashlib.sha256(getattr(a,k).read_bytes()).hexdigest() for k in ('baseline','candidate','config')};a.out.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
