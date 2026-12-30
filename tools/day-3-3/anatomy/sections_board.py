"""Model-only true triangle cross-sections, no reference or registration inputs."""
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from pathlib import Path
w=Path(__file__).parent;a=np.load(w/'native-structure.npz');A=np.load(w/'cranial-pilot.npz');B=np.load(w/'lower-pilot.npz');data=[('I baseline',a,'#9b9ba0'),('A crown',A,'#325d9d'),('AB crown + lower',B,'#b86132')]
def section(v,f,axis,z):
 T=v[f];d=T[:,:,axis]-z;out=[]
 for i in np.flatnonzero((d.min(1)<=0)&(d.max(1)>=0)):
  q=[]
  for j,k in ((0,1),(1,2),(2,0)):
   x,y=d[i,j],d[i,k]
   if abs(x)<1e-9:q.append(T[i,j])
   elif x*y<0:q.append(T[i,j]+x/(x-y)*(T[i,k]-T[i,j]))
  if len(q)>=2:out.append([q[0],q[-1]])
 return np.array(out).reshape(-1,2,3)
fig,axs=plt.subplots(2,3,figsize=(14,9),layout='constrained')
cuts=[(0,0,'Mid-sagittal, X=0',(1,2),(-85,125),(-112,125)),(0,45,'Sagittal, X=+45',(1,2),(-85,125),(-112,125)),(1,0,'Coronal, Y=0',(0,2),(-90,90),(-112,125)),(1,30,'Coronal, Y=+30',(0,2),(-90,90),(-112,125)),(2,80,'Upper transverse, Z=+80',(0,1),(-95,95),(125,-85)),(2,-70,'Lower transverse, Z=−70',(0,1),(-95,95),(125,-85))]
for ax,(axis,z,title,axes,xlim,ylim) in zip(axs.ravel(),cuts):
 for label,d,col in data:
  for n in ('face','support'):
   q=section(d[n]*1e3,a[n+'_tri'],axis,z)
   if len(q):ax.add_collection(LineCollection(q[:,:,list(axes)],colors=col,lw=2.2 if label.startswith('AB') else 1.65,alpha=.95))
 ax.set_title(title);ax.set_aspect('equal');ax.set_xlim(*xlim);ax.set_ylim(*ylim);ax.grid(alpha=.15);ax.set_xlabel('Model mm');ax.set_ylabel('Model mm')
fig.legend([Line2D([0],[0],color=c,lw=3) for _,_,c in data],[t for t,_,_ in data],loc='outside lower center',ncol=3,frameon=False)
fig.suptitle('D33 cranial and lower-oval mass — native synthetic sections',fontweight='bold',fontsize=15)
fig.savefig(w/'D33-native-sections.png',dpi=150)
