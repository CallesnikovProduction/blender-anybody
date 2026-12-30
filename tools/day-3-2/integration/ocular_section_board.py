"""Clean model-only linework from an exact local section JSON.
No source media; use identical position/scale for all compared sections.
"""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
p=argparse.ArgumentParser(description=__doc__);p.add_argument('section',type=Path);p.add_argument('out',type=Path);p.add_argument('--old',default='16');p.add_argument('--new',default='18');a=p.parse_args()
d=json.loads(a.section.read_text())['takes'];assert not a.out.exists()
roles={'Scleral volume':('#a9b0ba','Склера'),'Corneal shell':('#55d5eb','Роговица'),'Iris diaphragm':('#f1a858','Радужка'),'Pupil baffle':('#8bb2ff','Глубина зрачка'),'FaceFit and folded lid margins':('#cf8495','Кожа / веки')}
fig,axes=plt.subplots(2,1,figsize=(10.2,10.8),dpi=110,facecolor='#202327')
for ax,side in zip(axes,'RL'):
 ax.set_facecolor('#292d32');ax.set_aspect('equal');ax.set_xlim(-12,12);ax.set_ylim(8,-4);ax.grid(alpha=.15,color='#a5aab0')
 ax.set_title('Правый глаз' if side=='R' else 'Левый глаз',color='#e7e6e2',fontsize=14,loc='left',fontweight='bold')
 ax.tick_params(colors='#b7b8c0',labelsize=10);ax.set_xlabel('Поперечное направление · мм модели',color='#d0d0d5',fontsize=10);ax.set_ylabel('Глубина · мм модели',color='#d0d0d5',fontsize=10)
 for name,(col,label) in roles.items():
  x=d[a.old][side]['sections'][name];y=d[a.new][side]['sections'][name]
  ax.add_collection(LineCollection(x,colors=['#737985'],linewidths=1.7,linestyles='dashed',alpha=.9))
  ax.add_collection(LineCollection(y,colors=[col],linewidths=2.2,alpha=.96))
 ax.axhline(0,color='#9e9eaa',alpha=.22,linewidth=.7)
 ax.axvline(0,color='#9e9eaa',alpha=.22,linewidth=.7)
 handles=[Line2D([0],[0],color='#737985',ls='--',lw=2,label='До')]+[Line2D([0],[0],color=c,lw=2,label=l) for c,l in roles.values()]
 for sp in ax.spines.values():sp.set_color('#53565e')
fig.suptitle('Передний отдел глаза\nНативные горизонтальные сечения',color='#f3eee9',fontsize=23,fontweight='bold',y=.972)
fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.058),ncol=3,frameon=False,labelcolor='#e4e4e4',fontsize=11)
fig.text(.5,.028,'Геометрические сечения · мм модели · не трассировка света.',ha='center',color='#aeb3bb',fontsize=11)
fig.subplots_adjust(top=.875,bottom=.20,hspace=.38,left=.10,right=.965)
fig.savefig(a.out,facecolor=fig.get_facecolor(),dpi=110);plt.close(fig)
