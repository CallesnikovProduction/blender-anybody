"""Model dimensions only, for the DAY-2-2 mesh contract; no photo or video input required.

blender -b --disable-autoexec INPUT --python dimensions.py -- OUTPUT.csv
"""
import bpy,csv,math,sys
from pathlib import Path
out=Path(sys.argv[sys.argv.index('--')+1])
scene_names={s.name.split(' | ',1)[0]:s for s in bpy.data.scenes}
measure=[]

def get_shift(p,q,axis=None):
    drift=q-p
    return (abs(drift[axis]) if axis is not None else drift.length)*1000

def eval_obj(o):
    x=o.evaluated_get(bpy.context.evaluated_depsgraph_get());m=x.to_mesh()
    try:
        vs=[x.matrix_world@v.co for v in m.vertices]
    finally:x.to_mesh_clear()
    return vs

parts={'01':('B','ChippaFaceFit','D22 | D22B_IntegratedCervicalSupport'),
       '06':('C','EXP C | Face','EXP C | Cervical support and linked cheek rim')}
if '07' in scene_names:
    s=scene_names['07'];f=[o.name for o in s.objects if o.name.startswith('EXP D | Face')];n=[o.name for o in s.objects if o.name.startswith('EXP D | Support')]
    if len(f)==len(n)==1:parts['07']=('D',f[0],n[0])

measures=[
 ('Ширина скул, прокси',93,323,0),('Ширина нижней челюсти, прокси',172,397,0),
 ('Высота от условного верха лба до подбородка',10,152,2),
 ('Высота от переносицы до основания носа',168,2,2),('Высота от основания носа до подбородка',2,152,2),
 ('Медиальные уголки век, ось X',133,362,0),('Внешние уголки век, ось X',33,263,0),
 ('Вынос кончика носа от переносицы, ось Y',168,4,1),('Вынос верхней губы от переносицы, ось Y',168,0,1),
 ('Разность глубины подбородка и переносицы, ось Y',168,152,1)]
for scene_name,(key,f,n) in parts.items():
    sc=scene_names[scene_name];bpy.context.window.scene=sc;bpy.context.view_layer.update()
    face,neck=[eval_obj(sc.objects[alias]) for alias in (f,n)]
    for title,i,j,axis in measures:
        measure.append((key,title,f'FaceFit {i} ↔ {j}; проекция оси {"XYZ"[axis]}','номинальные мм модели',round(get_shift(face[i],face[j],axis),5),'положение людей/масштаб не измерены'))
    for axis,t in enumerate(('ширина','глубина','высота')):
        measure.append((key,f'Габарит лицевой оболочки — {t}',f'min–max {"XYZ"[axis]} по {len(face)} вершинам', 'номинальные мм модели',
            round((max(a[axis] for a in face)-min(a[axis] for a in face))*1000,5),'только лицевая оболочка, не размер головы человека'))
    # A model-only plane avoids conflating the integrated shoulders with head surface.
    head=face+[v for v in neck if v.z>=-.08]
    for axis,t in enumerate(('ширина','глубина','высота')):
        measure.append((key,f'Условная область головы (опора выше Z=−80 мм) — {t}',f'min–max {"XYZ"[axis]}: лицо + подмножество опоры','номинальные мм модели',
            round((max(a[axis] for a in head)-min(a[axis] for a in head))*1000,5),'зависит от выбора плоскости; затылок/высота без индивидуального подтверждения'))
with out.open('w',encoding='utf-8-sig',newline='') as h:
    writer=csv.writer(h);writer.writerow(('Вариант','Величина','Две опоры / сечение','Единицы','Значение','Ограничение'));writer.writerows(measure)
