"""Offline model viewer from the native OpenVSP STL, in millimetres."""
from pathlib import Path
import json
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.collections import PolyCollection

out=Path('reports/rev8')
import trimesh as tm

parts = Path("models/rev8/parts")
hinges = json.loads((parts/"hinges.json").read_text())
chunks, labels = [], []
for i, name in enumerate(["airframe","wing","tail_left","tail_right",*hinges]):
    triangles = tm.load_mesh(parts/(name+".stl"), process=False).triangles * 1000
    chunks.append(triangles)
    label = np.full(len(triangles), i+1 if i>=4 else 0)
    if i == 0:
        x,y,z = triangles.mean(axis=1).T
        label[abs(y)>100] = 1
        label[(abs(y)>100)&(x>233)] = 4
    labels.append(label)
mesh = np.concatenate(chunks)
ids = np.concatenate(labels)
classes = np.array([0,1,2,3,4,2,2,3,3])[ids]
colors=['#b4d5ea','#ffbd57','#17dcca','#ff805b','#609ad8']
v=mesh[:,1]-mesh[:,0]
w=mesh[:,2]-mesh[:,0]
normal=np.cross(v,w)
normal/=np.maximum(np.linalg.norm(normal,axis=1)[:,None],1e-9)
rgb=np.array([[int(c[i:i+2],16) for i in (1,3,5)] for c in colors])
fig,axs=plt.subplots(2,2,figsize=(16,10),facecolor='#081727')
for ax,(title,right,up) in zip(axs.flat,[
    ('PLAN   /   2286 mm span   ·   209 mm chord',[0,1,0],[-1,0,0]),
    ('ISOMETRIC   /   Twin 1045 tractors',[.62,.785,0],[.42,-.33,.845]),
    ('FRONT   /   700 mm shaft spacing',[0,-1,0],[0,0,1]),
    ('PROFILE   /   860 mm body',[1,0,0],[0,0,1])]):
    mat=np.array([right,up,np.cross(right,up)])
    pts=mesh@mat.T
    order=np.argsort(pts[:,:,2].mean(axis=1))
    shade=.55+.45*np.abs(normal@np.array([.31,.38,.87]))
    c=(rgb[classes]*shade[:,None]/255).clip(0,1)[order]
    ax.add_collection(PolyCollection(pts[order,:,:2],facecolors=c,edgecolors=c,linewidths=.25))
    ax.autoscale()
    ax.set_aspect('equal')
    ax.axis('off')
    ax.set_title(title,color='white',loc='left',fontsize=13)
    if title.startswith('PLAN'):
        ax.scatter([0,0],[-303,-139],s=60,color=['#ff4f81','#86f795'])
        for side,sign in [(-1,'↻'),(1,'↺')]:
            ax.text(side*350,-96,sign,color='#ffbd57',fontsize=24,ha='center')
    if title.startswith('PROFILE'):
        for pos,h,label,col in [(139,94,'Battery 139*','#86f795'),(303,140,'CG 303','#ff4f81')]:
            ax.annotate(label,(pos,5),(pos,h),color=col,ha='center',arrowprops={'arrowstyle':'->','color':col})
        ax.set_ylim(-120,240)
fig.suptitle('REV 8    /    Twin tractor     •     3S     •     Clark Y +2°',color='white',fontsize=21)
fig.text(.05,.03,'Teal   Ailerons       Coral   Ruddervators       Gold   Propellers       * Estimated battery center at 2.2 kg, mm aft of nose',color='white',fontsize=14)
fig.tight_layout(rect=(.02,.07,.98,.97))
fig.savefig(out/'model.png',dpi=150)
plt.close(fig)

# Orthographic views in each panel's hinge frame, with real midspan sections.
fig, axes = plt.subplots(2, 2, figsize=(14, 6), facecolor='#081727')
for row, (panel, base, tilt) in enumerate([('aileron_right', 'wing', 2), ('ruddervator_right', 'tail_right', 0)]):
    h = hinges[panel]
    axis = np.array(h['axis'])
    aft = np.array([np.cos(np.radians(tilt)), 0, -np.sin(np.radians(tilt))])
    up = np.cross(aft, axis)
    up /= np.linalg.norm(up)
    basis = np.column_stack((np.cross(axis, up), axis, up))
    plan, section = axes[row]
    for ax in (plan, section):
        ax.set_aspect('equal')
        ax.axis('off')
    for name in (base, panel):
        solid = tm.load_mesh(parts/(name+'.stl')).apply_scale(1000)
        solid.vertices = (solid.vertices-h['origin_mm']) @ basis
        if name == base:
            pts = solid.triangles[:, :, [1,0]] * [1,-1]
            plan.add_collection(PolyCollection(pts, facecolor=colors[0], edgecolor=colors[0], linewidth=.15))
        lines = tm.intersections.mesh_plane(solid, [0,1,0], [0,h['span_mm']/2,0])[:,:,[0,2]]
        for angle in ([0] if name == base else [-h['limit_deg'],0,h['limit_deg']]):
            c,s = np.cos(np.radians(angle)),np.sin(np.radians(angle))
            curves = lines @ np.array([[c,-s],[s,c]])
            section.plot(*curves.transpose(2,1,0),color=colors[0 if name==base else row+2],
                         lw=1.5,alpha=.5 if name==panel and angle==0 else 1)
    plan.set_xlim(-23,235)
    plan.set_ylim(-62,35)
    section.set_xlim(-19,59)
    section.set_ylim(-25,25)
    section.scatter(0,0,s=10,color='white')
    plan.set_title(panel.replace('_right','').title()+'   /   Panel removed',color='white',loc='left')
    section.set_title(f"Midspan section   /   ±{h['limit_deg']}°   /   hinge at white dot",color='white',loc='left')
fig.tight_layout(pad=2)
fig.savefig(out/'cutouts.png',dpi=160)
plt.close(fig)
html=Path('scripts/rev8_view.html').read_text(encoding='utf8')
(out/'model.html').write_text(html.replace('HINGE_DATA',json.dumps(list(hinges.values()))).replace('MESH_DATA',json.dumps(np.column_stack([mesh.reshape(-1,9).round(3),ids]).tolist(),separators=(',',':'))),encoding='utf8')
