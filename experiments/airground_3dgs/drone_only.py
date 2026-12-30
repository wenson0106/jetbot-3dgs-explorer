"""High-only drone baseline, equal count and original render/training settings."""
from pathlib import Path
import sys,json,math,os
import bpy,numpy as np
from mathutils import Vector
src=Path(__file__).resolve().parent
# On locally running validation, use same source bundle; Colab uses existing uploaded bundle.
hqsrc=src
sys.path.insert(0,str(hqsrc))
import airground_test as ag
import build_and_render as orig
from scene_layout import ROOM_W,ROOM_D,OBSTACLES
bvh,obj_names=ag.build()
plan=json.loads((hqsrc/'mixed_full.json').read_text())
fixed=[dict(x) for x in plan['train_stations'] if x['platform']=='drone']
val=plan['val_stations']
assert len(fixed)==24 and len(val)==24
# Retain the aerial stations from the mixed arm, then fill new high positions by greedy farthest point sampling.
# Candidate grid is the simulated apartment interior at the same height (2.1 m).
def eligible(x,y):
    # Reject solid volumes at camera/body heights and leave clearance from mesh surfaces.
    for x0,y0,x1,y1,z0,z1,name,category in OBSTACLES:
        if x0<=x<=x1 and y0<=y<=y1 and z0<=2.3 and z1>=2.1: return None
    d=[bvh.find_nearest(Vector((x,y,z)))[3] for z in (2.1,2.3)]
    if any(v is None or v<.24 for v in d): return None
    # Prevent near-coincident validation XYs and redundant candidates.
    if any(math.hypot(x-v['x'],y-v['y'])<.18 for v in val if v['platform']=='drone'): return None
    if any(math.hypot(x-v['x'],y-v['y'])<.05 for v in fixed): return None
    return min(d)
cand=[]
for x in np.arange(.30,ROOM_W-.29,.20):
    for y in np.arange(.30,ROOM_D-.29,.20):
        x,y=round(float(x),3),round(float(y),3)
        clear=eligible(x,y)
        if clear is not None:
            cand.append(dict(id=f'drone_extra_{len(cand):04d}',x=x,y=y,z=2.1,yaw=0.,tier='aerial',platform='drone',minimum_surface_clearance_m=float(clear)))
assert len(cand)>=84
p=np.array([[s['x'],s['y']] for s in cand])
anchors=np.array([[s['x'],s['y']] for s in fixed])
d=np.linalg.norm(p[:,None]-anchors[None,:],axis=2).min(axis=1)
extra=[]
for i in range(84):
    idx=int(np.argmax(d))
    assert d[idx]>.05
    extra.append(cand[idx])
    d=np.minimum(d,np.linalg.norm(p-p[idx],axis=1)); d[idx]=-1
train=fixed+extra
print('Drone-only stations:',len(train),'reused:',len(fixed),'new:',len(extra),'candidates:',len(cand),'minimum camera/body clearance:',min(s['minimum_surface_clearance_m'] for s in train),flush=True)
# Same held-out cameras and actual RGB files as both HQ models.
root=Path(os.environ.get('AIRGROUND_OUTPUT', str(src.parents[1]/'data'/'airground_hq'))).resolve()
output=root/'drone_only'
if '--plan-only' in sys.argv:
    output=root/'drone_plan'
output.mkdir(parents=True,exist_ok=True)
(output/'coverage_path.json').write_text(json.dumps(dict(train_stations=train,val_stations=val),indent=2))
refs=ag.refs_from_views(bvh,obj_names,val)
mask=ag.vis(bvh,refs,train)
vis=ag.report(refs,mask)
(output/'visibility.json').write_text(json.dumps(vis,indent=2))
print('Sampled visibility:',vis,flush=True)
if '--plan-only' in sys.argv: sys.exit(0)
union=root/'union/dataset'
imgdir=output/'dataset/images'; imgdir.mkdir(parents=True,exist_ok=True)
expected={s['id'] for s in fixed+val}
cameras=json.loads((union/'cameras.json').read_text())
for c in cameras:
    if c['station_id'] in expected:
        dst=imgdir/c['name']
        if not dst.exists(): dst.hardlink_to(union/'images'/c['name'])
assert len([p for p in imgdir.glob('*.png') if p.name.startswith(tuple(s['id']+'_' for s in fixed+val))])==288
old=orig.set_cycles_optix
def gpu(samples=24,bounces=6):
    old(samples,bounces); bpy.context.scene.render.use_persistent_data=True
    enabled=[d.name for d in bpy.context.preferences.addons['cycles'].preferences.devices if d.use and d.type=='OPTIX']
    assert enabled, 'No OptiX device'
    print('OptiX:',enabled,flush=True)
orig.set_cycles_optix=gpu
orig.render_dataset(output,24,512)
f=output/'dataset/cameras.json'; cc=json.loads(f.read_text())
platform={s['id']:s['platform'] for s in train+val}
for c in cc: c['platform']=platform[c['station_id']]
assert sum(c['split']=='train' for c in cc)==648
assert sum(c['split']=='val' for c in cc)==144
base=json.loads((output.parent/'ground_full/dataset/cameras.json').read_text())
assert [c for c in cc if c['split']=='val']==[c for c in base if c['split']=='val']
f.write_text(json.dumps(cc,indent=2))
print('DRONE DATASET VERIFIED',len(cc),'views',flush=True)
