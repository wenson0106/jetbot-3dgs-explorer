from pathlib import Path
import sys,json,os
import bpy,numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import build_and_render as original
import airground_test as airground
base=Path(__file__).resolve().parent
out=Path(os.environ.get('AIRGROUND_OUTPUT', str(base.parents[1]/'data'/'airground_hq'))).resolve()
out.mkdir(parents=True,exist_ok=True)
(out/'render_settings.json').write_text(json.dumps(dict(blender=bpy.app.version_string, resolution=512, samples=24, steps=20000, seed=123, denoiser='OptiX'),indent=2))
print('Blender:',bpy.app.version_string,flush=True)
airground.build()
# Original settings, same denoiser/GPU, persistent scene caches to reduce repeated render overhead.
orig_setup=original.set_cycles_optix
def setup(samples=24,bounces=6):
    orig_setup(samples,bounces)
    sc=bpy.context.scene
    prefs=bpy.context.preferences.addons['cycles'].preferences
    gpu=[(d.name,d.type) for d in prefs.devices if d.use]
    print('Devices:',gpu,flush=True)
    if not gpu or not any(t=='OPTIX' for n,t in gpu): raise RuntimeError('No OptiX GPU available')
    sc.render.use_persistent_data=True
original.set_cycles_optix=setup
def read(key): return json.loads((base/(key+'.json')).read_text())
union=out/'union'
union.mkdir(exist_ok=True)
plan=read('mixed_full')
(union/'coverage_path.json').write_text(json.dumps(plan))
original.render_dataset(union,24,512)
cameras=json.loads((union/'dataset/cameras.json').read_text())
platform={st['id']:st['platform'] for st in plan['train_stations']+plan['val_stations']}
for name in ('ground_full','mixed_equal'):
    sub=read(name)
    dst=out/name
    imgs=dst/'dataset/images'
    imgs.mkdir(parents=True,exist_ok=True)
    ids={st['id'] for st in sub['train_stations']+sub['val_stations']}
    for c in cameras:
        if c['station_id'] in ids:
            p=imgs/c['name']
            if not p.exists(): p.hardlink_to(union/'dataset/images'/c['name'])
    (dst/'coverage_path.json').write_text(json.dumps(sub))
    original.render_dataset(dst,24,512)
    file=dst/'dataset/cameras.json'
    cc=json.loads(file.read_text())
    for c in cc: c['platform']=platform[c['station_id']]
    assert len([c for c in cc if c['split']=='train'])==648
    assert len([c for c in cc if c['split']=='val'])==144
    assert all(c['width']==512 and c['height']==512 for c in cc)
    file.write_text(json.dumps(cc,indent=2))
    print('HQ dataset ready',name, len(cc),flush=True)
g=json.loads((out/'ground_full/dataset/cameras.json').read_text())
m=json.loads((out/'mixed_equal/dataset/cameras.json').read_text())
assert [c for c in g if c['split']=='val']==[c for c in m if c['split']=='val']
print('HQ datasets verified, same held out frames',flush=True)
