"""Air-ground cubemap experiment on the original apartment.

Run the original coverage_planner.py first. Run from Blender with:
  blender -b -t 8 -P src/airground_test.py -- --plan ../plan/coverage_path.json --out ../airground
  Add --render smoke for a tiny paired dataset or --render full for the full hybrid dataset.
The aerial positions are simulated camera stations, not a validated flight path.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np
import bpy
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_and_render as original

def args():
    p = argparse.ArgumentParser()
    p.add_argument("--plan", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--render", choices=["none", "smoke", "full", "pilot"], default="none")
    p.add_argument("--cube-size", type=int, default=128)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--device", choices=["cpu", "optix"], default="cpu")
    return p.parse_args(sys.argv[sys.argv.index("--")+1:])

def build():
    original.clear_scene()
    room = original.get_or_make_col("Room")
    ceiling = original.get_or_make_col("Ceiling")
    lights = original.get_or_make_col("Lights")
    original.get_or_make_col("JetBot")  # original capture hides vehicle meshes
    original.build_apartment(room, ceiling, original.make_procedural_art_textures())
    original.setup_lights(lights)
    bpy.context.view_layer.update()
    # World-space evaluated mesh (bevels included). Exclude lights and cameras.
    verts, polys, names = [], [], []
    dg = bpy.context.evaluated_depsgraph_get()
    for obj in list(room.objects) + list(ceiling.objects):
        if obj.type != "MESH":
            continue
        ob = obj.evaluated_get(dg)
        mesh = ob.to_mesh()
        shift = len(verts)
        verts.extend(ob.matrix_world @ v.co for v in mesh.vertices)
        for poly in mesh.polygons:
            polys.append([shift + j for j in poly.vertices])
            names.append(obj.name)
        ob.to_mesh_clear()
    return BVHTree.FromPolygons(verts, polys, all_triangles=False), names

def xyz(st):
    return Vector((st["x"], st["y"], st["z"]))

def set_cpu(samples=2,bounces=6):
    sc=bpy.context.scene
    sc.render.engine="CYCLES"
    sc.cycles.device="CPU"
    sc.cycles.samples=samples
    sc.cycles.max_bounces=bounces
    sc.cycles.diffuse_bounces=3
    sc.cycles.glossy_bounces=2
    sc.cycles.transmission_bounces=2
    sc.cycles.use_denoising=False
    sc.render.image_settings.file_format="PNG"
    sc.render.image_settings.color_mode="RGB"
    sc.render.image_settings.color_depth="8"
    sc.view_settings.view_transform="AgX"
    try: sc.view_settings.look="AgX - Medium High Contrast"
    except Exception: pass
    sc.view_settings.exposure=.25

def air_candidates(base, bvh, prefix, height=2.10):
    result=[]
    for st in base:
        q=dict(st, id=prefix+st["id"], z=height, tier="aerial", platform="drone")
        # Conservative camera and body clearance checks against actual evaluated mesh.
        cam=xyz(q); body=cam+Vector((0,0,.20))
        distances=[bvh.find_nearest(v)[3] for v in (cam,body)]
        if any(d is None or d < .24 for d in distances):
            continue
        q["minimum_surface_clearance_m"]=float(min(distances))
        result.append(q)
    return result

def fps(stations,k):
    p=np.array([[s["x"],s["y"],s["z"]] for s in stations]); k=min(k,len(p))
    if k==0: return []
    sel=[int(np.argmax(np.linalg.norm(p-p.mean(0),axis=1)))]
    ds=np.linalg.norm(p-p[sel[0]],axis=1)
    while len(sel)<k:
        ds[sel]=-1
        i=int(np.argmax(ds)); sel.append(i)
        ds=np.minimum(ds,np.linalg.norm(p-p[i],axis=1))
    return [stations[i] for i in sel]

def refs_from_views(bvh, names, val):
    # Independently held-out stations; each ray gives a first visible world-space surface.
    # Deduplicate same object/5 cm cell so nearby camera views do not overweight a patch.
    pts={}
    for st in val:
        pos=xyz(st)
        rz=Matrix.Rotation(float(st.get("yaw",0)),3,"Z")
        for _,fwd,up in original.cubemap_rotations():
            m=original.look_matrix(pos,pos+rz@fwd,rz@up).to_3x3()
            for u in np.linspace(-.95,.95,16):
                for v in np.linspace(-.95,.95,16):
                    direction=(m @ Vector((u,v,-1))).normalized()
                    loc,norm,idx,d=bvh.ray_cast(pos,direction,18)
                    if loc is None or d<.03: continue
                    name=names[idx]
                    key=(name,*np.round(np.array(loc)/.05).astype(int))
                    if key in pts: continue
                    # Distinguish upward furniture surfaces from undersides; exclude room shell.
                    obj_top=name.startswith(("Coffee_","Dining_","Desk_","Sofa_","Pillow_","Shelf_","Ottoman_","TVConsole_","Cabinet_"))
                    label=("furniture_top" if obj_top and norm.z>.85 else
                           "furniture_underside" if obj_top and norm.z<-.85 else
                           "other")
                    pts[key]=(loc,norm,label,name)
    return list(pts.values())

def vis(bvh,pts,stations):
    positions=[xyz(s) for s in stations]
    seen=np.zeros(len(pts),bool)
    for i,(point,norm,_,_) in enumerate(pts):
        for pos in positions:
            delta=pos-point; distance=delta.length
            if distance<.03 or norm.dot(delta)<=.00001: continue
            # Ray from camera toward sampled point. Correct visibility means first hit at point.
            loc,_,_,d=bvh.ray_cast(pos,-delta.normalized(),distance+.012)
            if loc is not None and abs(d-distance)<.012:
                seen[i]=True; break
    return seen

def report(pts, mask):
    labels=np.array([p[2] for p in pts])
    out={}
    for key,sel in [("all",np.ones(len(pts),bool))]+[(k,labels==k) for k in ("furniture_top","furniture_underside","other")]:
        n=int(sel.sum()); hits=int((sel&mask).sum())
        out[key]={"visible":hits,"total":n,"pct":round(100*hits/max(1,n),2)}
    return out

def main():
    a=args(); a.out.mkdir(parents=True,exist_ok=True)
    plan=json.loads(a.plan.read_text())
    ground=[dict(st,platform="jetbot") for st in plan["train_stations"]]
    ground_base=[s for s in ground if s.get("tier")=="base"]
    ground_hi=[s for s in ground if s.get("tier")=="high"]
    print("[airground] building original apartment",flush=True)
    bvh,names=build()
    air=fps(air_candidates(ground_base,bvh,"drone_"),24)
    assert len(air)==24
    val=[dict(st,platform="jetbot") for st in plan["val_stations"]]
    air_val=air_candidates(val,bvh,"val_drone_",height=2.00)
    assert len(air_val)>=6
    # Keep original low val and separate high val in all comparisons; no held-out stations train.
    all_val=val+air_val
    balanced=fps(ground_base,72)+fps(ground_hi,12)
    assert len(balanced)==84
    refs=refs_from_views(bvh,names,all_val)
    print("[airground] reference points",len(refs),"ground",len(ground),"air",len(air),"val",len(all_val),flush=True)
    vg=vis(bvh,refs,ground); vb=vis(bvh,refs,balanced); va=vis(bvh,refs,air)
    result={
      "method":"Exact Blender mesh first-hit visibility of deduplicated held-out ray points; NOT 3DGS metrics",
      "ground_stations":len(ground),"aerial_stations":len(air),
      "held_out_stations":len(all_val),
      "aerial_camera_height_m":2.10,"min_aerial_camera_body_surface_clearance_m":min(s["minimum_surface_clearance_m"] for s in air),
      "ground_108":report(refs,vg),"air_24":report(refs,va),
      "mixed_84_plus_24_equal_budget":report(refs,vb|va),
      "mixed_108_plus_24":report(refs,vg|va),
      "new_visible_with_aerial":report(refs,va&~vg),
      "limitations":"Exact simulator poses and mesh. Sampled visibility, not surface area or real reconstruction; no flight or hardware validation. Aerial stations selected from known ground camera XY locations."
    }
    (a.out/"visibility.json").write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    np.savez_compressed(a.out/"visibility_points.npz",xyz=np.array([p[0] for p in refs]),labels=np.array([p[2] for p in refs]),ground=vg,aerial=va,balanced=vb)
    for name,train in [("ground_full",ground),("mixed_equal",balanced+air),("mixed_full",ground+air)]:
        p=a.out/name; p.mkdir(exist_ok=True)
        (p/"coverage_path.json").write_text(json.dumps(dict(plan,train_stations=train,val_stations=all_val),indent=2))
    if a.render!="none":
        # A clean dataset directory prevents mixing stale images with changed camera poses.
        out=a.out/("smoke_dataset" if a.render=="smoke" else "pilot_all" if a.render=="pilot" else "mixed_full")
        out.mkdir(exist_ok=True)
        if (out/"dataset").exists(): raise RuntimeError("Use fresh output directory to avoid stale images")
        if a.render=="smoke":
            # Nearby low and high stations covering dining/study plus independent low/high validation.
            def nearest(ss,x,y): return min(ss,key=lambda s:(s["x"]-x)**2+(s["y"]-y)**2)
            train=[nearest(ground,4.1,2.55),nearest(air,4.1,2.55)]
            validation=[nearest(val,4.4,3.5),nearest(air_val,4.4,3.5)]
        elif a.render=="pilot":
            # 36 ground and 12 aerial used to form equal 36-station groups.
            train=fps(ground_base,30)+fps(ground_hi,6)+fps(air,12)
            validation=all_val
        else:
            train=ground+air;validation=all_val
        (out/"coverage_path.json").write_text(json.dumps(dict(plan,train_stations=train,val_stations=validation),indent=2))
        if a.device=="cpu":
            original.set_cycles_optix=set_cpu
        original.render_dataset(out,a.samples,a.cube_size)
        cameras=json.loads((out/"dataset/cameras.json").read_text())
        platforms={s["id"]:s["platform"] for s in train+validation}
        for row in cameras: row["platform"]=platforms[row["station_id"]]
        (out/"dataset/cameras.json").write_text(json.dumps(cameras,indent=2))
        print("[airground] dataset ready",len(cameras),"views",flush=True)
        if a.render=="pilot":
            train_ground=[st for st in train if st["platform"]=="jetbot"]
            train_air=[st for st in train if st["platform"]=="drone"]
            for label,subset in [("pilot_ground",train_ground),("pilot_mixed",fps(train_ground,24)+train_air)]:
                dst=a.out/label
                imgs=dst/"dataset/images"
                imgs.mkdir(parents=True,exist_ok=False)
                selected={st["id"] for st in subset+validation}
                for row in cameras:
                    if row["station_id"] in selected:
                        (imgs/row["name"]).hardlink_to(out/"dataset/images"/row["name"])
                (dst/"coverage_path.json").write_text(json.dumps(dict(plan,train_stations=subset,val_stations=validation)))
                original.render_dataset(dst,a.samples,a.cube_size)
                cc=json.loads((dst/"dataset/cameras.json").read_text())
                for row in cc: row["platform"]=platforms[row["station_id"]]
                (dst/"dataset/cameras.json").write_text(json.dumps(cc,indent=2))
                print("[airground] paired dataset",label,len(cc),"views",flush=True)
if __name__=="__main__": main()
