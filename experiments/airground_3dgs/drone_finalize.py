"""Create actual matched 3DGS walkthrough, verify datasets and package results."""
import hashlib,json,math,subprocess,zipfile,os
from pathlib import Path
import numpy as np,torch,cv2
from PIL import Image
from plyfile import PlyData
from gsplat.rendering import rasterization
from fused_ssim import fused_ssim
src=Path(__file__).resolve().parent
root=Path(os.environ.get('AIRGROUND_OUTPUT', str(src.parents[1]/'data'/'airground_hq'))).resolve()
names=['ground_full','mixed_equal','drone_only']
metrics=[json.loads((root/n/'gs_model/metrics.json').read_text()) for n in names]
settings=json.loads((root/'render_settings.json').read_text())
assert settings['steps']==20000 and settings['resolution']==512 and settings['samples']==24
manifests=[json.loads((root/n/'dataset/cameras.json').read_text()) for n in names]
val=[[c for c in m if c['split']=='val'] for m in manifests]
train=[[c for c in m if c['split']=='train'] for m in manifests]
assert val[0]==val[1]==val[2]
assert all(len(t)==648 for t in train) and all(len(v)==144 for v in val)
for t,v in zip(train,val):
    assert not ({c['station_id'] for c in t}&{c['station_id'] for c in v})
    train_poses={tuple(np.round(np.asarray(c['c2w']).ravel(),7)) for c in t}
    assert not (train_poses&{tuple(np.round(np.asarray(c['c2w']).ravel(),7)) for c in v})
assert all(m['steps']==20000 and m['train_views']==648 and m['val_views']==144 for m in metrics)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
for n,cams in zip(names,manifests):
    for c in cams:
        p=root/n/'dataset/images'/c['name']
        with Image.open(p) as im:
            assert im.size==(512,512)
            im.verify()
for c in val[0]: assert len({sha(root/n/'dataset/images'/c['name']) for n in names})==1
print('All 2376 per-arm PNGs verified; held-out 144 images SHA256 and poses match; no train/val pose overlap.',flush=True)
print(settings, metrics,flush=True)
def load_model(path):
    v=PlyData.read(str(path))['vertex'].data
    def fields(ns):
        return torch.tensor(np.stack([v[n] for n in ns],-1).copy(),device='cuda',dtype=torch.float32)
    return dict(means=fields(['x','y','z']),quats=torch.nn.functional.normalize(fields(['rot_'+str(i) for i in range(4)]),dim=1),scales=fields(['scale_'+str(i) for i in range(3)]).exp(),opacities=fields(['opacity']).reshape(-1).sigmoid(),colors=torch.cat([fields(['f_dc_'+str(i) for i in range(3)])[:,None,:],fields(['f_rest_'+str(i) for i in range(45)]).reshape(-1,3,15).transpose(1,2)],dim=1).contiguous())
models=[load_model(root/n/'gs_model/splat.ply') for n in names]
@torch.no_grad()
def render(model,vm,K,w,h):
    r,_,_=rasterization(**model,viewmats=vm,Ks=K,width=w,height=h,near_plane=.03,far_plane=25.,sh_degree=3,packed=False,rasterize_mode='antialiased',render_mode='RGB')
    return r[0,:,:,:3].clamp(0,1)
def Mat(a): return torch.tensor(np.array(a)[None],device='cuda',dtype=torch.float32)
def bgr(a): return cv2.cvtColor((a.cpu().numpy()*255).round().clip(0,255).astype(np.uint8),cv2.COLOR_RGB2BGR)
def draw_text(img,text,x,y,scale=.7,color=(240,244,248),thick=1):
    cv2.putText(img,text,(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,thick,cv2.LINE_AA)
W,H=1440,452
def qa(platform,query_xy):
    options=[c for c in val[0] if c['platform']==platform and c['face']=='front']
    c=min(options,key=lambda c: np.linalg.norm(np.array(c['c2w'])[:2,3]-query_xy))
    g=cv2.imread(str(root/names[0]/'dataset/images'/c['name']))
    vm=Mat(c['w2c']); K=Mat([[c['fx'],0,c['cx']],[0,c['fy'],c['cy']],[0,0,1]])
    r=[bgr(render(m,vm,K,512,512)) for m in models]
    canvas=np.full((H,W,3),(19,17,15),np.uint8)
    title='Held-out low view | ground truth and three reconstructions' if platform=='jetbot' else 'Held-out high view | ground truth and three reconstructions'
    draw_text(canvas,title,18,35,.8)
    for i,(im,l) in enumerate(zip([g]+r,['Blender ground truth','JetBot only','JetBot + aerial','Drone only'])):
        x=i*360; canvas[76:436,x:x+360]=cv2.resize(im,(360,360),interpolation=cv2.INTER_AREA)
        draw_text(canvas,l,x+12,65,.65)
    return canvas,c['name']
intro,lowname=qa('jetbot',[1.45,3.48])
high,highname=qa('drone',[4.08,2.62])
cv2.imwrite(str(root/'comparison_three_low.png'),intro)
cv2.imwrite(str(root/'comparison_three_high.png'),high)
print('QA matched held-out images:',lowname,highname,flush=True)
fps=24; w,h=480,300; fx=w/(2*math.tan(math.radians(85)/2))
K=Mat([[fx,0,w/2],[0,fx,h/2],[0,0,1]])
def camera(pos,target):
    f=np.array(target)-np.array(pos); f/=np.linalg.norm(f)
    r=np.cross(f,[0.,0.,1.]); r/=np.linalg.norm(r); d=np.cross(f,r)
    m=np.eye(4); m[:3,:3]=np.stack([r,d,f],1); m[:3,3]=pos
    return Mat(np.linalg.inv(m))
out=str(root/'airground_three_way_walkthrough.mp4')
proc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','bgr24','-s',f'{W}x{H}','-r',str(fps),'-i','-','-c:v','libx264','-preset','fast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',out],stdin=subprocess.PIPE)
for _ in range(2*fps): proc.stdin.write(intro.tobytes())
scenes=[('Living room',(1.45,3.48,.28),(1.45,3.23,2.10),(1.45,2.20,.45)),('Dining area',(4.08,2.62,.28),(4.08,2.38,2.10),(4.65,1.35,.76))]
for label,p0,p1,target in scenes:
    for i in range(7*fps):
        t=i/(7*fps-1); t=np.clip((t-.12)/.80,0,1); t=t*t*(3-2*t)
        pos=(1-t)*np.array(p0)+t*np.array(p1)
        vm=camera(pos,target)
        frame=np.full((H,W,3),(19,17,15),np.uint8)
        draw_text(frame,f'{label}  |  Camera z = {pos[2]:.2f} m  |  Blender simulation',18,30,.78)
        for j,(m,met,label2) in enumerate(zip(models,metrics,['JETBOT ONLY','JETBOT + AERIAL','DRONE ONLY'])):
            x=j*w
            im=bgr(render(m,vm,K,w,h))
            frame[64:64+h,x:x+w]=im
            draw_text(frame,label2,x+15,55,.7,(244,244,244),2)
            draw_text(frame,f"Low {met['jetbot_val_psnr']:.2f} dB | High {met['drone_val_psnr']:.2f} dB",x+14,396,.58)
            draw_text(frame,'648 views | 20,000 steps',x+14,420,.5,(170,175,178))
        proc.stdin.write(frame.tobytes())
    print('Rendered camera path:',label,flush=True)
for _ in range(2*fps): proc.stdin.write(high.tobytes())
proc.stdin.close()
assert proc.wait()==0
probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_streams','-show_format','-of','json',out]))
assert len(probe['streams'])==1 and probe['streams'][0]['codec_type']=='video'
assert int(probe['streams'][0]['width'])==W and int(probe['streams'][0]['height'])==H
assert abs(float(probe['format']['duration'])-18)<.1
print('Video verified:',Path(out).stat().st_size,'bytes, 18s, 1440x452; silent',flush=True)
archive=root/'airground_drone_only_results.zip'
with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
    for n in names:
        rels=['gs_model/metrics.json'] if n!='drone_only' else ['gs_model/splat.ply','gs_model/metrics.json','qa.png','dataset/cameras.json','dataset/init_points.npz','coverage_path.json','visibility.json']
        for rel in rels:
            z.write(root/n/rel,f'{n}/{rel}')
    for rel in ['render_settings.json','comparison_three_low.png','comparison_three_high.png']:
        z.write(root/rel,rel)
    for p in sorted(src.glob('*.py'))+sorted(src.glob('*.json')): z.write(p,'source/'+p.name)
with zipfile.ZipFile(archive) as z: assert z.testzip() is None
print('Result archive verified:',archive.stat().st_size,'bytes, SHA256',sha(archive),flush=True)
