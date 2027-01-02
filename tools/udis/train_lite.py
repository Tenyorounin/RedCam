#!/usr/bin/env python3
"""UDIS++ Lite: original learned feature/correlation/conv stages, low-rank
teacher-initialized dense heads, FP32 operations with INT8 stored weights.
Private captures are read locally; no photographs or intermediate features
are included in the exported pack. Uses fixed held-out frame IDs and authors'
Carpark example; reports errors, does not claim visual equivalence.
"""
import argparse, copy, ctypes, hashlib, json, math, os, random, subprocess, sys, time
from pathlib import Path
import cv2
import numpy as np
import onnx
from onnx import numpy_helper, helper
import onnxruntime as ort
import torch
from torch import nn
from torch.nn.utils.fusion import fuse_conv_bn_eval
from export import HASHES, sha, load_module, ccl, Stage1, Stage2, export, models
torch.set_num_threads(min(8,os.cpu_count() or 1))
torch.manual_seed(334);np.random.seed(334);random.seed(334)
cv2.setNumThreads(1)

def fuse(m):
    for name in ('1','bn1','bn2','bn3'):
        bn=getattr(m,name,None)
        cname='0' if name=='1' else name.replace('bn','conv')
        conv=getattr(m,cname,None)
        if isinstance(conv,nn.Conv2d) and isinstance(bn,nn.BatchNorm2d):
            setattr(m,cname,fuse_conv_bn_eval(conv,bn));setattr(m,name,nn.Identity())
    for child in m.children():fuse(child)
    return m

def fake_quant(w):
    shape=[w.shape[0]]+[1]*(w.ndim-1)
    scales=w.detach().abs().reshape(w.shape[0],-1).amax(1).clamp_min(1e-12).reshape(shape)/127
    q=torch.round(w/scales).clamp(-127,127)*scales
    return w+(q-w).detach()

def quantize_conv(m):
    for layer in m.modules():
        if isinstance(layer,nn.Conv2d):layer.weight.data.copy_(fake_quant(layer.weight).detach())

class Factor(nn.Module):
    def __init__(self,linear,rank):
        super().__init__()
        # Original trained matrix, randomized truncated SVD. Distillation
        # updates the factors rather than training a random model from scratch.
        u,s,v=torch.svd_lowrank(linear.weight.detach(),q=rank+12,niter=3)
        s=s[:rank].sqrt()
        self.first=nn.Linear(linear.in_features,rank,bias=False)
        self.second=nn.Linear(rank,linear.out_features,bias=True)
        self.first.weight.data.copy_(s[:,None]*v[:,:rank].T)
        self.second.weight.data.copy_(u[:,:rank]*s[None])
        self.second.bias.data.copy_(linear.bias.detach())
    def forward(self,x):return self.second(self.first(x))

def head(original,rank):
    return nn.Sequential(Factor(original[0],rank),nn.ReLU(),Factor(original[2],rank),nn.ReLU(),copy.deepcopy(original[4]))

def image(p):
    im=cv2.imread(str(p),cv2.IMREAD_COLOR)
    if im is None:raise ValueError(p)
    return cv2.resize(im,(512,512),interpolation=cv2.INTER_LINEAR)
def tensor(im):return torch.from_numpy(im.astype(np.float32).transpose(2,0,1)[None]/127.5-1)
def pairs(sphere,upstream,train_count):
    frames={int(p.stem.split('-')[1]):image(p) for p in sphere.glob('frame-*.jpg')}
    # Completely separate image IDs for testing, not randomly split pairs.
    held={5,6,7,15,16,17,24,25,26,27}
    train=sorted(set(frames)-held); test=sorted(set(frames)&held)
    groups=[list(range(1,9)),list(range(9,19)),list(range(19,27))]
    def natural(ids):
        allowed=set(ids);out=[]
        for g in groups:
            for k,x in enumerate(g):
                y=g[(k+1)%len(g)]
                if x in allowed and y in allowed:out.extend([(x,y),(y,x)])
        for x in ids:
            for y in ids:
                if x==y or (x,y) in out:continue
                # adjacent rings, similar yaw; poles are matched to adjacent ring.
                if x==0 and 1<=y<=8 or y==0 and 1<=x<=8 or x==27 and 19<=y<=26 or y==27 and 19<=x<=26:out.append((x,y))
                elif 1<=x<=26 and 1<=y<=26:
                    gx=next(g for g in groups if x in g);gy=next(g for g in groups if y in g)
                    ay=(gy.index(y)/len(gy));ax=gx.index(x)/len(gx)
                    if gx!=gy and abs(groups.index(gx)-groups.index(gy))==1 and min(abs(ax-ay),1-abs(ax-ay))<.13:out.append((x,y))
        return list(dict.fromkeys(out))
    def synthetic(i,rng):
        a=frames[i]; angle=float(rng.uniform(-12,12)); scale=float(rng.uniform(.8,1.2))
        A=cv2.getRotationMatrix2D((256,256),angle,scale);A[:,2]+=rng.uniform(-100,100,2)
        b=cv2.warpAffine(a,A,(512,512),borderMode=cv2.BORDER_REFLECT_101)
        b=np.clip(b.astype(np.float32)*rng.uniform(.85,1.15)+rng.uniform(-12,12),0,255).astype(np.uint8)
        return a,b,A
    rng=np.random.default_rng(334)
    tr=natural(train); rng.shuffle(tr);tr=tr[:train_count]
    te=natural(test); rng.shuffle(te);te=te[:16]
    for x,y in tr:yield 'train',f'real:{x}:{y}',frames[x],frames[y],None
    for j in range(24):
        x=train[j%len(train)];a,b,A=synthetic(x,rng);yield 'train',f'synthetic:{x}:{j}',a,b,A
    for x,y in te:yield 'test',f'real:{x}:{y}',frames[x],frames[y],None
    for j in range(8):
        x=test[j%len(test)];a,b,A=synthetic(x,rng);yield 'test',f'synthetic:{x}:{j}',a,b,A
    a=image(upstream/'Carpark-DHW/input1.jpg');b=image(upstream/'Carpark-DHW/input2.jpg')
    yield 'test','upstream:carpark',a,b,None
    yield 'test','upstream:carpark-reverse',b,a,None

def hwarp(warp,features,h):
    src=torch.tensor([[[0.,0.],[512.,0.],[0.,512.],[512.,512.]]])
    H=warp.torch_DLT.tensor_DLT(src/8,(src+h.reshape(1,4,2))/8)
    M=torch.tensor([[32.,0.,32.],[0.,32.,32.],[0.,0.,1.]])
    return warp.torch_homo_transform.transformer(features,torch.inverse(M)@H@M,(64,64))

def phi(model,stage,a,b):
    if stage==1:return model.regressNet1_part1(ccl(a,b)).flatten(1)
    return model.regressNet2_part1(ccl(a,b)).flatten(1)

def calibrate(teacher,student,warp,pairlist,out):
    cache={};scache={}
    def feat(net,im,key,d):
        if key not in d:
            x=net.feature_extractor_stage1(tensor(im));y=net.feature_extractor_stage2(x)
            if key.startswith('real:'):d[key]=(x,y)
            return x,y
        return d[key]
    records=[]
    with torch.no_grad():
        for i,(split,name,a,b,A) in enumerate(pairlist):
            ks=name.split(':')
            ka,kb=(f'real:{ks[1]}',f'real:{ks[2]}') if ks[0]=='real' else (name+':a',name+':b')
            x,xx=feat(teacher,a,ka,cache);y,yy=feat(teacher,b,kb,cache)
            u,uu=feat(student,a,ka,scache);v,vv=feat(student,b,kb,scache)
            f1=phi(teacher,1,xx,yy);h=teacher.regressNet1_part2(f1)
            f2=phi(teacher,2,x,hwarp(warp,y,h));m=teacher.regressNet2_part2(f2)
            s1=phi(student,1,uu,vv)
            s2=phi(student,2,u,hwarp(warp,v,h))
            records.append(dict(split=split,name=name,f1=f1,f2=f2,h=h,m=m,s1=s1,s2=s2))
            print('calibration',i+1,'/',len(pairlist),split,name,flush=True)
    torch.save(records,out/'calibration.pt')
    return records

def train_head(old,new,records,stage,epochs):
    # Distill exact original head behavior on perturbed real activation
    # distributions as well as the quantized student's real feature vectors.
    key='f'+str(stage); skey='s'+str(stage); target='h' if stage==1 else 'm'
    train=[r for r in records if r['split']=='train'];test=[r for r in records if r['split']=='test']
    x=torch.cat([r[skey] for r in train]);f=torch.cat([r[key] for r in train]);y=torch.cat([r[target] for r in train])
    vx=torch.cat([r[skey] for r in test]);vy=torch.cat([r[target] for r in test])
    # Mix activation vectors and add small feature noise. Labels are recomputed
    # using the original network, not interpolated guesses.
    with torch.no_grad():
        n=len(f);k=1024
        a=torch.randint(n,(k,));b=torch.randint(n,(k,));mix=torch.rand(k,1)
        z=f[a]*mix+f[b]*(1-mix)
        z+=(torch.randn_like(z)*f.std(0,unbiased=False).clamp_min(1e-4)*.05)
        z=z.clamp_min(0);zy=torch.cat([old(p) for p in z.split(64)])
        X=torch.cat([x.repeat(5,1),f.repeat(2,1),z]);Y=torch.cat([y.repeat(5,1),y.repeat(2,1),zy])
    opt=torch.optim.AdamW(new.parameters(),lr=2e-4,weight_decay=1e-5)
    best=None;bestloss=float('inf')
    # Select by internal training subset; holdout only reported, not used for model selection.
    perm=torch.randperm(len(X));valid=perm[:96];fit=perm[96:]
    for ep in range(epochs):
        new.train()
        for ix in fit[torch.randperm(len(fit))].split(64):
            pred=new(X[ix]);loss=torch.nn.functional.smooth_l1_loss(pred,Y[ix],beta=2.0)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(new.parameters(),10);opt.step()
        with torch.no_grad():
            new.eval();l=(new(X[valid])-Y[valid]).abs().mean().item()
            if l<bestloss:bestloss=l;best=copy.deepcopy(new.state_dict())
            if ep%5==0 or ep==epochs-1:print('head',stage,'epoch',ep,'internal MAE',l,'held-out MAE',(new(vx)-vy).abs().mean().item(),flush=True)
        if ep in (epochs//2,epochs*3//4):
            for group in opt.param_groups:group['lr']*=.4
    new.load_state_dict(best)
    # Quantization-aware fine-tuning with straight-through per-channel weights.
    # Exported graph later stores these exact INT8 tensors.
    class QLinear(nn.Linear):
        def forward(self,x):return torch.nn.functional.linear(x,fake_quant(self.weight),self.bias)
    for module in new.modules():
        if isinstance(module,nn.Linear):module.__class__=QLinear
    opt=torch.optim.AdamW(new.parameters(),lr=2e-5,weight_decay=1e-5)
    for ep in range(6):
        for ix in fit[torch.randperm(len(fit))].split(64):
            loss=torch.nn.functional.smooth_l1_loss(new(X[ix]),Y[ix],beta=2.0)
            opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(new.parameters(),10);opt.step()
    for module in new.modules():
        if isinstance(module,nn.Linear):
            module.weight.data.copy_(fake_quant(module.weight).detach());module.__class__=nn.Linear
    return new.eval()

def qdq(source,dest):
    model=onnx.load(str(source));nodes=[];initializers=[]
    for v in model.graph.initializer:
        a=numpy_helper.to_array(v)
        if a.dtype==np.float32 and a.ndim>=2 and a.size>=1024:
            # Use output channel for Conv/Gemm and transposed MatMul.
            axis=0
            for node in model.graph.node:
                if len(node.input)>1 and node.input[1]==v.name:
                    if node.op_type=='MatMul' or (node.op_type=='Gemm' and not any(at.name=='transB' and at.i==1 for at in node.attribute)):
                        axis=a.ndim-1
            other=tuple(i for i in range(a.ndim) if i!=axis)
            scale=np.max(np.abs(a),axis=other).clip(1e-12)/127
            view=[1]*a.ndim;view[axis]=a.shape[axis]
            q=np.clip(np.rint(a/scale.reshape(view)),-127,127).astype(np.int8)
            n=v.name
            initializers.extend([numpy_helper.from_array(q,n+'__q'),numpy_helper.from_array(scale.astype(np.float32),n+'__s'),
                                 numpy_helper.from_array(np.zeros_like(scale,dtype=np.int8),n+'__z')])
            nodes.append(helper.make_node('DequantizeLinear',[n+'__q',n+'__s',n+'__z'],[n],axis=axis,name=n+'__dq'))
        else:initializers.append(v)
    old=list(model.graph.node);del model.graph.node[:];model.graph.node.extend(nodes+old)
    del model.graph.initializer[:];model.graph.initializer.extend(initializers)
    onnx.checker.check_model(model);onnx.save(model,str(dest))

def metrics(errors):
    a=np.concatenate(errors);return dict(mae=float(np.mean(np.abs(a))),rmse=float(np.sqrt(np.mean(a*a))),p95=float(np.quantile(np.abs(a),.95)),max=float(np.max(np.abs(a))))

def main():
    p=argparse.ArgumentParser();p.add_argument('upstream',type=Path);p.add_argument('warp',type=Path);p.add_argument('sphere',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--train-pairs',type=int,default=48);p.add_argument('--epochs',type=int,default=30);p.add_argument('--rank',type=int,default=128)
    p.add_argument('--reevaluate',action='store_true');args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    assert sha(args.warp)==HASHES[0]
    if args.reevaluate:
        pairlist=list(pairs(args.sphere,args.upstream,args.train_pairs))
        records=torch.load(args.out/'calibration.pt',weights_only=True)
        qdq(args.out/'global-fp32.onnx',args.out/'warp-global.onnx')
        qdq(args.out/'local-fp32.onnx',args.out/'warp-local.onnx')
        evaluate(args,records,pairlist);return
    sys.path.insert(0,str(args.upstream/'Warp/Codes'));warp=load_module('upstream_warp',args.upstream/'Warp/Codes/network.py')
    original=models.resnet.resnet50;models.resnet.resnet50=lambda **kw:original(weights=None)
    teacher=warp.Network().eval();models.resnet.resnet50=original
    teacher.load_state_dict(torch.load(args.warp,map_location='cpu',weights_only=True)['model'],strict=True)
    student=copy.deepcopy(teacher).eval();fuse(student);quantize_conv(student)
    pairlist=list(pairs(args.sphere,args.upstream,args.train_pairs))
    records=calibrate(teacher,student,warp,pairlist,args.out) if not (args.out/'calibration.pt').exists() else torch.load(args.out/'calibration.pt',weights_only=True)
    for stage in (1,2):
        old=getattr(teacher,f'regressNet{stage}_part2')
        new=head(old,args.rank);print('initialized stage',stage,flush=True)
        new=train_head(old,new,records,stage,args.epochs);setattr(student,f'regressNet{stage}_part2',new)
    torch.save(student.state_dict(),args.out/'student.pt')
    a,b=tensor(pairlist[0][2]),tensor(pairlist[0][3])
    with torch.no_grad():h,x,y=Stage1(student)(a,b);w=hwarp(warp,y,h)
    export(Stage1(student),(a,b),args.out/'global-fp32.onnx',['a','b'],['homography','feature_a','feature_b'])
    export(Stage2(student),(x,w),args.out/'local-fp32.onnx',['a','b'],['mesh'])
    qdq(args.out/'global-fp32.onnx',args.out/'warp-global.onnx');qdq(args.out/'local-fp32.onnx',args.out/'warp-local.onnx')
    evaluate(args,records,pairlist)

def evaluate(args,records,pairlist):
    opt=ort.SessionOptions();opt.intra_op_num_threads=6
    g=ort.InferenceSession(str(args.out/'warp-global.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    l=ort.InferenceSession(str(args.out/'warp-local.onnx'),sess_options=opt,providers=['CPUExecutionProvider'])
    libpath=args.out/'geometry.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_name('geometry_test.cpp')),'-o',str(libpath)],check=True)
    lib=ctypes.CDLL(str(libpath));ptr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    lib.warp_features.argtypes=[ptr,ptr,ptr];lib.tps_map.argtypes=[ptr,ptr,ptr,ctypes.c_int,ptr]
    coords=np.stack(np.meshgrid(np.linspace(-.8,.8,15),np.linspace(-.8,.8,15)),axis=-1).reshape(-1,2).astype(np.float32)
    summary={};detail=[]
    for r,(_,name,a,b,A) in zip(records,pairlist):
        if r['split']!='test':continue
        matches=None
        if A is None:
            sift=cv2.SIFT_create(nfeatures=3000)
            ka,da=sift.detectAndCompute(a,None);kb,db=sift.detectAndCompute(b,None)
            if da is not None and db is not None and len(da)>1 and len(db)>1:
                bf=cv2.BFMatcher()
                ab={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(da,db,k=2) if m.distance<.75*n.distance}
                ba={m.queryIdx:m.trainIdx for m,n in bf.knnMatch(db,da,k=2) if m.distance<.75*n.distance}
                good=[(ka[i].pt,kb[j].pt) for i,j in ab.items() if ba.get(j)==i]
                if len(good)>=12:
                    good=np.array(good,np.float32);_,mask=cv2.findHomography(good[:,0],good[:,1],cv2.RANSAC,5.)
                    if mask is not None:matches=good[mask.ravel().astype(bool)]
        a,b=tensor(a),tensor(b)
        h,x,y=g.run(None,{'a':a.numpy(),'b':b.numpy()});w=np.empty_like(y)
        if lib.warp_features(y,h,w)!=0:continue
        m=l.run(None,{'a':x,'b':w})[0]
        th,tm=r['h'].numpy(),r['m'].numpy()
        tq=np.empty_like(coords);sq=np.empty_like(coords)
        if lib.tps_map(th,tm,coords,len(coords),tq)!=0 or lib.tps_map(h,m,coords,len(coords),sq)!=0:continue
        ok=(np.max(np.abs(tq),axis=1)<.98)&(np.max(np.abs(sq),axis=1)<.98)
        delta=(sq[ok]-tq[ok])*256
        cat=name.split(':')[0]
        entry={'name':name,'h_mae':float(np.abs(h-th).mean()),'m_mae':float(np.abs(m-tm).mean()),'tps_mae':float(np.abs(delta).mean()) if delta.size else None,'overlap_points':int(ok.sum())}
        if matches is not None and len(matches)>=12:
            q=np.ascontiguousarray(matches[:,0]/256-1);target=matches[:,1]
            entry['independent_sift_inliers']=len(q)
            for label,hh,mm in [('teacher',th,tm),('student',h,m)]:
                out=np.empty_like(q)
                if lib.tps_map(hh,mm,q,len(q),out)==0:
                    residual=np.linalg.norm((out+1)*256-target,axis=1)
                    entry[label+'_sift_median_px']=float(np.median(residual))
                    entry[label+'_sift_p75_px']=float(np.quantile(residual,.75))
                    entry[label+'_passes_residual_gate']=bool(np.median(residual)<=.025*512 and np.quantile(residual,.75)<=.055*512)
        if A is not None:
            # Ground truth known synthetic affine mapping from a to b, in upstream coordinate convention.
            px=(coords+1)*256;truth=np.c_[px,np.ones(len(px))]@A.T
            valid=ok&(np.max(np.abs(truth-256),axis=1)<250)
            if valid.any():
                entry['teacher_truth_mae']=float(np.abs((tq[valid]+1)*256-truth[valid]).mean())
                entry['student_truth_mae']=float(np.abs((sq[valid]+1)*256-truth[valid]).mean())
        detail.append(entry);print('heldout',entry,flush=True)
        if cat not in summary:summary[cat]={'h':[],'m':[],'tps':[]}
        summary[cat]['h'].append((h-th).flatten());summary[cat]['m'].append((m-tm).flatten())
        if delta.size:summary[cat]['tps'].append(delta.flatten())
    size=sum((args.out/n).stat().st_size for n in ('warp-global.onnx','warp-local.onnx'))
    report={'model':'UDIS++ Lite (experimental)', 'teacher_sha256':HASHES[0], 'rank':args.rank,'bytes':size,
            'train_pairs':sum(r['split']=='train' for r in records),'heldout_pairs':len(detail),'metrics':{k:{m:metrics(e) for m,e in v.items() if e} for k,v in summary.items()},
            'details':detail,'models':{n:sha(args.out/n) for n in ('warp-global.onnx','warp-local.onnx')}}
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
    assert size<=20_000_000,f'Model size {size} exceeds 20 MB'
if __name__=='__main__':main()
