#!/usr/bin/env python3
"""Export original UDIS++ (ICCV 2023) checkpoints, without retraining.
Usage: python export.py UPSTREAM WARP_PTH COMPOSITION_PTH OUTPUT_DIR
Upstream source: b4158950ab1411268c67a48169ba732a19d399d0.
"""
import argparse, hashlib, importlib.util, json, os, sys, ctypes, subprocess, tempfile
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
import torchvision.models as models
import onnx
import onnxruntime as ort
import cv2

HASHES = ('672064b8480812a148ef68457b6a4154ddbf65a213cbb2d58d7afa879486c0da',
          '0a90ea26ed562a58963b5de193031d647ce9e930bcb9ed32f06bd93e3c594cf0')
def sha(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

# Original CCL uses normalized 3x3 matching filters and a dynamic convolution.
# For a fixed batch of one, the convolution is exactly patch dot-product.
# No learned component is changed; this removes dynamic convolution filters.
def ccl(a,b):
    _,c,h,w=a.shape
    a=F.normalize(a,p=2,dim=1); b=F.normalize(b,p=2,dim=1)
    def patches(x):
        x=F.pad(x,(1,1,1,1))
        return torch.stack([x[:,:,dy:dy+h,dx:dx+w] for dy in range(3) for dx in range(3)],dim=2).reshape(1,c*9,h*w)
    scores=torch.matmul(patches(b).transpose(1,2),patches(a))*10.
    prob=F.softmax(scores,dim=1)
    ys=torch.arange(h,dtype=a.dtype).reshape(-1,1).expand(h,w).reshape(1,1,-1)
    xs=torch.arange(w,dtype=a.dtype).reshape(1,-1).expand(h,w).reshape(1,1,-1)
    pos=torch.cat((xs,ys),dim=1)
    return (torch.matmul(pos,prob)-pos).reshape(1,2,h,w)

class Stage1(nn.Module):
    def __init__(self,n): super().__init__(); self.n=n
    def forward(self,a,b):
        x=self.n.feature_extractor_stage1(a); y=self.n.feature_extractor_stage1(b)
        corr=ccl(self.n.feature_extractor_stage2(x),self.n.feature_extractor_stage2(y))
        h=self.n.regressNet1_part2(self.n.regressNet1_part1(corr).flatten(1))
        return h,x,y
class Stage2(nn.Module):
    def __init__(self,n): super().__init__(); self.n=n
    def forward(self,a,b):
        return self.n.regressNet2_part2(self.n.regressNet2_part1(ccl(a,b)).flatten(1))
class Composition(nn.Module):
    def __init__(self,n): super().__init__(); self.n=n
    def forward(self,a,b):
        return self.n(a,b,None,None)

def export(model,args,path,inputs,outputs,dynamic_axes=None):
    with torch.no_grad():
        torch.onnx.export(model.eval(),args,str(path),input_names=inputs,output_names=outputs,
                          opset_version=17,do_constant_folding=True,dynamic_axes=dynamic_axes)
    onnx.checker.check_model(str(path))
    print('exported',path,flush=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('upstream',type=Path); p.add_argument('warp',type=Path); p.add_argument('composition',type=Path); p.add_argument('out',type=Path); args=p.parse_args()
    assert (sha(args.warp),sha(args.composition))==HASHES,'Unexpected checkpoint digest'
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.upstream/'Warp/Codes'))
    warp=load_module('upstream_warp',args.upstream/'Warp/Codes/network.py')
    comp=load_module('upstream_composition',args.upstream/'Composition/Codes/network.py')
    # Original constructor downloads ImageNet weights, but strict checkpoint
    # restoration immediately replaces every parameter and buffer. Avoid download.
    original=models.resnet.resnet50
    models.resnet.resnet50=lambda **kw: original(weights=None)
    net=warp.Network().eval()
    models.resnet.resnet50=original
    net.load_state_dict(torch.load(args.warp,map_location='cpu',weights_only=True)['model'],strict=True)
    composer=comp.Network().eval()
    composer.load_state_dict(torch.load(args.composition,map_location='cpu',weights_only=True)['model'],strict=True)
    def image(name):
        im=cv2.imread(str(args.upstream/'Carpark-DHW'/name))
        return torch.from_numpy(cv2.resize(im,(512,512)).astype(np.float32).transpose(2,0,1)[None]/127.5-1)
    a,b=image('input1.jpg'),image('input2.jpg')
    st1,st2,co=Stage1(net),Stage2(net),Composition(composer)
    with torch.no_grad():
        ref_h,ref_m=net(a,b)
        h,x,y=st1(a,b)
        src=torch.tensor([[[0.,0.],[512.,0.],[0.,512.],[512.,512.]]])
        H=warp.torch_DLT.tensor_DLT(src/8,(src+h.reshape(1,4,2))/8)
        M=torch.tensor([[32.,0.,32.],[0.,32.,32.],[0.,0.,1.]])
        warped=warp.torch_homo_transform.transformer(y,torch.inverse(M)@H@M,(64,64))
        m=st2(x,warped)
        # Model-level parity includes the original forward, not a random model.
        torch.testing.assert_close(h,ref_h,atol=.02,rtol=.002)
        torch.testing.assert_close(m,ref_m,atol=.10,rtol=.002)
    export(st1,(a,b),args.out/'warp-global.onnx',['a','b'],['homography','feature_a','feature_b'])
    export(st2,(x,warped),args.out/'warp-local.onnx',['a','b'],['mesh'])
    ca,cb=a,b
    export(co,(ca,cb),args.out/'composition.onnx',['a','b'],['mask'],{'a':{2:'height',3:'width'},'b':{2:'height',3:'width'},'mask':{2:'height',3:'width'}})
    opts=ort.SessionOptions(); opts.intra_op_num_threads=4
    def run(name,a,b):
        s=ort.InferenceSession(str(args.out/name),sess_options=opts,providers=['CPUExecutionProvider'])
        return s.run(None,{'a':a.detach().numpy(),'b':b.detach().numpy()})
    oh,ox,oy=run('warp-global.onnx',a,b)
    # Validate exactly the C++ homography sampler used by the Android JNI.
    temp=tempfile.TemporaryDirectory()
    libpath=Path(temp.name)/'geometry.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_name('geometry_test.cpp')),'-o',str(libpath)],check=True)
    lib=ctypes.CDLL(str(libpath))
    ptr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    lib.warp_features.argtypes=[ptr,ptr,ptr]
    ow=np.empty_like(oy)
    assert lib.warp_features(oy,oh,ow)==0
    np.testing.assert_allclose(ow,warped.numpy(),atol=.025,rtol=.005)
    om=run('warp-local.onnx',torch.from_numpy(ox),torch.from_numpy(ow))[0]
    oc=run('composition.onnx',ca,cb)[0]
    with torch.no_grad(): rc=co(ca,cb).numpy()
    np.testing.assert_allclose(oh,ref_h.numpy(),atol=.02,rtol=.002)
    np.testing.assert_allclose(om,ref_m.numpy(),atol=.10,rtol=.002)
    np.testing.assert_allclose(oc,rc,atol=.0002,rtol=.001)
    np.savez(args.out/'reference.npz',a=a.numpy(),b=b.numpy(),h=ref_h.numpy(),m=ref_m.numpy(),x=x.numpy(),y=y.numpy(),warped=warped.numpy(),ort_h=oh,ort_x=ox,ort_y=oy)
    report={'upstream':'b4158950ab1411268c67a48169ba732a19d399d0','checkpoint_sha256':list(HASHES),
            'global_max_abs':float(np.max(np.abs(oh-ref_h.numpy()))),'native_feature_warp_max_abs':float(np.max(np.abs(ow-warped.numpy()))), 'local_max_abs':float(np.max(np.abs(om-ref_m.numpy()))),'composition_max_abs':float(np.max(np.abs(oc-rc))),
            'models':{name:sha(args.out/name) for name in ['warp-global.onnx','warp-local.onnx','composition.onnx']}}
    (args.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__': main()
