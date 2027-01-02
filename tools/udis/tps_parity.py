"""Compare the native TPS mapping with the upstream float32 transformer on coordinate images."""
import argparse, ctypes, importlib.util, subprocess, tempfile, sys
from pathlib import Path
import numpy as np
import torch
p=argparse.ArgumentParser()
p.add_argument('upstream',type=Path);p.add_argument('reference',type=Path)
a=p.parse_args()
sys.path.insert(0,str(a.upstream/'Warp/Codes'))
import utils.torch_DLT as dlt
import utils.torch_tps_transform as tps
torch.set_num_threads(4)
data=np.load(a.reference)
h=torch.from_numpy(data['h']).reshape(1,4,2)
m=torch.from_numpy(data['m']).reshape(1,169,2)
src=torch.tensor([[[0.,0.],[512.,0.],[0.,512.],[512.,512.]]])
H=dlt.tensor_DLT(src,src+h)
x,y=torch.meshgrid(torch.linspace(0,512,13),torch.linspace(0,512,13),indexing='xy')
rigid=torch.stack((x.flatten(),y.flatten()),dim=-1)[None]
q=torch.cat((rigid,torch.ones(1,169,1)),dim=-1)@torch.inverse(H).transpose(1,2)
mesh=q[...,:2]/q[...,2:]+m
rigid=rigid/256-1;mesh=mesh/256-1
# Coordinate image values are exact for bilinear interior samples.
w=512
x,y=torch.meshgrid(torch.arange(w)/256-1,torch.arange(w)/256-1,indexing='xy')
image=torch.stack((x,y,torch.ones_like(x)),dim=0)[None]
size=65
with torch.no_grad(): ref=tps.transformer(image,mesh,rigid,(size,size))[0].numpy()
x,y=np.meshgrid(np.linspace(-1,1,size,dtype=np.float32),np.linspace(-1,1,size,dtype=np.float32))
xy=np.ascontiguousarray(np.stack((x,y),axis=-1).reshape(-1,2))
out=np.empty_like(xy)
with tempfile.TemporaryDirectory() as tmp:
    so=Path(tmp)/'geo.so'
    subprocess.run(['g++','-std=c++17','-O3','-shared','-fPIC',str(Path(__file__).with_name('geometry_test.cpp')),'-o',str(so)],check=True)
    lib=ctypes.CDLL(str(so));ptr=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS')
    lib.tps_map.argtypes=[ptr,ptr,ptr,ctypes.c_int,ptr]
    assert lib.tps_map(data['h'],data['m'],xy,len(xy),out)==0
mask=(ref[2].reshape(-1)>.999)&(np.max(np.abs(out),axis=1)<.98)
err=np.max(np.abs(out[mask]-ref[:2].reshape(2,-1).T[mask]))
assert mask.sum()>100 and err<.003,(mask.sum(),err)
print('TPS interior points:',mask.sum(),'max normalized coordinate error:',err,'pixel equivalent at 512:',err*256)
