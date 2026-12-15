import sys,struct
import numpy as np
sys.path.insert(0,'00-engine/kernels/sm86/qwen35-moe/tests'); sys.path.insert(0,'00-engine/tools/sass-toolchain')
import sass_emu
rng=np.random.default_rng(11)
S,Hq,Hkv,D,RD=2,4,2,128,128
starts=[5,2]
maxpos=16
qw=Hq*D; kvw=Hkv*D
sqkv=rng.standard_normal((S,2*qw)).astype(np.float32)*0.5
skin=rng.standard_normal((S,kvw)).astype(np.float32)*0.5
svin=rng.standard_normal((S,kvw)).astype(np.float32)*0.5
half=RD//2
cos=rng.standard_normal((S,half)).astype(np.float32)*0.7
sin=rng.standard_normal((S,half)).astype(np.float32)*0.7
rope=np.concatenate([cos,sin],axis=1).astype(np.float32)  # [S][RD]
def rot(x,b):
    y=x.copy()
    v0=x[:half]; v1=x[half:RD]
    y[:half]=v0*cos[b]-v1*sin[b]
    y[half:RD]=v0*sin[b]+v1*cos[b]
    return y
exp_q=np.zeros((S,qw),dtype=np.float32)
stride=maxpos*kvw
exp_k=np.zeros((S*stride,),dtype=np.float32); exp_v=np.zeros((S*stride,),dtype=np.float32)
for b in range(S):
    for h in range(Hq):
        qin=sqkv[b,h*2*D:h*2*D+D]
        exp_q[b,h*D:(h+1)*D]=rot(qin,b)
    for kh in range(Hkv):
        kin=skin[b,kh*D:(kh+1)*D]
        idx=b*stride+starts[b]*kvw+kh*D
        exp_k[idx:idx+D]=rot(kin,b)
        exp_v[idx:idx+D]=svin[b,kh*D:(kh+1)*D]
k=sass_emu.Kernels.from_object('00-engine/baremetal/qwen35/build/kernels.o',arch='SM86')
mem=sass_emu.Memory()
def put(arr):
    a=mem.alloc(max(arr.nbytes,4)); mem.write(a,arr.tobytes()); return a
qa=put(sqkv); ka=put(skin); va=put(svin)
qo=mem.alloc(exp_q.nbytes); mem.write(qo,b'\x00'*exp_q.nbytes)
kc=mem.alloc(exp_k.nbytes); mem.write(kc,b'\x00'*exp_k.nbytes)
vc=mem.alloc(exp_v.nbytes); mem.write(vc,b'\x00'*exp_v.nbytes)
ra=put(rope)
tab=bytearray()
for b in range(S): tab+=struct.pack('<II8x',b*stride,starts[b])
ta=mem.alloc(len(tab)); mem.write(ta,bytes(tab))
eps=np.float32(1e-6); inv=np.float32(1.0/np.sqrt(D))
params=struct.pack('<QQQQQQQQQQ',qa,ka,va,qo,kc,vc,0,0,ra,0)
params+=struct.pack('<IIII',Hq,Hkv,D,RD)+struct.pack('<ff',eps,inv)+struct.pack('<Q',ta)
k.launch('k_qk_rope_kv_seq',grid=(2*Hkv+Hq,S,1),block=128,params=params,mem=mem)
yq=np.frombuffer(mem.read(qo,exp_q.nbytes),dtype=np.float32).reshape(S,qw)
yk=np.frombuffer(mem.read(kc,exp_k.nbytes),dtype=np.float32)
yv=np.frombuffer(mem.read(vc,exp_v.nbytes),dtype=np.float32)
print('Q maxdiff',float(np.max(np.abs(yq-exp_q))))
print('K maxdiff',float(np.max(np.abs(yk-exp_k))))
print('V maxdiff',float(np.max(np.abs(yv-exp_v))))
print('DONE')
