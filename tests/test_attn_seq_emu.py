import sys,struct
import numpy as np
sys.path.insert(0,'00-engine/kernels/sm86/qwen35-moe/tests'); sys.path.insert(0,'00-engine/tools/sass-toolchain')
import sass_emu
rng=np.random.default_rng(3)
S,Hq,Hkv,D=2,4,2,128
starts=[7,3]
maxpos=16
q=rng.standard_normal((S,Hq,D)).astype(np.float32)*0.5
K=np.zeros((S,maxpos,Hkv,D),dtype=np.float32); V=np.zeros((S,maxpos,Hkv,D),dtype=np.float32)
for s in range(S):
    K[s]=rng.standard_normal((maxpos,Hkv,D)).astype(np.float32)*0.5
    V[s]=rng.standard_normal((maxpos,Hkv,D)).astype(np.float32)*0.5
ratio=Hq//Hkv
scale=1.0/np.sqrt(D)
exp=np.zeros((S,Hq,D),dtype=np.float32)
for s in range(S):
    for h in range(Hq):
        kv=h//ratio
        logits=K[s,:starts[s]+1,kv]@q[s,h]*scale
        logits-=logits.max()
        pr=np.exp(logits); pr/=pr.sum()
        exp[s,h]=pr@V[s,:starts[s]+1,kv]
stride=maxpos*Hkv*D
off=[0,stride]
k=sass_emu.Kernels.from_object('00-engine/baremetal/qwen35/build/kernels.o',arch='SM86')
mem=sass_emu.Memory()
qa=mem.alloc(q.nbytes); mem.write(qa,q.tobytes())
ka=mem.alloc(K.nbytes); mem.write(ka,K.tobytes())
va=mem.alloc(V.nbytes); mem.write(va,V.tobytes())
ya=mem.alloc(q.nbytes); mem.write(ya,b'\x00'*q.nbytes)
tab=bytearray()
for s in range(S):
    tab+=struct.pack('<II8x',off[s],starts[s])
ta=mem.alloc(len(tab)); mem.write(ta,bytes(tab))
sa=mem.alloc(256); mem.write(sa,b'\x00'*256)
params=struct.pack('<QQQQQI4xI4xI4xf4xQ',qa,ka,va,ya,sa,Hq,Hkv,ratio,np.float32(scale),ta)
k.launch('k_attn128_seq',grid=(Hq,S,1),block=32,params=params,mem=mem)
y=np.frombuffer(mem.read(ya,q.nbytes),dtype=np.float32).reshape(S,Hq,D)
for s in range(S):
    md=float(np.max(np.abs(y[s]-exp[s])))
    print(f'seq{s} start={starts[s]} maxdiff={md:.3e} y00={y[s,0,0]:.5f} exp00={exp[s,0,0]:.5f}')
print('DONE')
