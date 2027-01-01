#!/bin/bash
#SBATCH --job-name=gesture_B5
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
export BWORK="$SLURM_SUBMIT_DIR"
export BOUT="$BWORK/runs/$SLURM_JOB_ID"
root="${GESTURE_ROOT:?Set GESTURE_ROOT}"
mkdir "$BOUT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
trap 'rm -f "$BOUT/input.npz"' EXIT
(
cd "$root"
source "$root/setup_track_a.sh"
cd "$BWORK"
export PYTHONPATH="$SLURM_SUBMIT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"
python -u - <<'PY'
import json,os,hashlib,numpy as np
from pathlib import Path
from prepare import pack,TrackA
read=lambda p:json.loads(Path(p).read_text())
a=read(f'runs/{int(os.environ["VERIFY_JOB"])}/partA.json')
p=read(f'runs/{int(os.environ["DATA_JOB"])}/pilot.json')
if a['status']!='PART_A_PASS' or p['manifest']!=a['manifest']:raise ValueError('Wrong A11 or pilot')
ds=TrackA.open(Path(os.environ['PROJECT'])/'storage/cache/VERSION.txt')
ids=p['rows']
if ds.motion.version['manifest']!=a['manifest'] or len(set(ids))!=32 or len(ids)!=32:raise ValueError('Manifest/pilot changed')
rows=[ds.motion.features.rows[i] for i in ids]
if not all(r['group']=='train' for r in rows):raise ValueError('Non-train row')
import random
from collections import defaultdict
from schemas.constants import REACTION_CATEGORIES
rng=random.Random(503)
dev=read(f'runs/{int(os.environ["EVAL_JOB"])}/rows.json')
allrows=ds.motion.features.rows
def persons(ids):return {allrows[i][k+'_pkey'] for i in ids for k in ('listener','speaker')}
reserved=persons(dev)
if len(dev)!=256 or reserved&persons(ids) or any(allrows[i]['group']!='train' for i in dev): raise ValueError('Wrong dev split')
for u,v in zip(dev[::2],dev[1::2]):
    if any(allrows[u][k]!=allrows[v][k] for k in ('listener_pkey','speaker_pkey','listener_mode')): raise ValueError('Invalid pairs')
pools=defaultdict(list)
for i,r in enumerate(allrows):
    if r['group']!='train' or any(r[k+'_pkey'] in reserved or r[k]['incomplete_recording'] for k in ('speaker','listener')): continue
    pools[r['listener_pkey'],ds.items[i][1].category_mask,r['listener_mode']].append(i)
for pool in pools.values():rng.shuffle(pool)
keys=list(pools)
rng.shuffle(keys)
train=[]
while len(train)<384 and any(pools.values()):
    for k in keys:
        if pools[k]:train.append(pools[k].pop())
        if len(train)==384:break
if len(train)<32 or persons(train)&reserved:raise ValueError('Insufficient disjoint data')
rng.shuffle(train)
ids=train+dev
rows=[allrows[i] for i in ids]
people=sorted({r['listener_pkey'] for r in rows})
out=Path(os.environ['BOUT'])
(out/'rows.json').write_text(json.dumps(dict(train=train,dev=dev,categories=REACTION_CATEGORIES)))
fields=('listener_motion','listener_valid','real_listener_audio','transcript_silent','ocean','category','intensity','category_mask','intensity_mask')
arrays={k:[] for k in fields}
for n in range(0,len(ids),32):
    b=pack(ds,ids[n:n+32])
    for k in fields: arrays[k].append(b[k])
np.savez(out/'input.npz',text=np.array([r['speaker']['text'] for r in rows]),
         person=np.array([people.index(r['listener_pkey']) for r in rows]),ntrain=len(train),
         **{k:np.concatenate(v) for k,v in arrays.items()})
print('Disjoint train/dev',len(train),len(dev))
PY
)
cd "$root"
source "$root/setup.sh"
cd "$BWORK"
export HF_HOME="$root/models/huggingface" TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1 WANDB_MODE=disabled
export HF_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/hub" CF_ROOT="$PARTNER/baseline_convofusion"
mkdir -p "$HF_HUB_CACHE"
export TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
export PYTHONPATH="$SLURM_SUBMIT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"
python -u - <<'PY'
import time,math,os,sys,json,hashlib,random
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

def check(ok,msg):
    if not ok: raise RuntimeError(msg)
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def read(p): return json.loads(p.read_text())
def load_native(a,inventory):
    root=Path(os.environ['CF_ROOT'])
    sys.path.insert(0,str(root))
    os.chdir(root)
    from omegaconf import OmegaConf
    from convofusion.models.get_model import get_model
    paths={}
    for name in ('config','diffusion','vae'):
        p,=[x['path'] for x in inventory[name] if x['sha256']==a['sha256'][name]]
        check(digest(p)==a['sha256'][name],name+' changed')
        paths[name]=p
    t5=Path(a['t5_path'])
    check(digest(t5/'model.safetensors')=='a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4','Unexpected T5')
    cfg=OmegaConf.load(paths['config'])
    cfg.TRAIN.PRETRAINED_VAE=paths['vae']
    cfg.TEST.CHECKPOINTS=paths['diffusion']
    cfg.DATASET.NFEATS,cfg.DATASET.NJOINTS=189,63
    OmegaConf.update(cfg,'model.text_encoder.params.modelpath',str(t5),force_add=True)
    class Data:
        nfeats,njoints=189,63
        def renorm2ori(self,x):return x
        def rep6d2joints(self,x):return x.reshape(x.shape[0],x.shape[1],63,3)
    m=get_model(cfg,Data()).cpu().eval()
    def state(name):
        d=torch.load(paths[name],map_location='cpu',weights_only=True)
        d=d.get('state_dict',d)
        return {k.removeprefix('module.'):v for k,v in d.items()}
    d=state('diffusion')
    for k,v in state('vae').items():
        if not k.startswith('vae.'): k='vae.'+k
        check(k not in d or torch.equal(v,d[k]),'Conflicting VAE')
        d[k]=v
    enc=m.get_submodule(a['t5_module'])
    ids=set(map(id,enc.parameters()))
    check(len(ids)==a['t5_verified'] and not any(p.requires_grad for p in enc.parameters()),'T5 changed')
    for n,v in m.named_parameters(remove_duplicate=False):
        if id(v) in ids: d.setdefault(n,v.detach())
    nn.Module.load_state_dict(m,d,strict=True)
    check(sum(p.numel() for p in m.parameters())==a['native_parameters'],'Architecture changed')
    m.requires_grad_(False)
    return m

class AudioAdapter(nn.Module):
    # Use the pretrained listener-audio cross-attention with time-aligned residual memory.
    def __init__(self,width):
        super().__init__()
        self.input=nn.Sequential(nn.LayerNorm(768),nn.Linear(768,128),nn.GELU())
        self.local=nn.Conv1d(128,128,5,padding=2)
        self.aligned=nn.Linear(128,128)
        nn.init.zeros_(self.aligned.weight)
        nn.init.zeros_(self.aligned.bias)
        self.head=nn.Linear(128,width)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
    def forward(self,w,base,enabled):
        x=self.input(w)
        x=F.interpolate(x.transpose(1,2),size=100,mode='linear',align_corners=False)
        h=(x+F.gelu(self.local(x))).transpose(1,2)
        chunks=F.pad(h,(0,0,0,28)).reshape(-1,8,16,128).mean(2)
        aligned=self.aligned(chunks).repeat_interleave(2,1)
        return (base+F.pad(self.head(h),(0,0,0,28))*enabled[:,None,None],
                aligned*enabled[:,None,None])

def prep(m,b,text):
    B=len(text)
    x=b['listener_motion']
    ok=b['listener_valid']
    check(x.shape==(B,100,189) and ok.any(1).all(),'Bad motion')
    idx=torch.arange(100,device=x.device)
    nearest=(idx[:,None]-idx).abs()[None].expand(B,-1,-1).masked_fill(~ok[:,None,:],999).argmin(-1)
    x=x.gather(1,nearest[:,:,None].expand(-1,-1,189))
    padded=torch.cat([x,x[:,-1:].expand(-1,28,-1)],1)
    z,dist,_=m.vae.encode(padded,[128]*B)
    check(tuple(z.shape)==(2,B,8,128),'VAE layout differs '+str(z.shape))
    z=dist.mean.reshape_as(z).permute(1,2,0,3).reshape(B,16,-1).contiguous()
    # Omit chunks that contain any invalid or padded target frame from direct loss.
    valid=F.pad(ok,(0,28),value=False).reshape(B,8,16).all(-1).repeat_interleave(2,1)
    check(valid.any(1).all(),'Empty latent supervision')
    ta=m.text_audio_encoder
    sp,sm,_=ta.text_encoder([s.strip() or '-'*10 for s in text],return_map=False)
    ls,lm,_=ta.text_encoder(['-'*10]*B,return_map=False)
    nmel=ta.audio_encoder.main[0].in_features
    mel=x.new_full((B,128,nmel),-90.)
    mel[...,40:45]=0.
    base=ta.audio_encoder(mel)
    cond=m.condition_fuser(sp,base,ls,x.new_full((B,8),2,dtype=torch.long),[0]*B)
    check(len(cond)==5 and cond[1].shape==base.shape,'Unexpected fuser')
    check(torch.isfinite(z).all(),'Nonfinite latent')
    return z,valid,cond,dict(spkemb=~sm,tlsn=~lm,alsn=None)

# Conditioning pilot. The audio adapter and all native modules stay frozen.
class Branch(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,512))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
    def forward(self,x):
        return (self.net(x)-self.net(torch.zeros_like(x)))[:,None,:]

def paired(diff,who):
    means=np.asarray([diff[who==k].mean() for k in np.unique(who)])
    if not len(means):return None
    ci=None
    if len(means)>=8:
        boot=np.random.default_rng(52).choice(means,(3000,len(means))).mean(1)
        ci=np.percentile(boot,[2.5,97.5]).tolist()
    return dict(delta=float(means.mean()),ci95=ci,listeners=len(means),wins=int((means>0).sum()))

def run(m,ad,b,text,who,n,out,device,steps=120):
    m.eval().requires_grad_(False)
    ad.eval().requires_grad_(False)
    ns=m.noise_scheduler
    check(m.predict_epsilon and getattr(ns.config,'prediction_type','epsilon')=='epsilon','Expected epsilon')
    T=ns.config.num_train_timesteps
    train=torch.arange(n,device=device)
    dev=torch.arange(n,len(text),device=device)
    check(len(dev)%2==0 and not b['transcript_silent'][dev].any(),'Expected spoken pairs')
    known=b['category_mask'].bool()
    im=b['intensity_mask'].bool()
    check(not (im & ~known).any() and known[:n].any(),'Bad supervision')
    cat=F.one_hot(b['category'].long().clamp_min(0),10).float()*known[:,None]
    rx=torch.cat((cat,(b['intensity']*im)[:,None],im.float()[:,None]),1)
    ocean=(b['ocean']-b['ocean'][:n].mean(0))*4
    persona,reaction=Branch(5).to(device),Branch(12).to(device)
    with torch.no_grad():
        parts=[prep(m,{k:v[i:i+16] for k,v in b.items()},text[i:i+16]) for i in range(0,len(text),16)]
        z,valid=[torch.cat([p[j] for p in parts]) for j in (0,1)]
        width=max(p[2][0].shape[1] for p in parts)
        sp=torch.cat([F.pad(p[2][0],(0,0,0,width-p[2][0].shape[1])) for p in parts])
        sm=torch.cat([F.pad(p[3]['spkemb'],(0,width-p[3]['spkemb'].shape[1]),value=True) for p in parts])
        c=[sp]+[torch.cat([p[2][j] for p in parts]) for j in range(1,5)]
        lm=torch.cat([p[3]['tlsn'] for p in parts])
        del parts
        w=b['real_listener_audio']
        active=~b['transcript_silent']
        fixed=w[:n][active[:n]].mean((0,1),keepdim=True)
        aud=ad(w,c[1],active)
    people=np.unique(who[n:])
    swaps=dict(zip(people,np.roll(people,1)))
    alt=torch.tensor([np.flatnonzero(who==swaps[k])[0] for k in who[n:]],device=device)
    labeled=train[known[:n]]
    print('Train',n,'labeled',len(labeled),'dev labeled',int(known[n:].sum()),flush=True)
    def predict(i,x,t,kind):
        cond=[v[i] for v in c]
        r=0
        if kind=='fixed' or kind=='other':
            a=fixed.expand(len(i),199,768) if kind=='fixed' else w[n+((i-n)^1)]
            cond[1],r=ad(a,cond[1],active[i])
        elif kind!='disabled':
            cond[1],r=aud[0][i],aud[1][i]
        if kind in ('persona','swap','joint','p_train','r_train'):
            val=persona(ocean[alt[i-n] if kind=='swap' else i])
            if kind=='p_train':val=val*(torch.rand(len(i),1,1,device=device)>.15)
            cond[4]=cond[4]+val
        if kind in ('joint','r_train'):
            val=reaction(rx[i])*known[i,None,None]
            if kind=='r_train':val=val*(torch.rand(len(i),1,1,device=device)>.15)
            cond[3]=cond[3]+val
        return m.denoiser(sample=x+r,timestep=t,encoder_hidden_states=tuple(cond),lengths=[128]*len(i),
            return_dict=False,mem_mask_dict=dict(spkemb=sm[i],tlsn=lm[i],alsn=None))[0]
    def loss(i,x,t,eps,k):
        y=predict(i,x,t,k)
        return ((y-eps).square().mean(-1)*valid[i]).sum(1)/valid[i].sum(1)
    for branch,kind,idx in [(persona,'p_train',train),(reaction,'r_train',labeled)]:
        opt=torch.optim.AdamW(branch.parameters(),lr=.001)
        for j in range(steps):
            i=idx[torch.randint(len(idx),(16,),device=device)]
            t=torch.randint(T,(len(i),),device=device)
            eps=torch.randn_like(z[i])
            x=ns.add_noise(z[i],eps,t)
            opt.zero_grad(set_to_none=True)
            v=loss(i,x,t,eps,kind).mean()
            v.backward()
            g=nn.utils.clip_grad_norm_(branch.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if (j+1)%40==0: print(kind,j+1,float(v.detach()),float(g),flush=True)
        branch.requires_grad_(False)
        check(branch.net[-1].weight.abs().max()>0,'Branch did not update')
    torch.save(dict(persona=persona.state_dict(),reaction=reaction.state_dict(),center=b['ocean'][:n].mean(0),
                    audio_job=int(os.environ["AUDIO_JOB"]),steps=steps),out/'branches.pt')
    kinds=['disabled','fixed','other','aligned','persona','swap','joint']
    torch.manual_seed(832)
    with torch.no_grad():
        values=[]
        for i in dev.split(16):
            acc=[]
            for f in (.1,.3,.5,.7,.9):
                t=torch.full((len(i),),int(f*T),device=device,dtype=torch.long)
                eps=torch.randn_like(z[i])
                x=ns.add_noise(z[i],eps,t)
                acc.append(torch.stack([loss(i,x,t,eps,k) for k in kinds]))
            values.append(torch.stack(acc).mean(0))
        scores=torch.cat(values,1).cpu().numpy().astype(float)
    check(np.isfinite(scores).all(),'Invalid scores')
    d=dict(zip(kinds,scores))
    np.savez(out/'scores.npz',**d)
    mask=known[n:].cpu().numpy()
    check(np.allclose(d['persona'][~mask],d['joint'][~mask],atol=1e-6),'Reaction mask error')
    metrics={k:paired(d[a]-d[bname],who[n:]) for k,a,bname in [
       ('disabled_minus_audio','disabled','aligned'),('fixed_minus_audio','fixed','aligned'),
       ('other_minus_audio','other','aligned'),('audio_minus_persona','aligned','persona'),
       ('swapped_minus_persona','swap','persona')]}
    metrics['persona_minus_joint_labeled_only']=paired((d['persona']-d['joint'])[mask],who[n:][mask])
    report=dict(train=n,train_listeners=len(np.unique(who[:n])),dev=len(dev),dev_listeners=len(people),
                train_cards=len(labeled),dev_cards=int(mask.sum()),steps_per_branch=steps,
                positive_favors_matched_condition=metrics,peak_GiB=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None)
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
    print(json.dumps(report,indent=2))

def main():
    work,out=Path(os.environ['BWORK']),Path(os.environ['BOUT'])
    a=read(work/f'runs/{int(os.environ["VERIFY_JOB"])}/partA.json')
    prev=work/f'runs/{int(os.environ["AUDIO_JOB"])}'
    ck=torch.load(prev/'adapter.pt',map_location='cpu',weights_only=True)
    check(ck['signature']==read(prev/'report.json')['signature'] and ck['step']==120 and
          ck['signature']['manifest']==a['manifest'] and ck['signature']['diffusion']==a['sha256']['diffusion']
          and ck['signature']['pilot']==digest(work/f'runs/{int(os.environ["DATA_JOB"])}/pilot.json'),'Pilot mismatch')
    device=torch.device('cuda')
    m=load_native(a,read(work/f'runs/{int(os.environ["DATA_JOB"])}/inventory.json')).to(device)
    ad=AudioAdapter(512)
    ad.load_state_dict(ck['adapter'],strict=True)
    ad.to(device)
    torch.manual_seed(503)
    with np.load(out/'input.npz',allow_pickle=False) as src:
        b={k:torch.from_numpy(src[k]).to(device) for k in src.files if k not in ('person','text','ntrain')}
        run(m,ad,b,src['text'].tolist(),src['person'],int(src['ntrain']),out,device)
main()
PY
