#!/bin/bash
#SBATCH --job-name=gesture_B1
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
b=pack(ds,ids)
out=Path(os.environ['BOUT'])
np.savez(out/'input.npz',text=np.array([r['speaker']['text'] for r in rows]),
         **{k:b[k] for k in ('listener_motion','listener_valid','real_listener_audio','transcript_silent')})
print('Prepared 32 training rows. Valid frames:',b['listener_valid'].sum())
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

def pilot(m,b,text,out,device,steps,bs,signature,resume=None):
    def sync():
        if device.type=='cuda':torch.cuda.synchronize()
    B=len(text)
    m.eval().requires_grad_(False)
    with torch.no_grad(): z,valid,c,masks=prep(m,b,text)
    w=b['real_listener_audio']
    active=~b['transcript_silent']
    check(w.shape==(B,199,768) and active.any(),'Bad audio')
    adapter=AudioAdapter(c[1].shape[-1]).to(device)
    opt=torch.optim.AdamW(adapter.parameters(),lr=0.0003)
    ns=m.noise_scheduler
    mode=getattr(ns.config,'prediction_type','epsilon' if m.predict_epsilon else 'sample')
    check(mode in ('epsilon','sample','v_prediction'),'Unknown scheduler target')
    T=ns.config.num_train_timesteps
    print('Native latent',tuple(z.shape),'valid tokens',int(valid.sum()),'target',mode,flush=True)
    def pred(i,noisy,t,kind):
        cond=[v[i] for v in c]
        if kind!='base':
            wa=w[i]
            if kind=='reverse':wa=wa.flip(1)
            if kind=='shift':wa=F.pad(wa[:,:-25],(0,0,25,0))
            use=active[i]
            if kind=='train':use=use & (torch.rand(len(i),device=device)>.15)
            cond[1],residual=adapter(wa,cond[1],use)
            noisy=noisy+residual
        mask={k:v[i] if v is not None else None for k,v in masks.items()}
        return m.denoiser(sample=noisy.clone(),timestep=t,encoder_hidden_states=tuple(cond),
            lengths=[128]*len(i),return_dict=False,mem_mask_dict=mask)[0]
    def inputs(i,t,eps):
        zz=z[i]
        noisy=ns.add_noise(zz.clone(),eps,t)
        target=eps if mode=='epsilon' else zz if mode=='sample' else ns.get_velocity(zz,eps,t)
        return noisy,target
    times=torch.linspace(.1,.9,B,device=device).mul(T-1).long()
    eps=torch.randn_like(z)
    @torch.no_grad()
    def evaluate():
        allpred={}
        for k in ('base','audio','reverse','shift'):
            chunks=[]
            for i in torch.arange(B,device=device).split(bs):
                x,y=inputs(i,times[i],eps[i])
                chunks.append(pred(i,x,times[i],k))
            allpred[k]=torch.cat(chunks)
        target=inputs(torch.arange(B,device=device),times,eps)[1]
        scores={}
        for k,p in allpred.items():
            check(p.shape==target.shape and torch.isfinite(p).all(),'Nonfinite prediction')
            scores[k+'_spoken_mse']=float((p-target).square()[valid & active[:,None]].mean())
        scores['max_audio_delta']=float((allpred['base']-allpred['audio']).abs().max())
        if (~active).any():
            check(torch.allclose(allpred['base'][~active],allpred['audio'][~active],atol=1e-5,rtol=1e-5),'Silence mismatch')
        return scores
    before=evaluate()
    check(before['max_audio_delta']<1e-5,'Initial adapter changes native output')
    print('Before',before,flush=True)
    start=0
    if resume:
        ck=torch.load(resume,map_location='cpu',weights_only=True)
        check(ck['signature']==signature,'Resume inputs changed')
        adapter.load_state_dict(ck['adapter'],strict=True)
        opt.load_state_dict(ck['optimizer'])
        start=ck['step']
        torch.set_rng_state(ck['rng'])
        if device.type=='cuda':torch.cuda.set_rng_state(ck['gpu_rng'])
    check(steps>start,'Increase STEPS above saved step')
    versions=[p._version for p in m.parameters()]
    sync()
    begin=time.perf_counter()
    warm=min(10,(steps-start)//3)
    for j in range(start+1,steps+1):
        if j==start+warm+1:
            sync()
            tick=time.perf_counter()
        i=torch.randperm(B,device=device)[:bs]
        t=torch.randint(T,(len(i),),device=device)
        x,y=inputs(i,t,torch.randn_like(z[i]))
        opt.zero_grad(set_to_none=True)
        p=pred(i,x,t,'train')
        loss=(p-y).square()[valid[i]].mean()
        loss.backward()
        grad=nn.utils.clip_grad_norm_(adapter.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if j%20==0 or j in (start+1,steps):
            print(j,'loss',float(loss.detach()),'grad',float(grad),flush=True)
        if j%40==0 or j==steps:
            torch.save(dict(signature=signature,step=j,adapter=adapter.state_dict(),optimizer=opt.state_dict(),
                 rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state() if device.type=='cuda' else None),out/'tmp.pt')
            os.replace(out/'tmp.pt',out/'adapter.pt')
    sync()
    elapsed=time.perf_counter()-tick
    check(versions==[p._version for p in m.parameters()] and all(p.grad is None for p in m.parameters()),'Backbone changed')
    saved=torch.load(out/'adapter.pt',map_location='cpu',weights_only=True)
    restored=AudioAdapter(c[1].shape[-1]).to(device)
    restored.load_state_dict(saved['adapter'],strict=True)
    check(all(torch.equal(p,q) for p,q in zip(adapter.parameters(),restored.parameters())),'Reload mismatch')
    after=evaluate()
    status='PILOT_SIGNAL' if after['audio_spoken_mse']<min(after[k+'_spoken_mse'] for k in ('base','reverse','shift')) else 'REVIEW'
    # Short native DDPM decode. Use the same randomness for both conditions.
    @torch.no_grad()
    def generate(kind):
        take=active.nonzero().flatten()[:2]
        torch.manual_seed(719)
        m.scheduler.set_timesteps(25)
        x=torch.randn_like(z[take])*m.scheduler.init_noise_sigma
        for t in m.scheduler.timesteps:
            t=torch.as_tensor(t,device=device,dtype=torch.long)
            noise=pred(take,x,t.expand(len(take)),kind)
            x=m.scheduler.step(noise,int(t),x).prev_sample
        sequence=x.reshape(len(take),8,2,128).permute(2,0,1,3).contiguous()
        decoded=m.vae.decode(sequence,[128]*len(take))[:,:100]
        check(decoded.shape==(len(take),100,189) and torch.isfinite(decoded).all(),'Bad decoded motion')
        return decoded.cpu().numpy()
    off=generate('base')
    on=generate('audio')
    np.savez(out/'motion.npz',base=off,audio=on,indices=active.nonzero().flatten()[:2].cpu().numpy())
    report=dict(decode_rms_delta=float(np.square(off-on).mean()**.5),status=status,before=before,after=after,steps=steps,batch_size=bs,
      seconds_per_cached_step=elapsed/(steps-start-warm),trainable=sum(p.numel() for p in adapter.parameters()),
      peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30 if device.type=='cuda' else None,
      target=mode,signature=signature,torch=str(torch.__version__))
    print(json.dumps(report,indent=2))
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
def main():
    work,out=Path(os.environ['BWORK']),Path(os.environ['BOUT'])
    check(torch.cuda.is_available(),'No GPU visible. Check allocation and environment.')
    device=torch.device('cuda')
    print(torch.cuda.get_device_name(),torch.__version__,flush=True)
    a=read(work/f'runs/{int(os.environ["VERIFY_JOB"])}/partA.json')
    inv=read(work/f'runs/{int(os.environ["DATA_JOB"])}/inventory.json')
    steps=int(os.environ.get('STEPS','120'))
    bs=int(os.environ.get('BATCH','8'))
    check(1<=bs<=32 and 1<=steps<=2000,'Pilot only')
    resume=os.environ.get('RESUME')
    if resume: resume=str(Path(resume).resolve())
    torch.manual_seed(42)
    model=load_native(a,inv).to(device)
    print('Strict load OK. Frozen parameters:',sum(p.numel() for p in model.parameters()),flush=True)
    with np.load(out/'input.npz',allow_pickle=False) as raw:
        text=raw['text'].tolist()
        batch={k:torch.from_numpy(raw[k]).to(device) for k in raw.files if k!='text'}
    h=hashlib.sha256()
    for k in sorted(batch): h.update(batch[k].cpu().numpy().tobytes())
    h.update(json.dumps(text).encode())
    sig=dict(manifest=a['manifest'],diffusion=a['sha256']['diffusion'],pilot=digest(work/f'runs/{int(os.environ["DATA_JOB"])}/pilot.json'),data=h.hexdigest(),batch=bs)
    torch.manual_seed(42)
    pilot(model,batch,text,out,device,steps,bs,sig,resume)
main()
PY
