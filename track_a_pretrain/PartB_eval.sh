#!/bin/bash
#SBATCH --job-name=gesture_B_eval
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
from collections import defaultdict
import random
rng=random.Random(246)
exclude={r[k+'_pkey'] for r in rows for k in ('listener','speaker')}
groups=defaultdict(list)
for i,r in enumerate(ds.motion.features.rows):
    if r['group']!='train' or r['listener_mode']=='SILENT': continue
    if any(r[k+'_pkey'] in exclude or r[k]['incomplete_recording'] for k in ('speaker','listener')): continue
    groups[r['listener_pkey'],r['speaker_pkey'],r['listener_mode']].append(i)
pairs=defaultdict(list)
for (person,_,mode),pool in groups.items():
    rng.shuffle(pool)
    for i,j in zip(pool[::2],pool[1::2]):
        pairs[person].append((i,j))
people=sorted(pairs)
rng.shuffle(people)
for k in people: rng.shuffle(pairs[k])
selected=[(k,*pairs[k][j]) for j in range(2) for k in people if len(pairs[k])>j][:128]
if len(selected)<16 or len(people)<8: raise ValueError('Too few paired examples')
ids=[i for k,u,v in selected for i in (u,v)]
rows=[ds.motion.features.rows[i] for i in ids]
if len(set(ids))!=len(ids) or set(ids)&set(p['rows']): raise ValueError('Overlap')
b=pack(ds,ids)
out=Path(os.environ['BOUT'])
(out/'rows.json').write_text(json.dumps(ids))
np.savez(out/'input.npz',text=np.array([r['speaker']['text'] for r in rows]),
         person=np.array([people.index(r['listener_pkey']) for r in rows]),
         mode=np.array([r['listener_mode'] for r in rows]),
         **{k:b[k] for k in ('listener_motion','listener_valid','real_listener_audio','transcript_silent')})
print('Fresh spoken rows',len(ids),'listeners',len(set(r['listener_pkey'] for r in rows)))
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

def summarize(scores,person,mode):
    listeners=np.unique(person)
    means=np.stack([scores[person==k].mean(0) for k in listeners])
    names=['aligned','disabled','reverse','shift','other_window']
    result=dict(n=len(person),listeners=len(listeners),listener_mean_mse=dict(zip(names,means.mean(0).tolist())))
    rng=np.random.default_rng(53)
    idx=rng.integers(len(means),size=(4000,len(means)))
    for j,name in enumerate(names[1:],1):
        delta=means[:,j]-means[:,0]
        result[name+'_minus_aligned']=dict(mean=float(delta.mean()),ci95=np.percentile(delta[idx].mean(1),[2.5,97.5]).tolist(),listener_wins=int((delta>0).sum()))
    result['rows_by_mode']={k:int((mode==k).sum()) for k in np.unique(mode).tolist()}
    return result

@torch.no_grad()
def evaluate(m,adapter,b,text,device):
    z,valid,c,masks=prep(m,b,text)
    w=b['real_listener_audio']
    B=len(text)
    check(B%2==0 and not b['transcript_silent'].any(),'Expected paired spoken windows')
    ns=m.noise_scheduler
    check(m.predict_epsilon and getattr(ns.config,'prediction_type','epsilon')=='epsilon','Expected epsilon')
    use=torch.ones(B,dtype=torch.bool,device=device)
    conditions=[]
    for wa in (w,None,w.flip(1),w.roll(25,1),w[torch.arange(B,device=device)^1]):
        cond=list(c)
        residual=0
        if wa is not None: cond[1],residual=adapter(wa,cond[1],use)
        conditions.append((tuple(cond),residual))
    sums=torch.zeros(B,len(conditions),device=device,dtype=torch.float64)
    for fraction in (.1,.3,.5,.7,.9):
        t=torch.full((B,),int(fraction*ns.config.num_train_timesteps),device=device,dtype=torch.long)
        eps=torch.randn_like(z)
        noisy=ns.add_noise(z.clone(),eps,t)
        for j,(cond,residual) in enumerate(conditions):
            y=m.denoiser(sample=noisy+residual,timestep=t,encoder_hidden_states=cond,lengths=[128]*B,
                         return_dict=False,mem_mask_dict=masks)[0]
            check(y.shape==eps.shape,'Denoiser layout changed')
            sums[:,j]+=((y-eps).square().mean(-1).double()*valid).sum(1)/valid.sum(1)
    check(torch.isfinite(sums).all(),'Nonfinite losses')
    return (sums/5).cpu().numpy()

def main():
    work,out=Path(os.environ['BWORK']),Path(os.environ['BOUT'])
    a=read(work/f'runs/{int(os.environ["VERIFY_JOB"])}/partA.json')
    prev=work/f'runs/{int(os.environ["AUDIO_JOB"])}'
    ck=torch.load(prev/'adapter.pt',map_location='cpu',weights_only=True)
    check(ck['signature']==read(prev/'report.json')['signature'] and ck['step']==120,'Unexpected adapter')
    check(ck['signature']['manifest']==a['manifest'] and ck['signature']['diffusion']==a['sha256']['diffusion']
          and ck['signature']['pilot']==digest(work/f'runs/{int(os.environ["DATA_JOB"])}/pilot.json'),'Pilot mismatch')
    device=torch.device('cuda')
    m=load_native(a,read(work/f'runs/{int(os.environ["DATA_JOB"])}/inventory.json')).to(device).eval()
    adapter=AudioAdapter(512)
    adapter.load_state_dict(ck['adapter'],strict=True)
    adapter.to(device).eval()
    torch.manual_seed(832)
    scores=[]
    with np.load(out/'input.npz',allow_pickle=False) as src:
        person,mode=src['person'],src['mode']
        text=src['text'].tolist()
        arrays={k:src[k] for k in ['listener_motion','listener_valid','real_listener_audio','transcript_silent']}
        for start in range(0,len(text),16):
            ix=slice(start,start+16)
            batch={k:torch.from_numpy(v[ix]).to(device) for k,v in arrays.items()}
            scores.append(evaluate(m,adapter,batch,text[ix],device))
            print('Checked',min(start+16,len(text)),flush=True)
    data=np.concatenate(scores)
    np.save(out/'paired_mse.npy',data)
    report=summarize(data,person,mode)
    report.update(source_job=int(os.environ["AUDIO_JOB"]),split='train development subset excluding both pilot roles',timesteps=5)
    print(json.dumps(report,indent=2))
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False))
main()
PY
