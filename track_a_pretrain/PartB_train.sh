#!/bin/bash
#SBATCH --job-name=gesture_train
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
export BWORK="$SLURM_SUBMIT_DIR"
export BOUT="$BWORK/runs/$SLURM_JOB_ID"
root="${GESTURE_ROOT:?Set GESTURE_ROOT}"
mkdir "$BOUT"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
export CACHE8="$BOUT/batches"
mkdir "$CACHE8"
trap 'rm -f "$CACHE8"/*.npy "$CACHE8/text.json"' EXIT
export RESUME_JOB="${RESUME_JOB:-}"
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

from scripts.validate_manifest import held_out
import shutil
rows=ds.motion.features.rows
train=[i for i,r in enumerate(rows) if r['group']=='train']
val=[i for i,r in enumerate(rows) if r['group']=='val']
if (len(train),len(val))!=(22795,4500):raise RuntimeError('Unexpected split')
if any(held_out(rows[i][k+'_pkey']) for k in ('listener','speaker') for i in train):raise RuntimeError('Leakage')
ids=train+val
names=[rows[i]['listener_pkey'] for i in ids]
held=[held_out(k) for k in names]
if sum(held)!=2695 or len(set(k for k,h in zip(names,held) if h))!=18:raise RuntimeError('Wrong held-out set')
out=Path(os.environ['BOUT'])
cache=Path(os.environ['CACHE8'])
if shutil.disk_usage(cache).free<20*2**30:raise RuntimeError('Need 20 GiB free scratch space')
(out/'rows.json').write_text(json.dumps(dict(ids=ids,n=len(train),held=held,person=np.unique(names,return_inverse=True)[1].tolist(),manifest=a['manifest'])))
(cache/'text.json').write_text(json.dumps([rows[i]['speaker']['text'] for i in ids]))
arrays={}
for j in range(0,len(ids),32):
    b=pack(ds,ids[j:j+32])
    for k in ('listener_motion','listener_valid','real_listener_audio','transcript_silent','ocean'):
        x=np.asarray(b[k])
        if j==0: arrays[k]=np.lib.format.open_memmap(cache/(k+'.npy'),mode='w+',dtype=x.dtype,shape=(len(ids),*x.shape[1:]))
        arrays[k][j:j+len(x)]=x
    if j%1024==0:print('Packed',j,'/',len(ids))
for a in arrays.values():a.flush()
print('Packed all windows')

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

# Train both adapters with frozen native modules.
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


def run(m,ad,b,text,who,n,out,device,held,signature,resume=None,epochs=5,batch=16):
    m.eval().requires_grad_(False)
    ad.train().requires_grad_(True)
    ns=m.noise_scheduler
    check(m.predict_epsilon and getattr(ns.config,'prediction_type','epsilon')=='epsilon','Expected epsilon')
    T=ns.config.num_train_timesteps
    people,first,inv=np.unique(who[:n],return_index=True,return_inverse=True)
    dp,df,di=np.unique(who[n:],return_index=True,return_inverse=True)
    check(not set(people)&set(who[held]),'Held-out overlap')
    traits=torch.from_numpy(np.array(b['ocean'])).to(device)
    check(torch.isfinite(traits).all() and traits.min()>=0 and traits.max()<=1,'OCEAN range')
    for start,idx,idx2 in ((0,first,inv),(n,df,di)):
        check(torch.equal(traits[start:start+len(idx2)],traits[(start+idx[idx2]).tolist()]),'OCEAN varies within listener')
    unique=traits[first.tolist()]
    center=unique.mean(0)
    ocean=(traits-center)*4
    net=Branch(5).to(device)
    params=list(net.parameters())+list(ad.parameters())
    def optimizer():
        return torch.optim.AdamW([dict(params=net.parameters(),lr=.001),dict(params=ad.parameters(),lr=.0001)])
    opt=optimizer()
    def sync():
        if device.type=='cuda': torch.cuda.synchronize()
    def forward(i,j,evaluate=False):
        torch.manual_seed(8000+j)
        with torch.no_grad():
            z,valid,c,mask=prep(m,{k:torch.from_numpy(v[i]).to(device) for k,v in b.items() if k.startswith('listener_')},[text[k] for k in i])
            t=torch.randint(T,(len(i),),device=device)
            eps=torch.randn_like(z)
            x=ns.add_noise(z,eps,t)
        enabled=~torch.from_numpy(b['transcript_silent'][i]).to(device)
        if not evaluate:enabled=enabled & (torch.rand(len(i),device=device)>.25)
        audio,res=ad(torch.from_numpy(b['real_listener_audio'][i]).to(device),c[1],enabled)
        def err(offset,use):
            cond=list(c)
            cond[4]=cond[4]+offset
            if use:cond[1]=audio
            y=m.denoiser(sample=x+res if use else x.clone(),timestep=t,encoder_hidden_states=tuple(cond),
                 lengths=[128]*len(i),return_dict=False,mem_mask_dict=mask)[0]
            return ((y-eps).square().mean(-1)*valid).sum(1)/valid.sum(1)
        matched=net(ocean[i])
        if not evaluate:return err(matched,True).mean()
        avg=net(ocean[first.tolist()]).mean(0,keepdim=True)
        return torch.stack([err(v,a) for a in (True,False) for v in (matched,avg)])

    per=math.ceil(n/batch)
    start=0
    best=float('inf')
    history=[]
    partial=0.
    signature=dict(signature,batch=batch,per=per,version=1)
    def save(file,step):
        tmp=out/(file+'.tmp')
        torch.save(dict(step=step,signature=signature,adapter=ad.state_dict(),persona=net.state_dict(),
           optimizer=opt.state_dict(),center=center,scale=4,history=history,best=best,partial=partial),tmp)
        os.replace(tmp,out/file)
    if resume:
        import shutil
        state=torch.load(resume/'latest.pt',map_location='cpu',weights_only=True)
        check(state['signature']==signature and torch.equal(state['center'],center.cpu()),'Resume mismatch')
        net.load_state_dict(state['persona'])
        ad.load_state_dict(state['adapter'])
        opt.load_state_dict(state['optimizer'])
        start,best,history,partial=[state[k] for k in ('step','best','history','partial')]
        if history:shutil.copyfile(resume/'best.pt',out/'best.pt')
        print('Resuming from',start)
    check(start<epochs*per,'Run already finished')
    save('latest.pt',start)
    for epoch in range(start//per,epochs):
        ad.train()
        net.train()
        order=np.random.default_rng(450+epoch).permutation(n)
        sync()
        tick=time.perf_counter()
        firststep=max(start,epoch*per)
        for j in range(firststep,(epoch+1)*per):
            off=(j%per)*batch
            i=order[off:off+batch].tolist()
            opt.zero_grad(set_to_none=True)
            loss=forward(i,j)
            check(torch.isfinite(loss),'Nonfinite loss')
            loss.backward()
            for module in (net,ad):nn.utils.clip_grad_norm_(module.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            partial+=float(loss.detach())*len(i)
            if (j+1)%100==0:
                print('Epoch',epoch+1,'step',j+1,'/',epochs*per,'mean loss',partial/min(off+batch,n),'sec/step',(time.perf_counter()-tick)/(j+1-firststep))
                if (j+1)%per:save('latest.pt',j+1)
        sync()
        elapsed=time.perf_counter()-tick
        ad.eval()
        net.eval()
        with torch.no_grad():
            scores=torch.cat([forward(list(range(k,min(k+batch,len(text)))),100000+k,True) for k in range(n,len(text),batch)],1).cpu().numpy()
        check(np.isfinite(scores).all(),'Nonfinite validation')
        mask=held[n:]
        def metrics(idx):
            w=who[n:][idx]
            a,h,z,q=scores[:,idx]
            return dict(rows=len(w),listeners=len(set(w)),recorded_audio_mse=float(a.mean()),
               no_audio_mse=float(z.mean()),no_audio_listener_mse=float(np.mean([z[w==u].mean() for u in np.unique(w)])),
               recorded_mean_minus_matched=paired(h-a,w),no_audio_mean_minus_matched=paired(q-z,w))
        result=dict(epoch=epoch+1,train_mse=partial/n,seconds_per_step=elapsed/((epoch+1)*per-firststep),
             held_out=metrics(mask),remaining_val=metrics(~mask),validation_seconds=time.perf_counter()-tick-elapsed)
        history.append(result)
        partial=0.
        score=result['held_out']['no_audio_listener_mse']
        if score<best:
            best=score
            save('best.pt',(epoch+1)*per)
        save('latest.pt',(epoch+1)*per)
        report=dict(status='COMPLETE' if epoch+1==epochs else 'RUNNING',train=n,val=len(di),steps=(epoch+1)*per,
          best_held_out_no_audio_mse=best,history=history)
        (out/'report.tmp').write_text(json.dumps(report,indent=2,allow_nan=False))
        os.replace(out/'report.tmp',out/'report.json')
        print(json.dumps(result),flush=True)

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

    cache=Path(os.environ['CACHE8'])
    data=read(out/'rows.json')
    b={k.stem:np.load(k,mmap_mode='r',allow_pickle=False) for k in cache.glob('*.npy')}
    job=os.environ.get('RESUME_JOB','')
    check(not job or job.isdigit(),'Invalid resume job')
    run(m,ad,b,read(cache/'text.json'),np.asarray(data['person']),data['n'],out,device,np.asarray(data['held']),
        dict(rows=digest(out/'rows.json'),native=a['sha256'],audio=digest(prev/'adapter.pt')),
        work/'runs'/job if job else None)
main()
PY
