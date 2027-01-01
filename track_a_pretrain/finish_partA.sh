#!/bin/bash
#SBATCH --job-name=gesture_A11
#SBATCH --partition=shared
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=logs/%j.out
#SBATCH --error=logs/%j.err
set -eo pipefail
umask 077
work="$SLURM_SUBMIT_DIR"
root="${GESTURE_ROOT:?Set GESTURE_ROOT}"
cd "$root"
source "$root/setup.sh"
cd "$work"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
if [ -d "$PARTNER/models/hf/hub" ]; then export HF_HOME="$PARTNER/models/hf"; fi
export CF_ROOT="$PARTNER/baseline_convofusion"
export PYTHONPATH="$SLURM_SUBMIT_DIR/..${PYTHONPATH:+:$PYTHONPATH}"
python -u - <<'PY'
import os,sys,json,hashlib,traceback
from pathlib import Path
from collections import Counter
work=Path.cwd()
old=work/f'runs/{int(os.environ["DATA_JOB"])}'
retry=work/f'runs/{int(os.environ["TIMING_JOB"])}'
out=work/'runs'/os.environ['SLURM_JOB_ID']
out.mkdir(exist_ok=False)
report={'status':'INCOMPLETE','data_job':int(os.environ["DATA_JOB"]),'timing_job':int(os.environ["TIMING_JOB"]),'training_started':False}
def save():
    (out/'partA.json').write_text(json.dumps(report,indent=2)+'\n')
def check(ok,msg):
    if not ok: raise ValueError(msg)
def read(p): return json.loads(p.read_text())
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()
def data():
    s=read(old/'summary.json')
    t=read(retry/'timing.json')
    p=read(old/'pilot.json')
    check(s['errors']==["data ModuleNotFoundError No module named 'soundfile'"] and s['full'] and s['rows_read']==27295,'Prior run differs')
    check(s['listener_frames_valid']+s['listener_frames_masked']==2729500,'Frame count')
    check(s['split']['held_out_in_training']==0 and s['split']['rows']=={'train':22795,'val':4500},'Split')
    check(t['previous_job']==int(os.environ["DATA_JOB"]) and s['manifest']==t['manifest']==p['manifest'] and len(set(p['rows']))==32,'Manifest or pilot')
    check(t['result']=='TIMING_OK' and t['role_windows']==54590 and t['above_40ms']==0 and read(retry/'timing_review.json')==[],'Timing')
    master=Path(os.environ['PROJECT'])/'storage/cache/VERSION.txt'
    check(sha(master)==s['version_sha256'],'Master changed')
    check(sha(Path(read(master)['paths']['source'])/'manifest_subset.csv')==s['manifest'],'Manifest changed')
    report.update(data='PASS',manifest=s['manifest'],split=s['split'],pilot_rows=32,timing=t)
    save()
def verify():
    inv=read(old/'inventory.json')
    paths={}
    for k in ('config','vae','diffusion','custom'):
        rows=inv[k]
        if k=='custom': rows=[r for r in rows if Path(r['path']).name=='stage4_sanity_overfit.pt']
        check(len(rows)==1,'Ambiguous or missing '+k)
        row=rows[0]
        file=Path(row['path'])
        check(file.stat().st_size==row['bytes'] and sha(file)==row['sha256'],k+' changed since data audit')
        paths[k]=str(file)
    report['inventory']='PASS'
    report['sha256']={k:sha(Path(v)) for k,v in paths.items()}
    save()
    import torch
    report['torch']=str(torch.__version__)
    def state(k):
        x=torch.load(paths[k],map_location='cpu',weights_only=True)
        for key in ('state_dict','model_state'):
            if key in x: x=x[key]; break
        check(isinstance(x,dict) and len(x)>0,k+' invalid state')
        if all(n.startswith('module.') for n in x): x={n[7:]:v for n,v in x.items()}
        report[k+'_prefixes']=dict(Counter(n.split('.')[0] for n in x))
        save()
        return x
    custom=state('custom')
    report['stage4_custom_signature']=all(any(n.startswith(prefix+'.') for n in custom) for prefix in
        ('base_backbone','noisy_in_proj','lsn_audio_xattn','persona_xattn','reaction_xattn'))
    report['stage4_tensor_elements']=sum(v.numel() for v in custom.values() if torch.is_tensor(v))
    save()
    diff=state('diffusion')
    vae=state('vae')
    root=Path(os.environ['CF_ROOT'])
    os.chdir(root)
    sys.path[:0]=[str(root),str(root/'quant_eval')]
    from omegaconf import OmegaConf
    from convofusion.models.get_model import get_model
    class Data:
        nfeats=189
        njoints=63
        def renorm2ori(self,x):return x
        def rep6d2joints(self,x):
            if x.ndim==4:return x
            return x.reshape(*x.shape[:2],63,3)
    cfg=OmegaConf.load(paths['config'])
    cfg.TRAIN.PRETRAINED_VAE=paths['vae']
    cfg.TEST.CHECKPOINTS=paths['diffusion']
    cfg.DATASET.NFEATS=189
    cfg.DATASET.NJOINTS=63
    model=get_model(cfg,Data()).cpu().eval()
    report['native_type']=type(model).__name__
    keys=model.state_dict()
    params=dict(model.named_parameters())
    report['parameter_groups']=dict(Counter(n.split('.')[0] for n in params))
    report['stage4_matching_names_and_shapes']=sum(n in custom and custom[n].shape==v.shape for n,v in params.items())
    save()
    # Native VAE may be stored separately or duplicated in the diffusion checkpoint.
    target={k for k in keys if k.startswith('vae.')}
    check(target and any(n.startswith('denoiser.') for n in params),'Review native VAE/denoiser names')
    if not any(k.startswith('vae.') for k in vae): vae={'vae.'+k:v for k,v in vae.items()}
    check(target<=vae.keys(),'Separate VAE lacks native keys: '+str(sorted(target-vae.keys())[:5]))
    conflicts=[k for k in target if k in diff and not torch.equal(diff[k],vae[k])]
    report['vae_disagreements']=len(conflicts)
    merged=dict(diff)
    for k in target: merged.setdefault(k,vae[k])
    missing=sorted(set(params)-merged.keys())
    wrong=sorted(k for k in keys.keys() & merged.keys() if not torch.is_tensor(merged[k]) or keys[k].shape!=merged[k].shape)
    extra=sorted(set(merged)-keys.keys())
    report.update(missing_parameters=missing[:20],shape_errors=wrong[:20],unexpected_keys=extra[:20],
                  missing_state_keys=sorted(keys.keys()-merged.keys())[:20])
    save()
    check(not missing and not wrong and not conflicts,'Missing weights, shape mismatch or inconsistent VAEs')
    check(not extra and keys.keys()==merged.keys(),'Strict state mismatch. Inspect buffers and unexpected keys')
    for k,v in merged.items():
        check(torch.isfinite(v).all().item(),'Nonfinite tensor '+k)
    model.load_state_dict(merged,strict=True)
    for n,v in model.named_parameters():
        check(torch.equal(v.detach(),merged[n].to(dtype=v.dtype)) and torch.isfinite(v).all().item(),'Loaded value mismatch '+n)
    report['strict_native_load']='PASS'
    report['native_parameters']=sum(p.numel() for p in params.values())
    check(report['stage4_custom_signature'],'Unrecognized Stage 4 layout')
    report['status']='PART_A_PASS'
try:
    data()
    verify()
except Exception as e:
    report.update(status='REVIEW',error=type(e).__name__+' '+str(e)[:1000])
    traceback.print_exc()
finally:
    save()
    print(json.dumps(report,indent=2))
sys.exit(0 if report['status']=='PART_A_PASS' else 1)
PY
