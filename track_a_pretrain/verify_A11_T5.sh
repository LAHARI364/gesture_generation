#!/bin/bash
#SBATCH --job-name=A11_T5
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
def locate():
    base=Path(os.environ['PROJECT'])
    partner=Path(os.environ['PARTNER'])
    roots=[base/'t5-base',base/'models',partner/'models',Path.home()/'.cache/huggingface',
           Path(os.environ['CF_ROOT'])/'t5-base',partner/'t5-base',base/'storage/cache/huggingface']
    for name in ('HF_HOME','HF_HUB_CACHE','HUGGINGFACE_HUB_CACHE','TRANSFORMERS_CACHE'):
        if os.environ.get(name): roots.append(Path(os.environ[name]))
    if os.environ.get('T5_DIR'): roots=[Path(os.environ['T5_DIR'])]
    hits=[]
    for root in dict.fromkeys(roots):
        if not root.is_dir(): continue
        for directory,dirs,files in os.walk(root):
            d=Path(directory)
            dirs[:]=sorted(x for x in dirs if x not in ('blobs','.git','.locks','refs'))
            if 'config.json' not in files: continue
            try:
                c=read(d/'config.json')
                if (c.get('model_type'),c.get('d_model'),c.get('num_layers'))!=('t5',768,12): continue
                if 't5-base' not in str(d).lower() and not os.environ.get('T5_DIR'): continue
                if 'flan' in str(d).lower(): continue
                def valid(names): return any((d/x).is_file() and (d/x).stat().st_size for x in names)
                tok=valid(['tokenizer.json','spiece.model'])
                wt=valid(['pytorch_model.bin','model.safetensors','model.safetensors.index.json','pytorch_model.bin.index.json'])
                hits.append((str(d.absolute()),bool(tok),bool(wt)))
            except (OSError,ValueError): continue
    report['t5_candidates']=hits
    save()
    choices=[p for p,t,w in hits if t and w]
    check(choices,'No complete accessible t5-base snapshot. Supply T5_DIR with local config, tokenizer and weights.')
    path=choices[0]
    report['t5_path']=path
    print('T5 snapshot',path,flush=True)
    return path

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
    path=locate()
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
    from transformers import T5EncoderModel,AutoTokenizer
    from transformers.models.t5.modeling_t5 import T5Stack
    from omegaconf import open_dict
    with open_dict(cfg.model.text_encoder):
        if cfg.model.text_encoder.get('params') is None: cfg.model.text_encoder.params={}
    with open_dict(cfg.model.text_encoder.params):
        cfg.model.text_encoder.params.modelpath=path
    AutoTokenizer.from_pretrained(path,local_files_only=True,use_fast=True)
    model=get_model(cfg,Data()).cpu().eval()
    # Verify the actual external T5 encoder, including any shared embedding aliases.
    ref,info=T5EncoderModel.from_pretrained(path,local_files_only=True,output_loading_info=True)
    check(not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs'),'Incomplete external T5: '+str(info.get('missing_keys'))[:300])
    enc=[(n,m) for n,m in model.named_modules() if isinstance(m,T5Stack) and not m.is_decoder]
    check(len(enc)==1,'Could not identify exactly one native T5 encoder')
    name,stack=enc[0]
    expected=ref.encoder.state_dict()
    actual=stack.state_dict()
    check(actual.keys()==expected.keys() and len(actual)>0,'T5 state mismatch')
    for k,v in actual.items():
        check(torch.equal(v,expected[k].to(v.dtype)) and torch.isfinite(v).all().item(),'T5 mismatch '+k)
    ext_ids={id(v) for v in stack.parameters()}
    ext={k for k,v in model.named_parameters(remove_duplicate=False) if id(v) in ext_ids}
    report['t5_verified']=len(ext_ids)
    report['t5_trainable']=sum(p.requires_grad for p in stack.parameters())
    report['t5_module']=name
    save()
    check(not report['t5_trainable'],'T5 is not frozen. Check the native config.')
    del ref,expected,actual
    report['native_type']=type(model).__name__
    keys=torch.nn.Module.state_dict(model)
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
    for k in ext:
        check(k in keys,'Missing T5 alias '+k)
        if k in merged: check(torch.equal(merged[k],keys[k]),'Conflicting T5 weights')
        merged[k]=keys[k].clone()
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
    torch.nn.Module.load_state_dict(model,merged,strict=True)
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
