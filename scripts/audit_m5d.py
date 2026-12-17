import json,os
from pathlib import Path
from utils.feature_dataset import FeatureDataset
from utils.motion_dataset import MotionDataset,audit_motion,require

def main():
    p=Path(os.environ['PROJECT'])
    job=int(os.environ['M5_JOB'])
    logs=(p/f'slurm_logs/m5_{job}.out').read_text().splitlines()
    roots=[Path(s) for s in logs if s.startswith(str(p/'storage/cache/m5c')+'/')]
    require(len(roots)>=2 and 'done' in logs[logs.index(str(roots[-1]))+1:],'No finished full cache')
    base=p/'storage/cache'
    ds=FeatureDataset(Path(os.environ['SOURCE_CACHE']),base/'transcripts/1275661/full-03ic36cw',
                      base/'m3/31b0c9621671c507')
    report=audit_motion(MotionDataset(ds,roots[-1]))
    require(report['splits']=={'train':22795,'val':4500} and report['unique_windows']==48646
            and report['recordings']==2484,'Unexpected Track A totals')
    report.update(integration_passed=True,fgd_validated=False)
    text=json.dumps(report,indent=2)
    (p/'reports'/('m5d_'+os.environ['SLURM_JOB_ID']+'.json')).write_text(text)
    print(text)
    print('Preview',roots[-1]/'preview.svg')

if __name__=='__main__':
    main()
