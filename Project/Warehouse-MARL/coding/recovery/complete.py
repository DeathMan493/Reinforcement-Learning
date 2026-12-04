"""Wait for the registered evaluation, then audit and export its evidence."""
import json
import shutil
import time
import zipfile
from pathlib import Path

from .audit_results import main as audit
from .figures import main as figures

ROOT=Path(__file__).resolve().parents[1]
RUN=ROOT/'runs/recovery_20261123'
DEST=ROOT.parent/'documentation/recovery_results'


def main():
    while True:
        state=json.loads((RUN/'finalization_status.json').read_text())
        if state['status']=='completed':break
        time.sleep(20)
    audit();figures()
    for filename in ['PLAN.json','GUIDED_PLAN.json','PRIMARY_RESULTS.json','RECOVERY_RESULTS.json']:
        shutil.copy2(RUN/filename,DEST/filename)
    evidence=DEST/'training_evidence';evidence.mkdir(exist_ok=True)
    for condition in ['ppo_sparse','ppo_cost','imitation_ppo']:
        for seed in (RUN/'training'/condition).glob('seed_*'):
            folder=evidence/condition/seed.name;folder.mkdir(parents=True,exist_ok=True)
            for name in ['config.json','training.csv','validation.csv']:
                shutil.copy2(seed/name,folder/name)
    shutil.copytree(RUN/'source',DEST/'registered_source',dirs_exist_ok=True)
    shutil.copytree(RUN/'evaluation',DEST/'evaluation',dirs_exist_ok=True)
    archive=DEST.parent/'Warehouse_Recovery_Results.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as zipped:
        for file in sorted(DEST.rglob('*')):
            if file.is_file():zipped.write(file,file.relative_to(DEST.parent))
    print(json.dumps(dict(status='complete',archive=str(archive))),flush=True)


if __name__=='__main__':main()
