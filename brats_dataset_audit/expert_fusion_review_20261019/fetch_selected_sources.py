"""Read-only author code snapshots pinned by the inventory step."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
from fetch_author_code import get, ROOT

FILES={
 'CSYSI/Controllable-LPMoE':['ICCV_25_LPMoE/mmseg_custom/models/backbones/LPMoE_modules.py',
   'ICCV_25_LPMoE/mmseg_custom/models/backbones/Controllable_LPMoE_B.py'],
 'konyul/MoME':['projects/mmdet3d_plugin/models/utils/multi_expert.py'],
 'jiezhu23/QME_ICCV25':['model.py','loss.py'],
 'zhongskr0114/ReMoE':['model_for_cifar/vit.py','train.py'],
 'nudt-sawlab/SpectralMoE-main':['SpectralMoE/models/backbones/depthmoe.py'],
 'eduardzamfir/MoCE-IR':['src/net/moce_ir.py','src/train.py']}


def fetch(repo):
    folder=ROOT/repo.replace('/','__')
    report=json.loads((folder/'provenance.json').read_text())
    for path in FILES[repo]:
        url='https://raw.githubusercontent.com/'+repo+'/'+report['commit']+'/'+path
        blob=get(url); dest=folder/'source'/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(blob)
        report['files'].append({'path':path,'sha256':hashlib.sha256(blob).hexdigest(),'url':url})
    (folder/'provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(repo,report['commit'],'read',len(FILES[repo]),'source files',flush=True)


if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(fetch,FILES))
