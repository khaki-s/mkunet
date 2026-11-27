"""Download small public source snapshots for reading, never execute them."""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parent/'literature'
REPOS=['CSYSI/Controllable-LPMoE','konyul/MoME','jiezhu23/QME_ICCV25',
       'zhongskr0114/ReMoE','nudt-sawlab/SpectralMoE-main','eduardzamfir/MoCE-IR']


def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'BraTS-public-literature-audit'})
    with urllib.request.urlopen(req,timeout=30) as r:
        content=r.read(8*1024*1024)
    return content


def fetch(repo):
    folder=ROOT/repo.replace('/','__');folder.mkdir(exist_ok=True)
    sha=json.loads(get('https://api.github.com/repos/'+repo+'/commits?per_page=1'))[0]['sha']
    tree=json.loads(get('https://api.github.com/repos/'+repo+'/git/trees/'+sha+'?recursive=1'))
    (folder/'tree.json').write_text(json.dumps(tree,indent=2)+'\n')
    paths=[x['path'] for x in tree['tree'] if x['type']=='blob']
    (folder/'paths.txt').write_text('\n'.join(paths)+'\n')
    candidates=[p for p in paths if p.endswith('.py') and any(t in p.lower() for t in
                ['moe','expert','interaction','adapter','router','model.py','loss.py','transformer'])]
    result={'repo':repo,'commit':sha,'candidate_files':candidates,'files':[]}
    for p in ['README.md']+[p for p in paths if p.lower().startswith('license')][:1]:
        blob=get('https://raw.githubusercontent.com/'+repo+'/'+sha+'/'+p)
        (folder/Path(p).name).write_bytes(blob)
        result['files'].append({'path':p,'sha256':hashlib.sha256(blob).hexdigest()})
    (folder/'provenance.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


if __name__=='__main__':
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(fetch,REPOS):
            print(json.dumps(result),flush=True)
