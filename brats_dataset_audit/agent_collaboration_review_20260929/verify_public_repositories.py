"""Read public repository trees only; do not install or execute third-party code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json,urllib.request,urllib.parse,datetime
repos=[('CoPEFT','fengxueguiren/CoPEFT','HEAD'),('LVAgent','64327069/LVAgent','HEAD'),('MA-VLA','zhangzaibin/future-robots','HEAD'),('CXRAgent','laojiahuo2003/CXRAgent','HEAD'),('MaAS','bingreeky/MaAS','HEAD'),('ECON','tmlr-group/ECON','HEAD'),('CEC','KJha02/crossEnvCooperation','HEAD'),('Puppeteer','OpenBMB/ChatDev','puppeteer'),('AgentNet','zoe-yyx/AgentNet','HEAD'),('SYMPHONY','ZHUWEI-hub/SYMPHONY','HEAD'),('MAGRPO','OpenMLRL/CoMLRL','HEAD'),('VIKI-R','MARS-EAI/VIKI-R','HEAD'),('ARG-Designer','Shiy-Li/ARG-Designer','HEAD'),('GHG','Jillian555/GHG','HEAD'),('GauDP','Ziyeeee/Policy-Lightning','HEAD')]
def check(item):
 name,repo,branch=item;url=f'https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1'
 try:
  with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'BraTS-research-audit'}),timeout=25) as r:d=json.load(r)
  paths=[v['path'] for v in d.get('tree',[]) if v['type']=='blob']
  py=[p for p in paths if p.endswith('.py')]
  relevant=[p for p in py if any(s in p.lower() for s in ('train','infer','eval','agent','ghg','copeft','magrpo','gaussian','gaudp','pipeline','run.py'))]
  return {'name':name,'repository':'https://github.com/'+repo,'branch_requested':branch,'git_tree_sha':d.get('sha'),'tree_truncated':d.get('truncated'), 'python_file_count':len(py),'relevant_python_paths':relevant,'all_file_paths':paths,'status':'public_source_tree_verified'}
 except Exception as e:return {'name':name,'repository':'https://github.com/'+repo,'status':'not_verified','error':str(e)}
with ThreadPoolExecutor(max_workers=4) as pool:records=list(pool.map(check,repos))
out=Path(__file__).resolve().parent/'public_repository_audit.json'
out.write_text(json.dumps({'checked_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Public source-tree inspection only; no full reproduction or dependency/weight availability guarantee.','repositories':records},ensure_ascii=False,indent=2)+'\n')
for r in records:print(r['name'],r['status'],r.get('python_file_count'),r.get('relevant_python_paths',[])[:6],r.get('error',''))
