"""Fetch specific alignment/communication sources at already recorded commits."""
import concurrent.futures as cf
import hashlib
import json
from pathlib import Path
import sys
from fetch_code_evidence import get, fetch, ROOT

requested = {
 'bytedance/Sa2VA': ['projects/sa2va/models/sa2va.py', 'projects/sa2va/hf/models/modeling_sa2va_chat.py'],
 'TianyuZhang-hdu/RaMA': ['src/llm/score.py','src/llm/client_llm.py','src/refinement/sam_refine.py','src/finetune_target.py','src/loss.py'],
 'znshje/TSegAgent': ['predictor.py','fdi_classifier.py','mesh_renderer.py'],
 'MIC-DKFZ/nnInteractive': ['nnInteractive/inference/inference_session.py'],
 'Xiangxu-0103/LiMoE': ['limoe/models/selfsup/slidr.py','docs/GET_STARTED.md'],
 'arco-group/Multi-Agent-TTA': ['cyclegan/test_monitoring_agent.py'],
}

def one(item):
 repo,paths=item; folder=ROOT/'repositories'/repo.replace('/','__')
 metadata=json.loads((folder/'verification.json').read_text()); rows=[]
 for path in paths:
  url=f'https://raw.githubusercontent.com/{repo}/{metadata["commit"]}/{path}'
  row={'repo':repo,'path':path,'url':url}
  try:
   data=get(url);dest=folder/path;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
   row['sha256']=hashlib.sha256(data).hexdigest()
  except Exception as e:row['error']=str(e)
  rows.append(row)
 return rows

if __name__=='__main__':
 with cf.ThreadPoolExecutor(max_workers=4) as pool: rows=[r for group in pool.map(one,requested.items()) for r in group]
 (ROOT/'focused_sources.json').write_text(json.dumps(rows,indent=2))
 for repo in ['HKUST-LongGroup/STAMP','ChiZai123456/AutoLand','exsinger-hub/MedRAD-SCA','UTAustin-SwarmLab/R3DM']:
  fetch(repo)
 # Fix PDF text extraction errors without modifying the original downloads.
 sys.path.insert(0,'/tmp/brats_research_pdf')
 from pypdf import PdfReader
 for f in ROOT.glob('miccai_*.pdf'):
  reader=PdfReader(f);text='\n'.join(p.extract_text() or '' for p in reader.pages)
  f.with_name(f.stem+'_full.txt').write_text(text,errors='replace')
  print(f.name,len(reader.pages),'extracted',flush=True)
