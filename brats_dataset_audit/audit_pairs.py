import json
from pathlib import Path
import pandas as pd
import numpy as np
root=Path('/data02/chujingyi/data/SAM_unet')
df=pd.read_csv(root/'per_case.csv')
pairs=[('t1ce_ET_minus_NCR','t1ce_4_zmed','t1ce_1_zmed'),('t1ce_ET_minus_ED','t1ce_4_zmed','t1ce_2_zmed'),('flair_ED_minus_brain0','flair_2_zmed','flair_0_zmed'),('t2_NCR_minus_ED','t2_1_zmed','t2_2_zmed'),('flair_NCR_minus_ED','flair_1_zmed','flair_2_zmed'),('t1_NCR_minus_ED','t1_1_zmed','t1_2_zmed'),('t1ce_ET_HF_minus_ED','t1ce_4_hfmed','t1ce_2_hfmed')]
out={'n_cases':len(df),'pairs':{}}
for name,a,b in pairs:
    v=(df[a]-df[b]).dropna().to_numpy()
    out['pairs'][name]={'n':len(v),'median':float(np.median(v)),'q25':float(np.quantile(v,.25)),'q75':float(np.quantile(v,.75)),'positive_fraction':float(np.mean(v>0))}
(root/'paired_contrasts.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
