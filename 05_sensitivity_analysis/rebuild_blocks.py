"""Rebuild the split representation from the supplied per-component quantities and structures."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

def aggregate(items,columns):
    items=[item for item in items if item['moles']*item['carbon_atoms']>0]
    weights=[v['moles']*v['carbon_atoms'] for v in items];total=sum(weights)
    if not total:return {k:np.nan for k in columns}
    output={}
    for k in columns:
        mode,descriptor=k.removeprefix('struct_carbon_').split('_',1)
        if mode=='morgan':
            output[k]=sum(w/total*v['desc']['morgan'][int(descriptor)] for w,v in zip(weights,items) if v['desc']['morgan'] is not None);continue
        pairs=[(v['desc'][descriptor],w/total) for v,w in zip(items,weights) if v['desc'][descriptor] is not None]
        if not pairs:output[k]=np.nan;continue
        mean=sum(x*w for x,w in pairs)
        if mode=='mean':output[k]=mean
        elif mode=='max':output[k]=max(x for x,w in pairs)
        elif mode=='std':output[k]=math.sqrt(max(0,sum(w*(x-mean)**2 for x,w in pairs)))
    return output

def run(root):
    folder=root/'05_sensitivity_analysis'; schema=pd.read_csv(root/'01_literature_data/training_data_1096_183.csv',nrows=0)
    cols=[k for k in schema if k.startswith(('struct_carbon_mean_','struct_carbon_max_','struct_carbon_std_','struct_carbon_morgan_'))]
    for cohort,key in [('literature','row_id'),('laboratory','sample')]:
        output=[]
        for line in (folder/f'{cohort}_carbon_inputs.jsonl').read_text().splitlines():
            entry=json.loads(line);row={key:entry[key]};cc={}
            for role in ['solute','solvent']:
                values=aggregate(entry[role],cols);row.update({role+'_'+k:v for k,v in values.items()});cc[role]=sum(x['moles']*x['carbon_atoms'] for x in entry[role])
            row['solvent_carbon_share']=cc['solvent']/sum(cc.values()) if sum(cc.values()) else np.nan;output.append(row)
        new=pd.DataFrame(output).set_index(key);path=folder/f'{cohort}_split_blocks.csv'
        if path.exists():
            saved=pd.read_csv(path).set_index(key);assert saved.index.equals(new.index);np.testing.assert_allclose(new[saved.columns],saved,rtol=1e-10,atol=1e-12,equal_nan=True)
        else:new.to_csv(path)
if __name__=='__main__':run(Path(sys.argv[1]))
