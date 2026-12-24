"""Run with python sensitivity.py SI_DATA_ROOT. Input files and the original five folds are supplied."""
import argparse
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score, root_mean_squared_error

def predict(train, target, test, trees):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center=np.nanmean(train,axis=0); spread=np.nanstd(train,axis=0,ddof=1)
    center=np.nan_to_num(center); spread=np.where(np.isfinite(spread)&(spread!=0),spread,1.)
    model=CatBoostRegressor(n_estimators=trees,loss_function='RMSE',random_state=42,thread_count=4,allow_writing_files=False,verbose=False)
    model.fit((train-center)/spread,target)
    return model.predict((test-center)/spread)

def stats(y,p):
    return dict(n=len(y),mae=mean_absolute_error(y,p),medae=median_absolute_error(y,p),rmse=root_mean_squared_error(y,p),r2=r2_score(y,p))

def run(d):
    out=d/'05_sensitivity_analysis';models=d/'03_model_comparison';lab=d/'04_experimental_spectra'
    train=pd.read_csv(next(d.rglob('training_data_1096_183.csv'))).set_index('row_id');cols=train.columns[3:].tolist();assert len(cols)==183
    X=train[cols]; y=train.target_nm; existing=pd.read_csv(models/'model_oof.csv').set_index('row_id').loc[X.index]; folds=existing.fold
    measured=pd.read_csv(lab/'samples.csv').set_index('sample');L=pd.read_csv(lab/'model_inputs.csv').set_index('sample').loc[measured.index,cols]
    ext=pd.read_csv(models/'external_predictions.csv').query('in_window').set_index('row_id');E=pd.read_csv(models/'external_mapped_417.csv').set_index('row_id').loc[ext.index,cols]
    predlab=measured[['F','observed']].copy(); predoof=existing[['fold','target_nm']].copy(); predext=ext[['target_nm']].copy()
    common=[s for s in cols if not s.startswith(('struct_carbon_mean_','struct_carbon_std_','struct_carbon_max_','struct_carbon_morgan_'))]
    def split(frame,file,key):
        blocks=pd.read_csv(out/file).set_index(key).loc[frame.index];return pd.concat([frame[common],blocks],axis=1)
    split_train=split(X,'literature_split_blocks.csv','row_id');split_lab=split(L,'laboratory_split_blocks.csv','sample');assert list(split_train)==list(split_lab) and len(split_train.columns)==293
    summary=[]
    for name,trees,x,l in [('pooled100',100,X,L),('pooled500',500,X,L),('split100',100,split_train,split_lab)]:
        if name.startswith('pooled'):
            predoof[name]=existing[f'CatBoost {trees}']; output=predict(x.to_numpy(),y,np.vstack([l,E]),trees);predlab[name]=output[:len(l)]; predext[name]=output[len(l):];summary.append({'model':name,'scope':'external_window',**stats(ext.target_nm,predext[name])})
        else:
            held=np.full(len(y),np.nan)
            for f in range(5):
                tr=folds!=f;te=~tr;assert set(train.paper_id[tr]).isdisjoint(train.paper_id[te]);held[te]=predict(x[tr].to_numpy(),y[tr],x[te].to_numpy(),trees)
            predoof[name]=held;predlab[name]=predict(x.to_numpy(),y,l.to_numpy(),trees)
        for scope,mask in [('source_all',np.ones(len(y),bool)),('source_window',y.between(440,630))]:summary.append({'model':name,'scope':scope,**stats(y[mask],predoof.loc[mask,name])})
        cases=predlab.groupby('F')[['observed',name]].mean()
        for scope,rows in [('lab_selected',cases),('local',cases.loc[1:14]),('expanded_selected',cases.loc[15:25])]:summary.append({'model':name,'scope':scope,**stats(rows.observed,rows[name])})
    np.testing.assert_allclose(predlab.pooled100,measured.predicted,atol=1e-5,rtol=0);np.testing.assert_allclose(predext.pooled100,ext.pred_nm,atol=1e-5,rtol=0)
    predoof.to_csv(out/'source_predictions.csv'); predlab.to_csv(out/'lab_predictions.csv');predext.to_csv(out/'external_predictions_window.csv');predlab.groupby('F').mean().to_csv(out/'formulation_predictions.csv')
    pd.DataFrame(summary).to_csv(out/'metrics.csv',index=False);print(pd.DataFrame(summary).round(3).to_string(index=False),flush=True)
    masks=[y<400,y.between(400,440,inclusive='left'),y.between(440,500,inclusive='left'),y.between(500,600,inclusive='left'),y.between(600,630),y>630,y.between(440,630)]
    pd.DataFrame([dict(band=k,**stats(y[m],predoof.pooled100[m])) for k,m in zip(['<400','400–440','440–500','500–600','600–630','>630','440–630'],masks)]).to_csv(out/'band_metrics.csv',index=False)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('data',type=Path);run(p.parse_args().data)
