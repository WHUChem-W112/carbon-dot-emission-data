"""Run from the supplementary data directory: evaluate.py DATA_ROOT. All splits use saved fold IDs."""
from pathlib import Path
import sys, warnings, json
import numpy as np
import pandas as pd
from grouped_ridge import run as nested_ridge
from sklearn.svm import SVR
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from catboost import CatBoostRegressor, Pool
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from scipy.stats import spearmanr

def scale(X,fit):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        m=np.nanmean(X[fit],axis=0); s=np.nanstd(X[fit],axis=0,ddof=1)
    return (X-np.nan_to_num(m))/np.where(np.isfinite(s)&(s!=0),s,1),np.nan_to_num(m),np.where(np.isfinite(s)&(s!=0),s,1)

def cb(n):return CatBoostRegressor(n_estimators=n,random_state=42,verbose=False,loss_function='RMSE',allow_writing_files=False,thread_count=4)

def run(root):
    out=root/'03_model_comparison';out.mkdir(exist_ok=True)
    t=pd.read_csv(root/'01_literature_data/training_data_1096_183.csv');cols=t.columns[4:].tolist();assert len(cols)==183
    ref=pd.read_csv(out/'reference_grouped_oof.csv').set_index('row_id').loc[t.row_id]; folds=ref.fold.to_numpy();y=t.target_nm.to_numpy();X=t[cols].to_numpy(float)
    ridge_pred, ridge_folds = nested_ridge(root, out)
    pred={'Ridge (grouped CV)': ridge_pred}; models={'SVR':lambda:SVR(C=1,epsilon=.1,kernel='rbf'),
        'Random Forest':lambda:RandomForestRegressor(n_estimators=300,random_state=42,n_jobs=4),
        'LightGBM':lambda:LGBMRegressor(n_estimators=100,random_state=42,verbosity=-1,n_jobs=4),
        'XGBoost':lambda:XGBRegressor(n_estimators=100,random_state=42,n_jobs=4,objective='reg:squarederror'),
        **{f'CatBoost {n}':lambda n=n:cb(n) for n in (100,300,500)}}
    foldstats=list(ridge_folds); metrics=lambda a,b: dict(MAE=mean_absolute_error(a,b),MedAE=median_absolute_error(a,b),RMSE=mean_squared_error(a,b)**.5,R2=r2_score(a,b))
    for name,factory in models.items():
        p=np.empty(len(t))
        for k in range(5):
            train=folds!=k;test=~train;assert set(t.paper_id[train]).isdisjoint(t.paper_id[test]);z,_,_=scale(X,train)
            if name in ('Ridge','SVR'):
                med=pd.DataFrame(z[train]).median().fillna(0).to_numpy(); z=np.where(np.isfinite(z),z,med)
            model=factory();model.fit(z[train],y[train]);p[test]=model.predict(z[test]);foldstats.append(dict(model=name,fold=k,n=sum(test),**metrics(y[test],p[test])))
        pred[name]=p;print(name,metrics(y,p),flush=True)
    np.testing.assert_allclose(pred['CatBoost 100'],ref.pred_nm.to_numpy(),atol=1e-5,rtol=0)
    pd.DataFrame([dict(model=k,**metrics(y,v)) for k,v in pred.items()]).to_csv(out/'model_summary.csv',index=False)
    pd.DataFrame(foldstats).to_csv(out/'model_folds.csv',index=False)
    pd.concat([t.iloc[:,:4],pd.Series(folds,name='fold'),pd.DataFrame(pred)],axis=1).to_csv(out/'model_oof.csv',index=False)
    z,m,s=scale(X,np.arange(len(t))); model=cb(100).fit(z,y)
    phi=model.get_feature_importance(Pool(z,feature_names=cols),type='ShapValues');np.testing.assert_allclose(phi.sum(axis=1),model.predict(z),atol=1e-7)
    shap=pd.DataFrame(phi[:,:-1],columns=cols); shap.insert(0,'row_id',t.row_id);shap['expected_nm']=phi[:,-1];shap.to_csv(out/'shap_values_nm.csv',index=False)
    table=[]
    for i,col in enumerate(cols):
        mask=np.isfinite(X[:,i]);rho=spearmanr(X[mask,i],phi[mask,i]).statistic if np.unique(X[mask,i]).size>1 and np.ptp(phi[mask,i])>0 else np.nan
        table.append(dict(feature=col,mean_abs_shap=np.mean(abs(phi[:,i])),rho_value_shap=rho))
    ranked=pd.DataFrame(table).sort_values('mean_abs_shap',ascending=False);ranked.to_csv(out/'shap_summary.csv',index=False);print(ranked.head(15).to_string(index=False),flush=True)
    ext=pd.read_csv(out/'external_mapped_417.csv'); external=ext.loc[~ext.paper_id.str.strip().str.lower().isin(t.paper_id.str.strip().str.lower())].copy();external['pred_nm']=model.predict((external[cols].to_numpy()-m)/s);external['in_window']=external.target_nm.between(440,630);external[['row_id','paper_id','target_nm','pred_nm','in_window']].to_csv(out/'external_predictions.csv',index=False);win=external[external.in_window];print('External all mapped',len(external),'window',len(win),metrics(win.target_nm,win.pred_nm),flush=True)
    dx=pd.read_csv(root/'04_experimental_spectra/model_inputs.csv'); px=model.predict((dx[cols].to_numpy()-m)/s); pd.DataFrame({'F':dx.F,'sample':dx['sample'],'predicted':px}).to_csv(out/'laboratory_predictions.csv',index=False)
    key=['paper_id','sample_id'];pair=t.groupby(key,dropna=False).size();multi=t.merge(pair[pair>1].rename('k'),on=key);by=multi.groupby(key,dropna=False); samex=sum(len(v[cols].drop_duplicates())==1 for _,v in by); repeatxy=[]
    for kk,v in by:
        zz=v.groupby(cols,dropna=False,sort=False).target_nm.agg(['size','nunique']);repeatxy.append((kk,any(zz['nunique']>1),len(v.target_nm.unique())>1))
    idx=list(zip(t.paper_id,t.sample_id));splits=[]
    for seed in range(5):
        tr,te=train_test_split(np.arange(len(t)),test_size=.2,random_state=seed); pairs=set(idx[i] for i in tr);papers=set(t.paper_id.iloc[tr]); splits.append(dict(seed=seed,test_n=len(te),same_sample_test_n=sum(idx[i] in pairs for i in te),same_paper_test_n=sum(t.paper_id.iloc[i] in papers for i in te)))
    pd.DataFrame(splits).to_csv(out/'random_source_overlap.csv',index=False)
    audit=dict(pairs=len(pair),repeated_pairs=int(sum(pair>1)),repeated_rows=len(multi),all_X_identical_pairs=samex,any_same_X_different_Y_pairs=sum(x[1] for x in repeatxy),any_different_Y_pairs=sum(x[2] for x in repeatxy));(out/'label_audit.json').write_text(json.dumps(audit,indent=2));print(audit,splits,flush=True)

if __name__=='__main__':run(Path(sys.argv[1]))
