#!/usr/bin/env python3
"""Recreate the final time-window false-positive/false-negative profile."""
import json, sys
from pathlib import Path
import pandas as pd
from catboost import CatBoostClassifier
ROOT=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(ROOT))
from app.features import CATEGORICAL_FEATURES, build_features
train=pd.read_csv(ROOT/'data/train.csv'); customers=pd.read_csv(ROOT/'data/customers.csv'); products=pd.read_csv(ROOT/'data/products.csv')
train['_crm_rank']=train.source.eq('crm').astype(int)
train=train.sort_values(['order_id','_crm_rank'],ascending=[True,False]).drop_duplicates('order_id').drop(columns='_crm_rank').reset_index(drop=True)
dt=pd.to_datetime(train.order_placed_at); tr=dt<'2026-04-01'; va=dt>='2026-04-01'
X,_=build_features(train,customers,products); y=train.returned.astype(int)
model=CatBoostClassifier(iterations=650,depth=5,learning_rate=.035,l2_leaf_reg=5,loss_function='Logloss',eval_metric='PRAUC',verbose=False,random_seed=42,allow_writing_files=False)
model.fit(X.loc[tr],y.loc[tr],cat_features=CATEGORICAL_FEATURES)
p=model.predict_proba(X.loc[va])[:,1]
d=train.loc[va].copy().reset_index(drop=True); d['actual_returned']=y.loc[va].to_numpy(); d['score']=p; d['call_flag']=d.score>=(45/(1150*.35))
# Shield flag is joined only for aggregate error analysis and not written at row level.
d=d.merge(customers[['customer_id','shield_member']],on='customer_id',how='left')
result={}
for name,mask in {'TP':(d.actual_returned==1)&d.call_flag,'FN':(d.actual_returned==1)&(~d.call_flag),'FP':(d.actual_returned==0)&d.call_flag,'TN':(d.actual_returned==0)&(~d.call_flag)}.items():
 s=d.loc[mask]
 result[name]={'n':int(len(s)),'prior_returns_gt_0_share':round(float((s.customer_prior_returns>0).mean()),4) if len(s) else None,'prior_orders_eq_0_share':round(float((s.customer_prior_orders==0).mean()),4) if len(s) else None,'cod_share':round(float((s.payment_mode=='cod').mean()),4) if len(s) else None,'shield_share':round(float((s.shield_member=='Y').mean()),4) if len(s) else None,'mean_score':round(float(s.score.mean()),4) if len(s) else None}
(ROOT/'evidence'/'error_profile.json').write_text(json.dumps({'validation_period':'2026-04-01 to 2026-06-30','threshold':45/(1150*.35),'groups':result,'reading':'Most false negatives had no recorded prior return history (only 4.8% had a prior return, versus 42.2% of true positives). This is one observed failure pattern, not a causal explanation.'},indent=2))
print(json.dumps(result,indent=2))
