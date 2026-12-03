from paths import DATA,OUTPUT
from pathlib import Path
import sys
import pandas as pd,numpy as np
from model_core import corr
from third_star import grades
O=OUTPUT;base=pd.read_csv(O/'primary_candidate.csv');d=pd.read_csv(O/'panel_1985_2017.csv');ro=pd.read_csv(O/'eligibility.csv');outputs=[]
for name in ['matched_crude','common_mean_period']:
 p=base.copy()
 for i,r in p.iterrows():
  v=ro[(ro.exposure==r.exposure)&(ro.outcome==r.outcome)]
  if name=='matched_crude':
   for key in ['r','p','lo','hi']:p.loc[i,'crude_'+key]=r['matched_crude_'+key]
   p.loc[i,'n_crude']=r.n_adjusted
  else:
   a=d[d.Year.between(1992,2014)].groupby('Code')[[r.exposure,r.outcome,'GDP','Total_energy']].mean()
   first=v[v.crude].Code;second=v[v.adjusted].Code
   one=corr(a.loc[first,r.exposure].to_numpy(),a.loc[first,r.outcome].to_numpy());two=corr(a.loc[second,r.exposure].to_numpy(),a.loc[second,r.outcome].to_numpy(),np.c_[np.log(a.loc[second,'GDP']),a.loc[second,'Total_energy']])
   for lab,values in [('crude',one),('adjusted',two)]:
    for key,value in values.items():p.loc[i,lab+'_'+key]=value
   p.loc[i,'mean_end']=2014
 for kind in ['linear','quadratic','spline']:
  vals=grades(p.crude_p,p.adjusted_p,p.adjusted_r,p[kind+'_p'],p[kind+'_beta'],p.crude_r)
  for key,v in zip(['crude_q','adjusted_q',kind+'_conjunction_p',kind+'_Holm',kind+'_stars'],vals):p[key]=v
 p['comparison']=name;outputs.append(p);print(name,p.linear_stars.value_counts().sort_index().to_dict())
pd.concat(outputs).to_csv(O/'primary_comparators.csv',index=False)
