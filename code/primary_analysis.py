from paths import DATA,OUTPUT
from pathlib import Path
import sys,json
import pandas as pd,numpy as np
from scipy import stats
from reconstruct_annual import DIRECT,RED,HEALTH,indicator
from model_core import corr,temporal
from audit_analysis import FOODS,OUTCOMES
from third_star import grades
S=DATA/'annual_sources';O=OUTPUT;keys=['Code','Year'];raw=pd.read_csv(S/'dietary.csv');codes=sorted(c for c in raw.Code.dropna().unique() if len(c)==3 and c.isalpha());raw=raw[raw.Code.isin(codes)].set_index(keys)
d=raw[list(DIRECT.values())].rename(columns={v:k for k,v in DIRECT.items()});d['Red meat']=raw[RED].sum(1,min_count=3)
for n,k in [('cereals','Cereals'),('total','Total_energy')]:d=d.join(indicator(S,n,k).set_index(keys),validate='one_to_one')
for k,n in HEALTH.items():
 v=pd.read_csv(S/(n+'.csv')).dropna(subset=['Code']);d=d.join(v.set_index(keys)[v.columns[3]].rename(k),validate='one_to_one')
v=pd.read_csv(S/'gdp.csv').dropna(subset=['Code']).set_index(keys);d=d.join(v['GDP per capita'].rename('GDP'),validate='one_to_one');years=np.arange(1985,2018);d=d.reindex(pd.MultiIndex.from_product([codes,years],names=keys));d.to_csv(O/'panel_1985_2017.csv');arrays={k:d[k].to_numpy().reshape(len(codes),len(years)) for k in d};rows=[];rosters=[];means=[]
for outcome in OUTCOMES:
 end=2014 if outcome=='Diabetes1992-2014' else 2017;t=np.flatnonzero((years>=1992)&(years<=end));hist=np.flatnonzero((years>=1992)&(years<=2014));tt=np.flatnonzero((years>=1997)&(years<=2014))
 for food in FOODS:
  x,y,g,e=[arrays[k] for k in [food,outcome,'GDP','Total_energy']];first=np.isfinite(x[:,t]).all(1)&np.isfinite(y[:,t]).all(1);second=first&np.isfinite(g[:,t]).all(1)&(g[:,t]>0).all(1)&np.isfinite(e[:,t]).all(1)
  third=second&np.isfinite(x[:,hist]).all(1)&np.isfinite(g[:,hist]).all(1)&(g[:,hist]>0).all(1)&np.isfinite(e[:,hist]).all(1)&np.isfinite(y[:,tt]).all(1)
  xm,ym,gm,em=[a[:,t].mean(1) for a in [x,y,g,e]]
  r={'exposure':food,'outcome':outcome,'mean_start':1992,'mean_end':end,'n_crude':int(first.sum()),'n_adjusted':int(second.sum()),'n_temporal':int(third.sum()),'temporal_start':1997,'temporal_end':2014,'country_years':int(third.sum())*len(tt)}
  for label,a,b,z in [('crude',xm[first],ym[first],None),('matched_crude',xm[second],ym[second],None),('adjusted',xm[second],ym[second],np.c_[np.log(gm[second]),em[second]])]:r.update({label+'_'+k:v for k,v in corr(a,b,z).items()})
  xx=x[third]/100;gg=np.log(g[third]);ee=e[third]/100;yy=y[third];past=lambda a:np.mean([a[:,tt-j] for j in range(1,6)],axis=0);xs=[past(xx),xx[:,tt],gg[:,tt],ee[:,tt],past(gg),past(ee)]
  for trend in ['linear','quadratic','spline']:r.update({trend+'_'+k:v for k,v in temporal(yy[:,tt],xs,trend).items()})
  rows.append(r)
  for i,c in enumerate(codes):
   rosters.append(dict(exposure=food,outcome=outcome,Code=c,crude=bool(first[i]),adjusted=bool(second[i]),temporal=bool(third[i])))
   if first[i]:means.append(dict(exposure=food,outcome=outcome,Code=c,food=xm[i],health=ym[i],GDP=gm[i],energy=em[i],adjusted=bool(second[i])))
res=pd.DataFrame(rows)
for col in ['crude','matched_crude','adjusted','linear','quadratic','spline']:res[col+'_q']=stats.false_discovery_control(res[col+'_p'])
for trend in ['linear','quadratic','spline']:
 vals=grades(res.crude_p,res.adjusted_p,res.adjusted_r,res[trend+'_p'],res[trend+'_beta'],res.crude_r)
 for k,v in zip(['crude_q','adjusted_q',trend+'_conjunction_p',trend+'_Holm',trend+'_stars'],vals):res[k]=v
res['adjustment_only']=(res.crude_q>=.05)&(res.adjusted_q<.05)
res.to_csv(O/'primary_candidate.csv',index=False);pd.DataFrame(rosters).to_csv(O/'eligibility.csv',index=False);pd.DataFrame(means).to_csv(O/'country_means.csv',index=False)
print(res.groupby('outcome')[['n_crude','n_adjusted','n_temporal','country_years']].agg(['min','max']).to_string());print('Stars',res.linear_stars.value_counts().sort_index().to_dict());print('spline',res.spline_stars.value_counts().sort_index().to_dict());print('adjustment_only',res.adjustment_only.sum());print('crude',sum(res.crude_q<.05),'adjusted',sum(res.adjusted_q<.05),'lag',sum(res.linear_q<.05));print(res[['exposure','outcome','crude_r','adjusted_r','linear_beta','linear_q','linear_Holm','linear_stars']].to_string(index=False))
