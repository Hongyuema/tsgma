from pathlib import Path
import sys,json
import pandas as pd,numpy as np,statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from paths import OUTPUT,REPOSITORY
from model_core import basis
O=OUTPUT;d=pd.read_csv(O/'panel_1985_2017.csv');r=pd.read_csv(O/'primary_candidate.csv');ro=pd.read_csv(O/'eligibility.csv');checks=[]
assert (r.n_adjusted==r.n_temporal).all();assert (ro.adjusted==ro.temporal).all();checks.append('Temporal eligibility retains every adjusted-stage country in all 48 pairs')
for col in ['crude','matched_crude','adjusted','linear','quadratic','spline']:np.testing.assert_allclose(r[col+'_q'],multipletests(r[col+'_p'],method='fdr_bh')[1])
for trend in ['linear','quadratic','spline']:np.testing.assert_allclose(r[trend+'_Holm'],multipletests(r[trend+'_conjunction_p'],method='holm')[1])
checks.append('Independent BH and Holm calculations agree')
# Independent explicit full-dummy regressions for one preselected pair per outcome.
for food,outcome in [('Animal fats group','Non-HDL'),('Cereals','Diabetes1992-2014'),('Alcoholic Beverages','Hypertension')]:
 codes=sorted(ro.query('exposure==@food and outcome==@outcome and temporal').Code);z=d[d.Code.isin(codes)&d.Year.between(1992,2014)].sort_values(['Code','Year']);G=len(codes);T=18
 a=lambda col:z[col].to_numpy().reshape(G,23)
 x=a(food)/100;g=np.log(a('GDP'));e=a('Total_energy')/100;y=a(outcome)[:,5:];idx=np.arange(5,23);past=lambda v:np.mean([v[:,idx-j] for j in range(1,6)],axis=0);xs=[past(x),x[:,idx],g[:,idx],e[:,idx],past(g),past(e)];C=np.repeat(np.eye(G),T,axis=0);Y=np.tile(np.eye(T)[:,1:],(G,1));row=r.query('exposure==@food and outcome==@outcome').iloc[0]
 for kind in ['linear','quadratic','spline']:
  b=basis(T,kind);Z=np.column_stack([C,Y,*[C[:,:-1]*np.tile(b[:,j],G)[:,None] for j in range(b.shape[1])],*[v.ravel() for v in xs]])
  model=sm.OLS(y.ravel(),Z).fit(cov_type='cluster',cov_kwds={'groups':np.repeat(np.arange(G),T),'use_correction':True},use_t=True)
  np.testing.assert_allclose([row[kind+'_beta'],row[kind+'_se']],[model.params[-6],model.bse[-6]],rtol=1e-7,atol=1e-9)
  checks.append(f'{food}/{outcome}: {kind} coefficient and SE agree with explicit full-dummy regression')

# Independent tabulated regression exports from the native Prism projects.
import re
from audit_analysis import FOODS,OUTCOMES
for fig,outcome in zip([2,3,4],OUTCOMES):
 for j,food in enumerate(FOODS,1):
  p=REPOSITORY/'artwork/prism'/f'fit_{fig}_{j}.txt'
  txt=p.read_text();m=re.search(r'R squared"\s+([0-9.eE+−-]+)',txt);n=re.search(r'Number of X values"\s+(\d+)',txt)
  row=r.query('exposure==@food and outcome==@outcome').iloc[0]
  assert m and n and int(n.group(1))==row.n_crude
  np.testing.assert_allclose(float(m.group(1)),row.crude_r**2,atol=5.1e-5,rtol=0)
checks.append('All 48 native Prism country counts and displayed R-squared values agree')
# Compare every computed numerical primary cell with the frozen manuscript reference.
ref=pd.read_csv(REPOSITORY/'reference_results/outcome_periods/primary_candidate.csv')
assert r[['exposure','outcome']].equals(ref[['exposure','outcome']])
cols=r.select_dtypes(include='number').columns
np.testing.assert_allclose(r[cols],ref[cols],atol=1e-9,rtol=1e-7)
checks.append('All primary estimates reproduce the frozen manuscript reference')
assert r.linear_stars.value_counts().sort_index().to_dict()=={0:28,1:13,2:7}
assert int(r.adjustment_only.sum())==8
(O/'validation_primary.json').write_text(json.dumps({'passed':checks},indent=2))
print(json.dumps({'passed':checks},indent=2))
