"""Correlation and clustered panel estimators used by the primary analysis."""
import numpy as np
from scipy import stats
from scipy.interpolate import CubicSpline
def basis(t,kind):
 v=np.linspace(-1,1,t)
 if kind=='linear':z=v[:,None]
 elif kind=='quadratic':z=np.column_stack([v,v*v])
 elif kind=='spline':
  knots=np.linspace(-1,1,4);z=CubicSpline(knots,np.eye(4),bc_type='natural')(v)
 else:raise ValueError(kind)
 z=z-z.mean(0);u,s,_=np.linalg.svd(z,full_matrices=False)
 return u[:,s>1e-10]

def residualize(a,kind):
 # Country and year effects; the balanced design makes these projections commute.
 d=a-a.mean(1,keepdims=True)-a.mean(0,keepdims=True)+a.mean((0,1),keepdims=True)
 q=basis(a.shape[1],kind)
 return d-np.einsum('tk,gkj->gtj',q,np.einsum('tk,gtj->gkj',q,d))

def temporal(y,xs,kind):
 g,t=y.shape;x=residualize(np.stack(xs,-1),kind).reshape(g*t,-1);v=residualize(y[:,:,None],kind).ravel()
 k=x.shape[1];rank=np.linalg.matrix_rank(x);assert rank==k
 inv=np.linalg.inv(x.T@x);b=inv@x.T@v;e=(v-x@b).reshape(g,t)
 scores=np.einsum('gtk,gt->gk',x.reshape(g,t,k),e)
 modelrank=g+t-1+(g-1)*basis(t,kind).shape[1]+k
 factor=g/(g-1)*(g*t-1)/(g*t-modelrank);cov=factor*inv@scores.T@scores@inv
 se=np.sqrt(cov[0,0]);crit=stats.t.ppf(.975,g-1)
 return dict(beta=b[0],se=se,lo=b[0]-crit*se,hi=b[0]+crit*se,p=2*stats.t.sf(abs(b[0]/se),g-1),model_rank=modelrank)

def corr(x,y,z=None):
 k=0
 if z is not None:
  z=np.column_stack([np.ones(len(x)),z]);k=z.shape[1]-1;x=x-z@np.linalg.lstsq(z,x,rcond=None)[0];y=y-z@np.linalg.lstsq(z,y,rcond=None)[0]
 r=stats.pearsonr(x,y).statistic;df=len(x)-k-2;p=2*stats.t.sf(abs(r)*np.sqrt(df/max(1-r*r,1e-16)),df)
 delta=stats.norm.ppf(.975)/np.sqrt(len(x)-k-3);ci=np.tanh(np.arctanh(np.clip(r,-.999999999,.999999999))+np.array([-delta,delta]))
 return dict(r=r,p=p,lo=ci[0],hi=ci[1])
