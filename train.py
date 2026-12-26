# Fixed estimation fit, causal one-step filtering on validation and test; no test-based selection.
from main import *
from scipy.stats import norm
rows=[]
for asset in ['BENCHMARK','ALP21','ALP01']:
 x=log[asset].dropna()*100; tr=x.loc[:'2024-12-31'].values
 def filt(v,p):
  omega,alpha,beta=p;h=np.empty(len(v));h[0]=np.mean(tr[:20]**2)
  for i in range(1,len(v)):h[i]=omega+alpha*v[i-1]**2+beta*h[i-1]
  return h
 def loss(p):
  h=filt(tr,p);return .5*np.sum(np.log(h)+tr**2/h)
 fit=minimize(loss,[.05,.05,.85],bounds=[(1e-8,10),(0,.999),(0,.999)],constraints=[{'type':'ineq','fun':lambda p:.999-p[1]-p[2]}],method='SLSQP')
 v=x.values; g=filt(v,fit.x) if fit.success else np.full(len(v),np.nan); e=np.full(len(v),np.nan);e[20]=np.mean(v[:20]**2)
 for i in range(21,len(v)):e[i]=.94*e[i-1]+.06*v[i-1]**2
 for name,h in [('GARCH(1,1)',g),('EWMA .94',e),('Rolling 20',x.shift(1).rolling(20).var().values)]:
  for split,mask in [('validation',x.index.str.startswith('2025')),('test',x.index.str.startswith('2026'))]:
   valid=mask&np.isfinite(h)&(h>0);y=v[valid]**2/10000;f=h[valid]/10000
   rows.append(dict(asset=asset,model=name,split=split,n=len(y),rmse=float(np.sqrt(np.mean((y-f)**2))) if len(y) else None,qlike=float(np.mean(np.log(f)+y/f)) if len(y) else None,converged=bool(fit.success) if name.startswith('GARCH') else True,omega=float(fit.x[0]/10000) if name.startswith('GARCH') else None,alpha=float(fit.x[1]) if name.startswith('GARCH') else None,beta=float(fit.x[2]) if name.startswith('GARCH') else None))
pd.DataFrame(rows).to_csv(D.parent/'model_results.csv',index=False)
