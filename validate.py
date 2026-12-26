from main import *
rows=[]
def check(name,actual,expected):
 a=np.asarray(actual,float);b=np.asarray(expected,float);ok=np.isclose(a,b,atol=1e-8,rtol=0,equal_nan=True);rows.append(dict(check=name,total=ok.size,passed=int(ok.sum())))
for asset in log:
 x=log[asset]; ref=roll[roll.asset_id==asset]
 for n in [5,10,20,30,60,90,252]:check(f'{asset} rolling {n}',x.rolling(n).std()*np.sqrt(252),ref[f'vol_{n}'])
 for lam in [.9,.94,.97]:
  v=x.values;h=np.full(len(v),np.nan);h[21]=np.mean(v[1:21]**2)
  for i in range(22,len(v)):h[i]=lam*h[i-1]+(1-lam)*v[i-1]**2
  check(f'{asset} EWMA {lam}',h,ew[(ew.asset_id==asset)&(ew['lambda']==lam)].variance)
for r in scenarios.itertuples():
 out=shock(Shock(innovation=r.innovation,alpha=r.alpha,beta=r.beta,omega=r.omega));check(r.scenario,[x['vol'] for x in out['series']],shocks[shocks.scenario==r.scenario].annual_vol)
pd.DataFrame(rows).to_csv(D.parent/'validation.csv',index=False);print(pd.DataFrame(rows)[['total','passed']].sum())
