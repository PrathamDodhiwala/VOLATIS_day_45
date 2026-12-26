from pathlib import Path
import numpy as np,pandas as pd
from fastapi import FastAPI,HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from scipy.optimize import minimize
from pydantic import BaseModel
D=Path(__file__).resolve().parent.parent/'reference'; S=Path(__file__).resolve().parent/'static'
def read(n):return pd.read_csv(D/(n+'.csv'))
def records(d):return d.replace([np.inf,-np.inf],np.nan).astype(object).where(pd.notna(d),None).to_dict('records')
m=read('historical_market_data'); a=read('asset_returns'); b=read('benchmark_returns'); roll=read('expected_rolling_volatility'); ew=read('expected_ewma_volatility'); reg=read('expected_volatility_regimes'); stats=read('expected_return_statistics'); port=read('expected_portfolio_volatility'); scenarios=read('volatility_shock_scenarios'); shocks=read('expected_volatility_shock_results'); log=a.pivot(index='trading_date',columns='asset_id',values='log_return'); log['BENCHMARK']=np.log1p(b.set_index('trading_date').benchmark_return)
app=FastAPI(title='VOLATIS');app.mount('/static',StaticFiles(directory=S),name='static')
@app.get('/')
def home():return FileResponse(S/'index.html')
@app.get('/api/assets')
def assets():return records(stats)
@app.get('/api/asset/{asset}')
def asset(asset:str,decay:float=.94):
 if asset not in log or not 0<decay<1:raise HTTPException(422,'Invalid asset or decay')
 x=log[asset]; v=x.values; h=np.full(len(v),np.nan);h[21]=np.mean(v[1:21]**2)
 for i in range(22,len(v)):h[i]=decay*h[i-1]+(1-decay)*v[i-1]**2
 q=pd.DataFrame({'date':x.index,'price':(m[m.asset_id==asset].adjusted_closing_price.values if asset!='BENCHMARK' else m[m.asset_id==m.asset_id.iloc[0]].benchmark_value.values),'return':v,'ewma':np.sqrt(252*h),**{f'v{n}':x.rolling(n).std().values*np.sqrt(252) for n in [5,10,20,30,60,90,252]}});q['regime']=reg[reg.asset_id==asset].regime.values
 return {'series':records(q),'diagnostics':records(read('statistical_diagnostics').query('asset_id==@asset')),'transitions':records(read('expected_regime_transitions').query('asset_id==@asset')),'range':records(read('expected_range_volatility').query('asset_id==@asset'))}
class Shock(BaseModel):
 innovation:float=.04;alpha:float=.08;beta:float=.9;omega:float=.000002;previous_variance:float=.0001
@app.post('/api/shock')
def shock(p:Shock):
 z=p.alpha+p.beta
 if min(p.alpha,p.beta,p.previous_variance)<0 or p.omega<=0 or not 0<z<1:raise HTTPException(422,'Require positive omega and 0 < alpha + beta < 1')
 lr=p.omega/(1-z);h=p.omega+p.alpha*p.innovation**2+p.beta*p.previous_variance
 return {'half_life':float(np.log(.5)/np.log(z)),'long_run':lr,'series':[{'day':k,'vol':float(np.sqrt(252*(lr+z**(k-1)*(h-lr))))} for k in range(1,21)]}
@app.get('/api/portfolio')
def portfolio():return {'series':records(port),'risk':records(read('expected_conditional_risk').groupby(['strategy','confidence']).tail(1)),'contributions':records(read('risk_contributions')),'scenarios':records(shocks.query('horizon==1'))}
@app.get('/api/validation')
def validation():return records(pd.read_csv(D.parent/'validation.csv'))
@app.get('/api/models')
def models():return records(pd.read_csv(D.parent/'model_results.csv'))
@app.get('/api/export/{name}')
def export(name:str):
 if name not in ['expected_rolling_volatility','expected_ewma_volatility','expected_conditional_risk','expected_portfolio_volatility']:raise HTTPException(404)
 return FileResponse(D/(name+'.csv'),filename=name+'.csv')
