from pathlib import Path
import numpy as np, pandas as pd, shutil
from scipy.stats import norm,t,jarque_bera
from statsmodels.tsa.stattools import adfuller,kpss
from statsmodels.stats.diagnostic import acorr_ljungbox,het_arch
import warnings
warnings.filterwarnings('ignore')
D=Path(__file__).resolve().parent; S=D.parent/'Day_44_QUANTUM'
for f in ['investment_universe','historical_market_data','asset_returns','benchmark_returns','expected_portfolio_weights']:
    if (S/(f+'.csv')).exists(): shutil.copyfile(S/(f+'.csv'),D/(('portfolio_weights' if f=='expected_portfolio_weights' else f)+'.csv'))
def save(n,x):
    x=pd.DataFrame(x); x.to_csv(D/(n+'.csv'),index=False); return x
m=pd.read_csv(D/'historical_market_data.csv'); u=pd.read_csv(D/'investment_universe.csv'); a=pd.read_csv(D/'asset_returns.csv'); b=pd.read_csv(D/'benchmark_returns.csv'); w=pd.read_csv(D/'portfolio_weights.csv');
assert len(m)==31500 and not m.duplicated(['asset_id','trading_date']).any() and (m.closing_price>0).all()
assert np.allclose(m.groupby('asset_id').adjusted_closing_price.pct_change(),m.daily_return,equal_nan=True)
r=a.pivot(index='trading_date',columns='asset_id',values='daily_return'); log=a.pivot(index='trading_date',columns='asset_id',values='log_return'); log['BENCHMARK']=np.log1p(b.set_index('trading_date').benchmark_return); r['BENCHMARK']=b.set_index('trading_date').benchmark_return
windows=[5,10,20,30,60,90,252]; save('rolling_volatility_parameters',[{'window':n,'ddof':1,'annualisation':252,'minimum_observations':n} for n in windows]); save('ewma_parameters',[{'lambda':l,'initial_observations':20,'mean':0} for l in [.9,.94,.97]])
stats=[]; rolls=[]; ews=[]; regimes=[]; trans=[]; diagnostics=[]; hs={}; regime_summary=[]
for asset in log:
    x=log[asset]; z=x.dropna(); simple=r[asset].dropna(); stats.append(dict(asset_id=asset,n=len(z),mean_daily=simple.mean(),annual_arithmetic=252*simple.mean(),annual_geometric=np.exp(z.mean()*252)-1, cumulative=np.exp(z.sum())-1,variance=z.var(),annual_vol=z.std()*np.sqrt(252),skew=z.skew(),excess_kurtosis=z.kurt(),downside=np.sqrt(np.mean(np.minimum(z,0)**2))*np.sqrt(252),q01=z.quantile(.01),q99=z.quantile(.99),minimum=z.min(),maximum=z.max()))
    q=pd.DataFrame({'asset_id':asset,'trading_date':x.index,**{f'vol_{n}':x.rolling(n).std().values*np.sqrt(252) for n in windows}}); rolls.append(q)
    for lam in [.9,.94,.97]:
        h=np.full(len(x),np.nan); v=x.to_numpy(); valid=np.flatnonzero(np.isfinite(v)); start=valid[19]+1; h[start]=np.mean(v[valid[:20]]**2)
        for i in range(start+1,len(v)): h[i]=lam*h[i-1]+(1-lam)*v[i-1]**2
        ews.append(pd.DataFrame({'asset_id':asset,'trading_date':x.index,'lambda':lam,'variance':h,'annual_vol':np.sqrt(252*h)}))
        if lam==.94: hs[asset]=h
    vol=x.rolling(20).std()*np.sqrt(252); thresholds=[vol.shift(1).expanding(min_periods=60).quantile(p) for p in [.25,.75,.9]]; labels=np.select([vol<=thresholds[0],vol<=thresholds[1],vol<=thresholds[2]],['Low','Normal','Elevated'],default='Severe'); lab=pd.Series(labels,index=x.index).where(thresholds[0].notna() & vol.notna()); regimes.append(pd.DataFrame({'asset_id':asset,'trading_date':x.index,'annual_vol':vol.values,'q25':thresholds[0].values,'q75':thresholds[1].values,'q90':thresholds[2].values,'regime':lab.values})); counts=pd.crosstab(lab.shift(1),lab)
    for prev,row in counts.iterrows():
        for nxt,c in row.items(): trans.append(dict(asset_id=asset,from_regime=prev,to_regime=nxt,count=c,probability=c/row.sum()))
    for name,group in pd.DataFrame({'regime':lab,'r':x,'v':vol}).dropna().groupby('regime'):
        run=(lab!=lab.shift()).cumsum(); durations=lab[lab==name].groupby(run).size(); regime_summary.append(dict(asset_id=asset,regime=name,count=len(group),frequency=len(group)/lab.notna().sum(),mean_return=group.r.mean(),mean_vol=group.v.mean(),mean_run_days=durations.mean()))
    for kind,series in [('price_log',z.cumsum()),('return',z),('squared_return',z*z),('absolute_return',abs(z)),('ewma_standardised',pd.Series(x.to_numpy()/np.sqrt(hs[asset]),index=x.index).dropna())]:
        vals=series.dropna(); diagnostics.append(dict(asset_id=asset,series=kind,adf_p=adfuller(vals,autolag=None,maxlag=5)[1],kpss_p=kpss(vals,nlags='auto')[1],ljung_box_p=acorr_ljungbox(vals,lags=[10],return_df=True).lb_pvalue.iloc[0],arch_lm_p=het_arch(vals,nlags=5)[1],jb_p=jarque_bera(vals).pvalue))
s=save('expected_return_statistics',stats); roll=save('expected_rolling_volatility',pd.concat(rolls)); ew=save('expected_ewma_volatility',pd.concat(ews)); save('expected_volatility_regimes',pd.concat(regimes)); save('expected_regime_transitions',trans); save('regime_summary',regime_summary); save('statistical_diagnostics',diagnostics)
# Existing synthetic OHLC, no new prices
out=[]
for asset,g in m.groupby('asset_id'):
    o,h,l,c=[g[k] for k in ['open','high','low','closing_price']]; valid=(l>0)&(h>=np.maximum(o,c))&(l<=np.minimum(o,c)); oc=np.log(c/o).where(valid); overnight=np.log(o/c.shift()).where(valid); hl=np.log(h/l).where(valid); rs=(np.log(h/o)*np.log(h/c)+np.log(l/o)*np.log(l/c)).where(valid); n=20; k=.34/(1.34+(n+1)/(n-1)); yz=overnight.rolling(n).var()+k*oc.rolling(n).var()+(1-k)*rs.rolling(n).mean(); out.append(pd.DataFrame({'asset_id':asset,'trading_date':g.trading_date,'valid_ohlc':valid,'parkinson':np.sqrt(252*(hl**2/(4*np.log(2))).rolling(n).mean()),'garman_klass':np.sqrt(252*(.5*hl**2-(2*np.log(2)-1)*oc**2).rolling(n).mean()),'rogers_satchell':np.sqrt(252*rs.rolling(n).mean()),'yang_zhang':np.sqrt(252*yz)}))
save('expected_range_volatility',pd.concat(out)); save('regime_assumptions',[dict(window=20,minimum_prior=60,q_low=.25,q_normal=.75,q_elevated=.9)])
# Deterministic examples, not fitted
omega=.000002; alpha=.08; beta=.90; h0=.0001; shock=.04
save('garch_reference_parameters',[dict(omega=omega,alpha=alpha,beta=beta,previous_variance=h0,innovation=shock,classification='assumed')]); save('arch_reference_examples',[dict(omega=.00002,alpha=.2,innovation=shock,variance=.00002+.2*shock**2)]);
base=omega+alpha*shock**2+beta*h0; long=omega/(1-alpha-beta); save('expected_garch_reference_results',[dict(horizon=k,variance=long+(alpha+beta)**(k-1)*(base-long),annual_vol=np.sqrt(252*(long+(alpha+beta)**(k-1)*(base-long))),half_life=np.log(.5)/np.log(alpha+beta)) for k in range(1,21)])
save('egarch_reference_examples',[dict(z=z,omega=-.2,alpha=.15,beta=.98,gamma=-.1,previous_variance=h0,variance=np.exp(-.2+.15*(abs(z)-np.sqrt(2/np.pi))+.98*np.log(h0)-.1*z)) for z in [-2,2]])
save('gjr_garch_reference_examples',[dict(innovation=z,omega=omega,alpha=.06,beta=.88,gamma=.08,previous_variance=h0,variance=omega+(.06+.08*(z<0))*z*z+.88*h0) for z in [-shock,shock]])
save('distribution_assumptions',[dict(distribution='normal',df=None,variance=1),dict(distribution='standardised Student t',df=6,variance=1)])
# Constant correlation estimated on training only. Simple return portfolio and EWMA simple return variance, not log-return mixing.
R=r.drop(columns='BENCHMARK'); corr=R.loc[:'2024-12-31'].corr().values; assert np.linalg.eigvalsh(corr).min()>-1e-10
save('conditional_correlation',pd.DataFrame(corr,index=R.columns,columns=R.columns).reset_index(names='asset_id'))
H=np.full(R.shape,np.nan); V=R.values; H[21]=np.mean(V[1:21]**2,axis=0)
for i in range(22,len(V)): H[i]=.94*H[i-1]+.06*V[i-1]**2
P=[]; risks=[]; targets=[]; contrib=[]; strategies=['Equal weight','Global minimum variance','Maximum Sharpe','Risk parity'];
for name in strategies:
    ww=w[w.strategy==name].set_index('asset_id').weight.reindex(R.columns).values; assert abs(ww.sum()-1)<1e-8
    pr=R@ww; covvar=np.einsum('ij,jk,ik->i',np.sqrt(H)*ww,corr,np.sqrt(H)*ww); pv=np.sqrt(covvar); P.append(pd.DataFrame({'strategy':name,'trading_date':R.index,'daily_return':pr.values,'rolling_20_annual':pr.rolling(20).std().values*np.sqrt(252),'conditional_daily_variance':covvar,'conditional_annual_vol':pv*np.sqrt(252)}))
    for conf in [.95,.99]:
        q=norm.ppf(conf); qt=t.ppf(conf,6); scale=np.sqrt(4/6); hist=(-pr.shift(1)).rolling(252).quantile(conf); risks.append(pd.DataFrame({'strategy':name,'trading_date':R.index,'confidence':conf,'historical_var':hist.values,'normal_var':pv*q,'normal_es':pv*norm.pdf(q)/(1-conf),'student_t_var':pv*qt*scale,'student_t_es':pv*scale*t.pdf(qt,6)*(6+qt**2)/((6-1)*(1-conf)),'normal_exceedance':np.where(np.isfinite(pv),(-pr.values>pv*q).astype(float),np.nan)}))
    for target in [.05,.1,.15]:
        risky=np.minimum(1,target/(pv*np.sqrt(252))); targets.append(pd.DataFrame({'strategy':name,'trading_date':R.index,'target_annual_vol':target,'risky_weight':risky,'cash_weight':1-risky}))
    h=H[-1]; C=np.sqrt(h)[:,None]*corr*np.sqrt(h)[None,:]; sigma=np.sqrt(ww@C@ww); rc=ww*(C@ww)/sigma; assert abs(rc.sum()-sigma)<1e-10
    for asset,v in zip(R.columns,rc): contrib.append(dict(strategy=name,asset_id=asset,daily_risk_contribution=v,percent_contribution=v/sigma))
p=save('expected_portfolio_volatility',pd.concat(P)); save('expected_conditional_risk',pd.concat(risks)); save('expected_volatility_targeting',pd.concat(targets)); save('risk_contributions',contrib); save('conditional_risk_assumptions',[dict(mean=0,confidence=c,student_df=6,historical_window=252,correlation='training only') for c in [.95,.99]]); save('volatility_targeting_assumptions',[dict(target=x,cap=1,cash_annual=.06,transaction_cost_per_side=.001) for x in [.05,.1,.15]])
# Shock trajectory with distinct portfolio covariance stress overlay
sc=[('Base',.0,.08,.90,1,1,0),('Positive shock',.04,.08,.90,1,1,0),('Negative shock',-.04,.08,.90,1,1,0),('Persistence',.04,.08,.915,1,1,0),('Long run volatility',.04,.08,.90,2,1,0),('Rapid reversion',.04,.08,.65,1,1,0),('Prolonged elevated',.06,.08,.91,2,1,0),('IT sector shock',.04,.08,.90,1,1.5,0),('Correlation convergence',.04,.08,.90,1,1,.5),('Combined severe',-.08,.10,.89,3,2,.7)]
scdf=save('volatility_shock_scenarios',[dict(scenario=n,innovation=e,alpha=a,beta=b,omega=omega*mult,sector_vol_multiplier=sm,correlation_mix=cm) for n,e,a,b,mult,sm,cm in sc]); sr=[]; ww=w[w.strategy=='Global minimum variance'].set_index('asset_id').weight.reindex(R.columns).values
for row in scdf.itertuples():
    pers=row.alpha+row.beta; lr=row.omega/(1-pers); v=row.omega+row.alpha*row.innovation**2+row.beta*h0; sd=np.sqrt(H[-1]); sd=sd*np.where(u.set_index('asset_id').sector.reindex(R.columns).values=='IT',row.sector_vol_multiplier,1); cor=(1-row.correlation_mix)*corr+row.correlation_mix*np.ones_like(corr); port=np.sqrt((ww*sd)@cor@(ww*sd));
    for k in range(1,21):
        vv=lr+pers**(k-1)*(v-lr); sr.append(dict(scenario=row.scenario,horizon=k,variance=vv,annual_vol=np.sqrt(vv*252),half_life=np.log(.5)/np.log(pers),long_run_variance=lr,portfolio_overlay_annual_vol=port*np.sqrt(252),portfolio_overlay_var95=port*norm.ppf(.95)))
save('expected_volatility_shock_results',sr)
print(s[['asset_id','annual_vol']].sort_values('annual_vol').iloc[[0,-1]].to_string(index=False)); print(p.groupby('strategy').tail(1).to_string(index=False)); print(pd.DataFrame(sr).query('horizon==1').to_string(index=False))
