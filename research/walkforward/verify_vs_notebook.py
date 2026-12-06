import time, sys, numpy as np, pandas as pd, numba as nb
sys.path.insert(0,'.')
from signals import ema
import vectorbt as vbt
grid=pd.read_csv('../../results/grid_search/SPY_grid.csv')
close=pd.read_csv('../../data/prices/SPY.csv',index_col=0,parse_dates=True)['Close'].loc['2015-01-01':'2021-12-31']
c=close.values.astype(float)

@nb.njit(cache=True)
def cu(a,b,i):
    if i==0: return False
    if np.isnan(a[i]) or np.isnan(b[i]) or np.isnan(a[i-1]) or np.isnan(b[i-1]): return False
    return a[i]>b[i] and a[i-1]<b[i-1]

@nb.njit(cache=True)
def sharpe_one(c,e1,e2,e3,fee):
    # vectorbt from_signals replica: signals shifted 1 bar, fill at that bar's close, fee on each fill
    n=len(c); inpos=False; cash=1.0; sh=0.0; prev_val=1.0
    rets=np.zeros(n); pend_e=False; pend_x=False
    for i in range(n):
        ent=pend_e; ext=pend_x
        if ent and ext: ent=False; ext=False          # vbt: conflicting signals ignored
        if ent and not inpos:
            sh=cash*(1-fee)/c[i]; cash=0.0; inpos=True
        elif ext and inpos:
            cash=sh*c[i]*(1-fee); sh=0.0; inpos=False
        val=cash+sh*c[i]
        rets[i]=val/prev_val-1 if i>0 else 0.0
        prev_val=val
        pend_e=cu(e1,e2,i) or cu(e1,e3,i) or cu(e2,e3,i)
        pend_x=cu(e2,e1,i) or cu(e3,e1,i) or cu(e3,e2,i)
    r=rets[1:]
    return r.mean()/r.std()*np.sqrt(365.0)        # vectorbt freq='D' -> 365-day year

spans=sorted(set(grid.ema1)|set(grid.ema2)|set(grid.ema3))
E={s:ema(c,int(s)) for s in spans}
sharpe_one(c,E[4],E[80],E[100],0.001)  # compile
t0=time.time()
mine=np.array([sharpe_one(c,E[a],E[b],E[d],0.001) for a,b,d in grid[['ema1','ema2','ema3']].values])
t_mine=time.time()-t0
# time the notebook's own method (vectorbt per combo) on 100 combos
sub=grid.sample(100,random_state=0)
t0=time.time()
for a,b,d in sub[['ema1','ema2','ema3']].values:
    m1=vbt.MA.run(close,int(a),ewm=True).ma; m2=vbt.MA.run(close,int(b),ewm=True).ma; m3=vbt.MA.run(close,int(d),ewm=True).ma
    en=(m1.vbt.crossed_above(m2)|m1.vbt.crossed_above(m3)|m2.vbt.crossed_above(m3)).shift(1).fillna(False)
    ex=(m1.vbt.crossed_below(m2)|m1.vbt.crossed_below(m3)|m2.vbt.crossed_below(m3)).shift(1).fillna(False)
    pf=vbt.Portfolio.from_signals(close=close.to_numpy(float),entries=en.to_numpy(bool),exits=ex.to_numpy(bool),init_cash=100000,fees=0.001,freq='D')
    s=pf.sharpe_ratio()
t_vbt=(time.time()-t0)/100*len(grid)
g=grid.sharpe.values
print(f"combos: {len(grid):,}")
print(f"my method:        {t_mine:6.1f} s for all combos")
print(f"notebook method:  ~{t_vbt/60:5.1f} min for all combos (timed on 100, scaled)")
print(f"correlation with your stored Sharpes: {np.corrcoef(mine,g)[0,1]:.4f}")
print(f"median abs difference: {np.median(np.abs(mine-g)):.4f}   within 0.02: {(np.abs(mine-g)<0.02).mean():.1%}")
top_g=set(map(tuple,grid.nlargest(20,'sharpe')[['ema1','ema2','ema3']].values))
order=np.argsort(-mine)[:20]; top_m=set(map(tuple,grid.iloc[order][['ema1','ema2','ema3']].values))
print("your top 3:", grid.nlargest(3,'sharpe')[['ema1','ema2','ema3','sharpe']].values.round(3).tolist())
print("my top 3:  ", [list(grid.iloc[i][['ema1','ema2','ema3']].astype(int))+[round(mine[i],3)] for i in order[:3]])
print("overlap of top-20 lists:", len(top_g&top_m),"/ 20")
