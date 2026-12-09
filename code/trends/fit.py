"""Trend fitting and forecasting for The Academic Forecast.

Every model is fit by least squares on the log of the series (multiplicative errors),
so AICc values are comparable across models. Models are ranked by rolling-origin
backtest error; prediction intervals come from a moving-block residual bootstrap.
"""
import json, math, sys
import numpy as np
from scipy.optimize import curve_fit
import warnings
warnings.filterwarnings('ignore')
RNG = np.random.default_rng(20261208)

def _lin(t, a, b): return np.log(np.clip(a + b*t, 1e-9, None))
def _exp(t, a, b): return a + b*t
def _quad(t, a, b, c): return np.log(np.clip(a + b*t + c*t*t, 1e-9, None))
def _logis(t, K, r, t0): return np.log(K) - np.log1p(np.exp(-r*(t - t0)))

NAMES = {'lin': 'Straight line', 'exp': 'Exponential', 'quad': 'Quadratic',
         'logis': 'Logistic (S-curve)', 'naive': 'No change (last value)',
         'rwd': 'Recent pace (random walk with drift)', 'damped': 'Damped trend'}
K_PAR = {'lin': 2, 'exp': 2, 'quad': 3, 'logis': 3, 'naive': 0, 'rwd': 1, 'damped': 3}
STEPMODELS = ('naive', 'rwd', 'damped')

def _holt(y, steps, a, b, phi):
    # damped additive trend with gaps of several periods (steps[i] = periods between obs i-1 and i)
    l, tr = y[0], (y[1]-y[0])/steps[1]
    pred = [y[0]]
    for i in range(1, len(y)):
        h = steps[i]; damp = sum(phi**j for j in range(1, h+1))
        f = l + damp*tr; pred.append(f)
        lp = l
        l = a*y[i] + (1-a)*f
        tr = b*(l-lp)/h + (1-b)*(phi**h)*tr
    return np.array(pred), l, tr

class Fit:
    def __init__(self, kind, t, y):
        self.kind = kind; self.t = np.asarray(t, float); self.y = np.asarray(y, float)
        self.t0 = self.t[-1]; self.tc = self.t - self.t0
        self.per = float(np.median(np.diff(self.t)))
        if kind in ('naive', 'rwd'):
            d = np.diff(self.y); dt = np.diff(self.t)
            self.drift = d.sum()/dt.sum() if kind == 'rwd' else 0.0
            self.p = (self.drift,)
            self.res = (d - self.drift*dt)/np.sqrt(dt/self.per)
            self.ok = True
            return
        if kind == 'damped':
            steps = np.concatenate([[1], np.maximum(1, np.round(np.diff(self.t)/self.per).astype(int))])
            self.steps = steps
            best = None
            for a in np.linspace(0.05, 0.95, 19):
                for b in np.linspace(0.05, 0.95, 10):
                    for phi in (0.8, 0.85, 0.9, 0.94, 0.98):
                        pr, l, tr = _holt(self.y, steps, a, b, phi)
                        e = float(((self.y[2:]-pr[2:])**2).sum())
                        if best is None or e < best[0]: best = (e, a, b, phi, l, tr, pr)
            _, a, b, phi, self.l, self.tr, pr = best
            self.p = (a, b, phi); self.res = (self.y - pr)[2:]; self.pr = pr
            self.ok = len(self.res) >= 3
            return
        f, p0, bounds = self._setup()
        try:
            self.p, _ = curve_fit(f, self.tc, self.y, p0=p0, bounds=bounds, maxfev=20000)
            self.f = f; self.ok = True
            self.res = self.y - f(self.tc, *self.p)
        except Exception:
            self.ok = False

    def _setup(self):
        t, y = self.tc, self.y; v = np.exp(y)
        b_e, a_e = np.polyfit(t, y, 1)
        if self.kind == 'exp':
            return _exp, (a_e, b_e), (-np.inf, np.inf)
        if self.kind == 'lin':
            b, a = np.polyfit(t, v, 1)
            return _lin, (a, b), (-np.inf, np.inf)
        if self.kind == 'quad':
            c, b, a = np.polyfit(t, v, 2)
            return _quad, (a, b, c), (-np.inf, np.inf)
        if self.kind == 'logis':
            vmax = v.max()
            return _logis, (vmax*1.5, max(b_e, 0.05), t[-1]), ([vmax*0.9, 1e-4, t[0]-50], [vmax*100, 20, t[-1]+60])

    def predict(self, tt):
        tt = np.asarray(tt, float)
        if self.kind in ('naive', 'rwd'):
            return self.y[-1] + self.drift*(tt - self.t[-1])
        if self.kind == 'damped':
            phi = self.p[2]; out = []
            for x in tt:
                h = max(1, int(round((x - self.t[-1])/self.per)))
                out.append(self.l + self.tr*sum(phi**j for j in range(1, h+1)))
            return np.array(out)
        return self.f(tt - self.t0, *self.p)

    def fitted(self):
        if self.kind in ('naive', 'rwd'):
            return np.concatenate([[self.y[0]], self.y[:-1] + self.drift*np.diff(self.t)])
        if self.kind == 'damped':
            return self.pr
        return self.predict(self.t)

    def aicc(self):
        if self.kind in STEPMODELS: return None
        n = len(self.y); k = K_PAR[self.kind] + 1
        rss = float((self.res**2).sum())
        if n - k - 1 <= 0: return None
        return n*math.log(rss/n) + 2*k + 2*k*(k+1)/(n-k-1)

def backtest(kind, t, y, H):
    """Rolling origin: for each of the last H origins, fit on earlier data and
    forecast every later point. Returns RMSE on the log scale."""
    errs = []; n = len(y)
    for o in range(n-H, n):
        if o < K_PAR[kind] + 4: continue
        m = Fit(kind, t[:o], y[:o])
        if not m.ok: return None
        errs.extend(m.predict(t[o:]) - y[o:])
    return float(np.sqrt(np.mean(np.square(errs)))) if errs else None

def bootstrap(kind, t, y, tf, B=1000, block=None):
    """Moving-block residual bootstrap. Returns array (B, len(tf)) of log forecasts."""
    base = Fit(kind, t, y); n = len(y)
    block = block or max(1, round(n**(1/3)))
    res = base.res - base.res.mean()
    out = []
    def blocks(L):
        idx = []
        while len(idx) < L:
            s = RNG.integers(0, len(res) - block + 1)
            idx.extend(range(s, s+block))
        return res[np.array(idx[:L])]
    hstep = np.diff(np.concatenate([[t[-1]], tf]))
    for _ in range(B):
        if kind in ('naive', 'rwd'):
            per = base.per
            d = blocks(n-1)*np.sqrt(np.diff(t)/per) + base.drift*np.diff(t)
            ys = np.concatenate([[y[0]], y[0] + np.cumsum(d)])
            m = Fit(kind, t, ys)
            sh = blocks(len(tf))
            path = y[-1] + np.cumsum(m.drift*hstep + sh*np.sqrt(hstep/per))
            out.append(path); continue
        if kind == 'damped':
            # simulate forward: shocks hit the level and feed the trend, as in the model
            a, b, phi = base.p; per = base.per
            l, tr = base.l, base.tr; path = []
            sh = blocks(len(tf))
            for i, hs in enumerate(hstep):
                h = max(1, int(round(hs/per)))
                for j in range(h):
                    f = l + phi*tr
                    e = sh[i]/np.sqrt(h)
                    lp = l; l = f + a*e
                    tr = phi*tr + a*b*e
                path.append(l)
            out.append(np.array(path)); continue
        ys = base.fitted() + blocks(n)
        m = Fit(kind, t, ys)
        if not m.ok: continue
        noise = blocks(len(tf))
        out.append(m.predict(tf) + noise)
    return np.array(out)

def coverage(kind, t, y, H, B=400):
    """Fit on all but the last H points, build an 80% interval, and count how many
    held-out points fall inside it."""
    n = len(y)
    if n - H < K_PAR[kind] + 3: return None
    sims = bootstrap(kind, t[:n-H], y[:n-H], t[n-H:], B=B)
    if len(sims) < 50: return None
    lo, hi = np.percentile(sims, [10, 90], axis=0)
    inside = int(((y[n-H:] >= lo) & (y[n-H:] <= hi)).sum())
    return inside, H

def analyse(t, v, H, tf, kinds=('lin', 'exp', 'quad', 'logis', 'naive', 'rwd', 'damped')):
    t = np.asarray(t, float); y = np.log(np.asarray(v, float)); tf = np.asarray(tf, float)
    rows = []
    for k in kinds:
        m = Fit(k, t, y)
        if not m.ok: continue
        bt = backtest(k, t, y, H)
        rows.append(dict(kind=k, name=NAMES[k], aicc=m.aicc(), bt=bt))
    aics = [r['aicc'] for r in rows if r['aicc'] is not None]
    amin = min(aics)
    wsum = sum(math.exp(-(a-amin)/2) for a in aics)
    for r in rows:
        r['w'] = None if r['aicc'] is None else math.exp(-(r['aicc']-amin)/2)/wsum
        r['miss'] = None if r['bt'] is None else math.exp(r['bt']) - 1
    ranked = sorted([r for r in rows if r['bt'] is not None], key=lambda r: r['bt'])
    best = ranked[0]['kind']
    sims = bootstrap(best, t, y, tf)
    q = {p: np.exp(np.percentile(sims, p, axis=0)).tolist() for p in (2.5, 10, 50, 90, 97.5)}
    cov = coverage(best, t, y, H)
    m = Fit(best, t, y)
    q['point'] = np.exp(m.predict(tf)).tolist()
    curves = [r for r in rows if r['aicc'] is not None]
    bc = min(curves, key=lambda r: r['aicc'])['kind']
    cm = Fit(bc, t, y)
    grid = np.linspace(t[0], tf[-1], 120)
    return dict(models=rows, best=best, tf=tf.tolist(), q=q, coverage=cov,
                params=[float(x) for x in m.p], best_curve=bc,
                curve_t=grid.tolist(), curve_v=np.exp(cm.predict(grid)).tolist())

if __name__ == '__main__':
    S = json.load(open(sys.argv[1]))
    out = {}
    SPEC = {
        'faculty': dict(H=6, tf=list(range(2024, 2031))),
        'aishare': dict(H=24, tf=[2026 + (m - 0.5)/12 for m in range(11, 13)] + [y + (m - 0.5)/12 for y in (2027, 2028) for m in range(1, 13)]),
        'post_sci': dict(H=24, tf=[2026 + 11.5/12] + [y + (m - 0.5)/12 for y in (2027, 2028) for m in range(1, 13)]),
        'post_edu': dict(H=24, tf=[2026 + 11.5/12] + [y + (m - 0.5)/12 for y in (2027, 2028) for m in range(1, 13)]),
        'arxiv': dict(H=3, tf=list(range(2026, 2031))),
        'neurips': dict(H=3, tf=list(range(2026, 2031))),
        'iclr': dict(H=3, tf=list(range(2027, 2031))),
        'sdl': dict(H=3, tf=list(range(2026, 2031)), start=2015),
    }
    for k, sp in SPEC.items():
        s = S[k]; t, v = s['t'], s['v']
        if 'start' in sp:
            keep = [i for i, x in enumerate(t) if x >= sp['start']]
            t = [t[i] for i in keep]; v = [v[i] for i in keep]
        r = analyse(t, v, sp['H'], sp['tf'])
        r['t'] = t; r['v'] = v; r['H'] = sp['H']
        out[k] = r
        print(f"\n== {k} (n={len(t)}, H={sp['H']}) best={r['best']} coverage={r['coverage']}")
        for m in r['models']:
            a = 'n/a' if m['aicc'] is None else f"{m['aicc']:.1f}"
            w = '' if m['w'] is None else f"w={m['w']:.2f}"
            mi = 'n/a' if m['miss'] is None else f"{100*m['miss']:.1f}%"
            print(f"   {m['name']:<24} AICc {a:>8} {w:<7} backtest miss {mi}")
        last = len(r['tf']) - 1
        print('   forecast end', r['tf'][last], 'point', round(r['q']['point'][last], 2), 'median', round(r['q'][50][last], 2),
              '80%', round(r['q'][10][last], 2), round(r['q'][90][last], 2),
              '95%', round(r['q'][2.5][last], 2), round(r['q'][97.5][last], 2))
    json.dump(out, open(sys.argv[2], 'w'))
