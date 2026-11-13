# ===== 10_inference.py =====
import os
import re
import sys
import math
import argparse
import json
import importlib
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
C = importlib.import_module('06_compare_versions')
import author_names as AN
W = dict(shop=3.0, author=2.0, kkd=2.0, jg=1.0, y20=1.0, y40=0.5)
SCHEMES = {'pts': dict(mode='sum', geo='dyn', p=dict(shop=3.0, author=1.0, kkd=1.0, jg=1.0), date=False, label='Points, edge-building weights and travel-time decay (main)'), 'pts_a2': dict(mode='sum', geo='dyn', p=dict(shop=3.0, author=2.0, kkd=1.0, jg=1.0), date=False, label='Same rule, same author 2'), 'pts_eq': dict(mode='sum', geo='dyn', p=dict(shop=1.0, author=1.0, kkd=1.0, jg=1.0), date=False, label='Same rule, equal weights'), 'add': dict(mode='sum', geo='fu', p=dict(W), date=True, label='Earlier points 3/2/2/1 + date, same prefecture'), 'add_eq': dict(mode='sum', geo='fu', p=dict(shop=1, author=1, kkd=1, jg=1, y20=1, y40=1), date=True, label='Earlier points, equal weights'), 'edge': dict(mode='or', geo='fu', p=dict(shop=0.9, author=0.6, kkd=0.3, jg=0.3), time=True, label='Strength overlay 1 − Π(1 − p), same prefecture')}
MAIN = 'pts'
TAU = dict(shop=24.0, kkd=12.0, jg=24.0)
GEO_MIN = 0.05
EVN = dict(shop='same shop', author='same author', kkd='printing place', jg='native place', date='date')
BINS = {'dyn': ([0, 1.5, 2.5, 3.5, 4.5, 1000000000.0], ['<1.5', '1.5–2.5', '2.5–3.5', '3.5–4.5', '≥4.5']), 'fu': ([-0.1, 2, 3, 4, 5, 6, 1000000000.0], ['≤2', '3', '4', '5', '6', '>6']), 'or': ([-0.01, 0.35, 0.55, 0.75, 0.95, 1.01], ['≤0.35', '0.35–0.55', '0.55–0.75', '0.75–0.95', '>0.95'])}
THRESH = 3.0
HIGH = 4.0
KMAX = 20
N_EX = 5
N_NULL = 1000
N_BOOT = 2000
SEED = 7
VERS = ['L2a_F', 'L2b_F', 'L2c_F', 'L3_F']
STEPS = [('L1', 'L2a_F'), ('L1', 'L2b_F'), ('L1', 'L2c_F'), ('L1', 'L3_F'), ('L2a_F', 'L3_F'), ('L2b_F', 'L3_F'), ('L2c_F', 'L3_F')]
TARGET = 'L3_F'
PERIODS = [(None, 1522, '<1522'), (1522, 1573, '1522–1572'), (1573, None, '≥1573')]

def log(*a):
    print(*a, flush=True)
    LOG.append(' '.join((str(x) for x in a)))
LOG = []

def S(x):
    return x if isinstance(x, str) and x else None

def authors(a):
    a = S(a)
    if not a:
        return frozenset()
    return frozenset((x for x in re.split('[、，,;；\\s]+', a) if len(x) >= 2))

def is_only(p):
    return isinstance(p, str) and len(p) <= 3 and p.endswith('氏')

def coord(row, f):
    if row.get(f + '_有坐标') != 'True' or row.get(f + '_配准_状态') != '已定':
        return None
    try:
        return (float(row[f + '_配准_经度']), float(row[f + '_配准_纬度']))
    except (TypeError, ValueError):
        return None

def load(v, c2f):
    d = pd.read_csv(os.path.join(B.DATA_DIR, B.VERSION_FILES[v]), dtype=str, low_memory=False)
    jgf = '刊刻者籍贯_含CBDB' if '刊刻者籍贯_含CBDB_配准_经度' in d.columns else '刊刻者籍贯'
    out = []
    for r in d.to_dict('records'):
        p = B.person_name(r.get('刊刻者'))
        shop = B.shop_key(r['书坊堂号']) if isinstance(r.get('书坊堂号'), str) else None
        kc, jc = (coord(r, '刊刻地'), coord(r, jgf))
        sc = coord(r, '书坊所在地') or kc
        fu = lambda c: S(c2f.get(C.rkey(c))) if c else None
        out.append({'ID': r['ID'], 'title': B.norm(r['题名']) if isinstance(r.get('题名'), str) else r['ID'], 'title_raw': r.get('题名'), 'author': '、'.join((B.norm(n) for n, _d in AN.parse(r.get('著者'), r.get('著者朝代')))) or None, 'person': p, 'person_raw': r.get('刊刻者'), 'year': B.year_of(r.get('年代')), 'shop': shop, 'shop_raw': r.get('书坊堂号'), 'kkd_raw': r.get('刊刻地'), 'kkd_c': kc, 'kkd_fu': fu(kc), 'jg_raw': r.get(jgf), 'jg_c': jc, 'jg_fu': fu(jc), 'shop_fu': fu(sc), 'shop_c': sc})
    return pd.DataFrame(out).set_index('ID')
MASK = 'project'
_PRE = re.compile('^(新刻|新刊|重刻|重刊|新鐫|新鍥|校正|重訂|增訂|新編|合刻|新板|京本|鼎鐫|鐫|刻|精刻|重校|新校|增補|合刊)+')
_SUF = re.compile('(合刻|合刊|全集|集|選|註|注|評林|批評)$')

def title_core(t):
    t = re.sub('[\\s\\d一二三四五六七八九十百卷附錄續集首末()（）〔〕\\[\\]·,，、]', '', str(t))
    return _SUF.sub('', _PRE.sub('', t))

def title_sim(a, b):
    a, b = (title_core(a), title_core(b))
    if not a or not b:
        return 0.0
    if a == b or a in b or b in a:
        return 1.0
    A, B_ = (set(a), set(b))
    return len(A & B_) / len(A | B_)

def hav(a, b):
    if a is None or b is None:
        return np.nan
    lo1, la1, lo2, la2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))

def period(y):
    if y is None or y != y:
        return '无年代'
    for lo, hi, lab in PERIODS:
        if (lo is None or y >= lo) and (hi is None or y < hi):
            return lab
    return '无年代'

def nbucket(n):
    return '1' if n <= 1 else '2–3' if n <= 3 else '4+'

class L1Index:

    def __init__(self, L1):
        self.L1 = L1
        P = L1[L1['person'].map(S).notna() & ~L1['person'].map(is_only)]
        self.n_rec = P['person'].value_counts().to_dict()
        self.titles = P.groupby('person')['title'].agg(set).to_dict()
        self.inv = {k: defaultdict(lambda: defaultdict(set)) for k in ('shop', 'author', 'kkd', 'jg')}
        self.years = defaultdict(list)
        for p, t, sh, au, kf, sf, jf, y in zip(P['person'], P['title'], P['shop'], P['author'], P['kkd_fu'], P['shop_fu'], P['jg_fu'], P['year']):
            if S(sh):
                self.inv['shop'][sh][p].add(t)
            for a_ in authors(au):
                self.inv['author'][a_][p].add(t)
            for f_ in {S(kf), S(sf)} - {None}:
                self.inv['kkd'][f_][p].add(t)
            if S(jf):
                self.inv['jg'][jf][p].add(t)
            if y is not None and y == y:
                self.years[p].append((y, t))
        self._build_coords(P)
        self.AT, self.TY, self.bycore = (defaultdict(set), defaultdict(set), defaultdict(set))
        for t, a, y in zip(L1['title'], L1['author'], L1['year']):
            for a_ in authors(a):
                self.AT[a_].add(t)
            if y is not None and y == y:
                self.TY[t].add(y)
        for t in set(L1['title']):
            self.bycore[title_core(t)].add(t)
        self.p_kkd = defaultdict(list)
        self.p_jg = defaultdict(list)
        self.p_shop = defaultdict(list)
        for p, t, kf, kc, jf, jc, sh in zip(P['person'], P['title'], P['kkd_fu'], P['kkd_c'], P['jg_fu'], P['jg_c'], P['shop']):
            if S(kf):
                self.p_kkd[p].append((kf, kc, t))
            if S(jf):
                self.p_jg[p].append((jf, jc, t))
            if S(sh):
                self.p_shop[p].append((sh, t))
        A = L1[L1['shop'].map(S).notna() & L1['shop_fu'].map(S).notna()]
        self.shop_loc = defaultdict(list)
        for sh, sf, sc, t in zip(A['shop'], A['shop_fu'], A['shop_c'], A['title']):
            self.shop_loc[sh].append((sf, sc, t))
        T = L1[L1['kkd_fu'].map(S).notna()]
        self.title_kkd = defaultdict(list)
        for t, kf, kc, rid in zip(T['title'], T['kkd_fu'], T['kkd_c'], T.index):
            self.title_kkd[t].append((kf, kc, rid))

    def other_titles(self, p, t):
        return len(self.titles.get(p, set()) - {t})
    sch = MAIN
    dist = None

    def _tf(self, p, ts, y):
        if y is None or y != y:
            return 1.0
        ds = [abs(y - yy) for yy, t in self.years.get(p, []) if t in ts]
        if not ds:
            return 1.0
        g = min(ds)
        return 1.0 if g <= B.TIME_FREE_YEARS else math.exp(-(g - B.TIME_FREE_YEARS) / B.TIME_DECAY_YEARS)

    def _hours(self, a, b):
        k = (a, b) if a <= b else (b, a)
        h = self._hcache.get(k)
        if h is None:
            try:
                h = float(self.dist.get_by_coord(a[0], a[1], b[0], b[1]))
            except Exception:
                h = float('inf')
            if h != h:
                h = float('inf')
            self._hcache[k] = h
        return h

    def _near(self, x, layer):
        key = (x, layer)
        if key not in self._ncache:
            tmax = -TAU[layer] * math.log(GEO_MIN)
            out = []
            for y in self.cp[layer]:
                h = self._hours(x, y)
                if h <= tmax:
                    out.append((y, math.exp(-h / TAU[layer])))
            self._ncache[key] = out
        return self._ncache[key]

    def _build_coords(self, P):
        r6 = lambda c: (round(float(c[0]), 6), round(float(c[1]), 6)) if isinstance(c, tuple) else None
        self.cp = {'kkd': defaultdict(lambda: defaultdict(set)), 'jg': defaultdict(lambda: defaultdict(set))}
        self.shop_cp = defaultdict(lambda: defaultdict(list))
        for p, t, kc, sc, jc, sh in zip(P['person'], P['title'], P['kkd_c'], P['shop_c'], P['jg_c'], P['shop']):
            for c in {r6(kc), r6(sc)} - {None}:
                self.cp['kkd'][c][p].add(t)
            if r6(jc):
                self.cp['jg'][r6(jc)][p].add(t)
            if S(sh):
                self.shop_cp[sh][p].append((r6(sc), t))
        self._r6 = r6
        self._hcache, self._ncache = ({}, {})

    def mask_set(self, rec, mode=None):
        mode = mode or MASK
        t = rec['title']
        X = {t}
        if mode in ('work', 'project'):
            X |= self.bycore.get(title_core(t), set())
            for a_ in authors(rec['author']):
                X |= {t2 for t2 in self.AT.get(a_, ()) if title_sim(t, t2) >= 0.8}
        if mode == 'project':
            y = rec['year']
            if y is not None and y == y:
                for a_ in authors(rec['author']):
                    X |= {t2 for t2 in self.AT.get(a_, ()) if any((abs(y - v) <= 2 for v in self.TY.get(t2, ())))}
        return frozenset(X)

    def evidence(self, rec, title, geo='fu'):
        ev = defaultdict(list)
        X = title if isinstance(title, (set, frozenset)) else {title}
        y = rec['year']
        dyn = geo == 'dyn' and self.dist is not None
        sh = S(rec['shop'])
        if sh and sh in self.inv['shop']:
            x = self._r6(rec['shop_c']) if dyn else None
            for p, ts in self.inv['shop'][sh].items():
                if ts - X:
                    f = 1.0
                    if x is not None:
                        locs = [c for c, t in self.shop_cp[sh].get(p, []) if t not in X and c is not None]
                        if locs:
                            f = max((math.exp(-self._hours(x, c) / TAU['shop']) for c in locs))
                    if f >= GEO_MIN:
                        ev[p].append(('shop', f))
        hit_a = {}
        for a_ in authors(rec['author']):
            for p, ts in self.inv['author'].get(a_, {}).items():
                ts2 = ts - X
                if not ts2:
                    continue
                f = self._tf(p, ts2, y)
                if f > hit_a.get(p, 0.0):
                    hit_a[p] = f
        for p, f in hit_a.items():
            if f >= GEO_MIN:
                ev[p].append(('author', f))
        if dyn:
            x = self._r6(rec['kkd_c']) or self._r6(rec['shop_c'])
            if x is not None:
                for k in ('kkd', 'jg'):
                    best = {}
                    for c, g in self._near(x, k):
                        for p, ts in self.cp[k][c].items():
                            ts2 = ts - X
                            if ts2:
                                f = g * self._tf(p, ts2, y)
                                if f > best.get(p, 0.0):
                                    best[p] = f
                    for p, f in best.items():
                        if f >= GEO_MIN:
                            ev[p].append((k, f))
            return ev
        f_ = S(rec['kkd_fu']) or S(rec['shop_fu'])
        if f_:
            for k in ('kkd', 'jg'):
                if f_ in self.inv[k]:
                    for p, ts in self.inv[k][f_].items():
                        if ts - X:
                            ev[p].append((k, self._tf(p, ts - X, y)))
        return ev

    def _score(self, items, y, p, title, scheme=None):
        cfg = SCHEMES[scheme or self.sch]
        pp = cfg['p']
        if cfg['mode'] == 'or':
            parts = [(k, pp[k] * (f if cfg.get('time') else 1.0)) for k, f in items]
            q = 1.0
            for _k, v in parts:
                q *= 1.0 - v
            return (1.0 - q, parts)
        if cfg['geo'] == 'dyn':
            parts = [(k, pp[k] * f) for k, f in items]
        else:
            parts = [(k, pp[k]) for k, _f in items]
        if cfg.get('date') and parts and (y is not None) and (y == y):
            ds = [abs(y - yy) for yy, t in self.years.get(p, []) if t not in (title if isinstance(title, (set, frozenset)) else {title})]
            if ds and min(ds) <= 40:
                parts.append(('date', pp['y20'] if min(ds) <= 20 else pp['y40']))
        return (sum((v for _k, v in parts)), parts)

    def rank(self, rec, title, scheme=None):
        y = rec['year']
        sk = scheme or self.sch
        ev = self.evidence(rec, title, SCHEMES[sk]['geo'])
        sc = {p: self._score(items, y, p, title, sk)[0] for p, items in ev.items()}
        return sorted(sc.items(), key=lambda kv: (-round(kv[1], 9), -self.n_rec.get(kv[0], 0), kv[0]))

    def explain(self, rec, title, p):
        items = self.evidence(rec, title, SCHEMES[self.sch]['geo']).get(p, [])
        return self._score(items, rec['year'], p, title)[1]

    @staticmethod
    def mode(items, title=None):
        xs = [(f, c) for f, c, t in items if isinstance(f, str) and (title is None or t != title)]
        if not xs:
            return (None, None)
        f = Counter((f for f, _ in xs)).most_common(1)[0][0]
        return (f, next((c for ff, c in xs if ff == f)))

def rank_of(ranked, target):
    for i, (p, _) in enumerate(ranked):
        if p == target:
            return i + 1
    return np.inf

def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))

def topk_table(ranks, weights=None, label=''):
    r = np.asarray(ranks, dtype=float)
    w = np.ones_like(r) if weights is None else np.asarray(weights, dtype=float)
    rows = []
    n_eff = w.sum() ** 2 / (w ** 2).sum() if len(w) else 0
    for k in range(1, KMAX + 1):
        hit = (r <= k).astype(float)
        p = (w * hit).sum() / w.sum() if len(w) else np.nan
        lo, hi = wilson(p * n_eff, n_eff) if n_eff else (np.nan, np.nan)
        rows.append({'组': label, 'k': k, '命中率': p, '下限95': lo, '上限95': hi, 'n': len(r), '有效n': round(n_eff, 1)})
    return rows

def null_band(rankings, targets, rng, weights=None):
    n = len(targets)
    w = np.ones(n) if weights is None else np.asarray(weights, float)
    out = np.zeros((N_NULL, KMAX))
    tg = np.array(targets, dtype=object)
    for i in range(N_NULL):
        perm = tg[rng.permutation(n)]
        rk = np.array([rankings[j].get(perm[j], np.inf) for j in range(n)])
        for k in range(1, KMAX + 1):
            out[i, k - 1] = (w * (rk <= k)).sum() / w.sum()
    return [{'k': k, '零模型均值': out[:, k - 1].mean(), '零模型2.5': np.percentile(out[:, k - 1], 2.5), '零模型97.5': np.percentile(out[:, k - 1], 97.5)} for k in range(1, KMAX + 1)]

def boot_delta(a, b, rng):
    a, b = (np.asarray(a, float), np.asarray(b, float))
    if len(a) == 0 or len(b) == 0:
        return (np.nan, np.nan, np.nan, np.nan)
    d = a.mean() - b.mean()
    bs = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(N_BOOT)]
    pool = np.concatenate([a, b])
    cnt = 0
    for _ in range(N_BOOT):
        rng.shuffle(pool)
        if abs(pool[:len(a)].mean() - pool[len(a):].mean()) >= abs(d) - 1e-12:
            cnt += 1
    return (d, np.percentile(bs, 2.5), np.percentile(bs, 97.5), (cnt + 1) / (N_BOOT + 1))

def infer_fields(SRC, IXs, Dv, v):
    out = []
    for field in ('刊刻地', '籍贯', '堂号'):
        raw_s = {'刊刻地': 'kkd_raw', '籍贯': 'jg_raw', '堂号': 'shop_raw'}[field]
        s_empty = SRC[raw_s].map(S).isna()
        dv = Dv.reindex(SRC.index)
        has = dv[{'刊刻地': 'kkd_fu', '籍贯': 'jg_fu', '堂号': 'shop'}[field]].map(S).notna()
        for rid in SRC.index[s_empty & has]:
            rec, tv = (SRC.loc[rid], dv.loc[rid])
            p = S(rec['person'])
            inf_f, inf_c, basis = (None, None, None)
            if field == '刊刻地':
                same = [(f_, c_, rid_) for f_, c_, rid_ in IXs.title_kkd.get(rec['title'], []) if rid_ != rid]
                if same:
                    inf_f, inf_c = IXs.mode([(f_, c_, 'x') for f_, c_, _ in same])
                    basis = '同书他条'
                if inf_f is None and p:
                    inf_f, inf_c = IXs.mode(IXs.p_kkd.get(p, []), rec['title'])
                    basis = '同人他书' if inf_f else None
                if inf_f is None and S(rec['shop']):
                    inf_f, inf_c = IXs.mode(IXs.shop_loc.get(rec['shop'], []), rec['title'])
                    basis = '同堂号' if inf_f else None
                if inf_f is None and p:
                    inf_f, inf_c = IXs.mode(IXs.p_jg.get(p, []))
                    basis = '刻者籍贯' if inf_f else None
                tgt_f, tgt_c = (tv['kkd_fu'], tv['kkd_c'])
            elif field == '籍贯':
                if p:
                    inf_f, inf_c = IXs.mode(IXs.p_jg.get(p, []), rec['title'])
                    basis = '同人他书' if inf_f else None
                    if inf_f is None:
                        inf_f, inf_c = IXs.mode(IXs.p_kkd.get(p, []))
                        basis = '刻者刊刻地' if inf_f else None
                if inf_f is None and S(rec['shop']):
                    inf_f, inf_c = IXs.mode(IXs.shop_loc.get(rec['shop'], []), rec['title'])
                    basis = '同堂号' if inf_f else None
                tgt_f, tgt_c = (tv['jg_fu'], tv['jg_c'])
            else:
                tgt_c = None
                if p:
                    xs = [s_ for s_, t in IXs.p_shop.get(p, []) if t != rec['title']]
                    if xs:
                        inf_f, basis = (Counter(xs).most_common(1)[0][0], '同人他书')
                tgt_f = tv['shop']
            copied = None
            if field in ('刊刻地', '籍贯'):
                kc_, jc_ = (tv.get('kkd_c'), tv.get('jg_c'))
                copied = bool(kc_ is not None and jc_ is not None and (kc_ == kc_) and (jc_ == jc_) and (hav(kc_, jc_) < 1.0) and (S(rec['kkd_raw']) is None))
            agree = inf_f == tgt_f if inf_f is not None else None
            out.append({'ID': rid, '题名': rec['title_raw'], '字段': field, '版本': v, 'L1刻者': rec['person_raw'], 'L1推测值': inf_f, '依据': basis, '工具书值': tgt_f, '是否一致': agree, '距离km': hav(inf_c, tgt_c) if field != '堂号' and inf_f is not None else np.nan, '复制地名案例': copied})
    return out

def scheme_table(IX, L1, Bm, elig, nat_pairs, rng, n_boot=300):
    wt = Bm['权重'].values.astype(float)
    who = Bm['目标'].values
    ppl = pd.unique(who)
    rows_by = {q: np.where(who == q)[0] for q in ppl}
    rows, top_main = ([], None)
    MLAB = {'title': 'masking: same title only', 'work': 'masking: same work (near-identical titles)', 'project': 'masking: same printing project'}
    CONF = [(sk, MASK) for sk in SCHEMES] + [(MAIN, m) for m in ('title', 'work') if m != MASK]
    for sk, mk in CONF:
        cfg = SCHEMES[sk]
        key = sk if mk == MASK else f'{sk}|{mk}'
        rk, top1 = ([], [])
        for rid in elig:
            rec = L1.loc[rid]
            ranked = IX.rank(rec, IX.mask_set(rec, mk), sk)
            rk.append(rank_of(ranked, rec['person']))
            top1.append(ranked[0][0] if ranked else None)
        rk = np.asarray(rk, float)
        if key == MAIN:
            top_main = top1
        rn = []
        for rid, tgt in nat_pairs:
            rec = L1.loc[rid]
            rn.append(rank_of(IX.rank(rec, rec['title'], sk), tgt))
        rn = np.asarray(rn, float)
        boots = np.array([[np.average(rk[ix] <= k, weights=wt[ix]) for k in (1, 5, 20)] for ix in (np.concatenate([rows_by[ppl[i]] for i in rng.choice(len(ppl), len(ppl), replace=True)]) for _ in range(n_boot))])
        for j, k in enumerate((1, 5, 20)):
            rows.append({'方案': key, '说明': cfg['label'] + '; ' + MLAB[mk], '组': '内部遮蔽基准(加权)', 'k': k, 'n': len(rk), '命中率': np.average(rk <= k, weights=wt), '下限95': np.percentile(boots[:, j], 2.5), '上限95': np.percentile(boots[:, j], 97.5), '真刻者在名单内的比例': float(np.isfinite(rk).mean()), 'top1': top1})
            if len(rn):
                lo, hi = wilson(int((rn <= k).sum()), len(rn))
                rows.append({'方案': key, '说明': cfg['label'] + '; ' + MLAB[mk], '组': '自然可验证(与工具书一致)', 'k': k, 'n': len(rn), '命中率': float((rn <= k).mean()), '下限95': lo, '上限95': hi, '真刻者在名单内的比例': float(np.isfinite(rn).mean()), 'top1': None})
    T = pd.DataFrame(rows)
    same = {}
    for sk in pd.unique(T['方案']):
        t1 = T[(T['方案'] == sk) & (T['k'] == 1) & (T['组'] == '内部遮蔽基准(加权)')]['top1'].iloc[0]
        same[sk] = float(np.mean([a == b for a, b in zip(t1, top_main)]))
    T['第1名与主方案相同的比例'] = T['方案'].map(same)
    return T.drop(columns='top1')

def infer_printer(SRC, IXs, Dv):
    people = set(IXs.n_rec)
    dv = Dv['person'].reindex(SRC.index)
    rk = []
    for rid in SRC.index[SRC['person'].map(S).isna() & dv.map(S).notna()]:
        tgt = dv.at[rid]
        rec = SRC.loc[rid]
        if is_only(tgt) or tgt not in people or IXs.other_titles(tgt, rec['title']) == 0:
            continue
        rk.append(rank_of(IXs.rank(rec, rec['title']), tgt))
    return np.asarray(rk, float)
BASES = ['L1', 'L2a_F', 'L2b_F', 'L2c_F', 'L3_F']
STRONG = 2.5
_INST = re.compile('(藩|府|司|監|局|寺|觀|衙|署|儒學|學宮|察院)$|藩')

def is_inst(p):
    return isinstance(p, str) and bool(_INST.search(p))

def predict_missing(L1, V, IX, rng, od, BIN_E, BIN_L, n_cal=2000):
    T3 = V[TARGET]
    ids = T3.index[T3['person'].map(S).isna()]
    R = L1.loc[ids]
    off = R['shop'].map(is_inst) | R['shop_raw'].map(is_inst)
    log(f'  L3 仍缺刻者 {len(R)} 条, 其中堂号为藩府官署(官刻)的 {int(off.sum())} 条不计')
    R = R[~off]
    clue = pd.DataFrame({'著者': R['author'].map(S).notna(), '年代': R['year'].notna(), '堂号': R['shop'].map(S).notna(), '地点': R['kkd_c'].notna() | R['shop_c'].notna()})
    has_clue = clue['著者'] | clue['堂号'] | clue['地点']
    pd.DataFrame([{'线索': k, '条数': int(v.sum()), '占比': float(v.mean())} for k, v in clue.items()] + [{'线索': '无可用线索(无著者、堂号、地点)', '条数': int((~has_clue).sum()), '占比': float((~has_clue).mean())}]).to_csv(os.path.join(od, '预测_线索.csv'), index=False, encoding='utf-8-sig')
    l1_printers = set(IX.n_rec)
    SUM, CAL, MV, CALS, per = ([], [], [], [], {})
    first_v = {}
    for v in BASES:
        D = L1 if v == 'L1' else V.get(v)
        if D is None:
            continue
        I = IX if v == 'L1' else L1Index(D)
        for p_ in I.n_rec:
            first_v.setdefault(p_, v)
        P = D[D['person'].map(S).notna() & ~D['person'].map(is_only)]
        elig = [rid for rid, p, t in zip(P.index, P['person'], P['title']) if I.other_titles(p, t) > 0 and (not is_inst(p))]
        if len(elig) > n_cal:
            elig = list(rng.choice(elig, n_cal, replace=False))
        cs, ch, rk_fair, rk_naive = ([], [], [], [])
        for rid in elig:
            tgt_ = D.at[rid, 'person']
            if v != 'L1':
                rn_ = [x for x in I.rank(D.loc[rid], I.mask_set(D.loc[rid])) if not is_inst(x[0])]
                rk_naive.append(rank_of(rn_, tgt_))
            rec = L1.loc[rid]
            r = [x for x in I.rank(rec, I.mask_set(rec)) if not is_inst(x[0])]
            rk_fair.append(rank_of(r, tgt_))
            if r:
                cs.append(r[0][1])
                ch.append(r[0][0] == D.at[rid, 'person'])
        cal = pd.DataFrame({'s': cs, 'h': ch})
        cal['档'] = pd.cut(cal['s'], BIN_E, labels=BIN_L, right=False)
        cal['证据库'] = v
        CALS.append(cal)
        rows = []
        for k_ in (1, 5, 20):
            MV.append({'证据库': v, 'k': k_, '被遮记录字段': 'L1 原有字段', 'n': len(rk_fair), '命中率': float(np.mean(np.asarray(rk_fair, float) <= k_)) if rk_fair else np.nan})
            if rk_naive:
                MV.append({'证据库': v, 'k': k_, '被遮记录字段': '本版本字段(含工具书补的地点)', 'n': len(rk_naive), '命中率': float(np.mean(np.asarray(rk_naive, float) <= k_))})
        for rid, rec in R.iterrows():
            r = [x for x in I.rank(rec, rec['title']) if not is_inst(x[0])]
            s1 = r[0][1] if r else 0.0
            s2 = r[1][1] if len(r) > 1 else 0.0
            b = pd.cut([s1], BIN_E, labels=BIN_L, right=False)[0] if r else None
            rows.append({'ID': rid, '第1名': r[0][0] if r else None, '分数': s1, '第2名': r[1][0] if len(r) > 1 else None, '第2名分数': s2, '与第2名差距': s1 - s2, '候选数': len(r), '分数档': b, '证据': ' + '.join((f'{EVN[a]} {x:.2g}' for a, x in I.explain(rec, rec['title'], r[0][0]))) if r else ''})
        X = pd.DataFrame(rows).set_index('ID')
        per[v] = X
        log(f'  遮蔽对照 {v:6s}: 被遮记录只留 L1 字段 前1 {np.mean(np.asarray(rk_fair, float) <= 1):.1%}' + (f'; 用本版本字段 前1 {np.mean(np.asarray(rk_naive, float) <= 1):.1%}' if rk_naive else ''))
    CA = pd.concat(CALS, ignore_index=True)
    rate = {}
    for lab in BIN_L:
        for v_, g in [('合并', CA)] + [(v_, CA[CA['证据库'] == v_]) for v_ in per]:
            g = g[g['档'] == lab]
            k, n = (int(g['h'].sum()), len(g))
            lo, hi = wilson(k, n)
            CAL.append({'证据库': v_, '分数档': lab, 'n': n, '命中': k, '命中率': k / n if n else np.nan, '下限95': lo, '上限95': hi})
            if v_ == '合并':
                rate[lab] = k / n if n else 0.0
    for v, X in per.items():
        X['该档遮蔽命中率'] = X['分数档'].map(lambda b: rate.get(b, np.nan) if b == b and b is not None else np.nan).astype(float)
        hc = X['候选数'] > 0
        strong = hc & (X['分数'] >= STRONG) & (X['与第2名差距'] > 0)
        SUM.append({'证据库': v, '仍缺刻者': len(X), '无可用线索': int((~has_clue).sum()), '有线索但无候选': int((has_clue.values & ~hc.values).sum()), '弱候选': int((hc & ~strong).sum()), '强候选': int(strong.sum()), '分数≥2.5(不论是否领先)': int((hc & (X['分数'] >= STRONG)).sum()), '预计猜对': float(X['该档遮蔽命中率'].fillna(0).sum()), '预计猜对_强候选': float(X.loc[strong, '该档遮蔽命中率'].fillna(0).sum())})
        log(f"  预测 {v:6s}: 有候选 {int(hc.sum())} / {len(X)}, 强候选 {int(strong.sum())}, 预计猜对 ≈ {SUM[-1]['预计猜对']:.0f}(强候选中 ≈ {SUM[-1]['预计猜对_强候选']:.0f})")
    pd.DataFrame(SUM).to_csv(os.path.join(od, '预测_汇总.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(CAL).to_csv(os.path.join(od, '预测_校准.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame(MV).to_csv(os.path.join(od, '预测_遮蔽对照.csv'), index=False, encoding='utf-8-sig')
    last = BASES[-1] if BASES[-1] in per else list(per)[-1]
    X = per[last].copy()
    X.insert(0, '题名', R['title_raw'])
    X.insert(1, '著者', R['author'])
    X.insert(2, '年代', R['year'])
    X.insert(3, '堂号', R['shop_raw'])
    X.insert(4, '刊刻地', R['kkd_raw'])
    X['候选人在L1已有刻书'] = X['第1名'].map(lambda p: p in l1_printers if isinstance(p, str) else np.nan)
    X['候选人最早见于'] = X['第1名'].map(lambda p: first_v.get(p) if isinstance(p, str) else None)
    if 'L1' in per and last != 'L1':
        X['L1证据库第1名'] = per['L1']['第1名']
        X['L1证据库分数'] = per['L1']['分数']
    X = X.sort_values(['分数', '与第2名差距', '题名'], ascending=[False, False, True])
    X.to_csv(os.path.join(od, f'预测_逐条_{last}.csv'), encoding='utf-8-sig')
    log(f"  预测逐条: 预测_逐条_{last}.csv(按分数排序; 强候选 {int(((X['分数'] >= STRONG) & (X['与第2名差距'] > 0)).sum())} 条, 供查证)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--bench-max', type=int, default=4000)
    ap.add_argument('--set', default='F', choices=['F', 'R'], help='R = 附录用 R 版本(L2a_R…L3_R); 输出写 实验结果\\推测比较_R\\, 正文(F)结果不动')
    args = ap.parse_args()
    if args.data_dir:
        B.DATA_DIR = args.data_dir
    global VERS, STEPS, TARGET, BASES
    if args.set == 'R':
        rr = lambda v: v.replace('_F', '_R')
        VERS = [rr(v) for v in VERS]
        STEPS = [(rr(a), rr(b)) for a, b in STEPS]
        TARGET, BASES = (rr(TARGET), [rr(v) for v in BASES])
    od = os.path.join(B.DATA_DIR, '实验结果', '推测比较' + ('_R' if args.set == 'R' else ''))
    os.makedirs(od, exist_ok=True)
    rng = np.random.default_rng(SEED)
    c2f = C.coord_to_fu()
    log('读取版本 ...')
    L1 = load('L1', c2f)
    V = {v: load(v, c2f) for v in VERS if os.path.exists(os.path.join(B.DATA_DIR, B.VERSION_FILES[v]))}
    if TARGET not in V:
        log(f'[停止] 没有 {TARGET} 数据文件')
        return
    try:
        L1Index.dist = B.DistanceIndex()
    except Exception as e:
        L1Index.dist = None
        log(f'  [提示] 读不到距离矩阵({e}); 地点证据退回按同府判定')
    IX = L1Index(L1)
    IX.sch = MAIN
    _m = SCHEMES[MAIN]
    BIN_E, BIN_L = BINS['or' if _m['mode'] == 'or' else _m['geo']]
    l1_people = set(IX.n_rec)
    json.dump({'scheme': MAIN, 'mode': SCHEMES[MAIN]['mode'], 'label': SCHEMES[MAIN]['label'], 'p': SCHEMES[MAIN]['p'], 'threshold': THRESH, 'high': HIGH, 'geo': _m.get('geo'), 'date': bool(_m.get('date')), 'bins': BIN_L}, open(os.path.join(od, '评分方案.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
    T3 = V[TARGET]
    nat = L1.index[L1['person'].map(S).isna() & T3['person'].reindex(L1.index).map(S).notna()]
    rows_nat, rankings_nat, targets_nat, nat_pairs = ([], [], [], [])
    for rid in nat:
        rec = L1.loc[rid]
        tgt = T3.at[rid, 'person']
        if is_only(tgt):
            continue
        ranked = IX.rank(rec, rec['title'])
        rk = rank_of(ranked, tgt)
        known = tgt in l1_people and IX.other_titles(tgt, rec['title']) > 0
        leak = tgt in l1_people and rec['title'] in IX.titles.get(tgt, set())
        s1 = ranked[0][1] if ranked else 0.0
        s2 = ranked[1][1] if len(ranked) > 1 else 0.0
        rows_nat.append({'ID': rid, '题名': rec['title_raw'], '目标(工具书)': T3.at[rid, 'person_raw'], '组': '自然可验证' if known else '新增' if tgt not in l1_people else '同书已见(不计)', '同题名已见此人': leak, '目标名次': rk, '第1名': ranked[0][0] if ranked else None, '第1名分数': s1, '与第2名差距': s1 - s2, '合格候选数': len(ranked), '其他题名数': IX.other_titles(tgt, rec['title']) if tgt in l1_people else 0, '年代段': period(rec['year']), '有堂号': S(rec['shop']) is not None})
        if known:
            rankings_nat.append({p: i + 1 for i, (p, _) in enumerate(ranked)})
            targets_nat.append(tgt)
            nat_pairs.append((rid, tgt))
    N = pd.DataFrame(rows_nat)
    val = N[N['组'] == '自然可验证'].copy()
    nov = N[N['组'] == '新增'].copy()
    log(f"刻者: L1 空、{TARGET} 补 {len(N)} 条; 自然可验证 {len(val)}, 新增 {len(nov)}, 同书已见 {int((N['组'] == '同书已见(不计)').sum())}")
    P = L1[L1['person'].map(S).notna() & ~L1['person'].map(is_only)]
    elig = [rid for rid, p, t in zip(P.index, P['person'], P['title']) if IX.other_titles(p, t) > 0]
    if args.bench_max and len(elig) > args.bench_max:
        elig = list(rng.choice(elig, args.bench_max, replace=False))
    rows_b, rankings_b, targets_b = ([], [], [])
    for rid in elig:
        rec = L1.loc[rid]
        X_ = IX.mask_set(rec)
        ranked = IX.rank(rec, X_)
        rk = rank_of(ranked, rec['person'])
        s1 = ranked[0][1] if ranked else 0.0
        s2 = ranked[1][1] if len(ranked) > 1 else 0.0
        top = ranked[0][0] if ranked else None
        ev = ' + '.join((f'{EVN[a]} {b:.2g}' for a, b in IX.explain(rec, X_, top))) if top else ''
        rows_b.append({'ID': rid, '题名': rec['title_raw'], '第1名': top, '证据': ev, '目标': rec['person'], '目标名次': rk, '第1名分数': s1, '与第2名差距': s1 - s2, '合格候选数': len(ranked), '其他题名数': IX.other_titles(rec['person'], rec['title']), '年代段': period(rec['year']), '有堂号': S(rec['shop']) is not None})
        rankings_b.append({p: i + 1 for i, (p, _) in enumerate(ranked)})
        targets_b.append(rec['person'])
    Bm = pd.DataFrame(rows_b)
    stratum = lambda D: D['其他题名数'].map(nbucket) + '|' + D['年代段'] + '|' + D['有堂号'].astype(str)
    Bm['层'] = stratum(Bm)
    if len(val):
        val['层'] = stratum(val)
        share_n = val['层'].value_counts(normalize=True)
        share_b = Bm['层'].value_counts(normalize=True)
        Bm['权重'] = Bm['层'].map(lambda s: share_n.get(s, 0) / share_b.get(s, np.nan)).fillna(0)
    else:
        Bm['权重'] = 1.0
    log(f"内部遮蔽基准: {len(Bm)} 条(加权后有效 n ≈ {Bm['权重'].sum() ** 2 / (Bm['权重'] ** 2).sum():.0f})")
    TK = pd.DataFrame(topk_table(Bm['目标名次'], Bm['权重'], '内部遮蔽基准(加权)') + topk_table(Bm['目标名次'], None, '内部遮蔽基准(未加权)') + topk_table(val['目标名次'], None, '自然可验证(与工具书一致)'))
    TK.to_csv(os.path.join(od, '刻者重建_前k.csv'), index=False, encoding='utf-8-sig')
    NB = []
    if len(val):
        for r in null_band(rankings_nat, targets_nat, rng):
            NB.append({'组': '自然可验证(与工具书一致)', **r})
    wb = Bm['权重'].values if Bm['权重'].sum() > 0 else None
    for r in null_band(rankings_b, targets_b, rng, wb):
        NB.append({'组': '内部遮蔽基准(加权)', **r})
    pd.DataFrame(NB).to_csv(os.path.join(od, '刻者重建_零模型.csv'), index=False, encoding='utf-8-sig')

    def mrr(r):
        r = np.asarray(r, float)
        return float(np.mean(np.where(np.isfinite(r), 1 / r, 0))) if len(r) else np.nan
    for lab, D, w in (('内部遮蔽基准(加权)', Bm, Bm['权重']), ('自然可验证', val, None)):
        r = D['目标名次'].values.astype(float)
        ww = np.ones(len(r)) if w is None else w.values
        log(f'  {lab}: 前1 {np.average(r <= 1, weights=ww):.1%}, 前5 {np.average(r <= 5, weights=ww):.1%}, 前10 {np.average(r <= 10, weights=ww):.1%}, 前20 {np.average(r <= 20, weights=ww):.1%}; MRR {mrr(r):.3f}; 名次中位数 {(np.median(r) if len(r) else np.nan)}')
    Bm['命中1'] = (Bm['目标名次'] <= 1).astype(int)
    calib, model = (None, None)
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.model_selection import StratifiedKFold
        have_sk = True
    except Exception as e:
        have_sk = False
        print(f'  [提示] 没有 scikit-learn({e}); 校准退回按分数分档的命中率(pip install scikit-learn 后可得逻辑回归校准曲线)')
    if have_sk and len(Bm) >= 200 and (Bm['命中1'].sum() >= 20) and (Bm['命中1'].sum() <= len(Bm) - 20):
        X = Bm[['第1名分数', '与第2名差距']].values
        y = Bm['命中1'].values
        pr = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y):
            pr[te] = LogisticRegression().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
        brier = float(np.mean((pr - y) ** 2))
        bins = np.unique(np.quantile(pr, np.linspace(0, 1, 9)))
        idx = np.clip(np.digitize(pr, bins[1:-1]), 0, len(bins) - 2)
        calib = pd.DataFrame([{'档': i + 1, '预测概率均值': pr[idx == i].mean(), '实际命中率': y[idx == i].mean(), 'n': int((idx == i).sum()), **dict(zip(('下限95', '上限95'), wilson(y[idx == i].sum(), (idx == i).sum())))} for i in range(len(bins) - 1) if (idx == i).any()])
        calib['Brier'] = brier
        calib['基线Brier'] = float(np.mean((y.mean() - y) ** 2))
        model = LogisticRegression().fit(X, y)
        log(f"  校准: 逻辑回归, 5 折交叉验证 Brier = {brier:.3f}(只用基础命中率时 {calib['基线Brier'].iloc[0]:.3f})")
    else:
        Bm['分数档'] = pd.cut(Bm['第1名分数'], BIN_E, labels=BIN_L, right=False)
        calib = Bm.groupby('分数档', observed=True)['命中1'].agg(['mean', 'size']).reset_index()
        calib.columns = ['分数档', '实际命中率', 'n']
        log('  校准: 样本不足, 改报按第 1 名分数分档的命中率')
    calib.to_csv(os.path.join(od, '校准.csv'), index=False, encoding='utf-8-sig')
    cut = pd.cut(Bm['第1名分数'].where(Bm['第1名'].notna()), BIN_E, labels=BIN_L, right=False)
    n_nocand = int(Bm['第1名'].isna().sum())
    log(f'  分档不含没有候选的记录 {n_nocand} 条({n_nocand / len(Bm):.0%}; 它们只出现在前 k 名曲线里, 算作没找回)')
    SB = []
    for lab_, g_ in Bm.groupby(cut, observed=True):
        k_, n_ = (int(g_['命中1'].sum()), len(g_))
        lo_, hi_ = wilson(k_, n_)
        SB.append({'分数档': str(lab_), 'n': n_, '命中': k_, '命中率': k_ / n_ if n_ else np.nan, '下限95': lo_, '上限95': hi_, '无候选记录数(不进分档)': n_nocand})
    pd.DataFrame(SB).to_csv(os.path.join(od, '分数档命中.csv'), index=False, encoding='utf-8-sig')
    log('  按分数分档(经验命中率): ' + '; '.join((f"{r['分数档']}: {r['命中率']:.0%} (n={r['n']})" for r in SB)))
    EXs = []
    for r_ in SB:
        g_ = Bm[(cut == r_['分数档']) & Bm['第1名'].notna()]
        if not len(g_):
            continue
        med = g_['第1名分数'].median()
        for ok_ in (1, 0):
            h_ = g_[g_['命中1'] == ok_].assign(_d=lambda d: (d['第1名分数'] - med).abs()).sort_values(['_d', 'ID'])
            for j_, (_i, x_) in enumerate(h_.head(N_EX).iterrows()):
                EXs.append({'分数档': r_['分数档'], '组': '猜对' if ok_ else '猜错', '序': j_ + 1, '题名': x_['题名'], '遮掉的刻者': x_['目标'], '第1名': x_['第1名'], '证据': x_['证据'], '分数': x_['第1名分数'], '命中': ok_})
    pd.DataFrame(EXs).to_csv(os.path.join(od, '分数档例子.csv'), index=False, encoding='utf-8-sig')
    rk_ = Bm['目标名次'].values.astype(float)
    wt_ = Bm['权重'].values.astype(float)
    who = Bm['目标'].values
    ppl = pd.unique(who)
    rows_by = {q: np.where(who == q)[0] for q in ppl}
    CB = []
    boots = []
    for _ in range(500):
        take_ = rng.choice(len(ppl), len(ppl), replace=True)
        idx_ = np.concatenate([rows_by[ppl[i]] for i in take_])
        boots.append([np.average(rk_[idx_] <= k, weights=wt_[idx_]) for k in range(1, 21)])
    boots = np.array(boots)
    for k in range(1, 21):
        CB.append({'k': k, '命中率': np.average(rk_ <= k, weights=wt_), '下限95': np.percentile(boots[:, k - 1], 2.5), '上限95': np.percentile(boots[:, k - 1], 97.5)})
    pd.DataFrame(CB).to_csv(os.path.join(od, '刻者重建_按人重抽样.csv'), index=False, encoding='utf-8-sig')
    log(f"  内部遮蔽基准的构成: {len(Bm)} 条记录(记录级), 涉及 {len(ppl)} 位刻者; 每人最多 {int(pd.Series(who).value_counts().max())} 条. 按刻者整群重抽样 500 次: 前1 {CB[0]['命中率']:.1%} [{CB[0]['下限95']:.1%}, {CB[0]['上限95']:.1%}], 前5 {CB[4]['命中率']:.1%} [{CB[4]['下限95']:.1%}, {CB[4]['上限95']:.1%}]")
    if model is not None and len(val):
        val['校准恢复概率'] = model.predict_proba(val[['第1名分数', '与第2名差距']].values)[:, 1]
    Bm.to_csv(os.path.join(od, '刻者重建_内部遮蔽基准.csv'), index=False, encoding='utf-8-sig')
    ST_ = scheme_table(IX, L1, Bm, elig, nat_pairs, rng)
    ST_.to_csv(os.path.join(od, '附表_评分方案对照.csv'), index=False, encoding='utf-8-sig')
    for r_ in ST_[ST_['组'] == '内部遮蔽基准(加权)'].itertuples():
        if r_.k == 1:
            k5 = ST_[(ST_['方案'] == r_.方案) & (ST_['组'] == r_.组) & (ST_['k'] == 5)]['命中率'].iloc[0]
            k20 = ST_[(ST_['方案'] == r_.方案) & (ST_['组'] == r_.组) & (ST_['k'] == 20)]['命中率'].iloc[0]
            log(f'  评分方案对照 {r_.方案:8s}: 前1 {r_.命中率:.1%}, 前5 {k5:.1%}, 前20 {k20:.1%}; 第1名与主方案相同 {r_.第1名与主方案相同的比例:.0%}')
    N = N.merge(val[['ID', '校准恢复概率']] if '校准恢复概率' in val else val[['ID']], on='ID', how='left')
    N.to_csv(os.path.join(od, '刻者重建_逐条.csv'), index=False, encoding='utf-8-sig')
    if len(nov):
        hi = (nov['第1名分数'] >= HIGH).mean()
        log(f"  新增组: {len(nov)} 条; 有高分潜在候选(第1名分数 ≥ {HIGH:g})的占 {hi:.1%}; 合格候选数中位数 {nov['合格候选数'].median():.0f}")
    AG, APX = ([], [])
    for v, Dv in V.items():
        APX += infer_fields(L1, IX, Dv, v)
    A = pd.DataFrame(APX)
    for (v, field), g in A.groupby(['版本', '字段']):
        gi = g[g['是否一致'].notna()]
        k, n = (int(gi['是否一致'].sum()), len(gi))
        lo, hi = wilson(k, n)
        row = {'版本': v, '字段': field, '工具书补值条数': len(g), '可推测条数': n, '可推测比例': n / len(g) if len(g) else np.nan, '一致率': k / n if n else np.nan, '下限95': lo, '上限95': hi, '距离中位数km': gi['距离km'].median(), '距离四分位25': gi['距离km'].quantile(0.25), '距离四分位75': gi['距离km'].quantile(0.75), '距离均值km': gi['距离km'].mean(), '距离标准差km': gi['距离km'].std()}
        if field in ('刊刻地', '籍贯'):
            a = gi.loc[gi['复制地名案例'] == True, '是否一致'].astype(float).values
            b = gi.loc[gi['复制地名案例'] == False, '是否一致'].astype(float).values
            d, dlo, dhi, p = boot_delta(a, b, rng)
            row.update({'复制案例n': len(a), '复制案例一致率': a.mean() if len(a) else np.nan, '非复制n': len(b), '非复制一致率': b.mean() if len(b) else np.nan, 'Δ一致率(复制−非复制)': d, 'Δ下限95': dlo, 'Δ上限95': dhi, '置换p': p})
        AG.append(row)
    for lab, D in (('刻者(自然可验证)', val),):
        k, n = (int((D['目标名次'] <= 1).sum()), len(D))
        lo, hi = wilson(k, n)
        AG.append({'版本': TARGET, '字段': lab, '工具书补值条数': len(N), '可推测条数': n, '可推测比例': n / len(N) if len(N) else np.nan, '一致率': k / n if n else np.nan, '下限95': lo, '上限95': hi})
    G = pd.DataFrame(AG)
    G.to_csv(os.path.join(od, '一致率_汇总.csv'), index=False, encoding='utf-8-sig')
    SRCS = {'L1': (L1, IX)}
    ST = []
    for src, tgt in STEPS:
        if src not in SRCS and src in V:
            SRCS[src] = (V[src], L1Index(V[src]))
        if src not in SRCS or tgt not in V:
            continue
        Ds, IXs = SRCS[src]
        rows_ = APX if src == 'L1' else infer_fields(Ds, IXs, V[tgt], tgt)
        Ar = pd.DataFrame([r for r in rows_ if r['版本'] == tgt])
        for field in ('刊刻地', '籍贯', '堂号'):
            gi = Ar[(Ar['字段'] == field) & Ar['是否一致'].notna()] if len(Ar) else Ar
            k, n = (int(gi['是否一致'].sum()), len(gi)) if len(gi) else (0, 0)
            lo, hi = wilson(k, n)
            ST.append({'来源': src, '目标': tgt, '阶段': 1 if src == 'L1' else 2, '字段': field, 'n': n, '一致': k, '一致率': k / n if n else np.nan, '下限95': lo, '上限95': hi})
        rk = infer_printer(Ds, IXs, V[tgt])
        for kk, lab in ((1, '刻者(第1名)'), (5, '刻者(前5名)')):
            k, n = (int((rk <= kk).sum()), len(rk))
            lo, hi = wilson(k, n)
            ST.append({'来源': src, '目标': tgt, '阶段': 1 if src == 'L1' else 2, '字段': lab, 'n': n, '一致': k, '一致率': k / n if n else np.nan, '下限95': lo, '上限95': hi})
        log(f'  递进 {src} → {tgt}: ' + '; '.join((f"{r['字段']} {r['一致率']:.0%} (n={r['n']})" for r in ST[-5:] if r['n'])))
    pd.DataFrame(ST).to_csv(os.path.join(od, '递进一致率.csv'), index=False, encoding='utf-8-sig')
    log('\n一致率(府级; 堂号按名称):')
    show = [c for c in ['版本', '字段', '工具书补值条数', '可推测条数', '一致率', '下限95', '上限95', '距离中位数km', '复制案例一致率', '非复制一致率', 'Δ一致率(复制−非复制)', '置换p'] if c in G]
    log(G[show].round(3).to_string(index=False))
    K = N.copy()
    K['字段'] = '刻者'
    K['版本'] = TARGET
    K['工具书值'] = K['目标(工具书)']
    K['L1推测值'] = K['第1名']
    K['是否一致'] = (K['目标名次'] <= 1).astype(object)
    K['候选名次(工具书值)'] = K['目标名次'].replace(np.inf, np.nan)
    K.loc[K['组'] != '自然可验证', '候选名次(工具书值)'] = np.nan
    K['候选分数'] = np.where(K['组'] == '新增', K['第1名分数'], np.nan)
    K.loc[K['组'] == '新增', '是否一致'] = None
    cols = ['ID', '题名', '字段', '版本', '组', 'L1推测值', '工具书值', '是否一致', '候选名次(工具书值)', '第1名分数', '与第2名差距', '合格候选数', '校准恢复概率', '候选分数', '同题名已见此人']
    K = K[[c for c in cols if c in K]]
    A2 = A.rename(columns={})
    A2['组'] = '地点/堂号'
    APP = pd.concat([K, A2], ignore_index=True, sort=False)
    APP.to_csv(os.path.join(od, '附件2_逐条推测.csv'), index=False, encoding='utf-8-sig')
    E = L1[L1['person'].map(S).isna()]
    pot = []
    for rid, rec in E.iterrows():
        ranked = IX.rank(rec, rec['title'])[:3]
        for i, (p, s) in enumerate(ranked):
            pot.append({'ID': rid, '题名': rec['title_raw'], '候选名次': i + 1, '候选人': p, '分数': s, f'{TARGET}刻者': T3.at[rid, 'person'] if rid in T3.index else None})
    PT = pd.DataFrame(pot)
    if len(PT):
        PT['工具书确认'] = PT['候选人'] == PT[f'{TARGET}刻者']
    PT.to_csv(os.path.join(od, '潜在刊刻者_前3.csv'), index=False, encoding='utf-8-sig')
    log(f"\n潜在刊刻者: L1 无刻者记录 {len(E)} 条, 有合格候选的 {(PT['ID'].nunique() if len(PT) else 0)} 条")
    log('\n预测仍缺刻者的书:')
    predict_missing(L1, V, IX, rng, od, BIN_E, BIN_L, n_cal=min(args.bench_max or 2000, 2000))
    with open(os.path.join(od, '摘要.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(LOG))
    log(f'已写出: {od}')
if __name__ == '__main__':
    main()


# ===== 10_diagnostics.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
C = importlib.import_module('06_compare_versions')
log = B.log
MAIN = ['L1', 'L2a_F', 'L2b_F', 'L3_F']
NEED = ['人物A', '人物B', '综合强度', '事实强度', '同姓籍贯', '同姓刊刻地', '同城异姓', '同伴之伴', '同时代著者', '同书异版', '共用刊工', '籍贯耗时h', '刊刻地耗时h', '籍贯候选数', '籍贯候选均值', '籍贯水路h', '刊刻地候选数', '刊刻地候选均值', '刊刻地候选最大', '刊刻地水路h']
W_GRID = [0.5, 2.0, 5.0]
SUMMARY_COLS = ['L1范围_边数', 'L1范围_有边比例', '强度>=0.5边数', '强度>=0.2边数', '基尼_强度_有边者', '基尼_强度_有边者_去仅姓', '前20与L1重合', '前20最多的姓', '前20最多姓人数', '强度最大的姓', '该姓强度占比', '强度排序相关_对L1_全体', '应天府强度占比', '建宁府强度占比', '苏州府强度占比', '应天府强度之和(L1范围)']

def noisy_or(*xs):
    q = 1.0
    for x in xs:
        q = q * (1.0 - x)
    return 1.0 - q

def load(v):
    p = os.path.join(B.OUT_ROOT, v, '边表.csv')
    if not os.path.exists(p):
        return None
    E = pd.read_csv(p, encoding='utf-8-sig', low_memory=False, usecols=lambda c: c in NEED)
    miss = [c for c in NEED if c not in E and c not in ('同城异姓', '同伴之伴', '同时代著者', '同书异版', '共用刊工')]
    if miss:
        sys.exit(f"{v} 的边表缺少诊断列 {miss}: 请先用新版 04 重跑 python 04_build_edges.py --version {','.join(MAIN)} (强度不变, 只多几列)")
    return E

def strong_stats(comp, base_strong02, base_strong05):
    s05, s02 = (comp >= 0.5, comp >= 0.2)
    return {'强度>=0.5边数': int(s05.sum()), '强度>=0.2边数': int(s02.sum()), '>=0.5保留率': round(float((s05 & base_strong05).sum() / max(base_strong05.sum(), 1)), 4), '>=0.2保留率': round(float((s02 & base_strong02).sum() / max(base_strong02.sum(), 1)), 4)}

def diag_one(E, v, scope):
    fact = E['事实强度'].fillna(0.0).values
    jg = E['同姓籍贯'].fillna(0.0).values
    kk = E['同姓刊刻地'].fillna(0.0).values
    sc = E['同城异姓'].fillna(0.0).values if '同城异姓' in E else np.zeros(len(E))
    for c in ('同伴之伴', '同时代著者', '同书异版', '共用刊工'):
        if c in E:
            sc = noisy_or(sc, E[c].fillna(0.0).values)
    comp0 = noisy_or(fact, noisy_or(noisy_or(jg, kk), sc))
    dev = float(np.abs(comp0 - E['综合强度'].values).max())
    if dev > 0.002:
        log(f'  [警告] {v} {scope}: 按基准公式重算的综合强度与边表最大差 {dev:.4f}(应 <0.001), 这份边表不是基准分叉?')
    b05, b02 = (E['综合强度'].values >= 0.5, E['综合强度'].values >= 0.2)
    jg_mean = np.where(jg > 0, B.P_SURNAME_JG * E['籍贯候选均值'].fillna(0.0).values, 0.0)
    kk_mean = E['刊刻地候选均值'].fillna(0.0).values
    kk_max = E['刊刻地候选最大'].fillna(0.0).values
    kk_mean = np.where(kk > 0, kk_mean, 0.0)
    kk_max = np.where(kk > 0, kk_max, 0.0)
    variants = {'基准': (jg, kk), '籍贯取均值': (jg_mean, kk), '刊刻地取最大(不叠加)': (jg, kk_max), '刊刻地取均值': (jg, kk_mean), '两层都取均值': (jg_mean, kk_mean)}
    cand = []
    for name, (j, k) in variants.items():
        comp = noisy_or(fact, noisy_or(noisy_or(j, k), sc))
        cand.append({'版本': v, '范围': scope, '算法': name, '边数': len(E), **strong_stats(comp, b02, b05)})
    nc = np.fmax(E['籍贯候选数'].fillna(0).values, E['刊刻地候选数'].fillna(0).values)
    comp_mean = noisy_or(fact, noisy_or(noisy_or(jg_mean, kk_mean), sc))
    groups = []
    for lab, lo, hi in [('无推断层(只有事实边)', -1, 0.5), ('1', 0.5, 1.5), ('2–3', 1.5, 3.5), ('4–9', 3.5, 9.5), ('10+', 9.5, 1000000000.0)]:
        g = (nc > lo) & (nc <= hi) if lo >= 0 else nc <= hi
        gs = g & b05
        groups.append({'版本': v, '范围': scope, '候选数': lab, '边数': int(g.sum()), '强边(>=0.5)': int(gs.sum()), '强边占本组': round(float(gs.sum() / max(g.sum(), 1)), 4), '强边在"两层都取均值"下仍>=0.5': int((gs & (comp_mean >= 0.5)).sum()), '保留率': round(float((gs & (comp_mean >= 0.5)).sum() / max(gs.sum(), 1)), 4), '本组平均综合强度_基准': round(float(E['综合强度'].values[g].mean()), 4) if g.any() else np.nan, '本组平均综合强度_均值算法': round(float(comp_mean[g].mean()), 4) if g.any() else np.nan})
    wj = E['籍贯水路h'].fillna(0.0).values
    wk = E['刊刻地水路h'].fillna(0.0).values
    no_split = float(E['籍贯水路h'].isna()[jg > 0].mean()) if (jg > 0).any() else np.nan
    rows = []
    t_j = E['籍贯耗时h'].fillna(0.0).values
    t_k = E['刊刻地耗时h'].fillna(0.0).values
    same_j = (jg == 0) | (t_j == 0)
    same_k = (kk == 0) | (t_k == 0)
    fact_strong = b05 & (fact >= 0.5)
    inf_strong = b05 & ~fact_strong
    same_type = inf_strong & same_j & same_k
    water_inv = inf_strong & ~same_type & ((jg > 0) & (wj > 0) | (kk > 0) & (wk > 0))
    land_only = inf_strong & ~same_type & ~water_inv
    rows.append({'版本': v, '范围': scope, '项目': '强边构成', '强边(>=0.5)': int(b05.sum()), '事实边(事实层自己>=0.5)': int(fact_strong.sum()), '同地型推断边(耗时0)': int(same_type.sum()), '异地_路径含水路': int(water_inv.sum()), '异地_纯陆路': int(land_only.sum()), '无拆分表可查的比例(同姓籍贯边)': round(no_split, 4) if no_split == no_split else np.nan})
    for k in [1.0] + W_GRID:
        j2 = jg * np.exp(-(k - 1.0) * wj / B.TAU_SURNAME_JG)
        k2 = kk * np.exp(-(k - 1.0) * wk / B.TAU_SURNAME_KKD)
        comp = noisy_or(fact, noisy_or(noisy_or(j2, k2), sc))
        st = strong_stats(comp, b02, b05)
        rows.append({'版本': v, '范围': scope, '项目': f'水路小时×{k:g}' + ('(=基准)' if k == 1.0 else ''), **st})
    return (cand, groups, rows)

def run_diag(args):
    B.use_fork(args.fork, args.data_dir)
    nodes = set(C.person_attrs('L1'))
    out = os.path.join(B.DATA_DIR, '实验结果', '诊断')
    os.makedirs(out, exist_ok=True)
    CAND, GRP, WAT = ([], [], [])
    for v in [x for x in args.versions.split(',') if x]:
        E = load(v)
        if E is None:
            log(f'[跳过] {v}: 没有边表')
            continue
        E1 = E[E['人物A'].isin(nodes) & E['人物B'].isin(nodes)]
        log(f'{v}: 全网边 {len(E)}, L1 范围边 {len(E1)}')
        for scope, X in [('L1范围', E1), ('全网', E)]:
            c, g, w = diag_one(X.reset_index(drop=True), v, scope)
            CAND += c
            GRP += g
            WAT += w
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    if args.only in ('all', 'cand'):
        c, g = (pd.DataFrame(CAND), pd.DataFrame(GRP))
        c.to_csv(os.path.join(out, '候选组合诊断.csv'), index=False, encoding='utf-8-sig')
        g.to_csv(os.path.join(out, '候选组合分组.csv'), index=False, encoding='utf-8-sig')
        log('\n一、候选组合诊断(L1 范围; 强边保留率 = 替代算法下仍过线的基准强边占比)')
        log(c[c['范围'] == 'L1范围'].drop(columns='范围').to_string(index=False))
        log('\n按候选数分组(L1 范围; 候选数 = 两层候选组合数的较大者):')
        log(g[g['范围'] == 'L1范围'].drop(columns='范围').to_string(index=False))
        log('\n读法: 基准(取最大)是上界, \'取均值\'是偏严的下界(均值会把很差的候选也算进来, 真实情形在两者之间); 保留率高、且各候选数组之间差别不大 = 强边不靠"在很多候选里挑最好一组"; 保留率随候选数升高而明显下降 = 候选多的边强度对"取最大"这一选择敏感, 应在写作中说明。')
        log(f"已写出: {os.path.join(out, '候选组合诊断.csv')} / 候选组合分组.csv")
    if args.only in ('all', 'water'):
        w = pd.DataFrame(WAT)
        w.to_csv(os.path.join(out, '水路依赖诊断.csv'), index=False, encoding='utf-8-sig')
        log('\n二、水路依赖诊断(L1 范围)')
        sub = w[w['范围'] == 'L1范围'].drop(columns='范围')
        a = sub[sub['项目'] == '强边构成'].dropna(axis=1, how='all')
        log(a.astype({c: int for c in a.columns if c.startswith(('强边', '事实边', '同地型', '异地'))}).to_string(index=False))
        log('')
        log(sub[sub['项目'] != '强边构成'].dropna(axis=1, how='all').to_string(index=False))
        log("\n读法: 强边构成里'同地型'与'事实边'占多数 = 与水路假设无关; 水路小时×k 后强边数变化小 = 结论对水路假设不敏感。")
        log(f"已写出: {os.path.join(out, '水路依赖诊断.csv')}")

def run_summary(args):
    B.use_fork(args.fork, args.data_dir)
    root = os.path.join(B.DATA_DIR, '版本对照')
    forks = [d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, '汇总.csv'))] if os.path.isdir(root) else []
    order = ['基准'] + [f for f in B.FORKS if f != '基准'] + sorted((f for f in forks if f not in B.FORKS))
    rows = []
    for fk in [f for f in order if f in forks]:
        t = pd.read_csv(os.path.join(root, fk, '汇总.csv'), encoding='utf-8-sig')
        if '版本' not in t:
            t = t.reset_index().rename(columns={'index': '版本'})
        t = t[t['版本'].isin(MAIN)].copy()
        t.insert(0, '分叉', fk)
        rows.append(t[['分叉', '版本'] + [c for c in SUMMARY_COLS if c in t.columns]])
    if not rows:
        log('没有找到任何 版本对照\\<分叉>\\汇总.csv, 先运行 06')
        return
    S = pd.concat(rows, ignore_index=True)
    nodes = set(C.person_attrs('L1'))
    tot = []
    for fk, v in zip(S['分叉'], S['版本']):
        E = C.load_edges(v, root=os.path.join(B.DATA_DIR, '边表', fk))
        tot.append(round(float(E.loc[E['人物A'].isin(nodes) & E['人物B'].isin(nodes), '综合强度'].sum()), 1) if E is not None else np.nan)
    S['总强度(L1范围)'] = tot
    for col, new in [('强度>=0.5边数', '强边相对L1倍数'), ('L1范围_有边比例', '有边比例相对L1倍数'), ('总强度(L1范围)', '总强度相对L1倍数')]:
        if col in S:
            base = S[S['版本'] == 'L1'].set_index('分叉')[col]
            S[new] = [round(x / base.get(f, np.nan), 2) if base.get(f, 0) else np.nan for f, x in zip(S['分叉'], S[col])]
    S['版本'] = pd.Categorical(S['版本'], MAIN, ordered=True)
    S['分叉'] = pd.Categorical(S['分叉'], [f for f in order if f in forks], ordered=True)
    S = S.sort_values(['分叉', '版本']).reset_index(drop=True)
    S.to_csv(os.path.join(root, '敏感性总表.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    log(f'\n三、敏感性总表(主链版本, {len(forks)} 个分叉)')
    log("(注意: 参数_*_pXX 分叉改了单次强度 p, 固定线 0.5 的含义随之变化, 它们的'强度>=0.5边数'与基准不可直接比;比较时看 总强度相对L1倍数、有边比例、基尼、前20重合、府占比这些不依赖固定线的指标)")
    for col in ['强度>=0.5边数', '强边相对L1倍数', '总强度相对L1倍数', 'L1范围_有边比例', '基尼_强度_有边者', '前20与L1重合', '应天府强度占比']:
        if col in S:
            log(f'\n{col}:')
            log(S.pivot(index='分叉', columns='版本', values=col).loc[[f for f in order if f in forks]].to_string())
    log(f"\n已写出: {os.path.join(root, '敏感性总表.csv')}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', default='all', choices=['all', 'cand', 'water', 'summary'])
    ap.add_argument('--versions', default=','.join(MAIN))
    ap.add_argument('--fork', default='基准', help='诊断读哪个分叉的边表(默认基准)')
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    if args.only != 'summary':
        run_diag(args)
    if args.only in ('all', 'summary'):
        run_summary(args)
if __name__ == '__main__':
    main()


# ===== 09h_fig7_inference.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
C_BENCH = '#333333'
C_NAT = G.COL['L3']
C_NULL = '#d9d9d9'
C_COPY = G.COL['L3']
C_NOCOPY = '#555555'

def style(ax, title):
    ax.set_title(title, fontsize=7.4, loc='left')
    ax.tick_params(labelsize=6, length=2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(color='#ececec', linewidth=0.5)
    ax.set_axisbelow(True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--set', default='F', choices=['F', 'R'], help='R = 附录 R 版本(读 推测比较_R, 写 附图_图7_R版本)')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    rr = (lambda v: v.replace('_F', '_R')) if args.set == 'R' else lambda v: v
    src = os.path.join(D, '实验结果', '推测比较' + ('_R' if args.set == 'R' else ''))
    import json
    try:
        SCH = json.load(open(os.path.join(src, '评分方案.json'), encoding='utf-8'))
    except Exception:
        SCH = {'mode': 'sum'}
    OR = SCH.get('mode') == 'or'
    NM = 'strength' if OR else 'score'
    need = ['刻者重建_前k.csv', '刻者重建_零模型.csv', '一致率_汇总.csv', '校准.csv', '刻者重建_内部遮蔽基准.csv']
    if not all((os.path.exists(os.path.join(src, f)) for f in need)):
        miss = [x for x in need if not os.path.exists(os.path.join(src, x))]
        print(f'  [停止] 没有 {src} 下 10_inference.py 的结果(缺 {miss}); 先运行 python 10_inference.py, 看它的日志有没有报错')
        sys.exit(1)
    TK = pd.read_csv(os.path.join(src, '刻者重建_前k.csv'), encoding='utf-8-sig')
    NB = pd.read_csv(os.path.join(src, '刻者重建_零模型.csv'), encoding='utf-8-sig')
    AG = pd.read_csv(os.path.join(src, '一致率_汇总.csv'), encoding='utf-8-sig')
    rd = lambda f: pd.read_csv(os.path.join(src, f), encoding='utf-8-sig') if os.path.exists(os.path.join(src, f)) else None
    CB, SB, ST, EX = (rd('刻者重建_按人重抽样.csv'), rd('分数档命中.csv'), rd('递进一致率.csv'), rd('分数档例子.csv'))
    BM = pd.read_csv(os.path.join(src, '刻者重建_内部遮蔽基准.csv'), encoding='utf-8-sig', usecols=['目标'])
    from math import sqrt
    from matplotlib import font_manager

    def wil(p, n, z=1.96):
        if not n or p != p:
            return (np.nan, np.nan)
        d = 1 + z * z / n
        c = (p + z * z / (2 * n)) / d
        h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
        return (max(0, c - h), min(1, c + h))
    names = {f.name for f in font_manager.fontManager.ttflist}
    cj = next((font_manager.FontProperties(family=n) for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Source Han Sans SC', 'SimSun', 'PingFang SC') if n in names), None)
    fig = plt.figure(figsize=(7.4, 5.55))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.92, 1.0], hspace=0.36, left=0.07, right=0.965, top=0.925, bottom=0.07)
    top = outer[0].subgridspec(1, 2, width_ratios=[0.85, 2.15], wspace=0.14)
    bot = outer[1].subgridspec(1, 2, width_ratios=[0.85, 2.15], wspace=0.27)
    cx = fig.add_subplot(top[0, 0])
    if SB is None:
        CA = pd.read_csv(os.path.join(src, '校准.csv'), encoding='utf-8-sig')
        if '分数档' in CA.columns:
            SB = CA.assign(下限95=[wil(p_, n_)[0] for p_, n_ in zip(CA['实际命中率'], CA['n'])], 上限95=[wil(p_, n_)[1] for p_, n_ in zip(CA['实际命中率'], CA['n'])]).rename(columns={'实际命中率': '命中率'})
    if SB is not None:
        xs = np.arange(len(SB))
        cx.errorbar(xs, SB['命中率'], yerr=[SB['命中率'] - SB['下限95'], SB['上限95'] - SB['命中率']], fmt='o', ms=3.0, color=C_BENCH, ecolor='#888888', elinewidth=0.8, capsize=1.5, zorder=3)
        for x_, (p_, n_, hi_) in enumerate(zip(SB['命中率'], SB['n'], SB['上限95'])):
            cx.text(x_, hi_ + 0.02, f'{p_:.0%}\nn={int(n_)}', fontsize=4.4, va='bottom', ha='center', color='#333333', linespacing=1.0)
        cx.set_xticks(xs)
        cx.set_xticklabels([x_.replace('–', '–\n') for x_ in SB['分数档'].astype(str)], fontsize=5.4, linespacing=0.95)
        cx.set_xlim(-0.5, len(SB) - 0.5)
        cx.set_ylim(0, 1.15)
        cx.set_yticks([0, 0.5, 1.0])
        cx.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        cx.set_xlabel(f"Evidence {NM} of the model's top candidate (score band)", fontsize=6.0)
        cx.set_ylabel("Hit rate (model's top candidate = withheld printer)", fontsize=6.0)
    style(cx, '')
    tx = fig.add_subplot(top[0, 1])
    tx.axis('off')
    _p = tx.get_position()
    tx.set_position([_p.x0, _p.y0 - 0.075, _p.width, _p.height + 0.075])
    DYN = SCH.get('geo') == 'dyn'
    comp = [('same shop', 'Same\nshop'), ('same author', 'Same\nauthor'), ('printing place', 'Printing\nplace'), ('native place', 'Native\nplace'), ('date', 'Date')]
    if OR or not SCH.get('date', True):
        comp = comp[:4]
    xcol = {'bin': 0.0, 'title': 0.075, 'who': 0.33, 'top': 0.468}
    xc = [0.62, 0.705, 0.79, 0.875] if len(comp) == 4 else [0.585, 0.655, 0.73, 0.81, 0.885]
    xt = 0.96
    y0 = 1.0
    hk = dict(fontsize=5.0, fontweight='bold', transform=tx.transAxes, va='center', color='#333333', linespacing=0.95)
    for k_, h_ in (('bin', 'Score\nband'), ('title', 'Title'), ('who', 'Withheld\nprinter'), ('top', "Model's top\ncandidate")):
        tx.text(xcol[k_], y0, h_, ha='left', **hk)
    for x_, (_k, h_) in zip(xc, comp):
        tx.text(x_, y0, h_, ha='center', **hk)
    tx.text(xt, y0, 'Total', ha='center', **hk)
    tx.plot([0, 1], [y0 - 0.07] * 2, color='#bbbbbb', lw=0.5, transform=tx.transAxes)
    if EX is not None and len(EX):
        if '组' not in EX.columns:
            EX['组'] = np.where(EX['命中'] == 1, '猜对', '猜错')
        bins_ = list(SB['分数档'].astype(str)) if SB is not None else list(pd.unique(EX['分数档'].astype(str)))
        pyt = importlib.import_module('09d_fig_surnames').py_tone
        pyn = lambda x: ' '.join((pyt(c) for c in str(x)))
        nrow = 2 * len(bins_)
        dy = (y0 - 0.07 - 0.1) / (nrow + 2 * 0.75)
        y = y0 - 0.07
        for grp_, lab_, col_ in (('猜对', "✓  Model's top candidate is the withheld printer", '#1a7f37'), ('猜错', "✗  Model's top candidate is wrong", '#b03030')):
            y -= dy * 0.75
            tx.text(xcol['bin'], y + dy * 0.22, lab_, fontsize=5.2, fontweight='bold', color=col_, transform=tx.transAxes, va='center')
            GX = EX[EX['组'] == grp_]
            for b_ in bins_:
                y -= dy
                yc = y + dy * 0.64
                kw = dict(fontsize=5.1, transform=tx.transAxes, va='center', color='#222222')
                tx.text(xcol['bin'], yc, b_, **kw)
                g_ = GX[GX['分数档'].astype(str) == b_]
                if '序' in g_.columns:
                    g_ = g_.sort_values('序')
                if not len(g_):
                    tx.text(xcol['title'], yc, 'no case in this band', **{**kw, 'color': '#999999', 'style': 'italic'})
                    tx.plot([0, 1], [y] * 2, color='#eeeeee', lw=0.35, transform=tx.transAxes)
                    continue
                r = g_.iloc[0]
                title = str(r['题名'])
                tx.text(xcol['title'], yc, title if len(title) <= 13 else title[:12] + '…', fontproperties=cj, **kw)
                tx.text(xcol['who'], yc, str(r['遮掉的刻者']), fontproperties=cj, **kw)
                tx.text(xcol['top'], yc, str(r['第1名']), fontproperties=cj, **{**kw, 'color': '#222222' if grp_ == '猜对' else '#b03030'})
                sub = dict(fontsize=4.2, transform=tx.transAxes, va='center', color='#666666')
                ys = y + dy * 0.25
                py_t = pyn(title if len(title) <= 13 else title[:12]).capitalize()
                tx.text(xcol['title'], ys, py_t if len(py_t) <= 38 else py_t[:36].rstrip() + '…', **sub)
                tx.text(xcol['who'], ys, pyn(r['遮掉的刻者']), **sub)
                tx.text(xcol['top'], ys, pyn(r['第1名']), **{**sub, 'color': '#666666' if grp_ == '猜对' else '#b03030'})
                parts = dict(((a_.rsplit(' ', 1)[0], a_.rsplit(' ', 1)[1]) for a_ in str(r['证据']).split(' + ') if ' ' in a_))
                for x_, (k_, _h) in zip(xc, comp):
                    v_ = parts.get(k_)
                    tx.text(x_, yc, v_ if v_ else '–', ha='center', **{**kw, 'color': '#222222' if v_ else '#bbbbbb'})
                tx.text(xt, yc, f"{r['分数']:.2g}", ha='center', fontweight='bold', **kw)
                tx.plot([0, 1], [y] * 2, color='#eeeeee', lw=0.35, transform=tx.transAxes)
    tx.text(0, 0.035, "Score = sum of the points shown: same shop 3 (× travel-time decay), same author 1, printing place 1 and native place 1 (× travel-time and date decay).\nNo candidate → no score band. Red = model's top candidate is wrong; romanised below. Five examples per block and band in the Appendix.", fontsize=4.4, color='#666666', transform=tx.transAxes, va='center', linespacing=1.3)
    tx.text(0, y0 + 0.075, 'Examples per score band (masked L1 validation): one hit, one miss', fontsize=5.6, transform=tx.transAxes, va='bottom', color='#222222')
    ax = fig.add_subplot(bot[0, 0])
    grp = '内部遮蔽基准(加权)'
    t = TK[TK['组'] == grp].sort_values('k')
    nb = NB[NB['组'] == grp].sort_values('k')
    if len(nb):
        ax.fill_between(nb['k'], nb['零模型2.5'], nb['零模型97.5'], color=C_NULL, alpha=0.8, lw=0, zorder=1, label='Random baseline: answers shuffled (95%)')
    lo_, hi_ = (CB['下限95'], CB['上限95']) if CB is not None else (t['下限95'], t['上限95'])
    kk = CB['k'] if CB is not None else t['k']
    ax.plot(kk, lo_, color=C_BENCH, lw=0.5, ls=(0, (2, 1.5)), zorder=2)
    ax.plot(kk, hi_, color=C_BENCH, lw=0.5, ls=(0, (2, 1.5)), zorder=2)
    ax.plot(t['k'], t['命中率'], color=C_BENCH, lw=1.4, zorder=3, label=f"Masked L1 validation\n({int(t['n'].iloc[0])} records, {BM['目标'].nunique()} printers)")
    for k_, ha_ in ((1, 'left'), (5, 'center'), (20, 'right')):
        r_ = t[t['k'] == k_]
        if len(r_):
            low = k_ == 1
            ax.scatter([k_], [r_['命中率'].iloc[0]], s=9, color=C_BENCH, zorder=4, clip_on=False)
            ax.text(k_ + (0.35 if low else 0), r_['命中率'].iloc[0] + (-0.006 if low else 0.012), f"{r_['命中率'].iloc[0]:.0%}", fontsize=5.4, ha=ha_, va='top' if low else 'bottom', color=C_BENCH)
    ax.set_xlim(1, 20)
    ax.set_xticks([1, 5, 10, 20])
    ax.set_ylim(0, max(0.1, float(np.nanmax(hi_)) * 1.25))
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set_xlabel('k = number of top-ranked candidates considered (dots: 1, 5, 20)', fontsize=5.6)
    ax.set_ylabel('Hit rate within the top k candidates', fontsize=6.0)
    style(ax, '')
    ax.legend(fontsize=4.7, frameon=False, loc='lower right', bbox_to_anchor=(1.0, 0.08), handlelength=1.3, labelspacing=0.6)
    ax.text(0.98, 0.02, 'dotted: 95% CI' + (' (resampling printers)' if CB is not None else ''), transform=ax.transAxes, fontsize=4.5, color='#666666', ha='right', va='bottom')
    fb = bot[0, 1].subgridspec(2, 2, wspace=0.14, hspace=0.62)
    C1, C2 = ('#333333', G.COL['L3'])
    short = {rr(k): v for k, v in {'L1': 'L1', 'L2a_F': 'L2a', 'L2b_F': 'L2b', 'L2c_F': 'L2c', 'L3_F': 'L3'}.items()}
    steps = [('L1', 'L2a_F'), ('L1', 'L2b_F'), ('L1', 'L2c_F'), ('L1', 'L3_F'), ('L2a_F', 'L3_F'), ('L2b_F', 'L3_F'), ('L2c_F', 'L3_F')]
    steps = [(rr(a), rr(b)) for a, b in steps]
    panels = [('刊刻地', 'Printing place · same prefecture'), ('籍贯', 'Native place · same prefecture'), ('堂号', 'Shop name · same name'), ('刻者(第1名)', "Printer · same person (model's top candidate)")]
    yy = {st: i + (0.5 if i >= 4 else 0) for i, st in enumerate(steps)}
    for j, (fld, ttl) in enumerate(panels):
        bx = fig.add_subplot(fb[j // 2, j % 2])
        bx.axhline(3.75, color='#bdbdbd', lw=0.5)
        for st in steps:
            bx.plot([0, 1.0], [yy[st], yy[st]], color='#a6a6a6', lw=0.4, ls=(0, (1, 1.6)), zorder=0, clip_on=False)
        for st in steps:
            y = yy[st]
            col = C1 if st[0] == 'L1' else C2
            if ST is None:
                break
            r = ST[(ST['来源'] == st[0]) & (ST['目标'] == st[1]) & (ST['字段'] == fld)]
            n = int(r['n'].iloc[0]) if len(r) else 0
            if n >= 10:
                p = float(r['一致率'].iloc[0])
                bx.plot([r['下限95'].iloc[0], r['上限95'].iloc[0]], [y, y], color=col, lw=0.9, solid_capstyle='butt')
                bx.scatter([p], [y], s=10, color=col, zorder=3)
                bx.text(1.01, y, f'{n}', fontsize=4.2, va='center', color='#777777', transform=bx.get_yaxis_transform())
            else:
                bx.text(1.01, y, 'none' if n == 0 else f'n={n}', fontsize=4.2, va='center', color='#aaaaaa', transform=bx.get_yaxis_transform())
        bx.set_yticks([yy[st] for st in steps])
        bx.set_yticklabels([f'{short[a_]} → {short[b_]}' for a_, b_ in steps] if j % 2 == 0 else [], fontsize=4.5)
        for tl, st in zip(bx.get_yticklabels(), steps):
            tl.set_color(C1 if st[0] == 'L1' else C2)
        bx.set_ylim(yy[steps[-1]] + 0.7, -0.7)
        bx.set_xlim(0, 1)
        bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        bx.set_xticks([0, 0.5, 1])
        bx.tick_params(labelsize=4.8, length=1.5)
        bx.tick_params(axis='y', length=0)
        bx.spines[['top', 'right']].set_visible(False)
        bx.grid(axis='x', color='#ececec', lw=0.5)
        bx.set_axisbelow(True)
        bx.set_title(ttl, fontsize=5.4, loc='left', pad=2)
        if j % 2 == 0:
            for y1_, y2_, lab_, c_ in ((-0.3, 3.3, 'Stage 1', C1), (4.2, 6.8, 'Stage 2', C2)):
                bx.annotate('', xy=(-0.235, y1_), xytext=(-0.235, y2_), xycoords=bx.get_yaxis_transform(), arrowprops=dict(arrowstyle='-', color=c_, lw=0.6), annotation_clip=False)
                bx.text(-0.25, (y1_ + y2_) / 2, lab_, rotation=90, fontsize=4.2, color=c_, ha='right', va='center', transform=bx.get_yaxis_transform())
        if j == 0:
            A = AG[(AG['版本'] == rr('L3_F')) & (AG['字段'] == '刊刻地')]
            if len(A) and A['复制案例一致率'].notna().iloc[0]:
                r = A.iloc[0]
                bx.text(0, -0.36, f"L1 → L3, coincident printing place vs not: {r['复制案例一致率']:.0%} vs {r['非复制一致率']:.0%} (Δ {r['Δ一致率(复制−非复制)'] * 100:+.0f} pp, p = {r['置换p']:.3f})", fontsize=4.5, color='#444444', transform=bx.transAxes, va='top')
        if j >= 2:
            bx.set_xlabel('Agreement with the subsequently added value (%)', fontsize=5.4, labelpad=1)
    fig.canvas.draw()
    pa, pt = (cx.get_position(), tx.get_position())
    fig.text(pa.x0 - 0.045, pa.y1 + 0.05, f"(a) Evidence {NM} and hit rate of the model's top candidate", fontsize=7.2, va='bottom', ha='left')
    pb = ax.get_position()
    rr = fig.canvas.get_renderer()
    inv = fig.transFigure.inverted()
    ytop = max((inv.transform(a_.get_tightbbox(rr))[1, 1] for a_ in fig.axes if a_.get_position().y1 < pa.y0))
    yt_ = ytop + 0.006
    fig.text(pb.x0 - 0.045, yt_, '(b) Recovering withheld printers from L1 alone', fontsize=7.2, va='bottom', ha='left')
    fx = min((a_.get_position().x0 for a_ in fig.axes if a_.get_position().y1 < pa.y0 and a_ is not ax))
    fig.text(fx - 0.075, yt_, '(c) Stepwise agreement: additions inferred from the earlier version', fontsize=7.2, va='bottom', ha='left')
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    if args.set == 'R':
        fig.text(0.997, 0.997, 'R versions: reference works replace L1 values', ha='right', va='top', fontsize=5.5, color='#555555')
    stem = os.path.join(od, '图7_推测比较' if args.set == 'F' else '附图_图7_R版本')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')
if __name__ == '__main__':
    main()


# ===== 09i_fig8_predict.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
N_TOP = 12
N_APP = 50
C_EXP = '#000000'
LAB = {'L1': 'L1', 'L2a_F': 'L2a', 'L2b_F': 'L2b', 'L2c_F': 'L2c', 'L3_F': 'L3'}
SEG = [('强候选', 'Strong candidate (score ≥ 2.5, ahead of 2nd)', '#333333'), ('弱候选', 'Weak candidate', '#8f8f8f'), ('有线索但无候选', 'Clue but no candidate', '#cfcfcf'), ('无可用线索', 'No author, shop name or place', '#ececec')]

def strong_list(PR):
    T = PR[(PR['分数'] >= 2.5) & (PR['与第2名差距'] > 0) & PR['第1名'].notna()].copy()
    T['_n'] = T.groupby('题名')['题名'].transform('size')
    T = T.drop_duplicates('题名').reset_index(drop=True)
    T['_no'] = np.arange(1, len(T) + 1)
    return T

def draw_table(tx, T, cj, pyn, fs=4.9, head_h=0.055, n_slots=None):
    comp = [('same shop', 'Same\nshop'), ('same author', 'Same\nauthor'), ('printing place', 'Printing\nplace'), ('native place', 'Native\nplace')]
    xs = {'no': 0.0, 'title': 0.03, 'author': 0.255, 'year': 0.36, 'shop': 0.405, 'top': 0.5}
    xc = [0.625, 0.68, 0.735, 0.79]
    xsc, x2 = (0.838, 0.875)
    y0 = 1.0
    hk = dict(fontsize=fs - 0.1, fontweight='bold', transform=tx.transAxes, va='center', color='#333333', linespacing=0.95)
    for k_, h_ in (('no', 'No.'), ('title', 'Title'), ('author', 'Author'), ('year', 'Year'), ('shop', 'Shop name'), ('top', "Model's top\ncandidate")):
        tx.text(xs[k_], y0, h_, ha='left', **hk)
    for x_, (_k, h_) in zip(xc, comp):
        tx.text(x_, y0, h_, ha='center', **hk)
    tx.text(xsc, y0, 'Score', ha='center', **hk)
    tx.text(x2, y0, '2nd candidate\n(score)', ha='left', **hk)
    tx.plot([0, 1], [y0 - head_h] * 2, color='#bbbbbb', lw=0.5, transform=tx.transAxes)
    dy = (y0 - head_h - 0.005) / max(n_slots or len(T), 1)
    y = y0 - head_h - 0.005
    trunc = lambda s_, n_: s_ if len(s_) <= n_ else s_[:n_ - 1] + '…'
    for _i, r in T.iterrows():
        y -= dy
        yc, ys_ = (y + dy * 0.66, y + dy * 0.26)
        kw = dict(fontsize=fs, transform=tx.transAxes, va='center', color='#222222')
        sub = dict(fontsize=fs - 1.0, transform=tx.transAxes, va='center', color='#666666')
        tx.text(xs['no'], yc, str(int(r['_no'])), **{**kw, 'color': '#888888'})
        t_ = str(r['题名'])
        tx.text(xs['title'], yc, trunc(t_, 14) + (f"  ×{int(r['_n'])}" if r['_n'] > 1 else ''), fontproperties=cj, **kw)
        tx.text(xs['title'], ys_, trunc(pyn(t_[:14]).capitalize(), 42), **sub)
        a_ = str(r['著者']) if isinstance(r['著者'], str) else '–'
        tx.text(xs['author'], yc, trunc(a_, 7), fontproperties=cj, **kw)
        if a_ != '–':
            tx.text(xs['author'], ys_, trunc(pyn(a_[:7]), 20), **sub)
        tx.text(xs['year'], yc, f"{int(r['年代'])}" if r['年代'] == r['年代'] else '–', **kw)
        sh = str(r['堂号']) if isinstance(r['堂号'], str) else '–'
        tx.text(xs['shop'], yc, trunc(sh, 6), fontproperties=cj, **kw)
        if sh != '–':
            tx.text(xs['shop'], ys_, trunc(pyn(sh[:6]), 18), **sub)
        fv = str(r.get('候选人最早见于') or 'L1')
        t_top = tx.text(xs['top'], yc, str(r['第1名']), fontproperties=cj, **{**kw, 'fontweight': 'bold'})
        if fv != 'L1':
            tx.annotate(LAB.get(fv, fv), xy=(1, 0.5), xycoords=t_top, xytext=(2, 0), textcoords='offset points', fontsize=fs - 0.7, va='center', color=G.COL.get(LAB.get(fv, fv), '#666666'), fontweight='bold')
        tx.text(xs['top'], ys_, pyn(r['第1名']), **sub)
        parts = dict(((a.rsplit(' ', 1)[0], a.rsplit(' ', 1)[1]) for a in str(r['证据']).split(' + ') if ' ' in a))
        for x_, (k_, _h) in zip(xc, comp):
            v_ = parts.get(k_)
            tx.text(x_, yc, v_ if v_ else '–', ha='center', **{**kw, 'color': '#222222' if v_ else '#bbbbbb'})
        tx.text(xsc, yc, f"{r['分数']:.2g}", ha='center', **{**kw, 'fontweight': 'bold'})
        if isinstance(r['第2名'], str):
            tx.text(x2, yc, f"{r['第2名']}  ({r['第2名分数']:.2g})", fontproperties=cj, **{**kw, 'color': '#555555'})
            tx.text(x2, ys_, trunc(pyn(r['第2名']), 18), **sub)
        else:
            tx.text(x2, yc, 'none', **{**kw, 'color': '#999999', 'style': 'italic'})
        tx.plot([0, 1], [y] * 2, color='#eeeeee', lw=0.35, transform=tx.transAxes)

def style(ax):
    ax.tick_params(labelsize=6, length=2)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(color='#ececec', linewidth=0.5)
    ax.set_axisbelow(True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--set', default='F', choices=['F', 'R'], help='R = 附录 R 版本(读 推测比较_R, 写 附图_图8_R版本)')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    global LAB
    sfx = '_R' if args.set == 'R' else '_F'
    if args.set == 'R':
        LAB = {k.replace('_F', '_R'): v for k, v in LAB.items()}
    src = os.path.join(D, '实验结果', '推测比较' + ('_R' if args.set == 'R' else ''))
    need = ['预测_汇总.csv', '预测_遮蔽对照.csv', f'预测_逐条_L3{sfx}.csv']
    miss = [x for x in need if not os.path.exists(os.path.join(src, x))]
    if miss:
        print(f'  [停止] 没有 {src} 下 10_inference.py 的预测结果(缺 {miss}); 先运行 python 10_inference.py')
        sys.exit(1)
    rd = lambda f: pd.read_csv(os.path.join(src, f), encoding='utf-8-sig')
    SM, MV, PR = (rd('预测_汇总.csv'), rd('预测_遮蔽对照.csv'), rd(f'预测_逐条_L3{sfx}.csv'))
    from matplotlib import font_manager
    names = {f.name for f in font_manager.fontManager.ttflist}
    cj = next((font_manager.FontProperties(family=n) for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Source Han Sans SC', 'SimSun', 'PingFang SC') if n in names), None)
    pyt = importlib.import_module('09d_fig_surnames').py_tone
    pyn = lambda x: ' '.join((pyt(c) for c in str(x)))
    fig = plt.figure(figsize=(7.4, 5.55))
    outer = fig.add_gridspec(2, 1, height_ratios=[0.66, 1.0], hspace=0.46, left=0.075, right=0.975, top=0.93, bottom=0.03)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.62, 1.0], wspace=0.22)
    ax = fig.add_subplot(top[0, 0])
    SM = SM.set_index('证据库').reindex([k for k in LAB if k in set(SM['证据库'])])
    ys = np.arange(len(SM))[::-1]
    n_all = int(SM['仍缺刻者'].iloc[0])
    for y, (v, r) in zip(ys, SM.iterrows()):
        x0 = 0
        for k, _lab, col in SEG:
            w = r[k]
            ax.barh(y, w, left=x0, height=0.5, color=col, edgecolor='white', lw=0.4, zorder=2)
            x0 += w
        ax.text(r['强候选'] + r['弱候选'] + 120, y + 0.02, f"{int(r['强候选'])} strong · {int(r['弱候选'])} weak", fontsize=4.9, va='center', color='#222222', zorder=4)
        ax.plot(r['预计猜对'], y + 0.38, marker='v', ms=3.6, color=C_EXP, zorder=5, clip_on=False)
        ax.text(r['预计猜对'], y + 0.5, f"≈{r['预计猜对']:.0f}", fontsize=5.6, color=C_EXP, ha='center', va='bottom')
    ax.set_yticks(ys)
    ax.set_yticklabels([LAB[v] for v in SM.index], fontsize=6.2)
    for tl, v in zip(ax.get_yticklabels(), SM.index):
        tl.set_color(G.COL.get(LAB[v], '#333333'))
        tl.set_fontweight('bold')
    ax.set_xlim(0, n_all)
    ax.set_ylim(-0.55, len(SM) - 0.05)
    ax.set_xlabel(f'Books still without a printer in L3 (n = {n_all:,})', fontsize=6.0)
    ax.set_ylabel('Printers known in', fontsize=6.0)
    style(ax)
    ax.grid(axis='y', visible=False)
    hs = [plt.Rectangle((0, 0), 1, 1, color=c) for _k, _l, c in SEG] + [plt.Line2D([], [], marker='v', ls='', ms=3.6, color=C_EXP)]
    ax.legend(hs, [l for _k, l, _c in SEG] + ['Expected correct attributions (≈ count)'], fontsize=4.7, frameon=False, loc='upper left', bbox_to_anchor=(-0.02, -0.21), ncol=3, handlelength=1.2, columnspacing=1.0)
    bx = fig.add_subplot(top[0, 1])
    M1 = MV[MV['k'] == 1]
    fair = M1[M1['被遮记录字段'] == 'L1 原有字段'].set_index('证据库')['命中率']
    naive = M1[M1['被遮记录字段'] != 'L1 原有字段'].set_index('证据库')['命中率']
    vs = [v for v in LAB if v in fair.index]
    yb = np.arange(len(vs))[::-1]
    h = 0.36
    for y, v in zip(yb, vs):
        col = G.COL.get(LAB[v], '#333333')
        bx.barh(y + h / 2, fair[v], height=h, color=col, zorder=2)
        bx.text(fair[v] + 0.006, y + h / 2, f'{fair[v]:.0%}', fontsize=4.9, va='center', color='#222222')
        if v in naive.index:
            bx.barh(y - h / 2, naive[v], height=h, color='white', edgecolor=col, hatch='//////', lw=0.6, zorder=2)
            bx.text(naive[v] + 0.006, y - h / 2, f'{naive[v]:.0%}', fontsize=4.9, va='center', color='#666666')
    bx.set_yticks(yb)
    bx.set_yticklabels([LAB[v] for v in vs], fontsize=6.2)
    for tl, v in zip(bx.get_yticklabels(), vs):
        tl.set_color(G.COL.get(LAB[v], '#333333'))
        tl.set_fontweight('bold')
    bx.set_xlim(0, max(0.35, float(np.nanmax(list(fair.values) + list(naive.values))) * 1.25))
    bx.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    bx.set_xlabel("Hit rate in masked validation\n(model's top candidate = withheld printer)", fontsize=6.0)
    style(bx)
    bx.grid(axis='y', visible=False)
    fig.canvas.draw()
    _r = fig.canvas.get_renderer()
    _x0 = min((t.get_window_extent(_r).x0 for t in bx.get_yticklabels()))
    _ax_x = bx.transAxes.inverted().transform((_x0, 0))[0]
    bx.legend([plt.Rectangle((0, 0), 1, 1, color='#777777'), plt.Rectangle((0, 0), 1, 1, facecolor='white', edgecolor='#777777', hatch='//////', lw=0.6)], ['Masked record keeps its L1 fields', 'Masked record keeps places added by reference works (circular)'], fontsize=4.7, frameon=False, loc='upper left', bbox_to_anchor=(_ax_x, -0.27), handlelength=1.2, borderaxespad=0, borderpad=0)
    tx = fig.add_subplot(outer[1])
    tx.axis('off')
    TT = strong_list(PR)
    T = TT.head(N_TOP)
    draw_table(tx, T, cj, pyn, fs=4.9)
    fig.canvas.draw()
    pa, pb = (ax.get_position(), bx.get_position())
    yt = max(pa.y1, pb.y1) + 0.025
    fig.text(pa.x0 - 0.06, yt, '(a) Books still lacking a printer: candidates by reference version', fontsize=7.2, va='bottom', ha='left')
    fig.text(pb.x0 - 0.09, yt, '(b) Masked validation with each version as reference', fontsize=7.2, va='bottom', ha='left')
    pt = tx.get_position()
    fig.text(pa.x0 - 0.06, pt.y1 + 0.03, '(c) Highest-scoring candidate printers, with L3 as reference', fontsize=7.2, va='bottom', ha='left')
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    if args.set == 'R':
        fig.text(0.997, 0.997, 'R versions: reference works replace L1 values', ha='right', va='top', fontsize=5.5, color='#555555')
    stem = os.path.join(od, '图8_预测缺失刻者' if args.set == 'F' else '附图_图8_R版本')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')
    if args.set == 'R':
        return
    from matplotlib.backends.backend_pdf import PdfPages
    for f_ in os.listdir(od):
        if f_.startswith('附图_预测_强候选'):
            os.remove(os.path.join(od, f_))
    n_pg = max(1, int(np.ceil(len(TT) / N_APP)))
    st2 = os.path.join(od, '附图_预测_强候选')
    with PdfPages(st2 + '.pdf') as pdf:
        for k in range(n_pg):
            TA = TT.iloc[k * N_APP:(k + 1) * N_APP]
            fa = plt.figure(figsize=(7.4, 10.4))
            ta = fa.add_axes([0.04, 0.025, 0.94, 0.925])
            ta.axis('off')
            draw_table(ta, TA, cj, pyn, fs=4.7, head_h=0.018, n_slots=N_APP)
            fa.text(0.04, 0.965, 'Strong candidate printers for books still lacking a printer, with L3 as reference' + (f' ({k + 1}/{n_pg})' if n_pg > 1 else ''), fontsize=7.2, va='bottom', ha='left')
            fa.text(0.04, 0.008, 'Strong = top score ≥ 2.5 and strictly ahead of the 2nd candidate; one row per title (×n = number of records). Coloured tag = reference work in which the candidate first appears.', fontsize=4.6, color='#666666', va='bottom', ha='left')
            fa.savefig(st2 + (f'_{k + 1}' if n_pg > 1 else '') + '.png', dpi=600)
            pdf.savefig(fa)
            plt.close(fa)
    print(f'已写出: {st2}*.png({n_pg} 页)/ .pdf(全部 {len(TT)} 条强候选)')
    write_table(PR, TT, pyn, od)

def write_table(PR, TT, pyn, od):
    comp = [('same shop', 'Same shop'), ('same author', 'Same author'), ('printing place', 'Printing place'), ('native place', 'Native place')]

    def rows(T, numbered):
        out = []
        for _i, r in T.iterrows():
            parts = dict(((a.rsplit(' ', 1)[0], a.rsplit(' ', 1)[1]) for a in str(r['证据']).split(' + ') if ' ' in a))
            s_ = lambda k: r[k] if isinstance(r.get(k), str) else ''
            d = {'No.': int(r['_no']) if numbered else None, 'Title 题名': s_('题名'), 'Title (pinyin)': pyn(s_('题名')).capitalize() if s_('题名') else '', 'Records 记录数': int(r['_n']) if '_n' in r else 1, 'Author 著者': s_('著者'), 'Author (pinyin)': pyn(s_('著者')) if s_('著者') else '', 'Year 年代': int(r['年代']) if r['年代'] == r['年代'] else None, 'Shop name 堂号': s_('堂号'), 'Printing place 刊刻地': s_('刊刻地'), 'Top candidate 第1名': s_('第1名'), 'Top candidate (pinyin)': pyn(s_('第1名')), 'First appears in 候选人最早见于': LAB.get(str(r.get('候选人最早见于') or 'L1'), str(r.get('候选人最早见于') or 'L1'))}
            for k_, h_ in comp:
                v_ = parts.get(k_)
                d[h_] = float(v_) if v_ else None
            d.update({'Score 分数': round(float(r['分数']), 3), '2nd candidate 第2名': s_('第2名'), '2nd score 第2名分数': round(float(r['第2名分数']), 3) if r['第2名分数'] == r['第2名分数'] else None, 'Lead 领先差距': round(float(r['与第2名差距']), 3) if r['与第2名差距'] == r['与第2名差距'] else None, 'Candidates 候选数': int(r['候选数']), 'Masked hit rate of score band 该档遮蔽命中率': round(float(r['该档遮蔽命中率']), 3) if r['该档遮蔽命中率'] == r['该档遮蔽命中率'] else None})
            if 'L1证据库第1名' in r:
                d['Top candidate with L1 as reference L1证据库第1名'] = s_('L1证据库第1名')
                d['L1 score L1证据库分数'] = round(float(r['L1证据库分数']), 3) if r['L1证据库分数'] == r['L1证据库分数'] else None
            if not numbered:
                d.pop('No.')
            out.append(d)
        return pd.DataFrame(out)
    A = rows(TT, True)
    B0 = PR[(PR['分数'] >= 2.5) & ~(PR['与第2名差距'] > 0) & PR['第1名'].notna()].copy()
    B0['_n'] = B0.groupby('题名')['题名'].transform('size')
    B0 = B0.drop_duplicates('题名').reset_index(drop=True)
    B = rows(B0, False)
    note = pd.DataFrame({'说明 Notes': ['Source: 实验结果/推测比较/预测_逐条_L3_F.csv (10_inference.py); books lacking a printer in every version, L3 F as reference.', 'Sheet 1 Strong: top score ≥ 2.5 and strictly ahead of the 2nd candidate (same definition as Fig. 8). Numbered as in the appendix figure 附图_预测_强候选.', 'Sheet 2 Tied: top score ≥ 2.5 but tied with the 2nd candidate (often members of one family or shop); not counted as strong.', 'One row per title; Records = number of catalogue records with that title. Evidence columns are the four components of the score.', 'Masked hit rate = share of masked books in the same score band whose withheld printer was ranked first (masked record keeps L1 fields only).', 'These are model candidates for checking against the books, not attributions.', f"Strong {len(A)} titles ({int(TT['_n'].sum())} records); tied {len(B)} titles ({(int(B0['_n'].sum()) if len(B0) else 0)} records)."]})
    A.to_csv(os.path.join(od, '附表_推测归属_强候选.csv'), index=False, encoding='utf-8-sig')
    xp = os.path.join(od, '附表_推测归属.xlsx')
    try:
        with pd.ExcelWriter(xp) as w:
            A.to_excel(w, sheet_name='Strong 强候选', index=False)
            B.to_excel(w, sheet_name='Tied 分数高但并列', index=False)
            note.to_excel(w, sheet_name='Notes 说明', index=False)
        print(f'已写出: {xp}(强候选 {len(A)} 题, 并列 {len(B)} 题)与 附表_推测归属_强候选.csv')
    except PermissionError:
        print(f'  [注意] {xp} 打不开写入(Excel 开着?); 已写 csv')
if __name__ == '__main__':
    main()


# ===== 14_candidate_concentration.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
C = importlib.import_module('06_compare_versions')
log = B.log
STRONG = 2.5
C_L3, C_BASE = ('#E7298A', '#bbbbbb')

def run(args):
    B.use_fork('基准', args.data_dir)
    v = 'L3_F' if args.set == 'F' else 'L3_R'
    sub = '推测比较' + ('_R' if args.set == 'R' else '')
    od = os.path.join(B.DATA_DIR, '实验结果', sub)
    fp = os.path.join(od, f'预测_逐条_{v}.csv')
    if not os.path.exists(fp):
        sys.exit(f'没有 {fp}, 先运行 10_inference.py' + (' --set R' if args.set == 'R' else ''))
    X = pd.read_csv(fp, encoding='utf-8-sig')
    strong = X[(X['分数'] >= STRONG) & (X['与第2名差距'] > 0) & X['第1名'].notna()]
    E = C.load_edges(v)
    if E is None:
        sys.exit(f'没有 {v} 的边表, 先运行 04')
    S = pd.concat([E.groupby('人物A')['综合强度'].sum(), E.groupby('人物B')['综合强度'].sum()]).groupby(level=0).sum()
    S = S[S > 0]
    R, _ = B.load_version(os.path.join(B.DATA_DIR, B.VERSION_FILES[v]))
    N = R.groupby('person')['rid'].nunique()
    labs = [f'D{i}' for i in range(1, 11)]
    dS = pd.qcut(S.rank(method='first'), 10, labels=labs)
    dN = pd.qcut(N.sort_index().rank(method='first'), 10, labels=labs)
    cand = strong['第1名']
    rows = []
    for key, dec, extra in [('网络强度', dS, 'No ties'), ('著录条数', dN, 'Not in L3')]:
        cd = cand.map(dec).astype(object).fillna(extra)
        for k in [extra] + labs:
            rows.append({'口径': key, '十分位': k, '刻者占比': np.nan if k == extra else 0.1, '强候选占比': round(float((cd == k).mean()), 4), '强候选本数': int((cd == k).sum())})
    T = pd.DataFrame(rows)
    od2 = os.path.join(B.DATA_DIR, '实验结果', '讨论')
    os.makedirs(od2, exist_ok=True)
    suf = '' if args.set == 'F' else '_R版本'
    T.to_csv(os.path.join(od2, f'4.3_强候选集中度{suf}.csv'), index=False, encoding='utf-8-sig')
    top = cand.value_counts().head(10).rename_axis('刻者').reset_index(name='强候选本数')
    top['网络强度'] = top['刻者'].map(S).round(2)
    top['强度名次'] = top['刻者'].map(S.rank(ascending=False, method='min'))
    top['著录条数'] = top['刻者'].map(N)
    pn = os.path.join(B.DATA_DIR, '全项目_地名对照表.csv')
    places = set(pd.read_csv(pn, encoding='utf-8-sig', usecols=['地名'])['地名'].astype(str)) if os.path.exists(pn) else set()
    top['疑似非人名'] = ['是' if p in places or B.NON_PERSON_HINT.search(p) else '' for p in top['刻者']]
    top.to_csv(os.path.join(od2, f'4.3_强候选_前10刻者{suf}.csv'), index=False, encoding='utf-8-sig')
    log(f'{v}: 强候选 {len(strong)} 本, 指向 {cand.nunique()} 位刻者; 有边刻者 {len(S)} 人; 有名字的刻者 {len(N)} 人')
    log(T.pivot(index='十分位', columns='口径', values='强候选占比').reindex(['No ties', 'Not in L3'] + labs).to_string())
    for key, extra in [('网络强度', 'No ties'), ('著录条数', 'Not in L3')]:
        t = T[T['口径'] == key].set_index('十分位')['强候选占比']
        log(f"  {key}: 第 10 组拿到 {t['D10']:.0%} 的强候选; {extra} {t[extra]:.0%}")
    log('强候选最多的 10 位:\n' + top.to_string(index=False))
    plot(T, len(strong), os.path.join(B.DATA_DIR, '图', '讨论', '讨论4.3_强候选集中度' + suf))
    log(f'已写出: 实验结果\\讨论\\4.3_强候选集中度{suf}.csv、4.3_强候选_前10刻者{suf}.csv; 图\\讨论\\讨论4.3_强候选集中度{suf}.png/.pdf')

def plot(T, n, stem):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True, gridspec_kw={'wspace': 0.08})
    for ax, (key, extra, xl, tt) in zip(axes, [('网络强度', 'No ties', 'No\nties', "(a) By the candidate's tie strength in L3"), ('著录条数', 'Not in L3', 'Not\nin L3', "(b) By the candidate's number of records")]):
        t = T[T['口径'] == key].reset_index(drop=True)
        x = np.arange(len(t))
        ax.bar(x, t['强候选占比'] * 100, color=C_L3, width=0.7, label='Books with a strong candidate')
        ax.step(x[1:], t['刻者占比'][1:] * 100, where='mid', color='#555555', lw=1, label='Printers (10% per decile)')
        ax.set_xticks(x)
        ax.set_xticklabels([xl] + [str(i) for i in range(1, 11)], fontsize=6.3)
        ax.set_xlabel('Decile (10 = highest)', fontsize=7)
        ax.set_title(tt, fontsize=7.3, loc='left')
        ax.tick_params(labelsize=6.3)
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel(f'Share of {n} books (%)', fontsize=7)
    axes[0].legend(fontsize=6, frameon=False, loc='upper left')
    fig.savefig(stem + '.png', dpi=600, bbox_inches='tight')
    fig.savefig(stem + '.pdf', bbox_inches='tight')
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--set', default='F', choices=['F', 'R'])
    run(ap.parse_args())
if __name__ == '__main__':
    main()


# ===== 估算_刊工推测潜力.py =====
import os
import re
import sys
import argparse
import importlib
from collections import defaultdict
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

def base_id(i):
    m = re.match('^(L1-\\d+)(?:-\\d+)?$', str(i))
    return m.group(1) if m else str(i)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='E:\\MINGDATA')
    a = ap.parse_args()
    D = a.data_dir
    B = importlib.import_module('04_build_edges')
    NL = importlib.import_module('new_layers')
    norm = B.norm
    pf = os.path.join(D, '实验结果', '推测比较', '预测_逐条_L3_F.csv')
    if not os.path.exists(pf):
        print(f'[停止] 没有 {pf}; 先运行 10_inference.py')
        return 1
    PR = pd.read_csv(pf, encoding='utf-8-sig', low_memory=False)
    idc = 'ID' if 'ID' in PR.columns else PR.columns[0]
    PR['base'] = PR[idc].map(base_id)
    C = NL.load_cutters(D, norm, 'L3_F')
    if not C:
        print('[停止] 没有刊工数据(刊工\\刊工_最终.csv / 瞿书刊工_最终.csv)')
        return 1
    L3 = pd.read_csv(os.path.join(D, B.VERSION_FILES['L3_F']), dtype=str, low_memory=False, encoding='utf-8-sig', usecols=lambda c: c in ('ID', '刊刻者'))
    L3 = L3[L3['刊刻者'].notna() & ~L3['刊刻者'].astype(str).str.match('^.{1,2}氏$')]
    pn = getattr(B, 'person_name', None)
    if pn is not None:
        L3 = L3[L3['刊刻者'].map(lambda x: pn(x) is not None)]
    L3['base'] = L3['ID'].map(base_id)
    cut2p = defaultdict(set)
    for b, p in zip(L3['base'], L3['刊刻者']):
        for k in C.get(b, ()):
            cut2p[k].add(norm(str(p)))
    n = len(PR)
    rows = []
    for _i, r in PR.iterrows():
        ks = C.get(r['base'], set())
        cand = set().union(*[cut2p.get(k, set()) for k in ks]) if ks else set()
        top = r.get('第1名')
        rows.append({'有刊工': bool(ks), '刊工给候选': bool(cand), '候选唯一': len(cand) == 1, '现有无候选': not isinstance(top, str), '现有非强候选': not (isinstance(top, str) and r.get('分数', 0) >= 2.5 and (r.get('与第2名差距', 0) > 0)), '与现有第1名一致': len(cand) == 1 and isinstance(top, str) and (norm(top) in cand)})
    X = pd.DataFrame(rows)
    pc = lambda k: f'{k:,}({100 * k / n:.1f}%)'
    A_, B_, C_ = (int(X['有刊工'].sum()), int(X['刊工给候选'].sum()), int(X['候选唯一'].sum()))
    D1 = int((X['刊工给候选'] & X['现有无候选']).sum())
    D2 = int((X['刊工给候选'] & X['现有非强候选']).sum())
    E_ = int(X['与现有第1名一致'].sum())
    E_n = int((X['候选唯一'] & ~X['现有无候选']).sum())
    lines = [f'缺刻者的书(所有版本都没有刻者) {n:,} 条; 刊工按版本ID 对应(李書 + 瞿書, 明代全名刻工)', f'A 有已配刊工的: {pc(A_)}', f'B 其中至少一名刊工也刻过有刻者的书(刊工能给出候选): {pc(B_)}', f'C 其中刊工只指向一位刻者: {pc(C_)}', f'D 刊工能给候选、而现有打分没有任何候选的: {pc(D1)}; 刊工能给候选、而现有不是强候选的: {pc(D2)}', f'E 刊工只指向一位、且现有打分也有第 1 名的 {E_n:,} 条中, 两者一致 {E_:,}' + (f'({100 * E_ / E_n:.1f}%)' if E_n else ''), '注: 这是潜在覆盖, 不是命中率; 刊工给出的候选未经遮蔽验证。']
    txt = '\n'.join(lines)
    print(txt)
    of = os.path.join(D, '实验结果', '推测比较', '刊工推测潜力.txt')
    with open(of, 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')
    print(f'\n已写出: {of}')
    return 0
if __name__ == '__main__':
    sys.exit(main() or 0)
