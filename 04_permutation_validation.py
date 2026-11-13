# ===== 08_experiments.py =====
import os
import sys
import time
import argparse
import importlib
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
C = importlib.import_module('06_compare_versions')
log = B.log
DEFAULT_VERSIONS = ['L1', 'L2a_F', 'L2b_F', 'L3_F', 'L1_CBDB_F']
SEED = 20261003
PERIOD_YEARS = 50
METRICS = ['L1范围_边数', 'L1范围_有边比例', '强度>=0.5边数', '强度>=0.2边数', '基尼_强度_有边者', '基尼_强度_有边者_去仅姓', '前20强度占比', '前20姓氏数', '前20最多姓人数', '该姓强度占比', '前2姓强度占比']
DETAIL = '置换明细.csv'
SUMMARY = '置换汇总.csv'
BY_S = '置换明细_按姓.csv'
BY_S_SUM = '置换汇总_按姓.csv'
BY_F = '置换明细_按府.csv'
BY_F_SUM = '置换汇总_按府.csv'
PART_DIR = '分版本'

def part_path(out, v, name):
    d = os.path.join(out, PART_DIR, v)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, name)

def read_all(out, name):
    import glob
    fs = ([os.path.join(out, name)] if os.path.exists(os.path.join(out, name)) else []) + sorted(glob.glob(os.path.join(out, PART_DIR, '*', name)))
    frames = []
    for f in fs:
        if os.path.getsize(f) == 0:
            continue
        d = pd.read_csv(f, encoding='utf-8-sig', on_bad_lines='skip')
        if len(d) and len(d.columns) > 3:
            d = d[d[d.columns[-1]].notna()]
        frames.append(d)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
MIN_PERSONS = 3
MODE_ID = {'global': 0, 'period': 1, 'province': 2, 'province_period': 3}
MODE_NAME = {'global': '全局', 'period': '50年段内', 'province': '布政司内', 'province_period': '布政司×50年段内'}
MASK_DETAIL = '遮蔽明细.csv'
MASK_SUMMARY = '遮蔽汇总.csv'
MASK_FU = ('应天府', '苏州府', '建宁府', '徽州府')
MASK_METRICS = METRICS + [f + '强度占比' for f in MASK_FU]
MASK_DEFAULT_VERSIONS = 'L2b_F,L3_F'

def per_surname(T, e, s, keep):
    st = T['强度之和'].groupby(lambda p: s.get(p) or '待核').sum()
    strong = e[e['综合强度'] >= 0.5]
    same = strong[[s.get(a) == s.get(b) for a, b in zip(strong['人物A'], strong['人物B'])]]
    n05 = same['人物A'].map(lambda p: s.get(p)).value_counts()
    return {k: (round(float(st.get(k, 0.0)), 3), int(n05.get(k, 0))) for k in keep}

def per_fu(e, s, fu):
    a, b = (e['人物A'], e['人物B'])
    fa, fb = (a.map(fu), b.map(fu))
    m = (fa == fb) & fa.notna() & ~fa.isin(['无坐标', '未归府']) & (a.map(s) == b.map(s)) & a.map(s).notna()
    return e.loc[m, '综合强度'].groupby(fa[m]).sum().round(3).to_dict()

def quiet_build(version, idx, perm_surname=None, only_set=None):
    orig_index, orig_log, orig_only = (B.build_surname_index, B.log, B.surname_only)
    if only_set is not None:
        B.surname_only = lambda p, surname: p in only_set
    if perm_surname is not None:
        real = orig_index

        def patched(persons):
            _, review = real(persons)
            return (perm_surname, review)
        B.build_surname_index = patched
    B.log = lambda *a, **k: None
    try:
        return B.build(version, idx)[0]
    finally:
        B.build_surname_index, B.log, B.surname_only = (orig_index, orig_log, orig_only)

def fu_to_prov():
    p = os.path.join(B.DATA_DIR, C.FU_TABLE)
    if not os.path.exists(p):
        return {}
    t = pd.read_csv(p, encoding='utf-8-sig')
    return dict(zip(t['府_1580'], t['布政司'])) if '布政司' in t else {}

def prepare(version, only_too=False, c2f=None, f2p=None):
    R, _ = B.load_version(os.path.join(B.DATA_DIR, B.VERSION_FILES[version]))
    persons = sorted(R['person'].unique())
    surname, _ = B.build_surname_index(persons)
    only = {p: B.surname_only(p, surname) for p in persons}
    located = set(R.loc[R['jg'].notna() | R['kkd'].notna(), 'person'])
    perm_set = sorted((p for p in surname if p in located and (only_too or not only[p])))
    yrs = R.dropna(subset=['year']).groupby('person')['year'].median()
    period = {p: f'{1368 + int((yrs[p] - 1368) // PERIOD_YEARS) * PERIOD_YEARS}–' if p in yrs else '无年代' for p in perm_set}
    prov = {}
    if c2f is not None:
        A = C.person_attrs(version)
        for p in perm_set:
            prov[p] = (f2p or {}).get(C.fu_of(A[p], c2f), '未归府') if p in A else '未归府'
    strata = {'period': period, 'province': prov, 'province_period': {p: f"{prov.get(p, '')}|{period[p]}" for p in perm_set}}
    return (surname, only, perm_set, strata)

def permute(surname, perm_set, strata, mode, rng):
    s = dict(surname)
    groups = defaultdict(list)
    for p in perm_set:
        groups['all' if mode == 'global' else strata[mode][p]].append(p)
    for ps in groups.values():
        labels = [surname[p] for p in ps]
        rng.shuffle(labels)
        s.update(zip(ps, labels))
    assert Counter((s[p] for p in perm_set)) == Counter((surname[p] for p in perm_set))
    return s

def bh(T, pcol, qcol):
    T[qcol] = np.nan
    for _key, g in T.groupby(['版本', '方式']):
        pv = g[pcol].dropna().sort_values()
        n = len(pv)
        if n:
            q = (pv * n / np.arange(1, n + 1)).iloc[::-1].cummin().iloc[::-1].clip(upper=1)
            T.loc[q.index, qcol] = q.round(4)

def summarize(D, OBS):
    rows = []
    for (v, mode), g in D.groupby(['版本', '方式']):
        for m in METRICS:
            x = g[m].astype(float).values
            obs = OBS.get(v, {}).get(m, np.nan)
            mu, sd = (x.mean(), x.std(ddof=1) if len(x) > 1 else np.nan)
            p = (1 + np.sum(np.abs(x - mu) >= abs(obs - mu))) / (len(x) + 1)
            rows.append({'版本': v, '方式': mode, '指标': m, '置换次数': len(x), '实际值': obs, '置换均值': round(mu, 4), '置换标准差': round(sd, 4), '置换2.5%': round(np.percentile(x, 2.5), 4), '置换97.5%': round(np.percentile(x, 97.5), 4), 'z': round((obs - mu) / sd, 2) if sd and sd > 0 else np.nan, '双侧经验p': round(p, 4), '实际值所在百分位': round(100 * np.mean(x < obs) + 50 * np.mean(x == obs), 1)})
    return pd.DataFrame(rows)

def quiet_build_masked(version, idx, masked):
    orig_load, orig_log = (B.load_version, B.log)

    def patched(path, include_anonymous=False):
        R, jg = orig_load(path, include_anonymous)
        m = R['person'].isin(masked)
        for c in ('jg', 'kkd', 'shop_loc'):
            R.loc[m, c] = None
        return (R, jg)
    B.load_version = patched
    B.log = lambda *a, **k: None
    try:
        return B.build(version, idx)[0]
    finally:
        B.load_version, B.log = (orig_load, orig_log)

def fu_shares(T, A, c2f, masked=frozenset()):
    fu = {p: '无坐标' if p in masked or p not in A else C.fu_of(A[p], c2f) for p in T.index}
    s = T['强度之和']
    named = [p for p, f in fu.items() if f not in ('无坐标', '未归府')]
    tot = float(sum((s[p] for p in named)))
    return {f + '强度占比': round(float(sum((s[p] for p in named if fu[p] == f))) / tot, 4) if tot else np.nan for f in MASK_FU}

def run_mask(args, idx):
    out = os.path.join(B.DATA_DIR, '实验结果', '遮蔽', args.fork)
    tag = getattr(B, 'MODEL_TAG', '')
    tf = os.path.join(out, '模型版本.txt')
    if os.path.exists(os.path.join(out, MASK_DETAIL)):
        old = open(tf, encoding='utf-8').read().strip() if os.path.exists(tf) else ''
        if old != tag:
            bak = out + '_旧模型_' + time.strftime('%Y%m%d_%H%M')
            os.rename(out, bak)
            log(f'遮蔽: 已有结果是旧模型算的, 文件夹改名为 {os.path.basename(bak)}(不删), 从头跑')
    os.makedirs(out, exist_ok=True)
    with open(tf, 'w', encoding='utf-8') as fh:
        fh.write(tag)
    dpath = os.path.join(out, MASK_DETAIL)
    versions = [v for v in args.mask_versions.split(',') if v]
    c2f = C.coord_to_fu()
    A1 = C.person_attrs('L1')
    nodes = set(A1)
    n_keep = sum((1 for a in A1.values() if a['jg'] or a['kkd']))
    log(f"\n遮蔽实验: L1 刻者 {len(nodes)} 人, 其中有坐标(籍贯或刊刻地)的 {n_keep} 人; 每次从'本版有坐标的 L1 刻者'里随机保留 {n_keep} 人, 其余遮掉坐标")
    D = pd.read_csv(dpath, encoding='utf-8-sig') if os.path.exists(dpath) else pd.DataFrame()
    done = set(zip(D['版本'], D['次序'])) if len(D) else set()

    def observe(v):
        E = C.load_edges(v)
        if E is None:
            return None
        surname, only, _, _ = prepare(v)
        A = C.person_attrs(v)
        m, T, _, _ = C.core_metrics(E, nodes, surname, only)
        m.update(fu_shares(T, A, c2f))
        return (m, surname, only, A)
    obs1 = observe('L1')
    if obs1 is None:
        sys.exit('没有 L1 的边表, 先运行 04')
    OBS = {'L1': obs1[0]}
    for vi, v in enumerate(versions):
        o = observe(v)
        if o is None:
            log(f'[跳过] {v}: 没有边表, 先运行 04')
            continue
        OBS[v] = o[0]
        _, surname, only, A = o
        located = sorted((p for p in nodes if p in A and (A[p]['jg'] or A[p]['kkd'])))
        log(f'\n{v}: L1 刻者中有坐标的 {len(located)} 人; 保留 {n_keep} 人, 每次遮掉 {len(located) - n_keep} 人')
        if len(located) <= n_keep:
            log('  (没有可遮的人, 跳过)')
            continue
        if args.summary:
            continue
        todo = [r for r in range(args.n) if (v, r) not in done]
        t0 = time.time()
        for k, r in enumerate(todo):
            rng = np.random.default_rng([SEED, 7, vi, r])
            keep = set(np.array(located)[rng.choice(len(located), n_keep, replace=False)])
            masked = set(located) - keep
            E = quiet_build_masked(v, idx, masked)
            E['key'] = list(zip(E['人物A'], E['人物B']))
            m, T, _, _ = C.core_metrics(E, nodes, surname, only)
            m.update(fu_shares(T, A, c2f, masked))
            row = pd.DataFrame([{'版本': v, '次序': r, **{x: m[x] for x in MASK_METRICS}}])
            row.to_csv(dpath, mode='a', header=not os.path.exists(dpath), index=False, encoding='utf-8-sig')
            if k == 0 or (k + 1) % 10 == 0 or k + 1 == len(todo):
                per = (time.time() - t0) / (k + 1)
                log(f'  遮蔽: {k + 1}/{len(todo)} 次, 每次约 {per:.0f} 秒, 本组还需约 {per * (len(todo) - k - 1) / 60:.0f} 分钟')
    D = pd.read_csv(dpath, encoding='utf-8-sig') if os.path.exists(dpath) else pd.DataFrame()
    if D.empty:
        log('还没有遮蔽结果。')
        return
    rows = []
    for v, g in D.groupby('版本'):
        if v not in OBS:
            continue
        for m in MASK_METRICS:
            x = g[m].astype(float).dropna().values
            if not len(x):
                continue
            mu, sd = (x.mean(), x.std(ddof=1) if len(x) > 1 else np.nan)
            o1, ov = (OBS['L1'].get(m, np.nan), OBS[v].get(m, np.nan))
            rows.append({'版本': v, '指标': m, '遮蔽次数': len(x), 'L1实际值': o1, '本版完整值(未遮蔽)': ov, '遮蔽均值': round(mu, 4), '遮蔽标准差': round(sd, 4), '遮蔽2.5%': round(np.percentile(x, 2.5), 4), '遮蔽97.5%': round(np.percentile(x, 97.5), 4), 'L1在遮蔽分布中的百分位': round(100 * np.mean(x < o1) + 50 * np.mean(x == o1), 1) if isinstance(o1, (int, float, np.floating, np.integer)) else np.nan, 'L1相对遮蔽均值的z': round((o1 - mu) / sd, 2) if isinstance(o1, (int, float, np.floating, np.integer)) and sd and (sd > 0) else np.nan, '双侧经验p': round((1 + np.sum(np.abs(x - mu) >= abs(o1 - mu))) / (len(x) + 1), 4) if isinstance(o1, (int, float, np.floating, np.integer)) else np.nan})
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(out, MASK_SUMMARY), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 250)
    show = S[S['指标'].isin(['L1范围_有边比例', '强度>=0.5边数', '基尼_强度_有边者', '前20最多姓人数', '该姓强度占比', '应天府强度占比', '苏州府强度占比', '建宁府强度占比', '徽州府强度占比'])]
    log('\n' + show[['版本', '指标', '遮蔽次数', 'L1实际值', '遮蔽均值', '遮蔽2.5%', '遮蔽97.5%', 'L1在遮蔽分布中的百分位', '本版完整值(未遮蔽)']].to_string(index=False))
    log("\n读法: 百分位在 2.5–97.5 之间 = L1 的这个特征用'随机的一小撮人'就能解释; 之外 = L1 有坐标的那批人是被系统性选出来的。")
    log(f'已写出: {os.path.join(out, MASK_SUMMARY)}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--versions', default=','.join(DEFAULT_VERSIONS))
    ap.add_argument('--n', type=int, default=100)
    ap.add_argument('--mode', default='global', help='global(默认) / period / province / province_period; 逗号分隔可多选; all = 四种都做')
    ap.add_argument('--only-too', action='store_true', help='仅姓节点也参与置换(默认不参与), 方式名加"+仅姓"')
    ap.add_argument('--summary', action='store_true')
    ap.add_argument('--no-summary', action='store_true', help='只做置换、不写汇总(run_all_pics 并行跑各版本时用; 最后再统一 --summary)')
    ap.add_argument('--fork', default='基准')
    ap.add_argument('--data-dir')
    ap.add_argument('--mask', action='store_true', help='做遮蔽实验(见文件头第二部分), 不做姓氏置换')
    ap.add_argument('--mask-versions', default=MASK_DEFAULT_VERSIONS, help='遮蔽实验用哪些版本, 逗号分隔')
    args = ap.parse_args()
    B.use_fork(args.fork, args.data_dir)
    if args.mask:
        return run_mask(args, None if args.summary else B.DistanceIndex())
    out = os.path.join(B.DATA_DIR, '实验结果', '姓氏置换', args.fork)
    os.makedirs(out, exist_ok=True)
    versions = list(B.VERSION_FILES) if args.versions == 'all' else [v for v in args.versions.split(',') if v]
    modes = list(MODE_ID) if args.mode == 'all' else ['global', 'period'] if args.mode == 'both' else [m for m in args.mode.split(',') if m]
    bad = [m for m in modes if m not in MODE_ID]
    if bad:
        sys.exit(f"未知方式 {bad}; 可选: {', '.join(MODE_ID)}")
    tag = '+仅姓' if args.only_too else ''
    need_prov = any((m.startswith('province') for m in modes))
    c2f = C.coord_to_fu() if need_prov else None
    f2p = fu_to_prov() if need_prov else None
    if need_prov and (not f2p):
        sys.exit("按布政司置换需要 全项目_坐标_府_CHGIS1580.csv 里的'布政司'列(用新版文件)")
    D = read_all(out, DETAIL)
    done = set(zip(D['版本'], D['方式'], D['次序'])) if len(D) else set()
    DS = read_all(out, BY_S)
    done_s = set(zip(DS['版本'], DS['方式'], DS['次序'])) if len(DS) else set()
    DF = read_all(out, BY_F)
    done_f = set(zip(DF['版本'], DF['方式'], DF['次序'])) if len(DF) else set()
    OBS_S, NPERM = ({}, {})
    OBS_F, FU_INFO = ({}, {})
    c2f_all = c2f if c2f is not None else C.coord_to_fu()
    f2p_all = f2p if f2p is not None else fu_to_prov()
    nodes = set(C.person_attrs('L1'))
    OBS = {}
    idx = None if args.summary else B.DistanceIndex()
    for vi, v in enumerate(versions):
        E_real = C.load_edges(v)
        if E_real is None:
            log(f'[跳过] {v}: 没有边表, 先运行 04')
            continue
        surname, only, perm_set, strata = prepare(v, args.only_too, c2f, f2p)
        only_set = {p for p, x in only.items() if x} if args.only_too else None
        OBS[v], T0, e0, _ = C.core_metrics(E_real, nodes, surname, only)
        cnt = Counter((surname[p] for p in perm_set))
        keep = sorted((k for k, n in cnt.items() if n >= MIN_PERSONS))
        NPERM[v] = cnt
        OBS_S[v] = per_surname(T0, e0, surname, sorted(set(surname.values())))
        A_v = C.person_attrs(v)
        fu = {p: C.fu_of(A_v[p], c2f_all) for p in surname if p in A_v}
        OBS_F[v] = per_fu(e0, surname, fu)
        info = defaultdict(lambda: [0, set()])
        for p in perm_set:
            f_ = fu.get(p)
            if f_ and f_ not in ('无坐标', '未归府'):
                info[f_][0] += 1
                info[f_][1].add(surname[p])
        FU_INFO[v] = {k: (n, len(ss)) for k, (n, ss) in info.items()}
        if args.summary:
            continue
        log(f"\n{v}: 可置换的刻者 {len(perm_set)} 人(有坐标、非待核{('; 含仅姓节点' if args.only_too else '、非仅姓')}); 实际 L1范围边数 {OBS[v]['L1范围_边数']}, 前20最多姓 {OBS[v]['前20最多的姓']} {OBS[v]['前20最多姓人数']} 人")
        for mode0 in modes:
            mode = mode0 + tag
            pv = v if mode0 == 'global' else f'{v}__{mode0}'
            dpath, spath, fpath = (part_path(out, pv, DETAIL), part_path(out, pv, BY_S), part_path(out, pv, BY_F))
            mi = MODE_ID[mode0] + (10 if args.only_too else 0)
            todo = [r for r in range(args.n) if (v, mode, r) not in done or (v, mode, r) not in done_s or (v, mode, r) not in done_f]
            if not todo:
                log(f'  {mode}: 已有 {args.n} 次, 跳过')
                continue
            t0 = time.time()
            for k, r in enumerate(todo):
                rng = np.random.default_rng([SEED, vi, mi, r])
                s = permute(surname, perm_set, strata, mode0, rng)
                E = quiet_build(v, idx, s, only_set)
                E['key'] = list(zip(E['人物A'], E['人物B']))
                m, T, e, _ = C.core_metrics(E, nodes, s, only)
                if (v, mode, r) not in done:
                    row = pd.DataFrame([{'版本': v, '方式': mode, '次序': r, **{x: m[x] for x in METRICS}}])
                    row.to_csv(dpath, mode='a', header=not os.path.exists(dpath), index=False, encoding='utf-8-sig')
                if (v, mode, r) not in done_s:
                    ps = per_surname(T, e, s, keep)
                    rows_s = pd.DataFrame([{'版本': v, '方式': mode, '次序': r, '姓': k, '强度之和': a, '强度>=0.5同姓边': b} for k, (a, b) in ps.items()])
                    rows_s.to_csv(spath, mode='a', header=not os.path.exists(spath), index=False, encoding='utf-8-sig')
                if (v, mode, r) not in done_f:
                    pf = per_fu(e, s, fu)
                    rows_f = pd.DataFrame([{'版本': v, '方式': mode, '次序': r, '府': k, '府内同姓强度': pf.get(k, 0.0)} for k in FU_INFO[v]])
                    rows_f.to_csv(fpath, mode='a', header=not os.path.exists(fpath), index=False, encoding='utf-8-sig')
                if k == 0 or (k + 1) % 10 == 0 or k + 1 == len(todo):
                    per = (time.time() - t0) / (k + 1)
                    log(f'  {mode}: {k + 1}/{len(todo)} 次, 每次约 {per:.0f} 秒, 本组还需约 {per * (len(todo) - k - 1) / 60:.0f} 分钟')
    if args.no_summary:
        log(f"\n{','.join(versions)}: 置换已完成(汇总稍后统一写)")
        return
    D = read_all(out, DETAIL)
    if D.empty:
        log('还没有置换结果。')
        return
    D = D[D['版本'].isin(OBS)]
    S = summarize(D, OBS)
    S.to_csv(os.path.join(out, SUMMARY), index=False, encoding='utf-8-sig')
    with open(os.path.join(out, '模型版本.txt'), 'w', encoding='utf-8') as fh:
        fh.write(getattr(B, 'MODEL_TAG', ''))
    pd.set_option('display.width', 250)
    show = S[S['指标'].isin(['基尼_强度_有边者', '前20最多姓人数', '该姓强度占比', '前2姓强度占比', '强度>=0.5边数'])]
    log('\n' + show[['版本', '方式', '指标', '置换次数', '实际值', '置换均值', '置换2.5%', '置换97.5%', 'z', '实际值所在百分位']].to_string(index=False))
    log(f'\n已写出: {os.path.join(out, SUMMARY)}')
    DS = read_all(out, BY_S)
    if DS.empty or not OBS_S:
        return
    rows = []
    for (v, mode, k), g in DS[DS['版本'].isin(OBS_S)].groupby(['版本', '方式', '姓']):
        if k not in OBS_S[v]:
            continue
        o_s, o_n = OBS_S[v][k]
        x, y = (g['强度之和'].values, g['强度>=0.5同姓边'].values)
        sd = x.std(ddof=1) if len(x) > 1 else np.nan
        z = (o_s - x.mean()) / sd if sd and sd > 0 else np.nan
        rows.append({'版本': v, '方式': mode, '姓': k, '可置换人数': NPERM[v].get(k, np.nan), '置换次数': len(g), '实际强度之和': o_s, '置换均值': round(x.mean(), 2), '置换2.5%': round(np.percentile(x, 2.5), 2), '置换97.5%': round(np.percentile(x, 97.5), 2), '实际/置换均值': round(o_s / x.mean(), 2) if x.mean() > 0 else np.nan, '实际值所在百分位': round(100 * np.mean(x < o_s) + 50 * np.mean(x == o_s), 1), 'z': round(z, 2) if z == z else np.nan, '单侧经验p': round((1 + np.sum(x >= o_s)) / (len(x) + 1), 4), '实际强边': o_n, '置换强边均值': round(y.mean(), 2)})
    SS = pd.DataFrame(rows).sort_values(['版本', '方式', '实际强度之和'], ascending=[True, True, False])
    from math import erfc, sqrt
    SS['单侧p(正态近似)'] = SS['z'].map(lambda z: 0.5 * erfc(z / sqrt(2)) if z == z else np.nan)
    bh(SS, '单侧经验p', 'FDR_q')
    bh(SS, '单侧p(正态近似)', 'FDR_q(正态近似)')
    SS['比随机更聚(FDR<0.05)'] = np.where(SS['FDR_q'] < 0.05, '是', '')
    SS.to_csv(os.path.join(out, BY_S_SUM), index=False, encoding='utf-8-sig')
    for (v, mode), g in SS.groupby(['版本', '方式'], sort=False):
        log(f'\n按姓({v}, {mode}; 实际强度之和最大的 10 个姓; 百分位 > 97.5 = 比随机更聚, < 2.5 = 比随机更散):')
        log(g.head(10)[['姓', '可置换人数', '实际强度之和', '置换均值', '置换2.5%', '置换97.5%', '实际值所在百分位', '实际强边', '置换强边均值']].to_string(index=False))
        hi, lo = (int((g['实际值所在百分位'] > 97.5).sum()), int((g['实际值所在百分位'] < 2.5).sum()))
        log(f"  全部 {len(g)} 个姓中: 比随机更聚 {hi} 个(经 FDR 校正后 {int((g['比随机更聚(FDR<0.05)'] == '是').sum())} 个), 比随机更散 {lo} 个")
    log(f'\n已写出: {os.path.join(out, BY_S_SUM)}')
    DF = read_all(out, BY_F)
    if DF.empty or not OBS_F:
        return
    rows = []
    for (v, mode, k), g in DF[DF['版本'].isin(OBS_F)].groupby(['版本', '方式', '府']):
        o = OBS_F[v].get(k, 0.0)
        x = g['府内同姓强度'].values
        sd = x.std(ddof=1) if len(x) > 1 else np.nan
        z = (o - x.mean()) / sd if sd and sd > 0 else np.nan
        n, ns = FU_INFO[v].get(k, (np.nan, np.nan))
        rows.append({'版本': v, '方式': mode, '府': k, '布政司': f2p_all.get(k, ''), '可置换人数': n, '不同姓数': ns, '置换次数': len(g), '实际府内同姓强度': round(o, 3), '置换均值': round(x.mean(), 3), '置换2.5%': round(np.percentile(x, 2.5), 3), '置换97.5%': round(np.percentile(x, 97.5), 3), '实际/置换均值': round(o / x.mean(), 2) if x.mean() > 0 else np.nan, 'z': round(z, 2) if z == z else np.nan, '单侧经验p': round((1 + np.sum(x >= o)) / (len(x) + 1), 4)})
    SF = pd.DataFrame(rows).sort_values(['版本', '方式', '可置换人数'], ascending=[True, True, False])
    from math import erfc, sqrt
    SF['单侧p(正态近似)'] = SF['z'].map(lambda z: 0.5 * erfc(z / sqrt(2)) if z == z else np.nan)
    bh(SF, '单侧经验p', 'FDR_q')
    bh(SF, '单侧p(正态近似)', 'FDR_q(正态近似)')
    SF['比随机更聚(FDR<0.05)'] = np.where(SF['FDR_q'] < 0.05, '是', '')
    SF.to_csv(os.path.join(out, BY_F_SUM), index=False, encoding='utf-8-sig')
    log(f'已写出: {os.path.join(out, BY_F_SUM)}')
if __name__ == '__main__':
    main()


# ===== 09d_fig_surnames.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import textwrap
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
MODE = 'global'
INCLUDE_CBDB = False
MAX_ITEMS = None
RATIO_CLIP = (0.25, 16)
VIEW = dict(elev=24, azim=-152)
Z_RATIO = 0.3
BAR = 0.74
GROUP_COL = {'L1': '#b4b4b4', 'L2a': '#7cc3c8', 'L2b': '#6b9fd6', 'L2c': '#a3a9dc', 'L3': '#355d94'}
SHADES = [0.0, 0.45, 0.62, 0.76]
FS_MAX, FS_MIN = (4.3, 2.6)
SURNAME_FIX = {'單': 'Shàn', '单': 'Shàn', '解': 'Xiè', '曾': 'Zēng', '仇': 'Qiú', '區': 'Ōu', '查': 'Zhā', '樂': 'Yuè', '繆': 'Miào', '覃': 'Qín', '尉': 'Yù', '蓋': 'Gě', '召': 'Shào', '種': 'Chóng', '翟': 'Zhái', '紀': 'Jǐ', '沈': 'Shěn', '石': 'Shí', '長': 'Cháng', '費': 'Fèi', '朴': 'Piáo', '區': 'Ōu'}

def py_tone(s):
    if s in SURNAME_FIX:
        return SURNAME_FIX[s]
    try:
        from pypinyin import pinyin, Style
        return ''.join((SURNAME_FIX.get(c) or pinyin(c, style=Style.TONE, heteronym=False)[0][0] for c in s)).capitalize()
    except Exception:
        return s

def rows_spec():
    out = []
    for g, vs, labs in G.GROUPS:
        keep = [(v, l) for v, l in zip(vs, labs) if INCLUDE_CBDB or 'CBDB' not in v]
        for i, (v, l) in enumerate(keep):
            base = np.array(to_rgb(GROUP_COL[g]))
            k = SHADES[min(i, len(SHADES) - 1)]
            out.append((v, 'L1' if l == 'L1' else f'{g} {l}', tuple(base + (1 - base) * k)))
    return out

def order_items(Tab):
    l1 = Tab['L1'] if 'L1' in Tab else pd.Series(np.nan, index=Tab.index)
    l3 = Tab['L3_F'] if 'L3_F' in Tab else Tab.max(axis=1)
    a = l1.dropna().sort_values(ascending=False).index.tolist()
    b = [k for k in l3.sort_values(ascending=False).index if k not in set(a)]
    out = a + b
    return out if MAX_ITEMS is None else out[:MAX_ITEMS]

def panel(ax, M, rows, labels, ratio, title, zlabel):
    nv, ni = M.shape
    n_box = MAX_ITEMS or ni
    xs, ys, zs, hz, cols = ([], [], [], [], [])
    for j, (_, _, c) in enumerate(rows):
        for i in range(ni):
            v = M[j, i]
            if not np.isfinite(v):
                continue
            if ratio:
                h = np.log2(np.clip(v, *RATIO_CLIP))
                z0, hh = (0.0, h) if h >= 0 else (h, -h)
            else:
                z0, hh = (0.0, v)
            (xs.append(j), ys.append(i), zs.append(z0), hz.append(max(hh, 1e-06)), cols.append(c))
    if xs:
        pc = ax.bar3d(np.array(xs) - BAR / 2, np.array(ys) - BAR / 2, zs, BAR, BAR, hz, color=cols, shade=True, edgecolor=(0, 0, 0, 0.2), linewidth=0.12)
        pc.set_clip_on(False)
    ax.set_box_aspect((nv, n_box, n_box * Z_RATIO), zoom=1.9)
    ax.view_init(**VIEW)
    ax.set_xlim(-0.6, nv - 0.4)
    ax.set_ylim(-0.6, n_box - 0.4)
    if ratio:
        lo, hi = (np.log2(RATIO_CLIP[0]), np.log2(RATIO_CLIP[1]))
        ax.set_zlim(lo, hi)
        t = list(range(int(lo), int(hi) + 1))
        ax.set_zticks(t)
        ax.set_zticklabels([f'×{2 ** k:g}' for k in t])
    else:
        top = np.nanmax(M) if np.isfinite(M).any() else 1
        ax.set_zlim(0, top * 1.05)
    ax.tick_params(axis='z', labelsize=5.0, pad=-1)
    ax.set_xticks(range(nv))
    ax.set_yticks(range(ni))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.tick_params(axis='x', length=0)
    ax.tick_params(axis='y', length=0)
    for i, lab in enumerate(labels):
        fs = FS_MAX - (FS_MAX - FS_MIN) * (i / max(ni - 1, 1)) ** 0.6
        ax.text(-1.0, i, 0, lab, zdir=(-1, 0, 0), fontsize=fs, ha='left', va='center', color='#333333', zorder=20)
    for a in (ax.xaxis, ax.yaxis, ax.zaxis):
        a.pane.set_facecolor((1, 1, 1, 0))
        a.pane.set_edgecolor('#c8c8c8')
        a._axinfo['grid'].update(color='#e6e6e6', linewidth=0.3)

def note(ax, text):
    ax.set_axis_off()
    ax.text2D(0.5, 0.5, text, ha='center', va='center', fontsize=7, color='#777777', transform=ax.transAxes)
CELL_H = 0.075
GROUP_GAP = 0.35
TICK_EVERY = 25
RAMP = ['#f7eea3', '#a9d7c8', '#56B4E9', '#3a78b7', '#3d4a9a', '#4b2a73', '#8e2a83', '#d6337f']
BR_N = {'a': [1, 2, 3, 5, 8, 12, 20, 35, 60, 100, 200], 'c': [1, 2, 3, 5, 8, 12, 18, 25, 35, 50, 70]}
BR_R = [0, 0.5, 0.8, 1.25, 1.6, 2, 3, 4, 6, 8, 12, 16]
C_NA = '#dcdcdc'

def count_all_surnames(vers):
    try:
        B = importlib.import_module('04_build_edges')
    except Exception as e:
        print(f'  [提示] 导入 04 失败({e}), (a) 只画 08 结果里的姓(有坐标 >= 3 人)')
        return None
    from collections import Counter
    out = {}
    for v in vers:
        fp = os.path.join(B.DATA_DIR, B.VERSION_FILES[v])
        if not os.path.exists(fp):
            continue
        R, _ = B.load_version(fp)
        ps = sorted(R['person'].unique())
        sn, _ = B.build_surname_index(ps)
        out[v] = Counter((sn[p] for p in sn if not B.surname_only(p, sn)))
    return pd.DataFrame(out).fillna(0) if out else None

def order_all(Tab):
    T = Tab.fillna(0)
    l1 = T['L1'] if 'L1' in T else 0 * T.iloc[:, 0]
    l3 = T['L3_F'] if 'L3_F' in T else T.max(axis=1)
    k = pd.DataFrame({'a': l1, 'b': l3, 'c': T.sum(axis=1)})
    return k.sort_values(['a', 'b', 'c'], ascending=False).index.tolist()

def row_y(rows):
    ys, y, prev = ([], 0.0, None)
    for v, _, _ in rows:
        g = v.split('_')[0]
        if prev is not None and g != prev:
            y += GROUP_GAP
        ys.append(y)
        y += 1
        prev = g
    return (ys, y)

def class_spec(key, ratio):
    br = BR_R if ratio else BR_N[key]
    cm = LinearSegmentedColormap.from_list('ramp', RAMP)
    cols = [cm(i / (len(br) - 1)) for i in range(len(br))]
    if ratio:
        labs = ['< ×0.5'] + [f'×{a:g}–{b:g}' + (' (≈ ×1)' if a == 0.8 else '') for a, b in zip(br[1:-1], br[2:])] + [f'≥ ×{br[-1]:g}']
        cols = cols[:len(labs)]
    else:
        labs = [f'{a}' if b - a == 1 else f'{a}–{b - 1}' for a, b in zip(br[:-1], br[1:])] + [f'≥{br[-1]}']
    return (br, cols, labs)

def heat(ax, M, rows, ratio, ticks, key):
    from matplotlib.colors import ListedColormap, BoundaryNorm
    ys, H = row_y(rows)
    ni = M.shape[1]
    br, cols, labs = class_spec(key, ratio)
    if ratio:
        K = np.where(np.isfinite(M), np.clip(np.digitize(M, br[1:]), 0, len(labs) - 1), np.nan)
    else:
        K = np.where(M >= br[0], np.digitize(M, br) - 1, np.nan)
    cm = ListedColormap(cols)
    norm = BoundaryNorm(np.arange(len(cols) + 1) - 0.5, len(cols))
    ax.set_facecolor('white')
    xe = np.arange(ni + 1)
    for j, y in enumerate(ys):
        if True:
            na = ~np.isfinite(K[j])
            ax.pcolormesh(xe, [y, y + 1], np.where(na, 0, np.nan)[None, :], cmap=ListedColormap([C_NA]), vmin=-0.5, vmax=0.5, edgecolors='white', linewidth=0.08)
        ax.pcolormesh(xe, [y, y + 1], K[j][None, :], cmap=cm, norm=norm, edgecolors='white', linewidth=0.08)
    ax.set_xlim(0, ni)
    ax.set_ylim(H, 0)
    ax.set_yticks([y + 0.5 for y in ys])
    ax.set_yticklabels([l for _, l, _ in rows], fontsize=4.6)
    for t, (v, _, _) in zip(ax.get_yticklabels(), rows):
        t.set_color(G.COL[v.split('_')[0]])
    ax.tick_params(axis='y', length=0, pad=1.5)
    if ticks:
        tk = [1] + list(range(TICK_EVERY, ni + 1, TICK_EVERY))
        ax.set_xticks([t - 0.5 for t in tk])
        ax.set_xticklabels([str(t) for t in tk], fontsize=4.3, color='#555555')
        ax.tick_params(axis='x', length=1.5, width=0.3, pad=1, color='#888888')
    else:
        ax.set_xticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    return (cm, norm, labs)

def ranked_text(labels, width):
    toks = []
    for i, l in enumerate(labels, 1):
        toks.append((f'[{i}] ' if i == 1 or i % TICK_EVERY == 0 else '') + l)
    return textwrap.fill(', '.join(toks), width=width, break_long_words=False)

def load(D, vers, rows):
    base = os.path.join(D, '实验结果', '姓氏置换', '基准')
    fs, ff = (os.path.join(base, '置换汇总_按姓.csv'), os.path.join(base, '置换汇总_按府.csv'))
    panels = {}
    if os.path.exists(fs):
        A = pd.read_csv(fs, encoding='utf-8-sig')
        A = A[A['方式'] == MODE]
        N = A.pivot_table(index='姓', columns='版本', values='可置换人数', aggfunc='first')
        R = A.pivot_table(index='姓', columns='版本', values='实际/置换均值', aggfunc='first')
        NA = count_all_surnames(vers)
        if NA is not None:
            N = NA
        cjk = [k for k in N.index if isinstance(k, str) and all(('一' <= c <= '鿿' for c in k))]
        if len(cjk) < len(N):
            print(f"  [提示] 去掉 {len(N) - len(cjk)} 个不是汉字的'姓'(如 □、标点): {[k for k in N.index if k not in set(cjk)]}")
        N = N.loc[cjk]
        xs = order_all(N.reindex(columns=vers))
        lab = [py_tone(s) for s in xs]
        panels['a'] = (N.reindex(index=xs, columns=vers).fillna(0).T.values.astype(float), lab, xs)
        panels['b'] = (R.reindex(index=xs, columns=vers).T.values.astype(float), lab, xs)
    else:
        print(f'  [提示] 没有 {fs}; 先运行 python 08_experiments.py --versions all')
    if os.path.exists(ff):
        F = pd.read_csv(ff, encoding='utf-8-sig')
        F = F[F['方式'] == MODE]
        NS = F.pivot_table(index='府', columns='版本', values='不同姓数', aggfunc='first')
        RF = F.pivot_table(index='府', columns='版本', values='实际/置换均值', aggfunc='first')
        xf = order_all(NS.reindex(columns=vers))
        labf = [G.en(f) or f for f in xf]
        panels['c'] = (NS.reindex(index=xf, columns=vers).fillna(0).T.values.astype(float), labf, xf)
        panels['d'] = (RF.reindex(index=xf, columns=vers).T.values.astype(float), labf, xf)
    else:
        print(f'  [提示] 没有 {ff}(08 新版跑完才有), c、d 两联先空着')
    return panels

def draw_heat(panels, rows, stem):
    W, LM, RM = (7.4, 0.42, 0.78)
    _, H = row_y(rows)
    hh = H * CELL_H
    TITLE, GAP_AB, TICKS, LIST_LH, BLOCK_GAP, TOP = (0.16, 0.03, 0.13, 0.095, 0.12, 0.08)
    fsl = 4.5
    width_chars = int((W - 0.3) * 72 / (fsl * 0.54))
    lists = {}
    for k in ('a', 'c'):
        if k in panels:
            lists[k] = ranked_text(panels[k][1], width_chars)
    nlines = {k: t.count('\n') + 1 for k, t in lists.items()}
    blk = lambda k: 2 * (TITLE + hh) + GAP_AB + TICKS + 0.12 + nlines.get(k, 1) * LIST_LH
    Htot = TOP + blk('a') + BLOCK_GAP + blk('c') + 0.13
    fig = plt.figure(figsize=(W, Htot))
    fx = lambda x: x / W
    fy = lambda y: 1 - y / Htot
    spec = [('a', 'b', '(a) Printers per surname', '(b) Same-surname ties: observed ÷ random', 'surnames'), ('c', 'd', '(c) Different surnames per prefecture', '(d) Same-surname ties within prefecture: observed ÷ random', 'prefectures')]
    y = TOP
    for k1, k2, t1, t2, what in spec:
        n = panels[k1][0].shape[1] if k1 in panels else 0
        for k, t, ratio, ticks in ((k1, t1, False, False), (k2, t2, True, True)):
            extra = f'  ·  all {n} {what}, ordered by L1 (highest left), then L3 F; grey = none in that version' if not ratio else '  ·  same order as above; grey = not tested (surname has < 3 located printers in that version)' if k == 'b' else '  ·  same order as above; grey = not tested (no located printer)'
            fig.text(fx(0.08), fy(y + 0.02), t, fontsize=7.2, va='top')
            if k in panels:
                fig.text(fx(0.08) + len(t) * 0.0074, fy(y + 0.035), extra, fontsize=5.2, va='top', color='#666666')
            y += TITLE
            ax = fig.add_axes([fx(LM), fy(y + hh), fx(W - LM - RM), hh / Htot])
            if k in panels:
                cm, norm, labs = heat(ax, panels[k][0], rows, ratio, ticks, k1)
                cax = fig.add_axes([fx(W - RM + 0.1), fy(y + hh), fx(0.07), hh / Htot])
                cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), cax=cax)
                cb.outline.set_linewidth(0.3)
                cb.set_ticks(range(len(labs)))
                cb.set_ticklabels(labs)
                cb.minorticks_off()
                cax.tick_params(labelsize=3.9, width=0.3, length=1.2, pad=1)
            else:
                ax.set_axis_off()
                ax.text(0.5, 0.5, 'no 08 result yet: run  python 08_experiments.py --versions all', ha='center', va='center', fontsize=6, color='#777777', transform=ax.transAxes)
            y += hh + (GAP_AB if not ratio else 0)
        y += TICKS
        if k1 in lists:
            hdr = f'Ranked {what} (left to right, numbers as on the axis): '
            fig.text(fx(0.12), fy(y), hdr, fontsize=5.0, va='top', color='#333333', fontweight='bold')
            fig.text(fx(0.12), fy(y + 0.1), lists[k1], fontsize=fsl, va='top', color='#444444', linespacing=1.25)
            y += 0.12 + nlines[k1] * LIST_LH
        y += BLOCK_GAP if k1 == 'a' else 0
    fig.text(fx(0.08), fy(Htot - 0.03), 'F = fill blank information;  R = replace information.  Observed ÷ random: same-surname tie strength vs 100 surname shuffles among located printers (×1 = as expected from group size).', fontsize=5.0, color='#555555', va='bottom')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--style', choices=['heat', '3d'], default='heat')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    rows = rows_spec()
    vers = [v for v, _, _ in rows]
    panels = load(D, vers, rows)
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    out = [{'联': k, '序号': i + 1, '版本': v, '项目': raw[i], '标签': lab[i], '值': M[j, i]} for k, (M, lab, raw) in panels.items() for j, v in enumerate(vers) for i in range(M.shape[1])]
    if out:
        pd.DataFrame(out).to_csv(os.path.join(od, '图5_姓氏_数据.csv'), index=False, encoding='utf-8-sig')
    for k, w in (('a', '姓'), ('c', '府')):
        if k in panels:
            M = panels[k][0]
            print(f'  ({k}) 共 {M.shape[1]} 个{w}; 其中 L1 有的 {int((M[0] > 0).sum())} 个')
    if 'b' in panels:
        print(f"  (b) 做过置换检验的姓(任一版本): {int(np.isfinite(panels['b'][0]).any(axis=0).sum())} 个")
    if args.style == '3d':
        stem = os.path.join(od, '图5_姓氏_3D')
        draw_3d(panels, rows, stem)
    else:
        stem = os.path.join(od, '图5_姓氏')
        draw_heat(panels, rows, stem)
    print(f'已写出: {stem}.png / .pdf')

def draw_3d(panels, rows, stem):
    global MAX_ITEMS
    MAX_ITEMS = 80
    panels = {k: (M[:, :80], lab[:80], raw[:80]) for k, (M, lab, raw) in panels.items()}
    spec = [('a', '(a) Printers per surname', 'Printers', False), ('b', '(b) Same-surname ties: observed ÷ random', 'Observed ÷ random', True), ('c', '(c) Different surnames per prefecture', 'Surnames', False), ('d', '(d) Same-surname ties within prefecture: observed ÷ random', 'Observed ÷ random', True)]
    fig = plt.figure(figsize=(7.6, 10.0))
    for i, (k, title, zl, ratio) in enumerate(spec):
        ax = fig.add_axes([-0.02, 0.765 - i * 0.235, 1.1, 0.215], projection='3d', computed_zorder=False)
        fig.text(0.02, 0.765 - i * 0.235 + 0.232, title, fontsize=8, va='top')
        if k in panels:
            panel(ax, panels[k][0], rows, panels[k][1], ratio, title, zl)
        else:
            note(ax, 'needs 08 results (08_experiments.py --versions all)')
    legend = [Patch(facecolor=c, edgecolor='#555555', linewidth=0.3, label=l) for _, l, c in rows]
    fig.legend(handles=legend, loc='lower center', ncol=min(len(rows), 9), fontsize=5.8, frameon=False, handlelength=1.2, columnspacing=0.9, bbox_to_anchor=(0.5, 0.0))
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
if __name__ == '__main__':
    main()


# ===== model_variants.py =====
import math
import os
import numpy as np
import pandas as pd
VARIANTS = {'变异_无同乡加成': {'const': {'P_FELLOW_EXTRA': 0.0}}, '变异_同乡加倍': {'const': {'P_FELLOW_EXTRA': 0.5}}, '变异_无同城层': {'const': {'P_SAME_CITY': 0.0, 'P_FELLOW_EXTRA': 0.0}}, '变异_地理衰减减半': {'tau': 0.5}, '变异_地理衰减加倍': {'tau': 2.0}, '变异_按耗时衰减': {'decay': 'hours'}, '变异_陆程30km': {'land_km': 30.0}, '变异_直线距离': {'distance': 'straight'}, '变异_府级地点': {'snap': 'prefecture'}, '变异_无同伴之伴': {'off': ['同伴之伴']}, '变异_无同时代著者': {'off': ['同时代著者']}, '变异_无同书异版': {'off': ['同书异版']}, '变异_无共用刊工': {'off': ['共用刊工']}, '变异_无新四层': {'off': ['同伴之伴', '同时代著者', '同书异版', '共用刊工']}}
LABEL_EN = {'变异_无同乡加成': 'No fellow-native boost', '变异_同乡加倍': 'Fellow-native boost doubled', '变异_无同城层': 'No same-city layer', '变异_地理衰减减半': 'Distance decay halved', '变异_地理衰减加倍': 'Distance decay doubled', '变异_按耗时衰减': 'Decay by model hours', '变异_陆程30km': 'Land stage 30 km a day', '变异_直线距离': 'Straight-line distance', '变异_府级地点': 'Places at prefecture level', '变异_无同伴之伴': 'No shared-partner layer', '变异_无同时代著者': 'No same-author layer', '变异_无同书异版': 'No rival-edition layer', '变异_无共用刊工': 'No shared-cutter layer', '变异_无新四层': 'None of the four weaker layers'}
GROUP_EN = {'变异_无同乡加成': 'Same-city layer', '变异_同乡加倍': 'Same-city layer', '变异_无同城层': 'Same-city layer', '变异_地理衰减减半': 'Distance decay', '变异_地理衰减加倍': 'Distance decay', '变异_按耗时衰减': 'Measuring distance', '变异_陆程30km': 'Measuring distance', '变异_直线距离': 'Measuring distance', '变异_府级地点': 'Spatial resolution', '变异_无同伴之伴': 'Four weaker layers', '变异_无同时代著者': 'Four weaker layers', '变异_无同书异版': 'Four weaker layers', '变异_无共用刊工': 'Four weaker layers', '变异_无新四层': 'Four weaker layers'}
_TAUS = ('TAU_SHOP', 'TAU_SURNAME_JG', 'TAU_SURNAME_KKD')
_DEFAULTS = {}
_COUNT_FILES = ('CITY_COUNT_FILE', 'FELLOW_COUNT_FILE')
_SNAP = None

def is_variant(fork):
    return fork in VARIANTS

def apply(B, fork, data_dir):
    global _SNAP
    for k in _TAUS + _COUNT_FILES:
        _DEFAULTS.setdefault(k, getattr(B, k))
        setattr(B, k, _DEFAULTS[k])
    _SNAP = None
    try:
        import new_layers as NL
        for c in NL.ENABLED:
            NL.ENABLED[c] = True
    except ImportError:
        NL = None
    if NL is not None:
        NL.TAU_NEW = _DEFAULTS.setdefault('NL.TAU_NEW', NL.TAU_NEW)
    spec = VARIANTS.get(fork)
    if not spec:
        return
    if NL is not None:
        for c in spec.get('off', []):
            NL.ENABLED[c] = False
    for k, v in spec.get('const', {}).items():
        setattr(B, k, v)
    if 'tau' in spec:
        for k in _TAUS:
            setattr(B, k, _DEFAULTS[k] * spec['tau'])
        if NL is not None:
            NL.TAU_NEW = _DEFAULTS['NL.TAU_NEW'] * spec['tau']
    if spec.get('snap') == 'prefecture':
        _SNAP = prefecture_snap(data_dir)
        for k in _COUNT_FILES:
            setattr(B, k, _DEFAULTS[k].replace('.csv', '_府级地点.csv'))

def map_point(pt):
    if _SNAP is None or pt is None:
        return pt
    return _SNAP.get((round(pt[0], 6), round(pt[1], 6)), pt)

def wrap_index(fork, idx):
    v = VARIANTS.get(fork, {})
    if v.get('decay') == 'hours':
        idx = HoursView(idx)
    elif v.get('land_km'):
        idx = LandStageView(idx, v['land_km'])
    if v.get('distance') == 'straight':
        return StraightLineIndex(idx)
    return idx

class LandStageView:

    def __init__(self, idx, land_km):
        import trip_days as TD
        self.base = idx
        self.coord_to_seq = idx.coord_to_seq
        self.hours_dict = getattr(idx, 'hours_dict', idx.dist_dict)
        parts = getattr(idx, 'split_parts', None)
        if parts is None:
            raise RuntimeError('陆程变异需要按行程日衰减的距离索引(03b 拆分表)')
        self.dist_dict, n = TD.eq_dict(self.hours_dict, parts, day_km_land=land_km)
        self.basis = 'days'
        print(f'陆程变异: 一日陆程 {land_km:g} km(基准 {TD.DAY_KM_LAND:g} km); {n} 对取拆分表重算', flush=True)

    def seq_of_coord(self, lon, lat):
        return self.base.seq_of_coord(lon, lat)

    def _get_by_seq(self, a, b):
        if a is None or b is None:
            return None
        if a == b:
            return 0.0
        return self.dist_dict.get((a, b) if a < b else (b, a))

    def get_by_coord(self, lon_a, lat_a, lon_b, lat_b):
        return self._get_by_seq(self.seq_of_coord(lon_a, lat_a), self.seq_of_coord(lon_b, lat_b))

    def get_hours_by_coord(self, lon_a, lat_a, lon_b, lat_b):
        return self.base.get_hours_by_coord(lon_a, lat_a, lon_b, lat_b)

class HoursView:

    def __init__(self, idx):
        self.base = idx
        self.coord_to_seq = idx.coord_to_seq
        self.dist_dict = getattr(idx, 'hours_dict', idx.dist_dict)
        self.hours_dict = self.dist_dict
        self.basis = 'hours'
        print('按耗时衰减变异: 衰减用模型耗时(小时), 不折行程日', flush=True)

    def seq_of_coord(self, lon, lat):
        return self.base.seq_of_coord(lon, lat)

    def _get_by_seq(self, a, b):
        if a is None or b is None:
            return None
        if a == b:
            return 0.0
        return self.dist_dict.get((a, b) if a < b else (b, a))

    def get_by_coord(self, lon_a, lat_a, lon_b, lat_b):
        return self._get_by_seq(self.seq_of_coord(lon_a, lat_a), self.seq_of_coord(lon_b, lat_b))
    get_hours_by_coord = get_by_coord

def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))

class StraightLineIndex:

    def __init__(self, idx):
        self.base = idx
        self.coord_to_seq = idx.coord_to_seq
        self.seq_xy = {s: c for c, s in idx.coord_to_seq.items()}
        keys = np.array(list(idx.dist_dict.keys()))
        hrs = np.array(list(idx.dist_dict.values()), dtype=float)
        a = np.array([self.seq_xy.get(k, (np.nan, np.nan)) for k in keys[:, 0]])
        b = np.array([self.seq_xy.get(k, (np.nan, np.nan)) for k in keys[:, 1]])
        km = haversine_km(a[:, 0], a[:, 1], b[:, 0], b[:, 1])
        ok = np.isfinite(km) & np.isfinite(hrs) & (hrs > 0)
        self.speed = float(np.median(km[ok]) / np.median(hrs[ok]))
        self.rank_corr = float(pd.Series(km[ok]).corr(pd.Series(hrs[ok]), method='spearman'))
        print(f'直线距离变异: 常速 {self.speed:.2f} km/h(中位数对齐); 直线距离与耗时的秩相关 {self.rank_corr:.3f}', flush=True)

    def seq_of_coord(self, lon, lat):
        return self.base.seq_of_coord(lon, lat)

    def get_by_coord(self, lon_a, lat_a, lon_b, lat_b):
        a, b = (self.seq_of_coord(lon_a, lat_a), self.seq_of_coord(lon_b, lat_b))
        if a is None or b is None:
            return None
        if a == b:
            return 0.0
        if self.base._get_by_seq(a, b) is None:
            return None
        (x1, y1), (x2, y2) = (self.seq_xy[a], self.seq_xy[b])
        return float(haversine_km(x1, y1, x2, y2)) / self.speed

def prefecture_reps(data_dir):
    pf = pd.read_csv(os.path.join(data_dir, '全项目_坐标_府_CHGIS1580.csv'), encoding='utf-8-sig')
    pf['pt'] = [(round(a, 6), round(b, 6)) for a, b in zip(pf['经度'], pf['纬度'])]
    locs = pd.read_csv(os.path.join(data_dir, '全项目_坐标点唯一表.csv'))
    in_matrix = {(round(a, 6), round(b, 6)) for a, b in zip(locs['经度'], locs['纬度'])}
    cnt = {}
    cf = os.path.join(data_dir, '全项目_地点人数.csv')
    if os.path.exists(cf):
        t = pd.read_csv(cf, encoding='utf-8-sig')
        cnt = {(round(a, 6), round(b, 6)): int(n) for a, b, n in zip(t['经度'], t['纬度'], t['人数'])}
    reps = {}
    for fu, g in pf[pf['府_1580'].notna() & (pf['府_1580'].astype(str).str.strip() != '')].groupby('府_1580'):
        pts = [p for p in dict.fromkeys(g['pt']) if p in in_matrix]
        if not pts:
            continue
        cx, cy = (np.mean([p[0] for p in pts]), np.mean([p[1] for p in pts]))
        reps[fu] = (max(pts, key=lambda p: (cnt.get(p, 0), -math.hypot(p[0] - cx, p[1] - cy))), pts)
    return reps

def prefecture_snap(data_dir):
    snap = {p: rep for rep, pts in prefecture_reps(data_dir).values() for p in pts}
    n_moved = sum((1 for p, r in snap.items() if p != r))
    print(f'府级地点变异: {len(set(snap.values()))} 个府代表点; {n_moved} 个县级点并入代表点', flush=True)
    return snap


# ===== 12_model_variants.py =====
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
MV = importlib.import_module('model_variants')
log = B.log
MAIN = '基准'
PARAM_FORKS = {'参数_窗15_衰30_p30': ('Parameters', 'Time window 15 years'), '参数_窗60_衰30_p30': ('Parameters', 'Time window 60 years'), '参数_窗30_衰15_p30': ('Parameters', 'Time decay 15 years'), '参数_窗30_衰60_p30': ('Parameters', 'Time decay 60 years'), '参数_窗30_衰30_p15': ('Parameters', 'Single-evidence p = 0.15'), '参数_窗30_衰30_p45': ('Parameters', 'Single-evidence p = 0.45')}
GROUP_ORDER = ['Data', 'Reading', 'Parameters', 'Same-city layer', 'Four weaker layers', 'Distance decay', 'Measuring distance', 'Spatial resolution']
C_DATA, C_MODEL = ('#E7298A', '#7f7f7f')

def strength(E, nodes):
    E = E[E['人物A'].isin(nodes) & E['人物B'].isin(nodes)]
    s = pd.concat([E.groupby('人物A')['综合强度'].sum(), E.groupby('人物B')['综合强度'].sum()]).groupby(level=0).sum()
    return (s.reindex(sorted(nodes), fill_value=0.0), E)

def metrics(fork, version, nodes):
    E = C.load_edges(version, root=os.path.join(B.DATA_DIR, '边表', fork))
    if E is None:
        return None
    s, E = strength(E, nodes)
    return {'strong': int((E['综合强度'] >= 0.5).sum()), 'total': float(E['综合强度'].sum()), 'share': float((s > 0).mean()), 's': s}

def compare(m, ref):
    keep = (m['s'] > 0) | (ref['s'] > 0)
    rho = float(m['s'][keep].corr(ref['s'][keep], method='spearman'))
    top = lambda x: set(x.sort_values(ascending=False).head(20).index)
    return {'强关系变化%': round(100 * (m['strong'] / ref['strong'] - 1), 1) if ref['strong'] else np.nan, '总强度变化%': round(100 * (m['total'] / ref['total'] - 1), 1) if ref['total'] else np.nan, '秩相关': round(rho, 3), '前20重合': len(top(m['s']) & top(ref['s']))}

def run(args):
    B.use_fork(MAIN, args.data_dir)
    nodes = set(C.person_attrs('L1'))
    ref3, ref1 = (metrics(MAIN, 'L3_F', nodes), metrics(MAIN, 'L1', nodes))
    if ref3 is None or ref1 is None:
        sys.exit('没有主模型(基准)的 L1 / L3_F 边表, 先运行 04')
    rows, missing = ([], [])

    def add(group, label, fork, m3, m1, ref):
        r = {'组': group, '变异': label, '分叉': fork, 'L3强关系': m3['strong'], 'L3总强度': round(m3['total'], 1), 'L3有边比例': round(m3['share'], 4), 'L1到L3强关系倍数': round(m3['strong'] / m1['strong'], 2) if m1 and m1['strong'] else np.nan}
        r.update(compare(m3, ref))
        rows.append(r)
    add('Data', 'Catalogue only (L1)', MAIN, ref1, ref1, ref3)
    rows[-1]['L1到L3强关系倍数'] = np.nan
    mr = metrics('补地只作籍贯', 'L3_F', nodes)
    if mr:
        add('Reading', 'Native-place-only reading', '补地只作籍贯', mr, metrics('补地只作籍贯', 'L1', nodes), ref3)
    else:
        missing.append('补地只作籍贯')
    for fk, (g, lab) in PARAM_FORKS.items():
        m3 = metrics(fk, 'L3_F', nodes)
        if m3 is None:
            missing.append(fk)
            continue
        add(g, lab, fk, m3, metrics(fk, 'L1', nodes), ref3)
    for fk in MV.VARIANTS:
        m3 = metrics(fk, 'L3_F', nodes)
        if m3 is None:
            missing.append(fk)
            continue
        add(MV.GROUP_EN[fk], MV.LABEL_EN[fk], fk, m3, metrics(fk, 'L1', nodes), ref3)
    T = pd.DataFrame(rows)
    T['组'] = pd.Categorical(T['组'], GROUP_ORDER, ordered=True)
    T = T.sort_values('组', kind='stable').reset_index(drop=True)
    od = os.path.join(B.DATA_DIR, '实验结果', '讨论')
    os.makedirs(od, exist_ok=True)
    T.to_csv(os.path.join(od, '4.2_模型变异_全部指标.csv'), index=False, encoding='utf-8-sig')
    T5 = pd.DataFrame({'Group': T['组'], 'Variant': T['变异'], 'Strong ties in L3': T['L3强关系'], 'Change in strong ties (%)': T['强关系变化%'], 'Change in total strength (%)': T['总强度变化%'], 'Growth L1→L3 (×)': T['L1到L3强关系倍数'], 'Rank correlation with main model': T['秩相关'], 'Top 20 retained': T['前20重合']})
    T5.to_csv(os.path.join(od, '4.2_表5_模型变异.csv'), index=False, encoding='utf-8-sig')
    pd.set_option('display.width', 220)
    log(f"主模型 L3_F: 强关系 {ref3['strong']}, 总强度 {ref3['total']:.1f}, 有边比例 {ref3['share']:.1%}; L1 强关系 {ref1['strong']}")
    log(T.drop(columns=['分叉']).to_string(index=False))
    if missing:
        log(f"\n[缺边表, 已跳过] {', '.join(missing)}")
    plot(T, os.path.join(B.DATA_DIR, '图', '讨论', '讨论4.2_模型变异层级'))
    log('\n已写出: 实验结果\\讨论\\4.2_模型变异_全部指标.csv、4.2_表5_模型变异.csv; 图\\讨论\\讨论4.2_模型变异层级.png/.pdf')

def plot(T, stem):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    n = len(T)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 0.26 * n + 1.1), sharey=True, gridspec_kw={'wspace': 0.1})
    y = np.arange(n)[::-1]
    col = np.array([C_DATA if g in ('Data', 'Reading') else C_MODEL for g in T['组']])
    pfork = T['分叉'].astype(str).str.contains('_p(?!30)\\d+$', regex=True).values
    panels = [('强关系变化%', '(a) Strong ties in L3 (% change)', 0, True), ('总强度变化%', '(b) Total strength in L3 (% change)', 0, True), ('秩相关', '(c) Rank correlation of printer strength', 1, False)]
    for ax, (key, title, ref, pct) in zip(axes, panels):
        ax.axvline(ref, color='#bbbbbb', lw=0.8, zorder=0)
        hollow = pfork if key == '强关系变化%' else np.zeros(n, bool)
        ax.scatter(T[key][~hollow], y[~hollow], c=col[~hollow], s=20, zorder=3)
        ax.scatter(T[key][hollow], y[hollow], facecolors='none', edgecolors=col[hollow], s=20, zorder=3, lw=0.9)
        for yi, v in zip(y, T[key]):
            if pd.notna(v):
                ax.text(v, yi + 0.22, f'{v:g}', ha='center', va='bottom', fontsize=5.3, color='#444444')
        ax.set_title(title, fontsize=7.2, loc='left')
        ax.tick_params(labelsize=6.3)
        ax.spines[['top', 'right']].set_visible(False)
        if pct:
            lo, hi = (np.nanmin(T[key]), np.nanmax(T[key]))
            ax.set_xlim(min(lo, -10) - 12, max(hi, 10) + 12)
    axes[2].set_xlim(min(np.nanmin(T['秩相关']), 0.9) - 0.05, 1.03)
    axes[0].set_yticks(y)
    axes[0].set_ylim(-0.6, n - 0.2)
    axes[0].set_yticklabels(T['变异'], fontsize=6.3)
    prev = None
    for yi, g in zip(y, T['组']):
        if g != prev and prev is not None:
            for ax in axes:
                ax.axhline(yi + 0.5, color='#e5e5e5', lw=0.6)
        prev = g
    for g in T['组'].unique():
        ys = y[(T['组'] == g).values]
        axes[0].text(-0.95, ys.mean(), g, transform=axes[0].get_yaxis_transform(), fontsize=6.3, ha='right', va='center', color=C_DATA if g in ('Data', 'Reading') else '#555555', fontweight='bold')
    if pfork.any():
        fig.text(0.5, -0.01, 'Hollow: the strength of single evidence (p) changes, so the 0.5 threshold for strong ties is not comparable; see (b) and (c).', ha='center', fontsize=5.8, color='#555555')
    fig.savefig(stem + '.png', dpi=600, bbox_inches='tight')
    fig.savefig(stem + '.pdf', bbox_inches='tight')
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    run(ap.parse_args())
if __name__ == '__main__':
    main()


# ===== 13_resolution_test.py =====
import os
import sys
import math
import argparse
import warnings
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy import ndimage
from skimage.graph import MCP_Geometric
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_variants as MV
DATA_DIR = 'E:\\MINGDATA'
COST = 'cost_surface_final.tif'
TERRAIN = 'cost_terrain_part.tif'
WATER_MAX = 0.2
RING_WILD, RING_PORT = (2.0, 0.5)
FACTORS = [1, 2, 4, 8, 20]
TAU = 24.0
PAIRS = [('Mountains (N. Fujian)', '建宁府', '福州府'), ('Mountains (N. Fujian)', '建宁府', '南昌府'), ('Water network (Lake Tai)', '苏州府', '杭州府'), ('Water network (Lake Tai)', '苏州府', '湖州府'), ('Water network (Lake Tai)', '湖州府', '杭州府'), ("River valley (Xin'an)", '徽州府', '杭州府'), ('Yangzi crossing', '应天府', '扬州府')]
PLACE_EN = {'建宁府': 'Jianning', '福州府': 'Fuzhou', '南昌府': 'Nanchang', '苏州府': 'Suzhou', '杭州府': 'Hangzhou', '湖州府': 'Huzhou', '徽州府': 'Huizhou', '应天府': 'Nanjing', '扬州府': 'Yangzhou'}
REGION_COL = {'Mountains (N. Fujian)': '#A6761D', 'Water network (Lake Tai)': '#1B9E77', "River valley (Xin'an)": '#7570B3', 'Yangzi crossing': '#E7298A'}

def log(*a):
    print(*a, flush=True)

def coarsen(c, t, f):
    if f == 1:
        return c
    H, W = c.shape
    Hp, Wp = (-(-H // f) * f, -(-W // f) * f)

    def blocks(a, fill):
        p = np.full((Hp, Wp), fill, dtype=np.float32)
        p[:H, :W] = a
        return p.reshape(Hp // f, f, Wp // f, f).transpose(0, 2, 1, 3).reshape(Hp // f, Wp // f, f * f)
    cb, tb = (blocks(c, np.nan), blocks(t, np.nan))
    valid = ~np.isnan(cb)
    land = valid & (tb > 0)
    water = valid & (tb <= 0) & (cb < WATER_MAX)
    barrier = valid & (tb <= 0) & (cb >= WATER_MAX)
    with np.errstate(invalid='ignore', divide='ignore'), warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        walk = np.nanmean(np.where(land, tb, np.nan), axis=2) * f
        extra = np.nanmax(np.where(land, np.maximum(cb - tb, 0), np.nan), axis=2)
        port = np.any(land & np.isclose(cb - tb, RING_PORT, atol=0.05), axis=2)
        wcost = np.nanmean(np.where(water, cb, np.nan), axis=2) * f
        bcost = np.nanmax(np.where(barrier, cb, np.nan), axis=2)
    is_w = water.any(axis=2)
    is_b = ~is_w & (barrier.sum(axis=2) >= 0.5 * valid.sum(axis=2)) & barrier.any(axis=2)
    is_l = ~is_w & ~is_b & land.any(axis=2)
    ring = ndimage.binary_dilation(is_w, structure=np.ones((3, 3), bool)) & is_l
    extra = np.where(np.isnan(extra), 0.0, extra)
    extra = np.where(ring, np.maximum(extra, np.where(port, RING_PORT, RING_WILD)), extra)
    out = np.full(is_w.shape, np.float32(1000000.0))
    out[is_w] = wcost[is_w]
    out[is_b] = bcost[is_b]
    out[is_l] = walk[is_l] + extra[is_l]
    return out.astype(np.float32)

def travel_hours(cost, terrain, transform, f, a, b):
    cc = coarsen(cost, terrain, f)
    ra, ca = rasterio.transform.rowcol(transform, *a)
    rb, cb = rasterio.transform.rowcol(transform, *b)
    ra, ca, rb, cb = (ra // f, ca // f, rb // f, cb // f)
    if not (0 <= ra < cc.shape[0] and 0 <= ca < cc.shape[1] and (0 <= rb < cc.shape[0]) and (0 <= cb < cc.shape[1])):
        return np.nan
    if (ra, ca) == (rb, cb):
        return 0.0
    cm, _ = MCP_Geometric(cc, fully_connected=True).find_costs([(ra, ca)], [(rb, cb)])
    return float(cm[rb, cb])

def haversine_km(x1, y1, x2, y2):
    x1, y1, x2, y2 = map(math.radians, (x1, y1, x2, y2))
    h = math.sin((y2 - y1) / 2) ** 2 + math.cos(y1) * math.cos(y2) * math.sin((x2 - x1) / 2) ** 2
    return 6371.0 * 2 * math.asin(math.sqrt(h))

def matrix_hours(a, b):
    try:
        import lookup_distance as LD
        LD.DATA_DIR = DATA_DIR
        idx = matrix_hours.idx = getattr(matrix_hours, 'idx', None) or LD.DistanceIndex(os.path.join(DATA_DIR, '全项目_坐标点唯一表.csv'), os.path.join(DATA_DIR, '全项目_地名对照表.csv'), os.path.join(DATA_DIR, '全项目_坐标间成本距离.csv'))
        v = idx.get_by_coord(a[0], a[1], b[0], b[1])
        return np.nan if v is None else float(v)
    except Exception:
        return np.nan

def run(args):
    global DATA_DIR
    if args.data_dir:
        DATA_DIR = args.data_dir
    reps = MV.prefecture_reps(DATA_DIR)
    names = pd.read_csv(os.path.join(DATA_DIR, '全项目_坐标_府_CHGIS1580.csv'), encoding='utf-8-sig')
    cname = {(round(x, 6), round(y, 6)): n for n, x, y in zip(names['CHGIS名'], names['经度'], names['纬度'])}
    where = {fu: rp for fu, (rp, _) in reps.items()}
    pairs = PAIRS
    if args.pairs:
        t = pd.read_csv(args.pairs, encoding='utf-8-sig')
        pairs = list(zip(t['区域'], t['甲'], t['乙']))
    miss = sorted({n for _, a, b in pairs for n in (a, b) if n not in where})
    if miss:
        log(f"[跳过] 这些府名不在 全项目_坐标_府_CHGIS1580.csv 的 府_1580 里(或该府没有距离矩阵里的点): {'、'.join(miss)}")
    pairs = [p for p in pairs if p[1] in where and p[2] in where]
    rows = []
    with rasterio.open(os.path.join(DATA_DIR, COST)) as src, rasterio.open(os.path.join(DATA_DIR, TERRAIN)) as tsrc:
        for region, na, nb in pairs:
            a, b = (where[na], where[nb])
            m = args.margin
            win = from_bounds(min(a[0], b[0]) - m, min(a[1], b[1]) - m, max(a[0], b[0]) + m, max(a[1], b[1]) + m, src.transform).round_offsets().round_lengths()
            cost = src.read(1, window=win, boundless=True, fill_value=-1).astype(np.float32)
            cost = np.where(np.isinf(cost) | (cost < 0), np.float32(1000000.0), cost)
            terr = tsrc.read(1, window=win, boundless=True, fill_value=0).astype(np.float32)
            tr = src.window_transform(win)
            r = {'区域': region, '甲': na, '乙': nb, '甲代表点': cname.get(a, ''), '乙代表点': cname.get(b, ''), '直线km': round(haversine_km(*a, *b), 1), '矩阵耗时h': round(matrix_hours(a, b), 2)}
            for f in FACTORS:
                h = travel_hours(cost, terr, tr, f, a, b)
                r[f'耗时h_{250 * f}m'] = round(h, 2)
                r[f'地理因子_{250 * f}m'] = round(math.exp(-h / TAU), 4) if np.isfinite(h) else np.nan
            rows.append(r)
            log(f'  {region}: {na}—{nb}  ' + '  '.join((f"{250 * f}m {r[f'耗时h_{250 * f}m']}h" for f in FACTORS)) + f"  (矩阵 {r['矩阵耗时h']}h)")
    T = pd.DataFrame(rows)
    od = os.path.join(DATA_DIR, '实验结果', '讨论')
    os.makedirs(od, exist_ok=True)
    T.to_csv(os.path.join(od, '4.2_成本面分辨率.csv'), index=False, encoding='utf-8-sig')
    plot(T, os.path.join(DATA_DIR, '图', '讨论', '讨论4.2_成本面分辨率'))
    log(f'已写出: 实验结果\\讨论\\4.2_成本面分辨率.csv; 图\\讨论\\讨论4.2_成本面分辨率.png/.pdf')

def plot(T, stem):
    os.makedirs(os.path.dirname(stem), exist_ok=True)
    res = [250 * f for f in FACTORS]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={'wspace': 0.32})
    ends = []
    for _, r in T.iterrows():
        h = np.array([r[f'耗时h_{x}m'] for x in res], dtype=float)
        g = np.array([r[f'地理因子_{x}m'] for x in res], dtype=float)
        c = REGION_COL.get(r['区域'], '#7f7f7f')
        axes[0].plot(res, h / h[0], '-o', color=c, ms=3, lw=1)
        axes[1].plot(res, g, '-o', color=c, ms=3, lw=1)
        ends.append((h[-1] / h[0], f"{PLACE_EN.get(r['甲'], r['甲'])}–{PLACE_EN.get(r['乙'], r['乙'])}", c))
    lo, hi = axes[0].get_ylim()
    gap, last = ((hi - lo) * 0.045, -np.inf)
    for yv, lab, c in sorted(ends):
        yv = max(yv, last + gap)
        axes[0].text(res[-1] * 1.08, yv, lab, fontsize=5.5, va='center', color=c)
        last = yv
    axes[0].axhline(1, color='#bbbbbb', lw=0.8, zorder=0)
    for ax, t in [(axes[0], '(a) Travel time relative to 250 m'), (axes[1], '(b) Distance factor e$^{-t/24h}$')]:
        ax.set_xscale('log')
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(res)
        ax.set_xticklabels(['250 m', '500 m', '1 km', '2 km', '5 km'], fontsize=6.5)
        ax.tick_params(labelsize=6.5)
        ax.set_xlabel('Cost-surface resolution', fontsize=7)
        ax.set_title(t, fontsize=7.5, loc='left')
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_xlim(200, res[-1] * 2.6)
    hs = [plt.Line2D([], [], color=c, marker='o', ms=3, lw=1) for c in REGION_COL.values()]
    fig.legend(hs, list(REGION_COL), loc='lower center', ncol=4, fontsize=6.5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.savefig(stem + '.png', dpi=600, bbox_inches='tight')
    fig.savefig(stem + '.pdf', bbox_inches='tight')
    plt.close(fig)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--pairs', help='自备地点对 csv(列: 区域, 甲, 乙)')
    ap.add_argument('--margin', type=float, default=1.5, help='裁剪时四周留的余量(度), 默认 1.5')
    run(ap.parse_args())
if __name__ == '__main__':
    main()


# ===== 15_specialist_compare.py =====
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
FIELDS = ['刊刻地', '刊刻者籍贯', '书坊堂号']
CASES = ['余象斗|余象鬥', '閔齊伋', '凌濛初', '毛晉']
MANUAL = ['专项研究是否记载', '文献', '备注']
LAYERS = ['同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓', '同伴之伴', '同时代著者', '同书异版', '共用刊工']

def famous_list(arg):
    if arg:
        return [x.strip() for x in arg.split(',') if x.strip()]
    try:
        return list(importlib.import_module('11_person_cards').FAMOUS)
    except Exception as e:
        log(f'[提示] 读不到 11 的 FAMOUS({e}), 用案例名单代替')
        return CASES

def resolve(names, pool):
    out = {}
    for x in names:
        alts = [B.norm(a) for a in x.split('|')]
        hit = next((a for a in alts if a in pool), None)
        out[alts[0]] = hit
    return out

def filled_per_person(version):
    d = pd.read_csv(os.path.join(B.DATA_DIR, B.VERSION_FILES[version]), dtype=str, low_memory=False)
    d = d[d['刊刻者'].notna()].copy()
    d['p'] = d['刊刻者'].map(B.person_name)
    d = d[d['p'].notna()]
    n = 0
    for f in FIELDS:
        src = f + '_L3来源'
        if src in d:
            n = n + (d[f].notna() & d[src].notna() & (d[src] != '总目(L1)')).astype(int)
    d['补'] = n
    return d.groupby('p').agg(记录数=('p', 'size'), 工具书补字段数=('补', 'sum'))

def strength(version, fork='基准'):
    E = C.load_edges(version, root=os.path.join(B.DATA_DIR, '边表', fork))
    if E is None:
        return (pd.Series(dtype=float), None)
    s = pd.concat([E.groupby('人物A')['综合强度'].sum(), E.groupby('人物B')['综合强度'].sum()]).groupby(level=0).sum()
    return (s, E)

def backflow(args, od):
    l1 = set(C.person_attrs('L1'))
    P = filled_per_person('L3_F')
    P = P[P.index.isin(l1)]
    s1, _ = strength('L1')
    s3, _ = strength('L3_F')
    sa, _ = strength('L3_F', '补地只作籍贯')
    P['S_L1'], P['S_L3'] = (s1.reindex(P.index).fillna(0), s3.reindex(P.index).fillna(0))
    P['S_L3_只作籍贯'] = sa.reindex(P.index).fillna(0) if len(sa) else np.nan
    P['每条记录补字段'] = P['工具书补字段数'] / P['记录数']
    P['新增强度占比'] = np.where(P['S_L3'] > 0, (P['S_L3'] - P['S_L1']) / P['S_L3'], np.nan)
    dS = P['S_L3'] - P['S_L1']
    P['读法敏感度'] = np.where(dS > 1e-09, ((P['S_L3'] - P['S_L3_只作籍贯']) / dS).clip(0, 1), np.nan)
    fam = resolve(famous_list(args.famous), set(P.index))
    miss = [k for k, v in fam.items() if v is None]
    if miss:
        log(f"[提示] 名家名单里这些人在 L1 刻者中找不到: {'、'.join(miss)}")
    fset = {v for v in fam.values() if v}
    P['组'] = np.where(P.index.isin(fset), '名家', '其他')
    P.sort_values(['组', 'S_L3'], ascending=[True, False]).to_csv(os.path.join(od, '4.4_回流检验_逐人.csv'), encoding='utf-8-sig')
    cols = ['记录数', '工具书补字段数', '每条记录补字段', 'S_L1', 'S_L3', '新增强度占比', '读法敏感度']
    G = P.groupby('组')[cols].agg(['median', 'mean']).round(3)
    G.insert(0, ('人数', ''), P.groupby('组').size())
    G.to_csv(os.path.join(od, '4.4_回流检验_汇总.csv'), encoding='utf-8-sig')
    pd.set_option('display.width', 220)
    log('一、回流检验(名家 vs 其他; 中位数 / 均值):\n' + G.to_string())
    log('名家逐人:\n' + P[P['组'] == '名家'][cols].round(3).to_string())

def cases(args, od):
    _, E3 = strength('L3_F')
    _, E1 = strength('L1')
    _, EA = strength('L3_F', '补地只作籍贯')
    if E3 is None:
        log('没有 L3_F 边表, 跳过案例导出')
        return
    pool = set(E3['人物A']) | set(E3['人物B'])
    names = [x.strip() for x in (args.cases.split(',') if args.cases else CASES)]
    for k, p in resolve(names, pool).items():
        if p is None:
            log(f'[跳过] 案例 {k}: L3_F 里没有他的关系')
            continue
        sub = E3[(E3['人物A'] == p) | (E3['人物B'] == p)].copy()
        sub['对方'] = np.where(sub['人物A'] == p, sub['人物B'], sub['人物A'])
        k1 = set(E1['key']) if E1 is not None else set()
        ka = dict(zip(EA['key'], EA['综合强度'])) if EA is not None else {}
        sub['L1已有'] = sub['key'].map(lambda x: '是' if x in k1 else '否')
        sub['只作籍贯读法强度'] = sub['key'].map(lambda x: round(ka.get(x, 0.0), 4))
        out = sub[['对方'] + [c for c in LAYERS if c in sub] + ['综合强度', '可画', 'L1已有', '只作籍贯读法强度']]
        out = out.sort_values('综合强度', ascending=False).round(4)
        fn = os.path.join(od, f'4.4_案例_{p}_关系.csv')
        old = pd.read_csv(fn, encoding='utf-8-sig', dtype=str) if os.path.exists(fn) else None
        for c in MANUAL:
            out[c] = ''
        if old is not None and set(MANUAL) <= set(old.columns):
            keep = old.set_index('对方')[MANUAL].fillna('')
            for c in MANUAL:
                out[c] = out['对方'].map(keep[c]).fillna('')
        out.to_csv(fn, index=False, encoding='utf-8-sig')
        log(f"二、案例 {p}: L3 关系 {len(out)} 条(强关系 {int((out['综合强度'] >= 0.5).sum())}; L1 已有 {int((out['L1已有'] == '是').sum())}); 已写 {fn}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--famous', help='名家名单, 逗号分隔; 一人几种写法用 | 隔开(默认取 11 的 FAMOUS)')
    ap.add_argument('--cases', help='案例刻者, 逗号分隔(默认 余象斗, 閔齊伋, 凌濛初, 毛晉)')
    args = ap.parse_args()
    B.use_fork('基准', args.data_dir)
    od = os.path.join(B.DATA_DIR, '实验结果', '讨论')
    os.makedirs(od, exist_ok=True)
    backflow(args, od)
    cases(args, od)
if __name__ == '__main__':
    main()


# ===== 16_inferred_ties.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
log = B.log
STRONG = 0.5
NEW = ['同伴之伴', '同时代著者', '同书异版', '共用刊工']
SHOW = ['人物A', '人物B', '姓', '同姓籍贯', '同姓刊刻地', '同城异姓'] + NEW + ['综合强度', '籍贯耗时h', '刊刻地耗时h', '同地k', '籍贯年代差', '刊刻地年代差', '只作籍贯读法强度', 'L1强度']

def load(fork, v):
    fp = os.path.join(B.DATA_DIR, '边表', fork, v, '边表.csv')
    return pd.read_csv(fp, encoding='utf-8-sig', low_memory=False) if os.path.exists(fp) else None

def keyed(E):
    return dict(zip(zip(E['人物A'], E['人物B']), E['综合强度'])) if E is not None else {}

def one(v, E1k):
    E = load('基准', v)
    if E is None:
        log(f'[跳过] {v}: 没有边表')
        return (None, None)
    EA = keyed(load('补地只作籍贯', v))
    R, _ = B.load_version(os.path.join(B.DATA_DIR, B.VERSION_FILES[v]))
    surname, _ = B.build_surname_index(sorted(R['person'].unique()))
    k = list(zip(E['人物A'], E['人物B']))
    E['只作籍贯读法强度'] = [round(EA.get(x, 0.0), 4) for x in k] if EA else np.nan
    E['L1强度'] = [round(E1k.get(x, 0.0), 4) for x in k]
    for c in ['同姓籍贯', '同姓刊刻地', '同城异姓', '事实强度', '同乡加成'] + NEW:
        E[c] = E[c].fillna(0) if c in E else 0.0
    sa, sb = (E['人物A'].map(surname), E['人物B'].map(surname))
    same = sa.notna() & (sa == sb)
    fact = E['事实强度'] > 0
    so = E['仅姓节点'] == '是'
    strong = E['综合强度'] >= STRONG
    inf = ~fact
    named = inf & same & ~so
    ns = named & strong
    jg, kk = (E['同姓籍贯'], E['同姓刊刻地'])
    lay = np.where((jg >= 0.2) & (kk >= 0.2), '两层', np.where(kk >= jg, '刊刻地', '籍贯'))
    lay = pd.Series(lay, index=E.index)
    t_dom = np.where(kk >= jg, E['刊刻地耗时h'], E['籍贯耗时h'])
    samept = pd.Series(pd.to_numeric(pd.Series(t_dom, index=E.index), errors='coerce') == 0, index=E.index)
    copy_dep = E['只作籍贯读法强度'] < STRONG if EA else pd.Series(False, index=E.index)
    in_l1 = E['L1强度'] >= STRONG
    row = {'版本': v, '强关系': int(strong.sum()), '明面证据强关系': int((strong & fact).sum()), '模型推导强关系': int((strong & inf).sum()), '其中涉及X氏': int((strong & inf & so).sum()), '其中具名同姓': int(ns.sum()), '具名·只靠籍贯层': int((ns & (lay == '籍贯')).sum()), '具名·只靠刊刻地层': int((ns & (lay == '刊刻地')).sum()), '具名·两层都有': int((ns & (lay == '两层')).sum()), '具名·同一地点': int((ns & samept).sum()), '具名·换读法后跌破0.5': int((ns & copy_dep).sum()) if EA else np.nan, '具名·L1已是强关系': int((ns & in_l1).sum()), '异姓模型推导关系': int((inf & ~same).sum()), '其中有同乡加成': int((inf & ~same & (E['同乡加成'] > 0)).sum()), '异姓模型推导关系≥0.2': int((inf & ~same & (E['综合强度'] >= 0.2)).sum())}
    for c in NEW:
        row[f'模型推导关系含{c}'] = int((inf & (E[c] > 0)).sum())
    E = E.sort_values('综合强度', ascending=False)
    groups = [('具名同姓·模型推导', E[named].head(20)), ('涉及X氏·模型推导', E[inf & so].head(10)), ('异姓·模型推导(最强)', E[inf & ~same].head(10)), ('异姓·模型推导(同乡加成最高)', E[inf & ~same].sort_values(['同乡加成', '综合强度'], ascending=False).head(10))]
    out = []
    for g, t in groups:
        t = t[[c for c in SHOW if c in t]].copy()
        t.insert(0, '组', g)
        out.append(t)
    T = pd.concat(out)
    T.to_csv(os.path.join(B.DATA_DIR, '边表', '基准', v, '模型推导关系_前20.csv'), index=False, encoding='utf-8-sig')
    return (row, groups)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--versions', default='L1,L2a_F,L2b_F,L2c_F,L3_F')
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    B.use_fork('基准', args.data_dir)
    E1k = keyed(load('基准', 'L1'))
    pd.set_option('display.width', 240)
    pd.set_option('display.max_columns', 30)
    rows = []
    for v in args.versions.split(','):
        r, groups = one(v, E1k)
        if r is None:
            continue
        rows.append(r)
        log(f'\n======== {v} ========')
        log(f"强关系 {r['强关系']} 条: 明面证据(同刻一书或同书坊) {r['明面证据强关系']}; 只靠模型推导 {r['模型推导强关系']}(涉及 X氏 {r['其中涉及X氏']}, 具名同姓 {r['其中具名同姓']})")
        if r['其中具名同姓']:
            n = r['其中具名同姓']
            log(f"  具名同姓的模型推导强关系 {n} 条: 只靠籍贯层 {r['具名·只靠籍贯层']}、只靠刊刻地层 {r['具名·只靠刊刻地层']}、两层都有 {r['具名·两层都有']}; 同一地点 {r['具名·同一地点']}({r['具名·同一地点'] / n:.0%}); 换成补地只作籍贯后跌破 0.5 {r['具名·换读法后跌破0.5']}; L1 已是强关系 {r['具名·L1已是强关系']}")
        log(f"  异姓的模型推导关系 {r['异姓模型推导关系']} 条(来自同城异姓与新四层), 其中 ≥ 0.2 的 {r['异姓模型推导关系≥0.2']} 条, 有同乡加成 {r['其中有同乡加成']} 条")
        log('  新四层在模型推导关系里: ' + ', '.join((f"{c} {r[f'模型推导关系含{c}']} 条" for c in NEW)))
        for g, t in groups:
            log(f'\n  {g} 前 {len(t)} 条:\n' + (t[[c for c in SHOW if c in t]].to_string(index=False) if len(t) else '  (无)'))
    if rows:
        od = os.path.join(B.DATA_DIR, '版本对照')
        os.makedirs(od, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(od, '模型推导关系_构成.csv'), index=False, encoding='utf-8-sig')
        log('\n构成汇总:\n' + pd.DataFrame(rows).set_index('版本').T.to_string())
        log(f'\n已写出: 版本对照\\模型推导关系_构成.csv; 边表\\基准\\<版本>\\模型推导关系_前20.csv')
if __name__ == '__main__':
    main()


# ===== 17_support_presence.py =====
import os
import re
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
B = importlib.import_module('04_build_edges')
FORKS = ['基准', '补地只作籍贯']
CHAIN = ['L1', 'L2a_F', 'L2b_F', 'L2c_F', 'L3_F']
MAIN = ('L3_F', '基准')

def famous_names():
    t = open(os.path.join(HERE, '11_person_cards.py'), encoding='utf-8').read()
    m = re.search('^FAMOUS\\s*=\\s*\\[(.*?)\\]', t, re.M | re.S)
    return [x.split('|') for x in re.findall("'([^']+)'", m.group(1))] if m else []

def load(D, fork, v):
    p = os.path.join(D, '边表', fork, v, '边表.csv')
    if not os.path.exists(p):
        return None
    E = pd.read_csv(p, encoding='utf-8-sig', low_memory=False, usecols=lambda c: c in ('人物A', '人物B', '综合强度', '事实强度', '推断强度', '同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓', '同乡加成', '同伴之伴', '同时代著者', '同书异版', '共用刊工'))
    E['key'] = list(zip(E['人物A'], E['人物B']))
    return E

def persons(D, v, cache={}):
    if v not in cache:
        R, _ = B.load_version(os.path.join(D, B.VERSION_FILES[v]))
        cache[v] = set(R['person'].dropna())
    return cache[v]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default=B.DATA_DIR)
    ap.add_argument('--strong', type=float, default=0.5)
    a = ap.parse_args()
    D = a.data_dir
    B.DATA_DIR = D
    od = os.path.join(D, '实验结果', '讨论')
    os.makedirs(od, exist_ok=True)
    S = a.strong
    combos, edges = ([], {})
    for v in B.VERSION_FILES:
        for f in FORKS:
            E = load(D, f, v)
            if E is not None:
                combos.append((v, f))
                edges[v, f] = E
    if MAIN not in edges:
        sys.exit('没有 L3_F 基准读法的边表, 先运行 04')
    print(f'组合 {len(combos)} 个(版本 × 读法): ' + ', '.join((f'{v}/{f}' for v, f in combos)))
    M = edges[MAIN]
    strong = M[M['综合强度'] >= S].copy()
    sets = {c: set(edges[c].loc[edges[c]['综合强度'] >= S, 'key']) for c in combos}
    pres = {v: persons(D, v) for v in {v for v, _f in combos}}
    rows = []
    for k, fact, w in zip(strong['key'], strong['事实强度'].fillna(0), strong['综合强度']):
        a_, b_ = k
        avail = [c for c in combos if a_ in pres[c[0]] and b_ in pres[c[0]]]
        hit = [c for c in avail if k in sets[c]]
        av_c = [c for c in avail if c[0] in CHAIN]
        hit_c = [c for c in av_c if k in sets[c]]
        rows.append({'人物A': a_, '人物B': b_, '综合强度_L3F': round(w, 4), '有明面证据': int(fact > 0), '只作籍贯仍强': int(k in sets.get(('L3_F', '补地只作籍贯'), set())), '两端都在的组合数': len(avail), '仍是强关系的组合数': len(hit), '支持度': round(len(hit) / len(avail), 4) if avail else np.nan, '主链两端都在': len(av_c), '主链仍强': len(hit_c), '主链支持度': round(len(hit_c) / len(av_c), 4) if av_c else np.nan, '不强的组合': '、'.join((f"{v}/{('只作籍贯' if f != '基准' else '基准')}" for v, f in avail if (v, f) not in hit))[:300]})
    T = pd.DataFrame(rows).sort_values(['支持度', '综合强度_L3F'], ascending=[False, False])
    T.to_csv(os.path.join(od, '4.3_关系支持度.csv'), index=False, encoding='utf-8-sig')
    n = len(T)
    bins = [(1.0, 1.0001, '= 1(核心网)'), (0.75, 1.0, '0.75–1'), (0.5, 0.75, '0.5–0.75'), (0.25, 0.5, '0.25–0.5'), (0.0, 0.25, '< 0.25')]
    summ = []
    for col, lab in (('支持度', '全部组合'), ('主链支持度', '主链')):
        for lo, hi, nm in bins:
            sel = T[(T[col] >= lo) & (T[col] < hi)]
            summ.append({'口径': lab, '支持度': nm, '强关系数': len(sel), '占比': round(len(sel) / n, 4) if n else np.nan, '其中有明面证据': round(sel['有明面证据'].mean(), 4) if len(sel) else np.nan, '其中只作籍贯仍强': round(sel['只作籍贯仍强'].mean(), 4) if len(sel) else np.nan})
    U = pd.DataFrame(summ)
    U.to_csv(os.path.join(od, '4.3_关系支持度_汇总.csv'), index=False, encoding='utf-8-sig')
    core = T[T['支持度'] >= 1]
    print(f"\n一、L3_F 基准读法的强关系 {n} 条: 核心网(两端都在的每个组合里都强){len(core)} 条({len(core) / max(n, 1):.1%}), 其中有明面证据 {core['有明面证据'].mean():.1%}; 非核心 {n - len(core)} 条中有明面证据 {T.loc[T['支持度'] < 1, '有明面证据'].mean():.1%}")
    print(U.to_string(index=False))

    def per_person(E):
        e = E[E['综合强度'] > 0].copy()
        f, i = (e['事实强度'].fillna(0), e['推断强度'].fillna(0))
        e['有据'] = e['综合强度'] * np.where(f + i > 0, f / (f + i).where(f + i > 0, 1), 0)
        s = pd.concat([e[['人物A', '综合强度', '有据']].rename(columns={'人物A': 'p'}), e[['人物B', '综合强度', '有据']].rename(columns={'人物B': 'p'})]).groupby('p').sum()
        return s
    P = per_person(M)
    alt = edges.get(('L3_F', '补地只作籍贯'))
    P['只作籍贯强度'] = per_person(alt)['综合强度'].reindex(P.index).fillna(0) if alt is not None else np.nan
    l1_names = persons(D, 'L1') if 'L1' in pres else set()
    l1_tied = set(edges['L1', '基准'][['人物A', '人物B']].values.ravel()) if ('L1', '基准') in edges else set()
    fam = {n_ for alts in famous_names() for n_ in alts}

    def group(p):
        if p in fam:
            return '名家'
        if p in l1_tied:
            return 'L1 已有关系'
        if p in l1_names:
            return 'L1 有名无关系'
        return '补全新增'
    P['组'] = [group(p) for p in P.index]
    P['有据份额'] = (P['有据'] / P['综合强度']).round(4)
    P['读法保留率'] = (P['只作籍贯强度'] / P['综合强度']).round(4)
    P = P.rename(columns={'综合强度': '强度'}).round(4)
    P.reset_index().rename(columns={'p': '刻者'}).sort_values('强度', ascending=False).to_csv(os.path.join(od, '4.2_两种在场_逐人.csv'), index=False, encoding='utf-8-sig')
    G = []
    for g, d in P.groupby('组'):
        G.append({'组': g, '人数': len(d), '强度合计': round(d['强度'].sum(), 1), '强度中位数': round(d['强度'].median(), 3), '有据份额_合计口径': round(d['有据'].sum() / d['强度'].sum(), 4), '有据份额_中位数': round(d['有据份额'].median(), 4), '读法保留率_合计口径': round(d['只作籍贯强度'].sum() / d['强度'].sum(), 4), '读法保留率_中位数': round(d['读法保留率'].median(), 4)})
    order = ['名家', 'L1 已有关系', 'L1 有名无关系', '补全新增']
    G = pd.DataFrame(G).set_index('组').reindex([o for o in order if o in set(P['组'])]).reset_index()
    G.to_csv(os.path.join(od, '4.2_两种在场_汇总.csv'), index=False, encoding='utf-8-sig')
    print('\n二、L3_F 有关系的刻者, 按组(有据份额 = 强度里来自同刻一书 / 同书坊的部分; 读法保留率 = 只作籍贯读法下剩下的比例):')
    print(G.to_string(index=False))
    BASE = ['同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地']
    NEW4 = ['同伴之伴', '同时代著者', '同书异版', '共用刊工']
    W = []
    for (v, f), E in edges.items():
        cols = [c for c in BASE + ['同城异姓'] + NEW4 if c in E]
        nz = E[cols].fillna(0) > 1e-09
        b_ = nz[[c for c in BASE if c in nz]].any(axis=1)
        n4 = nz[[c for c in NEW4 if c in nz]].any(axis=1) if any((c in nz for c in NEW4)) else pd.Series(False, index=E.index)
        cy = nz['同城异姓'] if '同城异姓' in nz else pd.Series(False, index=E.index)
        only_w = (n4 | cy) & ~b_
        only4 = n4 & ~b_ & ~cy
        diff = E['人物A'].astype(str).str[:1] != E['人物B'].astype(str).str[:1]
        ppl = lambda m: set(E.loc[m, '人物A']) | set(E.loc[m, '人物B'])
        allp, basep = (ppl(E['综合强度'] > 0), ppl(b_))
        nodes = persons(D, v)
        W.append({'版本': v, '读法': f, '有关系的人对': int((E['综合强度'] > 0).sum()), '只靠弱社会层的人对': int(only_w.sum()), '其中异姓占比': round(float(diff[only_w].mean()), 4) if only_w.any() else np.nan, '只靠新四层的人对': int(only4.sum()), '其中异姓占比_新四层': round(float(diff[only4].mean()), 4) if only4.any() else np.nan, '有同乡加成的人对': int((E['同乡加成'].fillna(0) > 0).sum()) if '同乡加成' in E else np.nan, '只有弱关系的刻者': len(allp - basep), '有边比例_全部层': round(len(allp & nodes) / len(nodes), 4) if nodes else np.nan, '有边比例_去掉弱社会层': round(len(basep & nodes) / len(nodes), 4) if nodes else np.nan})
    W = pd.DataFrame(W)
    W.to_csv(os.path.join(od, '4.4_弱社会层连接.csv'), index=False, encoding='utf-8-sig')
    print('\n三、只靠弱社会层(同城异姓 / 同乡加成 / 新四层)才连上的人对:')
    print(W.to_string(index=False))
    print(f'\n已写出: {od}\\4.3_关系支持度(.csv / _汇总.csv)、4.2_两种在场(_逐人.csv / _汇总.csv)')
if __name__ == '__main__':
    main()


# ===== 09k_appendix_tables.py =====
import os
import sys
import argparse
import importlib
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
T = importlib.import_module('09j_table1')
READ = [('基准', 'Baseline'), ('补地只作籍贯', 'Native-place-only')]
F_LINE = [('L1', 'L1'), ('L2a_F', 'L2a'), ('L2b_F', 'L2b'), ('L2c_F', 'L2c'), ('L3_F', 'L3')]

def rd(D, *parts):
    f = os.path.join(D, *parts)
    return pd.read_csv(f, encoding='utf-8-sig', low_memory=False) if os.path.exists(f) else None

def vlabel():
    out = {}
    for g, vs, labs in G.GROUPS:
        for v, lab in zip(vs, labs):
            out[v] = lab if g == 'L1' and lab == 'L1' else f'{g} {lab}'
    return out

def pct(x, d=1):
    return '–' if pd.isna(x) else f'{100 * float(x):.{d}f}'

def t_s1(D):
    S = {fk: rd(D, '版本对照', fk, '汇总.csv') for fk, _ in READ}
    if S['基准'] is None:
        return None
    S = {k: v.set_index('版本') if v is not None else None for k, v in S.items()}
    lab = vlabel()
    rows = []
    for g, vs, _ in G.GROUPS:
        for v in vs:
            if v not in S['基准'].index:
                continue
            b = S['基准'].loc[v]
            a = S['补地只作籍贯'].loc[v] if S['补地只作籍贯'] is not None and v in S['补地只作籍贯'].index else None
            gv = lambda r, c, f=lambda x: x: '–' if r is None or c not in r or pd.isna(r[c]) else f(r[c])
            rows.append([lab[v], gv(b, 'L1范围_有边比例', pct), gv(a, 'L1范围_有边比例', pct), gv(b, '强度>=0.5边数', lambda x: f'{int(x):,}'), gv(a, '强度>=0.5边数', lambda x: f'{int(x):,}'), gv(b, '基尼_强度_有边者', lambda x: f'{x:.2f}'), gv(b, '前20与L1重合', lambda x: f'{x:.2f}'), gv(a, '前20与L1重合', lambda x: f'{x:.2f}'), gv(b, '最大连通块人数_可画边', lambda x: f'{int(x):,}'), gv(b, '应天府强度占比', pct), gv(b, '强度排序相关_对L1_全体', lambda x: f'{x:.2f}'), gv(b, 'L1边保留率', lambda x: f'{x:.2f}')])
    X = pd.DataFrame(rows, columns=[('', 'Version'), ('Printers with ≥ 1 tie (%)', 'Baseline'), ('Printers with ≥ 1 tie (%)', 'Native-place-only'), ('Strong ties (≥ 0.5)', 'Baseline'), ('Strong ties (≥ 0.5)', 'Native-place-only'), ('', 'Gini of strength'), ('Top 20 shared with L1', 'Baseline'), ('Top 20 shared with L1', 'Native-place-only'), ('', 'Largest component'), ('', 'Nanjing share'), ('', 'Rank ρ with L1'), ('', 'L1 ties kept')])
    n1 = int(S['基准'].at['L1', 'L1刻者仍在']) if 'L1刻者仍在' in S['基准'].columns else None
    ns = [f"All {n1:,} L1 printer names; ties among them only (printers added by reference works are counted in Supplementary data, sheet 版本汇总). Native-place-only: a printing place a reference work wrote at the same point as the native place it wrote is used as a native place only; versions without such places are identical in both readings. Gini of strength: among printers with ties, baseline. Top 20 shared with L1: Jaccard overlap of the 20 strongest printers. Largest component: printers in the largest connected group of drawn ties. Nanjing share: share of strength on printers located in Yingtian prefecture. Rank ρ with L1: Spearman correlation of printers' strength with L1. L1 ties kept: share of L1 ties still present. F = reference works fill blanks; R = they replace L1 values; (CBDB) = CBDB native places added."]
    return ('Table S7  Network overview of all 19 versions', X, ns, dict(left=1, widths=[3.6] + [2.3] * (X.shape[1] - 1)))

def t_s2(D):
    F = rd(D, '版本对照', '基准', '府级构成.csv')
    if F is None:
        return None
    F = F[(F['范围'] == 'L1范围') & ~F['府'].isin(['无坐标', '未归府'])]
    W = F.groupby(['府', '版本'])[['强度占比', '强度之和']].sum()
    vs = [v for v, _ in F_LINE if v in set(F['版本'])]
    top = W.xs('L3_F', level='版本')['强度之和'].sort_values(ascending=False).head(10).index if 'L3_F' in vs else []
    fu_en = getattr(importlib.import_module('09g_appendix'), 'FU_EN', {})
    rows = []
    for f in top:
        r = [f'{fu_en.get(f, f)} {f}']
        r += [pct(W.loc[(f, v), '强度占比']) if (f, v) in W.index else '–' for v in vs]
        r += [f"{W.loc[(f, v), '强度之和']:,.0f}" if (f, v) in W.index else '–' for v in vs]
        rows.append(r)
    lab = dict(F_LINE)
    X = pd.DataFrame(rows, columns=[('', 'Prefecture')] + [('Share of tie strength (%)', lab[v]) for v in vs] + [('Summed tie strength', lab[v]) for v in vs])
    ns = ['Baseline reading, F versions, ties among L1 printers. Each printer is placed in the prefecture (CHGIS, 1580) of the printing place, or of the native place if there is no printing place. The share falls where the total grows faster than the prefecture; the summed strength shows the absolute change. The ten prefectures with the largest strength in L3 are listed; all prefectures in Supplementary data, sheet 府级构成.']
    return ('Table S2  Where tie strength lies, by prefecture', X, ns, dict(left=1, widths=[4.6] + [2.1] * (X.shape[1] - 1)))

def t_s3(D):
    A = rd(D, '实验结果', '推测比较', '附表_评分方案对照.csv')
    if A is None:
        return None
    A = A[A['组'] == '内部遮蔽基准(加权)']
    rows = []
    for (sch, note), g in A.groupby(['方案', '说明'], sort=False):
        g = g.set_index('k')
        cell = lambda k: f"{100 * g.at[k, '命中率']:.1f} ({100 * g.at[k, '下限95']:.1f}–{100 * g.at[k, '上限95']:.1f})" if k in g.index else '–'
        k0 = g.index.min()
        rows.append([note, cell(1), cell(5), cell(20), pct(g.at[k0, '真刻者在名单内的比例']), pct(g.at[k0, '第1名与主方案相同的比例'], 0)])
    X = pd.DataFrame(rows, columns=['Scoring scheme', 'Hit rate, top 1 (%)', 'Top 5 (%)', 'Top 20 (%)', 'Withheld printer among candidates (%)', 'Same top candidate as main (%)'])
    n = int(A['n'].max()) if len(A) else 0
    ns = [f'Masked validation in L1 ({n:,} records), weighted to the naturally verifiable cases; brackets: 95% CI from resampling printers. The first row is the scheme used in Figures 7 and 8. Rows differ in weights, geography (travel-time decay or same prefecture) and masking unit; hit rates hardly depend on the weights, because recovery depends on whether L1 holds evidence linking the book to its printer.']
    return ('Table S3  Alternative scoring schemes for the evidence score', X, ns, dict(left=1, widths=[9.0, 3.4, 3.4, 3.4, 3.4, 3.4]))

def t_s4(D):
    A = rd(D, '实验结果', '姓氏置换', '基准', '置换汇总_按姓.csv')
    if A is None:
        return None
    A = A[A['版本'] == 'L3_F']
    modes = [('global', 'Whole country'), ('period', 'Within 50-year periods'), ('province', 'Within provinces'), ('province_period', 'Provinces × periods')]
    modes = [(m, l) for m, l in modes if m in set(A['方式'])]
    if not modes:
        return None
    rows = []
    for m, l in modes:
        a = A[A['方式'] == m]
        more = int((a.get('比随机更聚(FDR<0.05)') == '是').sum()) if '比随机更聚(FDR<0.05)' in a else 0
        less = int((a['实际值所在百分位'] <= 2.5).sum())
        rows.append([l, f'{len(a):,}', str(more), str(less), str(int(a['置换次数'].max()))])
    X = pd.DataFrame(rows, columns=['Surnames shuffled', 'Surnames tested', 'More clustered than random (FDR < 0.05)', 'Less clustered than random (≤ 2.5th percentile)', 'Shuffles'])
    ns = ['L3, baseline reading. Surnames are shuffled among located printers within the stated unit; places, dates and records are kept. Tested: surnames with at least 3 located printers. Per-surname results in Supplementary data, sheet 按姓置换.']
    return ('Table S4  Same-surname clustering under four shuffling schemes', X, ns, dict(left=1))

def t_a1(D):
    S = rd(D, '版本对照', '敏感性总表.csv')
    if S is None or not (S['分叉'] == '基准').any():
        return None
    S = S.set_index(['分叉', '版本'])
    main = S.loc['基准', 'L3_F']
    m_st, m_g, m_t = (main['强度>=0.5边数'], main['强边相对L1倍数'], main['总强度相对L1倍数'])

    def rng(vals, f):
        vals = [v for v in vals if v == v]
        if not vals:
            return '–'
        lo, hi = (min(vals), max(vals))
        return f(lo) if abs(hi - lo) < 1e-09 else f'{f(lo)} to {f(hi)}' if '%' in f(lo) else f'{f(lo)}–{f(hi)}'
    dpc = lambda x: f'{x:+.0%}'.replace('+0%', '0%')
    mul = lambda x: f'{x:.1f}×'
    per = lambda x: f'{100 * x:.1f}%'

    def verdict(dst, grow, ref):
        if any((abs(g / ref - 1) > 0.2 for g in grow if g == g)):
            return 'Growth pattern changes'
        if any((abs(d) >= 0.1 for d in dst if d == d)):
            return 'Fewer or more strong ties; pattern unchanged'
        return 'Unchanged'
    rows = [['Main model', '—', f'{int(m_st):,}', mul(m_g), mul(m_t), per(main['L1范围_有边比例']), '—']]

    def fork_row(label, change, forks, strong_ok=True):
        fs = [f for f in forks if (f, 'L3_F') in S.index]
        if not fs:
            return
        L3 = [S.loc[f, 'L3_F'] for f in fs]
        dst = [r['强度>=0.5边数'] / m_st - 1 for r in L3] if strong_ok else []
        g = [r['强边相对L1倍数'] for r in L3]
        t = [r['总强度相对L1倍数'] for r in L3]
        rows.append([label, change, rng(dst, dpc) if strong_ok else 'not comparable', rng(g, mul) if strong_ok else '–', rng(t, mul), rng([r['L1范围_有边比例'] for r in L3], per), verdict(dst, g if strong_ok else t, m_g if strong_ok else m_t)])
    fork_row('Coarse place names', 'Prefecture- and region-level names (38 forms) not used for distance', ['排除粗粒度地名'])
    fork_row('Undated pairs', 'Pairs in which one printer has no date not counted', ['缺年代推断不计'])
    fork_row('Namesakes across generations', 'Printers active over more than 60 years left out of surname layers', ['排除跨代同名'])
    fork_row('Time window', '15 or 60 years instead of 30', ['参数_窗15_衰30_p30', '参数_窗60_衰30_p30'])
    fork_row('Time decay scale', '15 or 60 years instead of 30', ['参数_窗30_衰15_p30', '参数_窗30_衰60_p30'])
    fork_row('Surname-layer weight p', '0.15 or 0.45 instead of 0.3 (any time window)', [f for f in S.index.get_level_values(0).unique() if str(f).startswith('参数_') and (not str(f).endswith('p30'))], strong_ok=False)
    C_ = rd(D, '实验结果', '诊断', '候选组合诊断.csv')
    if C_ is not None:
        C_ = C_[C_['范围'] == 'L1范围']
        for alg, lab, ch in [('两层都取均值', 'Best place pair', 'Mean over all place pairs instead of the best pair')]:
            a = C_[C_['算法'] == alg].set_index('版本')
            if 'L3_F' in a.index and 'L1' in a.index:
                st = a.at['L3_F', '强度>=0.5边数']
                g = st / a.at['L1', '强度>=0.5边数']
                d = st / m_st - 1
                rows.append([lab, ch, dpc(d), mul(g), '–', '–', verdict([d], [g], m_g)])
    W = rd(D, '实验结果', '诊断', '水路依赖诊断.csv')
    if W is not None:
        W = W[W['范围'] == 'L1范围']
        ds, gs = ([], [])
        for k in ('水路小时×2', '水路小时×5'):
            a = W[W['项目'] == k].set_index('版本')
            if 'L3_F' in a.index and 'L1' in a.index:
                st = a.at['L3_F', '强度>=0.5边数']
                ds.append(st / m_st - 1)
                gs.append(st / a.at['L1', '强度>=0.5边数'])
        if ds:
            rows.append(['Water travel', 'Water hours × 2 or × 5', rng(ds, dpc), rng(gs, mul), '–', '–', verdict(ds, gs, m_g)])
    X = pd.DataFrame(rows, columns=['Check', 'What was changed', 'Strong ties in L3, vs main', 'Growth L1 → L3, strong ties', 'Growth L1 → L3, total strength', 'Printers with ≥ 1 tie, L3', 'Result'])
    X = X[['Check', 'What was changed', 'Result'] + [c for c in X.columns if c not in ('Check', 'What was changed', 'Result')]]
    ns = ['Each check changes one modelling choice and keeps all others as in the main model; versions L1 to L3 (F), baseline reading, ties among L1 printers. Strong tie = strength ≥ 0.5. Growth = value in L3 ÷ value in L1. With a different surname-layer weight p the line at 0.5 means something else, so strong ties are not compared and the total strength is used instead. Result: "Growth pattern changes" if growth differs from the main model by more than 20%; "Fewer or more strong ties" if strong ties in L3 differ by 10% or more. The one choice that does change the growth, reading tool-written printing places as native places, is the subject of Table 4 and Figure 6, not a robustness check. Two ranges show the two settings tried. Details: Supplementary data, sheet 敏感性总表.']
    return ('Table S5  Robustness of the main results to modelling choices', X, ns, dict(left=3, widths=[3.6, 6.2, 4.6, 2.9, 2.8, 2.8, 2.6]))
XLSX = [('版本汇总_基准', '版本对照/基准/汇总.csv', '06: 19 个版本的全部指标, 基准读法'), ('版本汇总_只作籍贯', '版本对照/补地只作籍贯/汇总.csv', '06: 同上, 补地只作籍贯'), ('府级构成', '版本对照/基准/府级构成.csv', '06: 各府人数与强度(L1 范围 / 新增刻者 / 全网)'), ('前20名单', '版本对照/基准/前20名单.csv', '06: 各版本强度前 20 名'), ('变化归因', '版本对照/基准/变化归因汇总.csv', '06: 相对 L1 各层强度的变化'), ('关系重合_全部', '版本对照/基准/边集重合_全部.csv', '06: 19 × 19 关系集合 Jaccard(全部存储的关系)'), ('关系重合_可画', '版本对照/基准/边集重合_可画.csv', '06: 同上, 可画的关系'), ('F到R人名变化', '版本对照/基准/F到R人名变化.csv', '06: F 与 R 版本逐条记录的刻者名差异'), ('边表质量', '边表/质量汇总.csv', '05: 各版本边数、可画边、硬检查'), ('置换汇总_基准', '实验结果/姓氏置换/基准/置换汇总.csv', '08: 姓氏置换, 网络指标'), ('置换汇总_只作籍贯', '实验结果/姓氏置换/补地只作籍贯/置换汇总.csv', '08: 同上, 补地只作籍贯'), ('按姓置换_基准', '实验结果/姓氏置换/基准/置换汇总_按姓.csv', '08: 每个姓的 z、百分位、FDR'), ('按姓置换_只作籍贯', '实验结果/姓氏置换/补地只作籍贯/置换汇总_按姓.csv', '08: 同上, 补地只作籍贯'), ('评分方案对照', '实验结果/推测比较/附表_评分方案对照.csv', '10: 附表 S3 的明细'), ('分数段例子', '实验结果/推测比较/分数档例子.csv', '10: 图 7 (a) 每段 5 条猜对、5 条猜错'), ('递进一致率', '实验结果/推测比较/递进一致率.csv', '10: 图 7 (c) 的数据'), ('预测逐条_L3', '实验结果/推测比较/预测_逐条_L3_F.csv', '10: 图 8 全部推测(按分数排序), 供查证'), ('预测逐条_L3_R', '实验结果/推测比较_R/预测_逐条_L3_R.csv', '10 --set R: R 版本'), ('敏感性总表', '版本对照/敏感性总表.csv', '10_diagnostics: 附表 S5 的明细(每个分叉 × 主链 4 版本)'), ('候选组合诊断', '实验结果/诊断/候选组合诊断.csv', '10_diagnostics: 取最好一对地点 vs 取均值'), ('水路依赖诊断', '实验结果/诊断/水路依赖诊断.csv', '10_diagnostics: 水路耗时放慢后的强关系'), ('遮蔽汇总', '实验结果/遮蔽/基准/遮蔽汇总.csv', '08 --mask: L1 能定位的人是否随机的一小撮'), ('未配准地名', '图/附表_未配准地名.csv', '09j: 没有配准的地名(省治粗粒度 / 未匹配 / 非地名)'), ('未归府坐标', '版本对照/基准/未归府坐标.csv', '06: 不落在 1580 年任何府内的坐标点'), ('刻者网络指标', '图/附表_刻者网络指标.csv', '11: 每位有边刻者的强度、名次、读法敏感度等')]
_ILLEGAL = None
XL_MAX_ROWS = 1048575

def _clean(X):
    import re
    global _ILLEGAL
    _ILLEGAL = _ILLEGAL or re.compile('[\\x00-\\x08\\x0b\\x0c\\x0e-\\x1f]')
    X = X.copy()
    for c in X.columns[X.dtypes == object]:
        X[c] = X[c].map(lambda v: _ILLEGAL.sub('', v)[:32000] if isinstance(v, str) else v)
    cut = len(X) > XL_MAX_ROWS
    return (X.head(XL_MAX_ROWS) if cut else X, cut)

def _engine():
    for e in ('openpyxl', 'xlsxwriter'):
        try:
            __import__(e)
            return e
        except ImportError:
            pass
    import subprocess
    print('  [提示] 没有 openpyxl, 自动安装 …')
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'openpyxl'])
    return 'openpyxl'

def write_xlsx(D, path):
    rows, frames = ([], [])
    for sh, rel, note in XLSX:
        f = os.path.join(D, *rel.split('/'))
        if not os.path.exists(f):
            rows.append(dict(工作表=sh, 来源=rel, 说明=note, 行数='(缺)'))
            continue
        try:
            X, cut = _clean(pd.read_csv(f, encoding='utf-8-sig', low_memory=False))
        except Exception as e:
            print(f'  [出错, 跳过该表] {sh}: 读 {rel} 失败: {e}')
            rows.append(dict(工作表=sh, 来源=rel, 说明=note, 行数=f'(读取出错: {e})'))
            continue
        frames.append((sh[:31], X))
        rows.append(dict(工作表=sh, 来源=rel, 说明=note + (f'(超出 Excel 行数上限, 只放前 {XL_MAX_ROWS} 行)' if cut else ''), 行数=len(X)))
    eng = _engine()
    bad = []
    with pd.ExcelWriter(path, engine=eng) as w:
        for sh, X in frames:
            try:
                X.to_excel(w, sheet_name=sh, index=False)
            except Exception as e:
                print(f'  [出错, 跳过该表] {sh}: {type(e).__name__}: {e}')
                bad.append(sh)
                for r in rows:
                    if r['工作表'][:31] == sh:
                        r['行数'] = f'(写出出错: {type(e).__name__})'
        pd.DataFrame(rows).to_excel(w, sheet_name='说明', index=False)
        try:
            w.book.move_sheet('说明', offset=-len(w.book.sheetnames) + 1) if eng == 'openpyxl' else None
        except Exception:
            pass
    print(f'已写出: {path}({len(frames) - len(bad)} 张工作表' + (f"; 出错跳过 {len(bad)} 张: {', '.join(bad)}" if bad else '') + ')')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    blocks = []
    for f in (t_s1, t_s2, t_s3, t_s4, t_a1):
        try:
            b = f(D)
            if b is None:
                print(f'  [提示] {f.__name__}: 缺输入, 跳过')
            else:
                blocks.append(b)
        except Exception as e:
            import traceback
            print(f'  [出错, 跳过] {f.__name__}: {type(e).__name__}: {e}')
            traceback.print_exc()
    ok = True
    if blocks:
        path = os.path.join(od, '附表.docx')
        try:
            T.write_docx(blocks, path)
            print(f'已写出: {path}({len(blocks)} 张表)')
        except PermissionError:
            import time
            path = os.path.join(od, f"附表_{time.strftime('%Y%m%d_%H%M')}.docx")
            T.write_docx(blocks, path)
            print(f'  [注意] 附表.docx 正在被占用(多半是在 Word 里打开), 另存为: {path}')
        except ImportError:
            print('  [出错] 没有 python-docx(pip install python-docx)')
            ok = False
        except Exception:
            import traceback
            print('  [出错] 附表.docx 写出失败, 详细信息:')
            traceback.print_exc()
            ok = False
    try:
        write_xlsx(D, os.path.join(od, '补充数据.xlsx'))
    except PermissionError:
        import time
        alt = os.path.join(od, f"补充数据_{time.strftime('%Y%m%d_%H%M')}.xlsx")
        print(f'  [注意] 补充数据.xlsx 正在被占用(多半是在 Excel 里打开), 另存为: {alt}')
        try:
            write_xlsx(D, alt)
        except Exception:
            import traceback
            traceback.print_exc()
            ok = False
    except Exception:
        import traceback
        print('  [出错] 补充数据.xlsx 写出失败, 详细信息:')
        traceback.print_exc()
        ok = False
    return 0 if ok else 1
if __name__ == '__main__':
    sys.exit(main() or 0)
