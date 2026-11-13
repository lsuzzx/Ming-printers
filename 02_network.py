# ===== new_layers.py =====
import os
import re
import math
import itertools
from collections import defaultdict
import pandas as pd
import author_names as AN
P_TRIAD_FOCUS, P_TRIAD_NOFOCUS, CAP_TRIAD_FOCUS, CAP_TRIAD_NOFOCUS, TRIAD_K_MAX = (0.1, 0.05, 0.3, 0.15, 3)
P_AUTHOR, CAP_AUTHOR = (0.1, 0.3)
P_RIVAL, CAP_RIVAL = (0.05, 0.15)
TAU_NEW = 12.0
P_CUTTER, CAP_CUTTER = (0.1, 0.3)
FULL_N = 10
NEW_COLS = ['同伴之伴', '同时代著者', '同书异版', '共用刊工']
CUTTER_FILE = os.path.join('刊工', '刊工_最终.csv')
CUTTER_FILE_QU = os.path.join('刊工', '瞿书刊工_最终.csv')
ENABLED = {c: True for c in NEW_COLS}

def thin(n):
    return min(1.0, FULL_N / max(n - 1, 1))

def noisy_or(ps):
    q = 1.0
    for p in ps:
        q *= 1.0 - p
    return 1.0 - q

def ming_authors(author, dynasty, norm=lambda s: s):
    return frozenset((norm(n) for n in AN.ming_only(author, dynasty)))
_PRE = re.compile('^(新刻|新刊|重刻|重刊|新鐫|新鍥|校正|重訂|增訂|新編|合刻|新板|京本|鼎鐫|鐫|刻|精刻|重校|新校|增補|合刊)+')
_SUF = re.compile('(合刻|合刊|全集|集|選|註|注|評林|批評)$')

def title_core(t):
    t = re.sub('[\\s\\d一二三四五六七八九十百卷附錄續集首末()（）〔〕\\[\\]·,，、]', '', str(t))
    return _SUF.sub('', _PRE.sub('', t))

def life_factor(lo, hi, ys):
    if not ys:
        return 1.0
    g = min((0 if lo <= y <= hi else min(abs(y - lo), abs(y - hi)) for y in ys))
    return 1.0 if g <= 30 else math.exp(-(g - 30) / 30.0)

def load_author_cbdb(data_dir, norm, map_point=lambda p: p):
    f = os.path.join(data_dir, '著者_CBDB.csv')
    if not os.path.exists(f):
        return {}
    T = pd.read_csv(f, encoding='utf-8-sig')
    T = T[T['匹配'].isin(['高', '中(未核年代)'])]
    out = {}
    for r in T.itertuples():
        lo = int(r.活动起) if r.活动起 == r.活动起 else None
        hi = int(r.活动止) if r.活动止 == r.活动止 else None
        pt = map_point((float(r.籍贯经度), float(r.籍贯纬度))) if r.籍贯经度 == r.籍贯经度 else None
        out[norm(r.著者)] = (lo, hi if lo is not None else None, pt)
    return out

def cutter_sources(version):
    v = version or ''
    src = []
    if v.startswith('L2c') or v.startswith('L3') or (not v):
        src.append('李书')
    if v.startswith('L2a') or v.startswith('L3') or (not v):
        src.append('瞿书')
    return src

def has_cutters(version):
    return bool(cutter_sources(version))

def load_cutters(data_dir, norm, version=None):
    out, found = (defaultdict(set), False)
    for src in cutter_sources(version):
        f = os.path.join(data_dir, CUTTER_FILE if src == '李书' else CUTTER_FILE_QU)
        if not os.path.exists(f):
            continue
        found = True
        F = pd.read_csv(f, dtype=str, low_memory=False)
        F = F[(F['时段'] == '明') & (F['全名'] == 'True') & (F['身份'] == '刻工') & F['版本ID'].notna()]
        col = 'key' if src == '瞿书' else '刻工'
        for o, k in zip(F['版本ID'], F[col]):
            k = str(k)
            tail = re.search('#\\d+$', k)
            out[o].add(norm(k[:tail.start()]) + tail.group(0) if tail else norm(k))
    return out if found else None

def _pair(a, b):
    return (a, b) if a < b else (b, a)

def build_layers(R, ctx):
    tf, dist, so, log = (ctx['time_factor'], ctx['dist'], ctx['surname_only'], ctx['log'])
    out = defaultdict(dict)
    stats = {}
    places = defaultdict(list)
    P = R[~R['person'].map(so)]
    _gc = {}

    def t_min(la, lb):
        best, bp = (None, None)
        for x_ in la:
            for y_ in lb:
                if x_ == y_:
                    return (0.0, (x_, y_))
                k_ = (x_, y_) if x_ < y_ else (y_, x_)
                if k_ not in _gc:
                    _gc[k_] = dist(x_, y_)
                t_ = _gc[k_]
                if t_ is not None and (best is None or t_ < best):
                    best, bp = (t_, (x_, y_))
        return (best, bp)

    def geo(la, lb, a, b):
        la, lb = ([x_ for x_ in la if x_ is not None], [x_ for x_ in lb if x_ is not None])
        if not (la and lb):
            return (0.0, None)
        t_, bp = t_min(la, lb)
        return (0.0, None) if t_ is None else (math.exp(-t_ / TAU_NEW), bp)
    yrs = lambda rows: sorted({int(y) for y in rows if y is not None and y == y})
    if ENABLED['同伴之伴']:
        fact_n = ctx['fact_n']
        nb = defaultdict(dict)
        for (a, b), n in fact_n.items():
            nb[a][b] = n
            nb[b][a] = n
        kkd_pts = R.dropna(subset=['kkd']).groupby('person')['kkd'].agg(set).to_dict()
        years = R.dropna(subset=['year']).groupby('person')['year'].agg(lambda s: sorted({int(x) for x in s})).to_dict()
        acc = defaultdict(list)
        for b, ns in nb.items():
            if so(b) or len(ns) < 2:
                continue
            th = thin(len(ns))
            for a, c in itertools.combinations(sorted(ns), 2):
                if _pair(a, c) in fact_n:
                    continue
                acc[a, c].append((b, min(ns[a], ns[c], TRIAD_K_MAX), th))
        n = 0
        for (a, c), bs in acc.items():
            shared = kkd_pts.get(a, set()) & kkd_pts.get(c, set())
            focus = bool(shared)
            p = P_TRIAD_FOCUS if focus else P_TRIAD_NOFOCUS
            h, _ = tf(years.get(a), years.get(c))
            if focus:
                x_ = sorted(shared)[0]
                gp = (x_, x_)
            else:
                g_, gp = geo(kkd_pts.get(a, ()), kkd_pts.get(c, ()), a, c)
                h *= g_
            w = noisy_or([(1 - (1 - p) ** k) * th for _b, k, th in bs]) * h
            w = min(w, CAP_TRIAD_FOCUS if focus else CAP_TRIAD_NOFOCUS)
            if gp:
                places[a, c].append((w, gp))
            if w >= ctx['store_min']:
                out[a, c].update(同伴之伴=w, 同伴之伴桥='、'.join(sorted((b for b, _k, _t in bs)))[:120], 同伴之伴桥数=len(bs), 同伴之伴焦点='是' if focus else '')
                n += 1
        stats['同伴之伴'] = n
        log(f'  同伴之伴: {n} 对(桥 = 明面关系、非仅姓节点; 有共同刊刻地 p = {P_TRIAD_FOCUS}, 否则 {P_TRIAD_NOFOCUS} × 地理(τ = {TAU_NEW:g}h); k ≤ {TRIAD_K_MAX}; 桥连 > {FULL_N + 1} 人时摊薄; 封顶 {CAP_TRIAD_FOCUS}/{CAP_TRIAD_NOFOCUS})')
    if ENABLED['同时代著者']:
        by = defaultdict(lambda: defaultdict(list))
        first = ctx['author_first']
        acb = ctx.get('author_cbdb') or {}
        home_max = {}
        for p, base, au, y, kk in zip(P['person'], P['base'], P['author_set'], P['year'], P['kkd']):
            for x in au:
                by[x][p].append((base, y, kk))
        parts = defaultdict(list)
        for x, d in by.items():
            if len(d) < 2:
                continue
            th = thin(len(d))
            for a, b in itertools.combinations(sorted(d), 2):
                ba, bb = ({r[0] for r in d[a]}, {r[0] for r in d[b]})
                if ba == bb and len(ba) == 1:
                    continue
                h, _ = tf(yrs((r[1] for r in d[a])), yrs((r[1] for r in d[b])))
                cb = acb.get(x)
                if cb and cb[0] is not None:
                    ha, hb = (life_factor(cb[0], cb[1], yrs((r[1] for r in d[a]))), life_factor(cb[0], cb[1], yrs((r[1] for r in d[b]))))
                else:
                    f0 = [first[x]] if x in first else None
                    ha, _ = tf(f0, yrs((r[1] for r in d[a])))
                    hb, _ = tf(f0, yrs((r[1] for r in d[b])))
                g_, gp = geo([r[2] for r in d[a]], [r[2] for r in d[b]], a, b)
                home = 0.0
                if cb and cb[2] is not None and (g_ > 0) and (x not in (a, b)):
                    ta, _p = t_min([cb[2]], [r[2] for r in d[a] if r[2] is not None])
                    tb, _p = t_min([cb[2]], [r[2] for r in d[b] if r[2] is not None])
                    if ta is not None and tb is not None:
                        home = math.exp(-max(ta, tb) / TAU_NEW)
                v_ = P_AUTHOR * h * ha * hb * th * g_ * (1.0 + home)
                home_max[a, b] = max(home_max.get((a, b), 0.0), home)
                parts[a, b].append((x, v_))
                if gp:
                    places[a, b].append((v_, gp))
        n = 0
        for k, lst in parts.items():
            w = min(noisy_or([v for _x, v in lst]), CAP_AUTHOR)
            if w >= ctx['store_min']:
                out[k].update(同时代著者=w, 同时代著者名='、'.join(sorted((x for x, _v in lst)))[:120], 同时代著者数=len(lst), 著者籍贯加成=round(home_max.get(k, 0.0), 4))
                n += 1
        stats['同时代著者'] = n
        n_home = sum((1 for k in parts if home_max.get(k, 0) >= 0.05 and k in out and ('同时代著者' in out[k])))
        log(f'  同时代著者: {n} 对(明代著者 {len(by)} 位, 有 ≥ 2 刻者的 {sum((len(d) >= 2 for d in by.values()))} 位; CBDB 有年代 / 籍贯的 {sum((1 for x in by if acb.get(x) and acb[x][0] is not None))} / {sum((1 for x in by if acb.get(x) and acb[x][2] is not None))} 位; 每位 {P_AUTHOR} × h × 地理(τ = {TAU_NEW:g}h) × (1 + 著者籍贯加成) × 摊薄, 封顶 {CAP_AUTHOR}; 籍贯加成 ≥ 0.05 的 {n_home} 对)')
    if ENABLED['同书异版']:
        T = P.assign(core=P['title_raw'].map(title_core))
        T = T[T['core'].str.len() >= 2]
        parts = defaultdict(list)
        for core, g in T.groupby('core'):
            ppl = g.groupby('person')
            if len(ppl) < 2:
                continue
            th = thin(len(ppl))
            recs = {p: list(zip(gp['base'], gp['year'], gp['kkd'], gp['author_set'])) for p, gp in ppl}
            for a, b in itertools.combinations(sorted(recs), 2):
                best = 0.0
                for ba, ya, ka, aa in recs[a]:
                    for bb, yb, kb, ab in recs[b]:
                        if ba == bb or (aa and ab and (not aa & ab)):
                            continue
                        h, _ = tf(yrs([ya]), yrs([yb]))
                        g_, gp = geo([ka], [kb], a, b)
                        if gp and h * g_ > 0:
                            places[a, b].append((P_RIVAL * h * g_ * th, gp))
                        best = max(best, h * g_)
                if best > 0:
                    parts[a, b].append((core, P_RIVAL * best * th))
        n = 0
        for k, lst in parts.items():
            w = min(noisy_or([v for _c, v in lst]), CAP_RIVAL)
            if w >= ctx['store_min']:
                out[k].update(同书异版=w, 同书异版题名='、'.join(sorted((c for c, _v in lst)))[:120], 同书异版数=len(lst))
                n += 1
        stats['同书异版'] = n
        log(f'  同书异版: {n} 对(每部 {P_RIVAL} × h × 地理(τ = {TAU_NEW:g}h) × 摊薄, 封顶 {CAP_RIVAL})')
    if ENABLED['共用刊工'] and has_cutters(ctx['version']):
        cut = load_cutters(ctx['data_dir'], ctx['norm'], ctx['version'])
        if cut is None:
            log(f'  [提示] 未找到 {CUTTER_FILE}(run_kangong.py 的输出), 共用刊工层跳过')
        else:
            by = defaultdict(lambda: defaultdict(list))
            for p, e, y, kk in zip(P['person'], P['base'], P['year'], P['kkd']):
                for c in cut.get(e, ()):
                    by[c][p].append((e, y, kk))
            parts = defaultdict(list)
            for c, d in by.items():
                if len(d) < 2:
                    continue
                th = thin(len(d))
                for a, b in itertools.combinations(sorted(d), 2):
                    ea, eb = ({r[0] for r in d[a]}, {r[0] for r in d[b]})
                    if ea == eb and len(ea) == 1:
                        continue
                    h, _ = tf(yrs((r[1] for r in d[a])), yrs((r[1] for r in d[b])))
                    g_, gp = geo([r[2] for r in d[a]], [r[2] for r in d[b]], a, b)
                    v_ = P_CUTTER * h * th * g_
                    parts[a, b].append((c, v_))
                    if gp:
                        places[a, b].append((v_, gp))
            n = 0
            for k, lst in parts.items():
                w = min(noisy_or([v for _c, v in lst]), CAP_CUTTER)
                if w >= ctx['store_min']:
                    out[k].update(共用刊工=w, 共用刊工名='、'.join(sorted((c for c, _v in lst)))[:120], 共用刊工数=len(lst))
                    n += 1
            stats['共用刊工'] = n
            log(f'  共用刊工: {n} 对(刊工 {len(by)} 人与本版本刻者相连, 服务 ≥ 2 刻者的 {sum((len(d) >= 2 for d in by.values()))} 人; 每位 {P_CUTTER} × h × 地理(τ = {TAU_NEW:g}h) × 摊薄, 封顶 {CAP_CUTTER})')
    for k in out:
        c = places.get(k)
        if c:
            best = max(c, key=lambda q: q[0])[1]
            out[k]['关系地A'] = f'{best[0][0]:.6f},{best[0][1]:.6f}'
            out[k]['关系地B'] = f'{best[1][0]:.6f},{best[1][1]:.6f}'
    return (out, stats)

def author_first(ALL):
    out = {}
    for au, y in zip(ALL['author_set'], ALL['year']):
        if y is None or y != y:
            continue
        for x in au:
            if x not in out or y < out[x]:
                out[x] = int(y)
    return out


# ===== 04_build_edges.py =====
import os
import re
import sys
import math
import argparse
import itertools
from collections import defaultdict
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lookup_distance import DistanceIndex
import model_variants as MV
import author_names as AN
import trip_days as TD
import new_layers as NL
try:
    from opencc import OpenCC
except ImportError:
    import subprocess
    print('未找到 opencc, 正在自动安装 opencc-python-reimplemented ...', flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'opencc-python-reimplemented'])
    from opencc import OpenCC
_S2T = OpenCC('s2t').convert
DATA_DIR = 'E:\\MINGDATA'
FORKS = ('基准', '收紧', '补地只作籍贯', '排除粗粒度地名', '缺年代推断不计', '排除跨代同名')
NOYEAR_FORK = '缺年代推断不计'
SPAN_FORK = '排除跨代同名'
SPAN_MAX = 60
TOOL_PLACE_FORK = '补地只作籍贯'
COARSE_FORK = '排除粗粒度地名'
COARSE_LIST = '粗粒度地名清单.csv'
_COARSE = None

def coarse_names():
    global _COARSE
    if _COARSE is None:
        p = os.path.join(DATA_DIR, COARSE_LIST)
        if os.path.exists(p):
            t = pd.read_csv(p, encoding='utf-8-sig', dtype=str).fillna('')
            mc = [c for c in t.columns if c.startswith(('人工确认', '本敏感性中排除'))]
            mark = t[mc[0]].str.strip() if mc else pd.Series('', index=t.index)
            auto = t['建议'].str.startswith('建议排除')
            ex = (mark == '1') | (mark != '0') & (mark != '1') & auto
            _COARSE = set(t.loc[ex, '原写法'])
        else:
            _COARSE = set()
    return _COARSE
FORK = '基准'
OUT_ROOT = os.path.join(DATA_DIR, '边表', FORK)
TEST_VERSION = 'L1'
SURNAME_ONLY_SUFFIX = ('', '家', '家塾', '家墊')
PARAM_FORK_RE = re.compile('^参数_窗(\\d+)_衰(\\d+)_p(\\d+)$')

def use_fork(fork, data_dir=None):
    global FORK, OUT_ROOT, DATA_DIR, TIME_FREE_YEARS, TIME_DECAY_YEARS, P_SURNAME_JG, P_SURNAME_KKD
    global P_SAME_CITY, CITY_FULL_N, P_FELLOW_EXTRA, FELLOW_FULL_N
    pm = PARAM_FORK_RE.match(fork)
    if fork not in FORKS and (not pm) and (not MV.is_variant(fork)):
        sys.exit(f"未知分叉 {fork}; 可选: {', '.join(FORKS)}, 参数_窗<年>_衰<年>_p<百分数>, 或 {', '.join(MV.VARIANTS)}")
    if data_dir:
        DATA_DIR = data_dir
    TIME_FREE_YEARS, TIME_DECAY_YEARS, P_SURNAME_JG, P_SURNAME_KKD = (30, 30, 0.3, 0.3)
    P_SAME_CITY, CITY_FULL_N, P_FELLOW_EXTRA, FELLOW_FULL_N = (0.05, 10, 0.25, 10)
    if pm:
        TIME_FREE_YEARS, TIME_DECAY_YEARS = (int(pm.group(1)), int(pm.group(2)))
        P_SURNAME_JG = P_SURNAME_KKD = int(pm.group(3)) / 100.0
    MV.apply(sys.modules[__name__], fork, DATA_DIR)
    FORK = fork
    OUT_ROOT = os.path.join(DATA_DIR, '边表', fork)
VERSION_FILES = {'L1': 'L1_三字段配准_拆行版_坐标v3.csv', 'L2a_F': 'L2a_F_三字段配准_拆行版_坐标v3.csv', 'L2a_R': 'L2a_R_三字段配准_拆行版_坐标v3.csv', 'L2b_F': 'L2b_F_三字段配准_拆行版_坐标v3.csv', 'L2b_R': 'L2b_R_三字段配准_拆行版_坐标v3.csv', 'L2c_F': 'L2c_F_三字段配准_拆行版_坐标v3.csv', 'L2c_R': 'L2c_R_三字段配准_拆行版_坐标v3.csv', 'L3_F': 'L3_F_三字段配准_拆行版_坐标v3.csv', 'L3_R': 'L3_R_三字段配准_拆行版_坐标v3.csv', 'L1_CBDB_F': 'L1_CBDB_F_拆行版_坐标v3.csv', 'L1_CBDB_R': 'L1_CBDB_R_拆行版_坐标v3.csv', 'L2a_F_CBDB': 'L2a_F_CBDB_拆行版_坐标v3.csv', 'L2a_R_CBDB': 'L2a_R_CBDB_拆行版_坐标v3.csv', 'L2b_F_CBDB': 'L2b_F_CBDB_拆行版_坐标v3.csv', 'L2b_R_CBDB': 'L2b_R_CBDB_拆行版_坐标v3.csv', 'L2c_F_CBDB': 'L2c_F_CBDB_拆行版_坐标v3.csv', 'L2c_R_CBDB': 'L2c_R_CBDB_拆行版_坐标v3.csv', 'L3_F_CBDB': 'L3_F_CBDB_拆行版_坐标v3.csv', 'L3_R_CBDB': 'L3_R_CBDB_拆行版_坐标v3.csv'}
P_CO_PRINT = 0.9
P_SHOP = 0.9
P_SURNAME_JG = 0.3
P_SURNAME_KKD = 0.3
TAU_SHOP = 24.0
SHOP_MAX_H = 24.0
TAU_SURNAME_JG = 24.0
TAU_SURNAME_KKD = 12.0
MAX_K = 3
TIME_FREE_YEARS = 30
TIME_DECAY_YEARS = 30
TIME_FOR_SHOP = False
P_SAME_CITY = 0.05
CITY_FULL_N = 10
MODEL_TAG = '2026-10-29 CBDB 刻者匹配修正(只有姓 / 女性不配; 生于明而 CBDB 记为清者补配, 如 毛晉) + 2026-10-26 距离衰减改按行程日(路程书日程: 陆 43 km/日按坡度折小时、水 60 km/日、换乘 10 h/日; 当量 8 h/日, τ 24h≡3 日、12h≡1.5 日) + 2026-10-20b 长江等宽阔江面按内河 + 上下船候风 4h(距离矩阵重算) + 刻者栏非人名(地名、藩府、别号)不作人 + 海路不走(成本面外海与疆域外不通, 距离矩阵重算; 无陆路可达的地点对不建边) + 著者清理 + 著者 CBDB(只在 CBDB 版本; 自刻不加籍贯加成) + 九层(新四层须两边书有刊刻地, 沿成本距离衰减 12h; 同书坊限 24h): 原五层(同乡加成提到 0.25, 同城同乡封顶 0.3) + 同伴之伴 / 同时代著者(仅明代, 30 年定律) / 同书异版 / 共用刊工(李书进含 L2c、瞿书版刻辞典刻工 10-20 起进含 L2a 的版本); L3 合并顺序按字段'
CITY_COUNT_FILE = '全项目_地点人数.csv'
P_FELLOW_EXTRA = 0.25
FELLOW_FULL_N = 10
FELLOW_COUNT_FILE = '全项目_地点同乡人数.csv'
STORE_MIN = 0.001
DRAW_MIN = 0.05
TAU_GRID = [6, 12, 24, 48, 96]
PATH_SPLIT_FILE = os.path.join(DATA_DIR, '全项目_地点对_水陆拆分.csv')
DAY_KM_LAND = 43.0
DAY_KM_WATER = 60.0
TRANSFER_H_PER_DAY = 10.0
FARE_BOAT_PER_KM = 0.00022
FARE_LAND_PER_KM = 0.0
LODGING_PER_NIGHT = 0.03
COMPOUND_SURNAMES = {'歐陽', '司馬', '諸葛', '上官', '皇甫', '東方', '夏侯', '尉遲', '公孫', '長孫', '慕容', '令狐', '宇文', '聞人', '澹臺', '南宮', '西門', '万俟', '司徒', '司空', '端木', '鍾離', '呼延', '赫連', '軒轅', '太史', '申屠', '濮陽', '淳于', '單于'}
NON_PERSON_HINT = re.compile('^(釋|沙門|僧)|(山人|居士|道人|道者|主人|主者|世家|老人)$|(使司|王府|太后|府學|縣學|儒學|書林|書坊|山房|書屋|精舍|草堂|堂|齋|閣|館|按察|布政|巡按|兵備|知府|知縣|提學|副使|僉事|參政|御史|\\d)')
NON_PERSON_HINT_LONG = re.compile('(司|府|縣|寺|院|觀|宮|藩|刻|刊|梓)')
SHOP_SUFFIX = re.compile('(堂|齋|閣|樓|館|軒|居|房|屋|舍|坊|院|林|社|庵|亭|園|室|藩|府|莊|塾|廬|山房)$')
GENERIC_SHOPS = {'家塾', '家刻', '書林', '書坊', '書肆', '書院', '家塾本'}

def log(*a):
    print(*a, flush=True)
KEEP_CHARS = set('余于范郁游云党种朴岳后干台冲丑吁适谷姜仇曾周沈席卜折松')

def norm(s):
    s = re.sub('[\\s“”"\\\'「」『』]', '', str(s))
    return ''.join((ch if ch in KEEP_CHARS else _S2T(ch) for ch in s))
NONPERSON_EXTRA = {'雲林', '吳門', '吴门', '云林', '武林', '虎林', '錢塘', '金陵', '建邑', '閩中', '書林', '書坊', '坊刻'}
FU_RE = re.compile('^[一-鿿]府$')
_NP = {}
NONPERSON_HITS = {}

def _nonperson_sets():
    if 'places' not in _NP:
        pl = set()
        f = os.path.join(DATA_DIR, '全项目_地名对照表.csv')
        if os.path.exists(f):
            T = pd.read_csv(f, encoding='utf-8-sig')
            pl = {norm(x) for x in T['地名'].dropna().astype(str) if 2 <= len(str(x)) <= 4}
        keep, extra = (set(), {norm(x) for x in NONPERSON_EXTRA})
        f2 = os.path.join(DATA_DIR, '非人名_人工.csv')
        if os.path.exists(f2):
            M = pd.read_csv(f2, encoding='utf-8-sig')
            for n, how in zip(M['名字'].astype(str), M['处理'].astype(str)):
                (keep if how.strip() == '保留' else extra).add(norm(n))
        _NP.update(places=pl, keep=keep, extra=extra)
    return _NP

def nonperson_reason(name):
    if not name:
        return None
    S = _nonperson_sets()
    if name in S['keep']:
        return None
    if name in S['extra']:
        return '手工名单(地名别号等)'
    if FU_RE.match(name):
        return '藩府(机构)'
    if name in S['places']:
        return '与地名相同'
    return None

def person_name(raw):
    if not isinstance(raw, str) or not raw.strip():
        return None
    p = norm(raw)
    why = nonperson_reason(p)
    if why:
        NONPERSON_HITS.setdefault((p, why), 0)
        NONPERSON_HITS[p, why] += 1
        return None
    return p

def shop_key(raw):
    s = norm(raw)
    m = re.match('^.*?[（(](.+?)[）)]$', s)
    if m:
        s = m.group(1)
    if s in GENERIC_SHOPS or not SHOP_SUFFIX.search(s):
        return None
    return s

def build_surname_index(person_keys):
    clean = [p for p in person_keys if 2 <= len(p) <= 3 and '氏' not in p and (not NON_PERSON_HINT.search(p[2:] if p[:2] in COMPOUND_SURNAMES else p))]
    freq = defaultdict(int)
    for p in clean:
        freq[p[:2] if p[:2] in COMPOUND_SURNAMES else p[0]] += 1
    common = {s for s, c in freq.items() if c >= 3} | COMPOUND_SURNAMES
    surname, review = ({}, [])
    for p in person_keys:
        if len(p) == 1:
            surname[p] = p
            continue
        if re.fullmatch('.氏', p) or (re.fullmatch('(..)氏', p) and p[:2] in COMPOUND_SURNAMES):
            surname[p] = p[:-1]
            continue
        body = p[2:] if p[:2] in COMPOUND_SURNAMES else p
        if '氏' not in p and (NON_PERSON_HINT.search(body) or (len(p) >= 4 and NON_PERSON_HINT_LONG.search(body))):
            review.append((p, '', '像号/机构/官衔/僧道, 不自动给姓'))
            continue
        if '氏' in p:
            xs = [m.start() for m in re.finditer('氏', p)]
            cand = p[xs[0] - 1] if xs[0] >= 1 else ''
            if len(p) == 3 and p.endswith('氏') and (p[0] in common) and (p[1] in common):
                review.append((p, '', '"甲乙氏"(如林楊氏): 夫姓/本姓无法判断'))
            elif cand in common and len(p) <= 4:
                surname[p] = cand
            else:
                review.append((p, cand, '含"氏"但结构不规整'))
            continue
        head = p[:2] if p[:2] in COMPOUND_SURNAMES else p[0]
        if head in common and len(p) <= 3:
            surname[p] = head
        elif len(p) == 4 and p[:2] in COMPOUND_SURNAMES:
            surname[p] = p[:2]
        elif len(p) == 3 and freq.get(p[1], 0) >= 10:
            review.append((p, p[1], '首字不是常见姓、第二字是常见姓, 疑似分割错误(如"建劉君麗")'))
        elif len(p) == 3:
            surname[p] = head
        else:
            review.append((p, '', '两字名首字不常见(可能是年号/地名), 或四字以上无法拆分'))
    return (surname, review)

def surname_only(p, surname):
    s = surname.get(p)
    if not s:
        return False
    if p == s:
        return True
    i = p.rfind(s + '氏')
    return i >= 0 and p[i + len(s) + 1:] in SURNAME_ONLY_SUFFIX

def year_of(v):
    try:
        y = int(str(v)[:4])
        return y if 1300 <= y <= 1700 else None
    except (TypeError, ValueError):
        return None

def time_factor(ya, yb):
    if not ya or not yb:
        return (0.0 if FORK == NOYEAR_FORK else 1.0, None)
    gap = int(np.min(np.abs(np.subtract.outer(np.array(ya), np.array(yb)))))
    if gap <= TIME_FREE_YEARS:
        return (1.0, gap)
    return (math.exp(-(gap - TIME_FREE_YEARS) / TIME_DECAY_YEARS), gap)

def noisy_or(ps):
    q = 1.0
    for p in ps:
        q *= 1.0 - p
    return 1.0 - q

def tool_place_same_as_jg(d, f):

    def src(field):
        for c in (field + '_来源', field + '_L3来源'):
            if c in d.columns:
                return d[c].fillna('').str[:3]
        return pd.Series('', index=d.index)
    sf, sj = (src(f), src('刊刻者籍贯'))
    tool = sf.isin(['L2a', 'L2b', 'L2c'])
    same = (d.get(f + '_配准_经度') == d.get('刊刻者籍贯_配准_经度')) & (d.get(f + '_配准_纬度') == d.get('刊刻者籍贯_配准_纬度')) & d.get(f + '_配准_经度', pd.Series(index=d.index, dtype=str)).notna()
    return (tool & (sf == sj) & same).to_dict()

def load_version(path, include_anonymous=False):
    d = pd.read_csv(path, dtype=str, low_memory=False)
    jg = '刊刻者籍贯_含CBDB' if '刊刻者籍贯_含CBDB_配准_经度' in d.columns else '刊刻者籍贯'

    def coord(row, f):
        if row.get(f + '_有坐标') != 'True' or row.get(f + '_配准_状态') != '已定':
            return None
        if FORK == COARSE_FORK:
            names = coarse_names()
            dep = str(row.get(f + '_配准_依据', ''))
            if names and row.get(f) in names or (not names and re.search('\\| \\S+府;', dep)):
                return None
        return MV.map_point((float(row[f + '_配准_经度']), float(row[f + '_配准_纬度'])))
    tool_same = {'刊刻地': None, '书坊所在地': None}
    if FORK == TOOL_PLACE_FORK:
        for f in tool_same:
            tool_same[f] = tool_place_same_as_jg(d, f)
    if include_anonymous:
        keep = d['刊刻者'].notna() | d['书坊堂号'].notna() | d['刊刻地'].notna()
    else:
        keep = d['刊刻者'].notna()
    recs = []
    for _, r in d[keep].iterrows():
        rid = r['ID']
        pn = person_name(r['刊刻者']) if pd.notna(r['刊刻者']) else None
        if pn is None and (not include_anonymous) and pd.notna(r['刊刻者']):
            continue
        has_p = pn is not None
        base = re.sub('-\\d+$', '', rid) if r.get('多刻者拆行') == 'True' else rid
        shop_raw = r.get('书坊堂号')
        kkd = None if tool_same['刊刻地'] is not None and tool_same['刊刻地'][_] else coord(r, '刊刻地')
        sl = None if tool_same['书坊所在地'] is not None and tool_same['书坊所在地'][_] else coord(r, '书坊所在地')
        shop_loc = sl or kkd
        recs.append({'rid': rid, 'base': base, 'person': pn, 'person_raw': r['刊刻者'] if has_p else None, 'title': norm(r['题名']) if pd.notna(r['题名']) else rid, 'year': year_of(r.get('年代')), 'jg': coord(r, jg), 'kkd': kkd, 'shop_loc': shop_loc, 'shop_raw': shop_raw if pd.notna(shop_raw) else None, 'kkd_name': r.get('刊刻地_配准_CHGIS名'), 'jg_name': r.get(jg + '_配准_CHGIS名'), 'shop_name': r.get('书坊所在地_配准_CHGIS名') if pd.notna(r.get('书坊所在地')) else r.get('刊刻地_配准_CHGIS名'), 'kkd_raw': r.get('刊刻地'), 'title_raw': r['题名'] if pd.notna(r['题名']) else rid, 'author_set': NL.ming_authors(r.get('著者'), r.get('著者朝代'), norm), 'author_raw': r.get('著者') if pd.notna(r.get('著者')) else None, 'author_dyn': r.get('著者朝代') if pd.notna(r.get('著者朝代')) else None})
    return (pd.DataFrame(recs), jg)

def load_path_split():
    f = os.path.join(DATA_DIR, os.path.basename(PATH_SPLIT_FILE))
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    water = d['内河km'] + d['海路km'] + d['湖面km']
    trans = d['登船h'] + d['小河渡涉h']
    water_h = d['内河h'] + d['海路h'] + d['湖面h']
    land_h = d['陆路步行h'] + (d['未识别h'] if '未识别h' in d else 0.0)
    return {(min(a, b), max(a, b)): (lk, wk, th, wh, lh) for a, b, lk, wk, th, wh, lh in zip(d['坐标序号A'], d['坐标序号B'], d['陆路km'], water, trans, water_h, land_h)}

def water_hours_of(split, idx, x, y):
    if split is None:
        return None
    a, b = (idx.seq_of_coord(x[0], x[1]), idx.seq_of_coord(y[0], y[1]))
    if a is None or b is None:
        return None
    if a == b:
        return 0.0
    v = split.get((min(a, b), max(a, b)))
    if v is None:
        return None
    if getattr(idx, 'basis', 'hours') == 'days':
        return round(float(TD.H_EQ_PER_DAY * v[1] / TD.DAY_KM_WATER), 3)
    return round(float(v[3]), 3)

def trip_of(split, idx, x, y):
    if split is None:
        return None
    a, b = (idx.seq_of_coord(x[0], x[1]), idx.seq_of_coord(y[0], y[1]))
    if a is None or b is None:
        return None
    if a == b:
        return (0, 0, 0.0)
    v = split.get((min(a, b), max(a, b)))
    if v is None:
        return None
    lk, wk, th = v[:3]
    days = max(1, math.ceil(TD.days_of(v[4], wk, th) - 1e-09))
    nights = days - 1
    fare = wk * FARE_BOAT_PER_KM + lk * FARE_LAND_PER_KM + nights * LODGING_PER_NIGHT
    return (days, nights, round(fare, 4))

def _pt(x):
    return (round(x[0], 6), round(x[1], 6))

def city_counts(rebuild=False):
    fn, fn2 = (os.path.join(DATA_DIR, CITY_COUNT_FILE), os.path.join(DATA_DIR, FELLOW_COUNT_FILE))
    if os.path.exists(fn) and os.path.exists(fn2) and (not rebuild):
        t = pd.read_csv(fn, encoding='utf-8-sig')
        t2 = pd.read_csv(fn2, encoding='utf-8-sig')
        return ({(round(a, 6), round(b, 6)): int(n) for a, b, n in zip(t['经度'], t['纬度'], t['人数'])}, {((round(a, 6), round(b, 6)), (round(c, 6), round(d, 6))): int(n) for a, b, c, d, n in zip(t2['刊刻地经度'], t2['刊刻地纬度'], t2['籍贯经度'], t2['籍贯纬度'], t2['人数'])})
    cnt, fel = (defaultdict(set), defaultdict(set))
    for v, f in VERSION_FILES.items():
        path = os.path.join(DATA_DIR, f)
        if not os.path.exists(path):
            continue
        R, _ = load_version(path)
        kk = R.dropna(subset=['kkd']).groupby('person')['kkd'].apply(lambda s: {_pt(x) for x in s}).to_dict()
        jj = R.dropna(subset=['jg']).groupby('person')['jg'].apply(lambda s: {_pt(x) for x in s}).to_dict()
        for p, ks in kk.items():
            for k in ks:
                cnt[k].add(p)
                for h in jj.get(p, ()):
                    fel[k, h].add(p)
    t = pd.DataFrame([{'经度': x[0], '纬度': x[1], '人数': len(ps)} for x, ps in cnt.items()]).sort_values('人数', ascending=False)
    t2 = pd.DataFrame([{'刊刻地经度': k[0], '刊刻地纬度': k[1], '籍贯经度': h[0], '籍贯纬度': h[1], '人数': len(ps)} for (k, h), ps in fel.items()]).sort_values('人数', ascending=False)
    for d_, f_ in ((t, fn), (t2, fn2)):
        tmp = f_ + f'.tmp{os.getpid()}'
        d_.to_csv(tmp, index=False, encoding='utf-8-sig')
        os.replace(tmp, f_)
    log(f'  地点人数: {len(t)} 个刊刻地配准点; 同乡人数: {len(t2)} 个(刊刻地, 籍贯)组合(19 个版本合并), 已写 {fn}、{fn2}')
    return ({x: len(ps) for x, ps in cnt.items()}, {x: len(ps) for x, ps in fel.items()})

def build(version, idx):
    path = os.path.join(DATA_DIR, VERSION_FILES[version])
    log(f'\n######## {version}: {os.path.basename(path)}')
    ALL, jg_field = load_version(path, include_anonymous=True)
    R = ALL[ALL['person'].notna()].reset_index(drop=True)
    A = ALL[ALL['person'].isna()].reset_index(drop=True)
    raw_names = R.groupby('person')['person_raw'].agg(lambda s: '/'.join(sorted(set(s))))
    merged = int(raw_names.str.contains('/').sum())
    log(f"  刻者记录 {len(R)} 行, 不同刻者 {R['person'].nunique()} 人(其中 {merged} 人因简繁/引号统一而合并了写法); 籍贯字段: {jg_field}")
    years = R.dropna(subset=['year']).groupby('person')['year'].apply(lambda s: sorted(set((int(x) for x in s))))
    years = years.to_dict()

    def dist(a, b):
        return idx.get_by_coord(a[0], a[1], b[0], b[1])
    layers = defaultdict(dict)
    split = load_path_split()
    if split is None:
        log(f'  [提示] 未找到 {os.path.basename(PATH_SPLIT_FILE)}(03b 的输出), 行程天数/留宿/盘缠 三类列留空')

    def rec(a, b, **kw):
        k = (a, b) if a < b else (b, a)
        layers[k].update(kw)
    co = defaultdict(set)
    co_ids = defaultdict(set)
    for base, g in R.groupby('base'):
        ps = sorted(set(g['person']))
        if len(ps) < 2:
            continue
        title = g['title'].iloc[0]
        for a, b in itertools.combinations(ps, 2):
            co[a, b].add(title)
            co_ids[a, b].add(base)
    for (a, b), titles in co.items():
        rec(a, b, 同刻一书=noisy_or([P_CO_PRINT] * len(titles)), 同刻题名数=len(titles), 同刻题名='、'.join(sorted(titles))[:200], 同刻记录ID='、'.join(sorted(co_ids[a, b]))[:200])
    log(f'  同刻一书: {len(co)} 对')
    R['shop'] = R['shop_raw'].map(lambda s: shop_key(s) if s else None)
    not_shop = R[R['shop_raw'].notna() & R['shop'].isna()]['shop_raw'].value_counts()
    S = R.dropna(subset=['shop'])
    shop_pairs = defaultdict(list)
    far_shop = []
    n_noloc = 0
    for shop, g in S.groupby('shop'):
        ent = g.groupby('person')['shop_loc'].apply(lambda s: sorted({x for x in s if x}))
        if len(ent) < 2:
            continue
        for a, b in itertools.combinations(sorted(ent.index), 2):
            if not ent[a] or not ent[b]:
                n_noloc += 1
                continue
            ts = [dist(x, y) for x in ent[a] for y in ent[b]]
            ts = [t for t in ts if t is not None]
            if not ts:
                n_noloc += 1
                continue
            t = min(ts)
            if t > SHOP_MAX_H:
                far_shop.append({'堂号': shop, '人物A': a, '人物B': b, '耗时h': round(t, 2), '地点A': '、'.join(sorted({str(n) for n in g.loc[g['person'] == a, 'shop_name'].dropna()})), '地点B': '、'.join(sorted({str(n) for n in g.loc[g['person'] == b, 'shop_name'].dropna()}))})
                continue
            tf, gap = time_factor(years.get(a), years.get(b))
            if not TIME_FOR_SHOP:
                tf = 1.0
            shop_pairs[a, b].append((shop, P_SHOP * math.exp(-t / TAU_SHOP) * tf, t, gap))
    for (a, b), lst in shop_pairs.items():
        best = min(lst, key=lambda x: x[2])
        rec(a, b, 同书坊=noisy_or([x[1] for x in lst]), 同书坊堂号='、'.join(sorted({x[0] for x in lst})), 同书坊耗时h=round(best[2], 2), 同书坊地理因子=round(math.exp(-best[2] / TAU_SHOP), 4), 同书坊年代差=best[3])
    _FAR_SHOP[version] = pd.DataFrame(far_shop)
    log(f'  同书坊: {len(shop_pairs)} 对(同一堂号但一方缺地点、无法算距离而未建: {n_noloc} 对; 两地相距 > {SHOP_MAX_H:g}h 作同名异地堂号、不建边: {len(far_shop)} 对); 堂号栏不像堂号而未采用: {len(not_shop)} 种')
    persons = sorted(R['person'].unique())
    surname, review = build_surname_index(persons)
    _LAST_SURNAME[version] = surname
    _AUTH = ALL.dropna(subset=['author_raw']).groupby(['author_raw', 'author_dyn'], dropna=False).size().reset_index(name='记录数')
    _AUTH['清理后著者(朝代)'] = ['、'.join((f"{n}({d or '?'})" for n, d in AN.parse(x, y))) for x, y in zip(_AUTH['author_raw'], _AUTH['author_dyn'])]
    _AUTH['明代著者(同时代著者层用)'] = ['、'.join(AN.ming_only(x, y)) for x, y in zip(_AUTH['author_raw'], _AUTH['author_dyn'])]
    _AUTHORS[version] = _AUTH.rename(columns={'author_raw': '著者(原文)', 'author_dyn': '著者朝代(原文)'}).sort_values('记录数', ascending=False)
    jg_locs = R.dropna(subset=['jg']).groupby('person')['jg'].apply(lambda s: sorted(set(s))).to_dict()
    kkd_cnt = R.dropna(subset=['kkd']).groupby(['person', 'kkd'])['title'].nunique()
    kkd_locs = defaultdict(dict)
    for (p, loc), n in kkd_cnt.items():
        kkd_locs[p][loc] = int(n)
    kkd_years, kkd_rids = (defaultdict(lambda: defaultdict(set)), defaultdict(lambda: defaultdict(set)))
    for p, loc, y, rid in zip(R['person'], R['kkd'], R['year'], R['rid']):
        if loc is None:
            continue
        kkd_rids[p][loc].add(rid)
        if y is not None and y == y:
            kkd_years[p][loc].add(int(y))
    jg_recs = defaultdict(list)
    for p, loc, y, rid in zip(R['person'], R['jg'], R['year'], R['rid']):
        if loc is not None:
            jg_recs[p].append((loc, int(y) if y is not None and y == y else None, rid))

    def jg_candidates(p):
        if surname_only(p, surname):
            seen = {}
            for loc, y, rid in jg_recs[p]:
                seen.setdefault((loc, y), []).append(rid)
            return [(loc, [y] if y is not None else None, rids) for (loc, y), rids in seen.items()]
        out = []
        for loc in jg_locs.get(p, []):
            out.append((loc, years.get(p), [r for l, _, r in jg_recs[p] if l == loc]))
        return out

    def kkd_years_of(p, loc):
        ys = kkd_years[p].get(loc)
        if ys:
            return sorted(ys)
        return None if surname_only(p, surname) else years.get(p)
    by_surname = defaultdict(list)
    n_excl = 0
    for p, s in surname.items():
        if p in jg_locs or p in kkd_locs:
            if FORK == '收紧' and surname_only(p, surname):
                n_excl += 1
                continue
            if FORK == SPAN_FORK and (not surname_only(p, surname)):
                ys = years.get(p)
                if ys and max(ys) - min(ys) > SPAN_MAX:
                    n_excl += 1
                    continue
            by_surname[s].append(p)
    if FORK == '收紧':
        log(f'  [收紧分叉] {n_excl} 个有坐标的仅姓节点不进同姓×地理层(仍参与同刻一书、同书坊)')
    if FORK == SPAN_FORK:
        log(f'  [排除跨代同名] {n_excl} 个具体人物年份跨度 > {SPAN_MAX} 年, 不进同姓×地理层(仍参与同刻一书、同书坊)')
    sens_rows = []
    n_pairs = 0
    for s, ps in by_surname.items():
        for a, b in itertools.combinations(sorted(ps), 2):
            n_pairs += 1
            _, gap = time_factor(years.get(a), years.get(b))
            out = {}
            if a in jg_locs and b in jg_locs:
                best, ws = (None, [])
                for xa, ya, ra in jg_candidates(a):
                    for xb, yb, rb in jg_candidates(b):
                        t = dist(xa, xb)
                        if t is None:
                            continue
                        g = math.exp(-t / TAU_SURNAME_JG)
                        tf, gp = time_factor(ya, yb)
                        ws.append(g * tf)
                        if best is None or g * tf > best[0]:
                            best = (g * tf, t, g, tf, gp, ra, rb, xa, xb)
                if best:
                    w, t, g, tf, gp, ra, rb, xa, xb = best
                    tr = trip_of(split, idx, xa, xb)
                    if tr:
                        out.update({'籍贯行程天数': tr[0], '籍贯留宿夜数': tr[1], '籍贯盘缠两': tr[2]})
                    out.update({'籍贯候选数': len(ws), '籍贯候选均值': round(float(np.mean(ws)), 4), '籍贯水路h': water_hours_of(split, idx, xa, xb)})
                    out.update({'同姓籍贯': P_SURNAME_JG * w, '籍贯耗时h': round(t, 2), '籍贯地理因子': round(g, 4), '籍贯时间因子': round(tf, 4), '籍贯年代差': gp, '籍贯依据记录': '、'.join(sorted(set(ra))[:3]) + ' | ' + '、'.join(sorted(set(rb))[:3])})
                    sens_rows.append(('同姓籍贯', t, tf, 1))
            if a in kkd_locs and b in kkd_locs:
                parts, best = ([], None)
                for x, na in kkd_locs[a].items():
                    for y, nb in kkd_locs[b].items():
                        t = dist(x, y)
                        if t is None:
                            continue
                        k = min(na, nb, MAX_K)
                        g = math.exp(-t / TAU_SURNAME_KKD)
                        tf, gp = time_factor(kkd_years_of(a, x), kkd_years_of(b, y))
                        part = (1 - (1 - P_SURNAME_KKD * g) ** k) * tf
                        parts.append(part)
                        if best is None or part > best[0]:
                            best = (part, t, g, tf, gp, k, x, y)
                if parts:
                    _, t, g, tf, gp, k, x, y = best
                    tr = trip_of(split, idx, x, y)
                    if tr:
                        out.update({'刊刻地行程天数': tr[0], '刊刻地留宿夜数': tr[1], '刊刻地盘缠两': tr[2]})
                    out.update({'刊刻地候选数': len(parts), '刊刻地候选均值': round(float(np.mean(parts)), 4), '刊刻地候选最大': round(float(max(parts)), 4), '刊刻地水路h': water_hours_of(split, idx, x, y)})
                    out.update({'同姓刊刻地': max(parts) if FORK == '收紧' else noisy_or(parts), '刊刻地耗时h': round(t, 2), '刊刻地地理因子': round(g, 4), '同地k': k, '刊刻地时间因子': round(tf, 4), '刊刻地年代差': gp, '刊刻地依据记录': '、'.join(sorted(kkd_rids[a][x])[:3]) + ' | ' + '、'.join(sorted(kkd_rids[b][y])[:3])})
                    sens_rows.append(('同姓刊刻地', t, tf, k))
            if out and max(out.get('同姓籍贯', 0), out.get('同姓刊刻地', 0)) >= STORE_MIN:
                rec(a, b, 姓=s, 年代差=gap, **out)
    log(f'  同姓配对检查 {n_pairs} 对; 能识别姓的刻者 {len(surname)} 人, 待核 {len(review)} 人')
    NREF, FREF = city_counts()
    jg_pts = {p: {_pt(x) for x in xs} for p, xs in R.dropna(subset=['jg']).groupby('person')['jg'].apply(list).to_dict().items()}
    pts = defaultdict(set)
    for p, k in zip(R['person'], R['kkd']):
        if FORK == '收紧' and surname_only(p, surname):
            continue
        if k is not None:
            pts[_pt(k)].add(p)
    away = {}

    def leave_factor(x, h):
        if (x, h) not in away:
            t = 0.0 if x == h else dist(h, x)
            away[x, h] = (0.0 if t is None else 1 - math.exp(-t / TAU_SURNAME_JG), t)
        return away[x, h]
    city = {}
    n_fel = 0
    for x, ps in pts.items():
        if len(ps) < 2:
            continue
        n = max(NREF.get(x, len(ps)), len(ps))
        pc = P_SAME_CITY * min(1.0, CITY_FULL_N / max(n - 1, 1))
        for a, b in itertools.combinations(sorted(ps), 2):
            sa, sb = (surname.get(a), surname.get(b))
            if sa and sb and (sa == sb):
                continue
            tf, _ = time_factor(years.get(a), years.get(b))
            extra, fh, ft, fm = (0.0, None, None, None)
            for h in jg_pts.get(a, set()) & jg_pts.get(b, set()):
                lf, t = leave_factor(x, h)
                m = max(FREF.get((x, h), 2), 2)
                e = P_FELLOW_EXTRA * lf * min(1.0, FELLOW_FULL_N / max(m - 1, 1))
                if fh is None or e > extra:
                    extra, fh, ft, fm = (e, h, t, m)
            w = (pc + extra) * tf
            if w > city.get((a, b), (0,))[0]:
                city[a, b] = (w, n, tf, pc, extra, ft, fm)
    n_city = 0
    for (a, b), (w, n, tf, pc, extra, ft, fm) in city.items():
        if w >= STORE_MIN:
            kw = dict(同城异姓=w, 同城地点人数=n, 同城时间因子=round(tf, 4), 同城基础p=round(pc, 6))
            if fm is not None and extra > 0:
                kw.update(同乡加成=round(extra, 6), 同乡人数=fm, 同乡离乡耗时h=None if ft is None else round(ft, 2))
                n_fel += 1
            rec(a, b, **kw)
            n_city += 1
    log(f'  同城异姓: {n_city} 对(p = {P_SAME_CITY}, 地点人数 > {CITY_FULL_N + 1} 时按 {CITY_FULL_N}/(人数−1) 摊薄); 其中离乡同乡(籍贯同一点、不在本地) {n_fel} 对得到加成(加成 ≤ {P_FELLOW_EXTRA}, 离乡尺度 {TAU_SURNAME_JG:g}h, 同乡 > {FELLOW_FULL_N + 1} 人时摊薄)')
    fact_n = {k: len(t) for k, t in co.items()}
    for k, lst in shop_pairs.items():
        fact_n[k] = fact_n.get(k, 0) + len({x[0] for x in lst})
    new, _st = NL.build_layers(R, dict(time_factor=time_factor, dist=dist, surname_only=lambda p: surname_only(p, surname), fact_n=fact_n, version=version, data_dir=DATA_DIR, norm=norm, log=log, author_first=NL.author_first(ALL), author_cbdb=NL.load_author_cbdb(DATA_DIR, norm, MV.map_point) if 'CBDB' in version else {}, store_min=STORE_MIN))
    for (a, b), kw in new.items():
        rec(a, b, **kw)

    def min_t(la, lb):
        ts = [t for t in (dist(x, y) for x in la for y in lb) if t is not None]
        return round(min(ts), 2) if ts else None
    rows = []
    for (a, b), v in layers.items():
        fact = noisy_or([v.get('同刻一书', 0), v.get('同书坊', 0)])
        inf_parts = [v.get('同姓籍贯', 0), v.get('同姓刊刻地', 0), v.get('同城异姓', 0)] + [v.get(c, 0) for c in NL.NEW_COLS]
        infer = max(inf_parts) if FORK == '收紧' else noisy_or(inf_parts)
        comp = noisy_or([fact, infer])
        if comp < STORE_MIN:
            continue
        v['事实强度'], v['推断强度'] = (fact, infer)
        v['边类型'] = '事实+推断' if fact >= 5e-05 and infer >= 5e-05 else '事实' if fact >= 5e-05 else '推断'
        if v.get('籍贯耗时h') is None and a in jg_locs and (b in jg_locs):
            v['籍贯耗时h'] = min_t(jg_locs[a], jg_locs[b])
        if v.get('刊刻地耗时h') is None and a in kkd_locs and (b in kkd_locs):
            v['刊刻地耗时h'] = min_t(list(kkd_locs[a]), list(kkd_locs[b]))
        rows.append({'人物A': a, '人物B': b, **v, '综合强度': comp, '仅姓节点': '是' if surname_only(a, surname) or surname_only(b, surname) else ''})
    E = pd.DataFrame(rows)
    for c in ['同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓'] + NL.NEW_COLS:
        if c not in E:
            E[c] = 0.0
        E[c] = E[c].fillna(0.0)
    city_only = (E['事实强度'].round(4) <= 0) & (E['同姓籍贯'].round(4) <= 0) & (E['同姓刊刻地'].round(4) <= 0) & (E[NL.NEW_COLS].round(4).sum(axis=1) <= 0)
    E['可画'] = np.where((E['综合强度'] >= DRAW_MIN) & ~city_only, '是', '')
    geo = 1 - (1 - E['事实强度']) * (1 - E['同姓籍贯']) * (1 - E['同姓刊刻地']) * (1 - E['同城异姓'])
    nongeo = 1 - np.prod([1 - E[c] for c in NL.NEW_COLS], axis=0)
    E['关系来源'] = np.where(nongeo > geo, '非地理为主', '地理为主')
    Eb = E[~city_only]
    long = pd.concat([Eb[['人物A', '综合强度']].rename(columns={'人物A': 'p'}).assign(i=Eb.index), Eb[['人物B', '综合强度']].rename(columns={'人物B': 'p'}).assign(i=Eb.index)])
    long['仅姓'] = long['i'].map(E['仅姓节点'].eq('是'))
    best = long.sort_values(['综合强度', '仅姓'], ascending=[False, True]).drop_duplicates('p')
    weak = best[best['综合强度'] < DRAW_MIN]
    E.loc[weak['i'].unique(), '可画'] = '兜底'
    for c in ['同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓'] + NL.NEW_COLS + ['事实强度', '推断强度', '综合强度']:
        E[c] = E[c].round(4)
    for c in ['年代差', '籍贯年代差', '刊刻地年代差', '同地k', '同书坊年代差', '同刻题名数', '籍贯候选数', '刊刻地候选数', '籍贯行程天数', '籍贯留宿夜数', '刊刻地行程天数', '刊刻地留宿夜数', '同城地点人数', '同乡人数', '同伴之伴桥数', '同时代著者数', '同书异版数', '共用刊工数']:
        if c in E:
            E[c] = E[c].astype('Int64')
    E = E.sort_values('综合强度', ascending=False).reset_index(drop=True)
    front = ['人物A', '人物B', '综合强度', '可画', '关系来源', '边类型', '事实强度', '推断强度', '同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓', '同城地点人数', '同城时间因子', '同城基础p', '同乡加成', '同乡人数', '同乡离乡耗时h', '同伴之伴', '同伴之伴桥', '同伴之伴桥数', '同伴之伴焦点', '同时代著者', '同时代著者名', '同时代著者数', '著者籍贯加成', '同书异版', '同书异版题名', '同书异版数', '共用刊工', '共用刊工名', '共用刊工数', '籍贯耗时h', '刊刻地耗时h', '年代差', '仅姓节点', '籍贯地理因子', '籍贯时间因子', '籍贯年代差', '刊刻地地理因子', '刊刻地时间因子', '刊刻地年代差', '同地k', '籍贯候选数', '籍贯候选均值', '籍贯水路h', '刊刻地候选数', '刊刻地候选均值', '刊刻地候选最大', '刊刻地水路h', '同书坊地理因子', '籍贯行程天数', '籍贯留宿夜数', '籍贯盘缠两', '刊刻地行程天数', '刊刻地留宿夜数', '刊刻地盘缠两', '同刻记录ID', '籍贯依据记录', '刊刻地依据记录']
    E = E[[c for c in front if c in E] + [c for c in E if c not in front]]
    pl = []
    for field, col, name_col in [('籍贯', 'jg', 'jg_name'), ('刊刻地', 'kkd', 'kkd_name')]:
        t = R.dropna(subset=[col]).groupby(['person', col]).agg(题名数=('title', 'nunique'), 地名=(name_col, 'first')).reset_index()
        t['字段'] = field
        t['经度'] = t[col].map(lambda x: x[0])
        t['纬度'] = t[col].map(lambda x: x[1])
        pl.append(t[['person', '字段', '地名', '经度', '纬度', '题名数']].rename(columns={'person': '人物'}))
    PL = pd.concat(pl, ignore_index=True)
    sens = []
    sr = pd.DataFrame(sens_rows, columns=['层', 't', 'tf', 'k'])
    for layer, p0 in [('同姓籍贯', P_SURNAME_JG), ('同姓刊刻地', P_SURNAME_KKD)]:
        x = sr[sr['层'] == layer]
        for tau in TAU_GRID:
            w = 1 - (1 - p0 * np.exp(-x['t'] / tau)) ** x['k'] if len(x) else pd.Series(dtype=float)
            w = w * x['tf'] if len(x) else w
            sens.append({'层': layer, 'τ(小时)': tau, '>=存储下限': int((w >= STORE_MIN).sum()), '>=画图下限': int((w >= DRAW_MIN).sum()), '>=0.2': int((w >= 0.2).sum())})
    if shop_pairs:
        ts = np.array([min((x[2] for x in lst)) for lst in shop_pairs.values()])
        for tau in TAU_GRID:
            w = P_SHOP * np.exp(-ts / tau)
            sens.append({'层': '同书坊', 'τ(小时)': tau, '>=存储下限': int((w >= STORE_MIN).sum()), '>=画图下限': int((w >= DRAW_MIN).sum()), '>=0.2': int((w >= 0.2).sum())})
    SENS = pd.DataFrame(sens)
    REV = pd.DataFrame(review, columns=['刻者', '建议姓', '原因'])
    REV['原文写法'] = REV['刻者'].map(raw_names)
    REV['著录行数'] = REV['刻者'].map(R['person'].value_counts())
    REV = REV.sort_values('著录行数', ascending=False)
    NOSHOP = not_shop.rename_axis('堂号栏原文').reset_index(name='行数')
    SH = ALL.copy()
    SH['shop'] = SH['shop_raw'].map(lambda s: shop_key(s) if s else None)
    SH = SH.dropna(subset=['shop'])
    SH['loc'] = SH['shop_loc'].map(lambda x: f'{x[0]:.6f},{x[1]:.6f}' if x else '')
    srows, prow = ([], [])
    for (shop, loc), g in SH.groupby(['shop', 'loc']):
        named = g[g['person'].notna()]
        ys = g['year'].dropna()
        srows.append({'堂号': shop, '地点': g['shop_name'].dropna().iloc[0] if g['shop_name'].notna().any() else '', '经度': float(loc.split(',')[0]) if loc else None, '纬度': float(loc.split(',')[1]) if loc else None, '记录数': len(g), '有刻者记录': len(named), '无刻者记录': len(g) - len(named), '刻者': '、'.join(sorted(set(named['person'])))[:200], '最早年': int(ys.min()) if len(ys) else pd.NA, '最晚年': int(ys.max()) if len(ys) else pd.NA})
        for p, gp in named.groupby('person'):
            prow.append({'人物': p, '仅姓节点': '是' if surname_only(p, surname) else '', '堂号': shop, '地点': srows[-1]['地点'], '经度': srows[-1]['经度'], '纬度': srows[-1]['纬度'], '记录数': len(gp)})
    SHOPS = pd.DataFrame(srows).sort_values('记录数', ascending=False) if srows else pd.DataFrame()
    for c in ('最早年', '最晚年'):
        if c in SHOPS:
            SHOPS[c] = SHOPS[c].astype('Int64')
    PSE = pd.DataFrame(prow)
    A2 = A.copy()
    A2['堂号键'] = A2['shop_raw'].map(lambda s: shop_key(s) if s else None)
    A2['类型'] = np.where(A2['shop_raw'].notna() & A2['kkd_raw'].notna(), '堂号+刊刻地', np.where(A2['shop_raw'].notna(), '仅堂号', '仅刊刻地'))
    ANON = A2.rename(columns={'rid': 'ID', 'title': '题名', 'year': '年代', 'shop_raw': '堂号原文', 'kkd_raw': '刊刻地原文', 'kkd_name': '刊刻地_CHGIS名'})
    ANON['年代'] = ANON['年代'].astype('Int64')
    ANON['有坐标'] = ANON['kkd'].notna()
    ANON = ANON[['ID', '题名', '年代', '类型', '堂号原文', '堂号键', '刊刻地原文', '刊刻地_CHGIS名', '有坐标']]
    log(f'  无刻者但有堂号/刊刻地的记录 {len(ANON)} 条(' + ', '.join((f'{k} {v}' for k, v in ANON['类型'].value_counts().items())) + f'); 书坊表 {len(SHOPS)} 个书坊(堂号@地点), 人-书坊关系 {len(PSE)} 条')
    return (E, PL, REV, NOSHOP, SENS, SHOPS, PSE, ANON)
_LAST_SURNAME = {}
_FAR_SHOP = {}
_AUTHORS = {}

def top_edge_groups(E, surname, n=20):
    E = E.sort_values('综合强度', ascending=False)
    fact = E['事实强度'] > 0 if '事实强度' in E else pd.Series(False, index=E.index)
    sa, sb = (E['人物A'].map(surname), E['人物B'].map(surname))
    same = sa.notna() & (sa == sb)
    so = E['仅姓节点'] == '是' if '仅姓节点' in E else pd.Series(False, index=E.index)
    return {'明面证据(同刻一书或同书坊)': E[fact].head(10), '模型推导·同姓·不含X氏': E[~fact & same & ~so].head(n), '模型推导·含X氏': E[~fact & so].head(10), '模型推导·异姓': E[~fact & ~same].head(10)}

def write_outputs(version, E, PL, REV, NOSHOP, SENS, SHOPS, PSE, ANON):
    od = os.path.join(OUT_ROOT, version)
    os.makedirs(od, exist_ok=True)
    E.to_csv(os.path.join(od, '边表.csv'), index=False, encoding='utf-8-sig')
    PL.to_csv(os.path.join(od, '人地表_同地异姓层.csv'), index=False, encoding='utf-8-sig')
    REV.to_csv(os.path.join(od, '姓氏待核.csv'), index=False, encoding='utf-8-sig')
    NOSHOP.to_csv(os.path.join(od, '堂号栏未采用.csv'), index=False, encoding='utf-8-sig')
    pd.DataFrame([{'名字': n, '原因': w, '记录数': c} for (n, w), c in sorted(NONPERSON_HITS.items(), key=lambda x: -x[1])], columns=['名字', '原因', '记录数']).to_csv(os.path.join(od, '非人名_刻者.csv'), index=False, encoding='utf-8-sig')
    NONPERSON_HITS.clear()
    SENS.to_csv(os.path.join(od, '参数敏感性.csv'), index=False, encoding='utf-8-sig')
    SHOPS.to_csv(os.path.join(od, '书坊表.csv'), index=False, encoding='utf-8-sig')
    PSE.to_csv(os.path.join(od, '人_书坊关系.csv'), index=False, encoding='utf-8-sig')
    ANON.to_csv(os.path.join(od, '无刻者记录_有堂号或刊刻地.csv'), index=False, encoding='utf-8-sig')
    FAR = _FAR_SHOP.get(version, pd.DataFrame())
    FAR.to_csv(os.path.join(od, '堂号同名异地.csv'), index=False, encoding='utf-8-sig')
    if version in _AUTHORS:
        _AUTHORS[version].to_csv(os.path.join(od, '著者清理对照.csv'), index=False, encoding='utf-8-sig')
    lines = [f'版本 {version}  分叉 {FORK}', f'边总数(综合强度>={STORE_MIN}): {len(E)}', '  边类型: ' + ', '.join((f'{k} {v}' for k, v in E['边类型'].value_counts().items())), '  可画边类型: ' + ', '.join((f'{k} {v}' for k, v in E.loc[E['可画'] == '是', '边类型'].value_counts().items())), f"  纯推断边强度 >=0.5: {int(((E['边类型'] == '推断') & (E['综合强度'] >= 0.5)).sum())} 条"]
    for c in ['同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓'] + NL.NEW_COLS:
        if c in E:
            lines.append(f'  含{c}的边: {(E[c] > 0).sum()}')
    lines.append(f'  同名异地堂号(相距 > {SHOP_MAX_H:g}h, 不建边): {len(FAR)} 对, 见 堂号同名异地.csv')
    if '同城异姓' in E:
        co = (E['事实强度'] <= 0) & (E['同姓籍贯'] <= 0) & (E['同姓刊刻地'] <= 0) & (E['同城异姓'] > 0) & (E[NL.NEW_COLS].sum(axis=1) <= 0)
        lines.append(f"  只靠同城异姓的边: {int(co.sum())} 条(不画), 强度合计 {E.loc[co, '综合强度'].sum():.1f}")
    q = E['综合强度'].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_dict()
    lines.append(f'综合强度分位数: {q}')
    lines.append(f"可画(>= {DRAW_MIN}): {(E['可画'] == '是').sum()}, 兜底: {(E['可画'] == '兜底').sum()}")
    lines.append(f"涉及'仅姓节点'(如 王氏, 只知姓不知名)的边: {(E['仅姓节点'] == '是').sum()} 条, 占 {(E['仅姓节点'] == '是').mean():.1%}")
    nodes = pd.unique(E[['人物A', '人物B']].values.ravel())
    lines.append(f'涉及人物: {len(nodes)}')
    lines.append(f'人地表: {len(PL)} 行; 姓氏待核: {len(REV)} 人; 堂号栏未采用: {len(NOSHOP)} 种')
    lines.append(f'书坊表: {len(SHOPS)} 个书坊(堂号@地点); 人-书坊关系 {len(PSE)} 条; 无刻者但有堂号/刊刻地的记录 {len(ANON)} 条(' + ', '.join((f'{k} {v}' for k, v in ANON['类型'].value_counts().items())) + ')')
    lines.append('\n参数敏感性(不同 τ 下的边数):\n' + SENS.to_string(index=False))
    cols = ['人物A', '人物B', '同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓', '综合强度']
    fact = E['事实强度'] > 0
    strong = E['综合强度'] >= 0.5
    lines.append(f"\n强关系(>= 0.5) {int(strong.sum())} 条: 有明面证据(同刻一书或同书坊) {int((strong & fact).sum())} 条, 只靠模型推导 {int((strong & ~fact).sum())} 条(其中涉及 X氏 {int((strong & ~fact & (E['仅姓节点'] == '是')).sum())} 条)")
    for g, t in top_edge_groups(E, _LAST_SURNAME.get(version, {})).items():
        lines.append(f'\n最强关系 · {g}:\n' + (t[cols].to_string(index=False) if len(t) else '(无)'))
    txt = '\n'.join(lines)
    with open(os.path.join(od, '摘要.txt'), 'w', encoding='utf-8') as f:
        f.write(txt)
    with open(os.path.join(od, '模型版本.txt'), 'w', encoding='utf-8') as f:
        f.write(MODEL_TAG)
    log(txt)
    log(f'\n已写出到: {od}')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true', help='一次性跑完19个版本')
    ap.add_argument('--version', help='只跑指定版本, 如 L1_CBDB_F(默认 TEST_VERSION=L1)')
    ap.add_argument('--fork', default='基准', help='建模分叉: 基准(默认) / 收紧 / 补地只作籍贯 / 排除粗粒度地名 / 缺年代推断不计 / 排除跨代同名 / 参数_窗W_衰D_pP / 变异_*(见 model_variants.py) / both(前两个) / all')
    ap.add_argument('--data-dir')
    ap.add_argument('--city-counts', action='store_true', help='只(重新)计算 全项目_地点人数.csv(同城异姓层用), 不建边')
    args = ap.parse_args()
    global DATA_DIR
    if args.data_dir:
        DATA_DIR = args.data_dir
    if args.city_counts:
        use_fork('基准', DATA_DIR)
        city_counts(rebuild=True)
        return
    forks = list(FORKS) if args.fork == 'all' else ['基准', '收紧'] if args.fork == 'both' else [args.fork]
    cs, dt = (os.path.join(DATA_DIR, 'cost_surface_final.tif'), os.path.join(DATA_DIR, '全项目_坐标间成本距离.csv'))
    if os.path.exists(cs) and os.path.exists(dt) and (os.path.getmtime(cs) > os.path.getmtime(dt)):
        sys.exit('【停止】成本面(cost_surface_final.tif)比距离矩阵新: 成本面改过但距离还没重算。先运行 python 02_compute_distances.py --recompute(或 python 完整输出.py --fresh-distances)。')
    idx = DistanceIndex()
    versions = args.version.split(',') if args.version else list(VERSION_FILES) if args.all else [TEST_VERSION]
    for v in versions:
        if v not in VERSION_FILES:
            sys.exit(f"未知版本 {v}; 可选: {', '.join(VERSION_FILES)}")
    for f in forks:
        use_fork(f, DATA_DIR)
        log(f'\n================ 分叉: {f} ================')
        fidx = MV.wrap_index(f, idx)
        for v in versions:
            if not os.path.exists(os.path.join(DATA_DIR, VERSION_FILES[v])):
                log(f'[跳过] 文件不存在: {VERSION_FILES[v]}')
                continue
            write_outputs(v, *build(v, fidx))
if __name__ == '__main__':
    main()


# ===== 05_check_edges.py =====
import os
import re
import sys
import math
import argparse
import importlib
import itertools
from collections import defaultdict
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
import new_layers as NL
import check_new_layers as CNL
log = B.log
LAYERS = ['同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地']
SEED = 20261001
SAMPLE_N = {'同刻一书': 20, '同书坊_同地': 10, '同书坊_异地': 10, '同姓籍贯': 15, '同姓刊刻地': 15, '兜底': 10, '姓氏判定': 40}
SAMPLE_FILE = '抽样核对表.csv'
DIST_BINS = [(0, 2), (2, 6), (6, 12), (12, 24), (24, 48), (48, 1000000000.0)]
STRENGTH_BINS = [(0, 0), (1e-09, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 1.01)]

class Report:

    def __init__(self):
        self.lines = []
        self.fail = 0
        self.total = 0

    def add(self, s=''):
        self.lines.append(s)
        log(s)

    def check(self, name, ok, detail=''):
        self.total += 1
        if not ok:
            self.fail += 1
        self.add(f"  [{('通过' if ok else '失败')}] {name}" + (f' —— {detail}' if detail else ''))

def wilson_low(k, n, z=1.96):
    if n == 0:
        return float('nan')
    p = k / n
    den = 1 + z * z / n
    c = p + z * z / (2 * n)
    r = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - r) / den

def load_all(version):
    od = os.path.join(B.OUT_ROOT, version)
    E = pd.read_csv(os.path.join(od, '边表.csv'), encoding='utf-8-sig', low_memory=False)
    REV = pd.read_csv(os.path.join(od, '姓氏待核.csv'), encoding='utf-8-sig')
    R, jg_field = B.load_version(os.path.join(B.DATA_DIR, B.VERSION_FILES[version]))
    return (E, REV, R)

def person_info(R):
    jg = R.dropna(subset=['jg']).groupby('person')['jg'].apply(lambda s: sorted(set(s))).to_dict()
    kkd = R.dropna(subset=['kkd']).groupby('person')['kkd'].apply(lambda s: sorted(set(s))).to_dict()
    return (jg, kkd)

def hard_checks(rep, version, E, R, surname, idx):
    rep.add('\n一、硬检查(必须全过)')
    pair_ok = (E['人物A'] < E['人物B']).all()
    rep.check('每条边 A<B, 无自环', pair_ok)
    dup = int(E.duplicated(['人物A', '人物B']).sum())
    rep.check('无重复边', dup == 0, f'重复 {dup} 条' if dup else '')
    lays = LAYERS + [c for c in ['同城异姓'] + NL.NEW_COLS if c in E]
    rng_ok = all((((E[c] >= 0) & (E[c] <= 1)).all() for c in lays + ['综合强度']))
    rep.check('各层强度与综合强度都在 [0,1]', rng_ok)
    rep.check(f'综合强度均 >= 存储下限({B.STORE_MIN})', E['综合强度'].min() >= B.STORE_MIN - 0.0001, f"最小 {E['综合强度'].min():.5f}")
    L = {c: E[c].fillna(0).values for c in lays}
    sc = L.get('同城异姓', np.zeros(len(E)))
    nw = [L[c] for c in NL.NEW_COLS if c in L]
    fact = 1 - (1 - L['同刻一书']) * (1 - L['同书坊'])
    if B.FORK == '收紧':
        infer = np.maximum.reduce([L['同姓籍贯'], L['同姓刊刻地'], sc] + nw)
        how = '事实=noisy-OR(同刻,同书坊), 推断=max(各推断层), 综合=noisy-OR(事实,推断)'
    else:
        infer = 1 - (1 - L['同姓籍贯']) * (1 - L['同姓刊刻地']) * (1 - sc) * np.prod([1 - x for x in nw], axis=0) if nw else 1 - (1 - L['同姓籍贯']) * (1 - L['同姓刊刻地']) * (1 - sc)
        how = f'{len(lays)} 层 noisy-OR'
    comp = 1 - (1 - fact) * (1 - infer)
    diff = np.abs(comp - E['综合强度'].values).max() if len(E) else 0
    rep.check(f'综合强度重新算一遍一致({B.FORK}: {how})', diff < 0.001, f'最大偏差 {diff:.5f}')
    if '事实强度' in E:
        d2 = max(np.abs(fact - E['事实强度'].values).max(), np.abs(infer - E['推断强度'].values).max()) if len(E) else 0
        rep.check('事实强度、推断强度两列重新算一遍一致', d2 < 0.001, f'最大偏差 {d2:.5f}')
    draw = E['可画'].fillna('')
    city_only = (fact <= 0) & (L['同姓籍贯'] <= 0) & (L['同姓刊刻地'] <= 0) & (np.sum(nw, axis=0) <= 0 if nw else True)
    bad_draw = int(((draw == '是') & ((E['综合强度'] < B.DRAW_MIN - 0.0001) | city_only)).sum() + ((draw == '') & (E['综合强度'] >= B.DRAW_MIN + 0.0001) & ~city_only).sum())
    rep.check("'可画'标记与阈值一致(只靠同城异姓的边不画; 新四层照常画)", bad_draw == 0, f'{bad_draw} 条不一致' if bad_draw else '')
    if '同城异姓' in E:
        n_ = E['同城地点人数'].astype(float).values if '同城地点人数' in E else None
        if n_ is not None:
            m_ = sc > 0
            pc = B.P_SAME_CITY * np.minimum(1.0, B.CITY_FULL_N / np.maximum(n_[m_] - 1, 1))
            ex = E['同乡加成'].astype(float).fillna(0.0).values[m_] if '同乡加成' in E else np.zeros(int(m_.sum()))
            dsc = float(np.max(np.abs(sc[m_] - (pc + ex) * E['同城时间因子'].astype(float).values[m_]))) if m_.any() else 0.0
            rep.check('同城异姓: 强度 = (p × 摊薄 + 同乡加成) × 时间系数', abs(dsc) < 0.002, f'最大偏差 {dsc:.4f}')
            if '同乡加成' in E and E['同乡加成'].notna().any():
                F = E[E['同乡加成'].notna()]
                t_ = F['同乡离乡耗时h'].astype(float).values
                mm = F['同乡人数'].astype(float).values
                want = getattr(B, 'P_FELLOW_EXTRA', 0.1) * (1 - np.exp(-t_ / B.TAU_SURNAME_JG)) * np.minimum(1.0, getattr(B, 'FELLOW_FULL_N', 10) / np.maximum(mm - 1, 1))
                dfx = float(np.nanmax(np.abs(F['同乡加成'].astype(float).values - want)))
                rep.check(f"同城同乡加成 = {getattr(B, 'P_FELLOW_EXTRA', 0.1):g} × (1 − e^(−离乡耗时/24h)) × 同乡摊薄, 且总值 ≤ {B.P_SAME_CITY + getattr(B, 'P_FELLOW_EXTRA', 0.1):g}", dfx < 0.002 and float(F['同城异姓'].max()) <= B.P_SAME_CITY + getattr(B, 'P_FELLOW_EXTRA', 0.1) + 0.0001, f'{len(F)} 条, 最大偏差 {dfx:.4f}')
            same_s = 0
            for a, b in zip(E.loc[m_, '人物A'], E.loc[m_, '人物B']):
                if surname.get(a) and surname.get(a) == surname.get(b):
                    same_s += 1
            rep.check('同城异姓: 两头不同姓(或姓待核)', same_s == 0, f'{same_s} 条同姓' if same_s else f'共查 {int(m_.sum())} 条')
    CNL.check(rep, version, E, R, B, surname)
    persons_edge = pd.unique(E.loc[~city_only, ['人物A', '人物B']].values.ravel())
    drawn = pd.unique(E[draw != ''][['人物A', '人物B']].values.ravel())
    rep.check('每个有边的人至少留有一条可画边(含兜底)', len(set(persons_edge) - set(drawn)) == 0, f'{len(set(persons_edge) - set(drawn))} 人被丢' if len(set(persons_edge) - set(drawn)) else '')
    exp = set()
    for _, g in R.groupby('base'):
        ps = sorted(set(g['person']))
        for a, b in itertools.combinations(ps, 2):
            exp.add((a, b))
    got = set(map(tuple, E.loc[E['同刻一书'] > 0, ['人物A', '人物B']].values))
    rep.check('同刻一书: 独立重数的配对集合与边表完全一致', exp == got, f'应有 {len(exp)} 对, 边表 {len(got)} 对, 缺 {len(exp - got)}, 多 {len(got - exp)}')
    R2 = R.copy()
    R2['shop'] = R2['shop_raw'].map(lambda s: B.shop_key(s) if s else None)
    pshop = R2.dropna(subset=['shop']).groupby('person')['shop'].apply(set).to_dict()
    sub = E[E['同书坊堂号'].notna()] if '同书坊堂号' in E else E.iloc[0:0]
    bad = 0
    for _, r in sub.iterrows():
        for h in str(r['同书坊堂号']).split('、'):
            if h not in pshop.get(r['人物A'], set()) or h not in pshop.get(r['人物B'], set()):
                bad += 1
                break
    rep.check('同书坊: 每条边标的堂号, 两人原始著录里都有', bad == 0, f'{bad} 条对不上' if bad else f'共查 {len(sub)} 条')
    if '同书坊耗时h' in E and (E['同书坊'] > 0).any():
        far = int((E.loc[E['同书坊'] > 0, '同书坊耗时h'].astype(float) > getattr(B, 'SHOP_MAX_H', 1000000000.0) + 1e-06).sum())
        rep.check(f"同书坊: 两地耗时都 ≤ {getattr(B, 'SHOP_MAX_H', 0):g}h(更远的是同名异地堂号, 不建边)", far == 0, f'{far} 条超出' if far else '')
    s_edges = E[(E['同姓籍贯'] > 0) | (E['同姓刊刻地'] > 0)]
    bad = 0
    for _, r in s_edges.iterrows():
        a, b = (r['人物A'], r['人物B'])
        if a not in surname or b not in surname or surname[a] != surname[b] or (surname[a] != r['姓']):
            bad += 1
    rep.check('同姓层: 两头同姓、且都不在姓氏待核名单里', bad == 0, f'{bad} 条不满足' if bad else f'共查 {len(s_edges)} 条')

    def _only(p):
        s = surname.get(p)
        if not s:
            return False
        if p == s:
            return True
        core = re.sub('(家塾|家墊|家)$', '', p)
        return core.endswith(s + '氏')
    if '仅姓节点' in E:
        exp_flag = np.array([_only(a) or _only(b) for a, b in zip(E['人物A'], E['人物B'])])
        got_flag = (E['仅姓节点'] == '是').values
        rep.check("'仅姓节点'标记与独立判断一致", (exp_flag == got_flag).all(), f'{int((exp_flag != got_flag).sum())} 条不一致' if (exp_flag != got_flag).any() else '')
    if '籍贯地理因子' in E:
        j = E[E['同姓籍贯'] > 0]
        dj = (B.P_SURNAME_JG * j['籍贯地理因子'] * j['籍贯时间因子'] - j['同姓籍贯']).abs().max() if len(j) else 0
        k = E[E['同姓刊刻地'] > 0]
        part = (1 - (1 - B.P_SURNAME_KKD * k['刊刻地地理因子']) ** k['同地k'].astype(float)) * k['刊刻地时间因子']
        if B.FORK == '收紧':
            dk = (part - k['同姓刊刻地']).abs().max() if len(k) else 0
        else:
            dk = max(0.0, (part - k['同姓刊刻地']).max()) if len(k) else 0
        rep.check('因子分解乘回去与强度一致(籍贯: 0.3×地理×时间; 刊刻地: 贡献最大一对)', max(dj, dk) < 0.002, f'最大偏差 籍贯 {dj:.4f}, 刊刻地 {dk:.4f}')
    if B.FORK == '收紧' and '仅姓节点' in E:
        leak = int(((E['仅姓节点'] == '是') & ((E['同姓籍贯'] > 0) | (E['同姓刊刻地'] > 0))).sum())
        rep.check('收紧分叉: 仅姓节点没有进同姓×地理层', leak == 0, f'{leak} 条泄漏' if leak else '')
    jg, kkd = person_info(R)
    rng = np.random.default_rng(SEED)

    def recheck(col, locs_of, n=300):
        sub = E[E[col].notna()]
        if not len(sub):
            return None
        sub = sub.iloc[rng.permutation(len(sub))[:n]]
        mism, checked = (0, 0)
        for _, r in sub.iterrows():
            la, lb = (locs_of.get(r['人物A']), locs_of.get(r['人物B']))
            if not la or not lb:
                continue
            ts = [t for t in (idx.get_by_coord(x[0], x[1], y[0], y[1]) for x in la for y in lb) if t is not None]
            if not ts:
                continue
            checked += 1
            if min((abs(x - r[col]) for x in ts)) > 0.011:
                mism += 1
        return (mism, checked)
    for col, locs in [('籍贯耗时h', jg), ('刊刻地耗时h', kkd)]:
        res = recheck(col, locs)
        if res is None:
            continue
        mism, checked = res
        rep.check(f'{col}: 抽 {checked} 条用距离矩阵重查, 数值一致', mism == 0, f'{mism} 条不一致' if mism else '')
    rep.add(f'  硬检查合计: {rep.total - rep.fail}/{rep.total} 通过')
    return exp

def components(pairs, nodes):
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = (find(a), find(b))
        if ra != rb:
            parent[ra] = rb
    sizes = defaultdict(int)
    for n in nodes:
        sizes[find(n)] += 1
    return sorted(sizes.values(), reverse=True)

def structure(rep, E, R, REV, surname):
    rep.add('\n二、结构体检(不判对错, 看有没有异常形状)')
    persons = R['person'].nunique()
    in_edge = set(pd.unique(E[['人物A', '人物B']].values.ravel()))
    rep.add(f'  刻者 {persons} 人; 有边的 {len(in_edge)} 人({len(in_edge) / persons:.1%}); 边 {len(E)} 条')

    def pattern(r):
        ls = [c for c in LAYERS if r[c] > 0]
        return '+'.join(ls) if ls else '(各层都四舍五入为0)'
    pat = E.apply(pattern, axis=1).value_counts()
    rep.add('  边由哪些层构成(条数):')
    for k, v in pat.head(10).items():
        rep.add(f'    {k:<24}{v:>8}  {v / len(E):.1%}')
    only_s = E[(E['同刻一书'] == 0) & (E['同书坊'] == 0)]
    d = E[E['可画'] == '是']
    d_only_s = d[(d['同刻一书'] == 0) & (d['同书坊'] == 0)]
    if '仅姓节点' in E:
        rep.add(f"  涉及'仅姓节点'(王氏这类)的边 {int((E['仅姓节点'] == '是').sum())} 条({(E['仅姓节点'] == '是').mean():.1%}); 可画边里 {int((d['仅姓节点'] == '是').sum())} 条")
    rep.add(f"  可画边 {len(d)} 条, 其中只靠'同姓×地理'成立的 {len(d_only_s)} 条({len(d_only_s) / max(len(d), 1):.1%}); 这部分是推断边, 不是刊刻事实, 论文里要单独说明")
    pure = E[(E['同刻一书'] == 0) & (E['同书坊'] == 0)]
    if '年代差' in E and len(pure):
        miss = pure['年代差'].isna()
        rep.add(f"  纯推断边 {len(pure)} 条中, 因一方无年代而不受时间衰减的 {int(miss.sum())} 条({miss.mean():.0%}); 可画的纯推断边中 {int((miss & (pure['可画'] == '是')).sum())} 条。(年代缺失不猜、不打折; 后续版本补上年代后这些边可能变弱——'信息增加, 边反而减少', 不可读成关系被否定)")
    for lay in ('籍贯', '刊刻地'):
        c = f'{lay}留宿夜数'
        if c in E and E[c].notna().any():
            x = pure[c].dropna() if c in pure else pd.Series(dtype=float)
            if len(x):
                rep.add(f"  纯推断边按{lay}行程(描述, 不影响强度): 当日可达(0 夜) {int((x == 0).sum())}, 1 夜 {int((x == 1).sum())}, 2–3 夜 {int(x.between(2, 3).sum())}, 4 夜以上 {int((x >= 4).sum())}; {lay}盘缠中位数 {pure[f'{lay}盘缠两'].median():.3f} 两; 无此项 {len(pure) - len(x)} 条(该边没有{lay}这一层: 至少一方缺{lay}坐标, 不是漏算)")
    if '边类型' in E:
        rep.add(f'  [{B.FORK}] 边类型: ' + ', '.join((f'{k} {v}' for k, v in E['边类型'].value_counts().items())) + f"; 纯推断边强度 >=0.5 的 {int(((E['边类型'] == '推断') & (E['综合强度'] >= 0.5)).sum())} 条")
    odd = sorted((p for p in R['person'].unique() if '氏' in p and p in surname and (not B.surname_only(p, surname)) and (surname[p] + '氏' in p)))
    if odd:
        rep.add(f"  'X氏'后面还跟着字的 {len(odd)} 个(王氏洛川=号; 李氏鄖陽、尹氏原 结构不明), 按具体的人处理, 其中是否其实只知姓, 可人工看: " + '、'.join(odd[:40]))
    jg, kkd = person_info(R)
    iso = [p for p in R['person'].unique() if p not in in_edge]
    rev = set(REV['刻者'])
    c_rev = [p for p in iso if p in rev]
    c_noloc = [p for p in iso if p not in rev and p not in jg and (p not in kkd)]
    c_rest = [p for p in iso if p not in rev and (p in jg or p in kkd)]
    rep.add(f'  没有任何边的 {len(iso)} 人: 在姓氏待核名单 {len(c_rev)}, 籍贯和刊刻地都无坐标 {len(c_noloc)}, 其余(有坐标但没有同刻/同堂号/同姓相近对象) {len(c_rest)}')
    rep.add(f'  姓氏待核 {len(REV)} 人({len(REV) / persons:.1%} 的刻者), 它们不进同姓层; 清单见 姓氏待核.csv')
    nodes = list(in_edge)
    for name, sub in [('全部边', E), ('可画边(含兜底)', E[E['可画'].fillna('') != ''])]:
        sz = components(map(tuple, sub[['人物A', '人物B']].values), list(pd.unique(sub[['人物A', '人物B']].values.ravel())))
        if sz:
            rep.add(f'  {name}: 连通块 {len(sz)} 个, 最大块 {sz[0]} 人({sz[0] / len(in_edge):.1%} 的有边人物), 第二大 {(sz[1] if len(sz) > 1 else 0)}, 单点对(2人块) {sum((1 for x in sz if x == 2))} 个')
    deg = pd.concat([E['人物A'], E['人物B']]).value_counts()
    rep.add("  边最多的 8 人(看是不是被某一层撑大, 或是'X氏'这类泛称节点):")
    for p, n in deg.head(8).items():
        m = E[(E['人物A'] == p) | (E['人物B'] == p)]
        lay = {c: int((m[c] > 0).sum()) for c in LAYERS}
        tag = '(仅姓)' if B.surname_only(p, surname) else ''
        rep.add(f'    {p + tag:<12}{n:>6} 条  ' + '  '.join((f'{c}{v}' for c, v in lay.items() if v)))
    rep.add(f'  综合强度分位数(10/25/50/75/90%): ' + ' / '.join((f"{E['综合强度'].quantile(x):.3f}" for x in (0.1, 0.25, 0.5, 0.75, 0.9))))
    return deg

def find_input(name, max_depth=3):
    p = os.path.join(B.DATA_DIR, name)
    if os.path.exists(p):
        return p
    base_depth = B.DATA_DIR.rstrip('\\/').count(os.sep)
    for root, dirs, files in os.walk(B.DATA_DIR):
        dirs[:] = [d for d in dirs if d not in ('边表', '__pycache__', '.git', '.idea') and (not d.lower().startswith('venv'))]
        if root.count(os.sep) - base_depth >= max_depth:
            dirs[:] = []
        if name in files:
            return os.path.join(root, name)
    return None

def cbdb_file_of(version):
    key = version if 'CBDB' in version else 'L1_CBDB_F' if version == 'L1' else version + '_CBDB'
    return key if key in B.VERSION_FILES else None

def load_cbdb_ids(version):
    key = cbdb_file_of(version)
    f = find_input(B.VERSION_FILES[key]) if key else None
    if f is None:
        return None
    d = pd.read_csv(f, dtype=str, low_memory=False, usecols=lambda c: c in ('刊刻者', 'CBDB_personid'))
    if 'CBDB_personid' not in d.columns:
        return None
    d = d[d['刊刻者'].notna() & d['CBDB_personid'].notna()].copy()
    d['pid'] = d['CBDB_personid'].str.replace('\\.0$', '', regex=True)
    d['person'] = d['刊刻者'].map(B.person_name)
    d = d[d['person'].notna()]
    g = d.groupby('person')['pid'].agg(lambda s: set(s))
    log(f'  CBDB 人物ID 取自 {os.path.basename(f)} 的 CBDB_personid 列')
    return {p: next(iter(s)) for p, s in g.items() if len(s) == 1}

def load_pairs(fname, a_col, b_col, ok_filter=None):
    f = find_input(fname)
    if f is None:
        return None
    d = pd.read_csv(f, dtype=str, encoding='utf-8-sig')
    if ok_filter is not None:
        d = ok_filter(d)
    return {tuple(sorted(x)) for x in zip(d[a_col], d[b_col]) if x[0] != x[1]}

def auc_of(score_pos, neg_edge_scores, n_neg_total):
    neg_edge = np.sort(np.asarray(neg_edge_scores, dtype=float))
    n0 = n_neg_total - len(neg_edge)
    sp = np.asarray(score_pos, dtype=float)
    if len(sp) == 0 or n_neg_total <= 0:
        return float('nan')
    lo = np.searchsorted(neg_edge, sp, 'left')
    hi = np.searchsorted(neg_edge, sp, 'right')
    less = lo + np.where(sp > 0, n0, 0)
    eq = hi - lo + np.where(sp == 0, n0, 0)
    return float(((less + 0.5 * eq) / n_neg_total).mean())

def external(rep, version, E, R, surname, idx):
    rep.add('\n三、与 CBDB 的对照(亲属 / 社会关系; 不参与建边; 只作描述和参考, 不是对模型的验证, 数字高低都不触发修复)')
    if 'CBDB' in version:
        rep.add("  [说明] 这是 CBDB 版: 籍贯有一部分取自 CBDB, 与下面的亲属/社会关系同源, 所以数字只说明与 CBDB 的一致程度。各版本(L2、L3、CBDB)之间的差异是'加入信息后网络怎么变'的对照, 不是对错, 不需要为此修复。")
    pid_of = load_cbdb_ids(version)
    kin = load_pairs('edges_kin.csv', 'person_a_id', 'person_b_id', lambda d: d[d['kin_relation'] != '非可用'])
    assoc = load_pairs('edges_assoc.csv', 'person_a_id', 'person_b_id')
    if pid_of is None or kin is None or assoc is None:
        miss = [n for n, x in [(B.VERSION_FILES.get(cbdb_file_of(version) or '', '该版本的CBDB版文件'), pid_of), ('edges_kin.csv', kin), ('edges_assoc.csv', assoc)] if x is None]
        rep.add(f"  [跳过] 在 {B.DATA_DIR} 及其 3 层子文件夹里没找到: {' / '.join(miss)}。请把这些文件复制到 {B.DATA_DIR}(或其子文件夹)后重跑, 本节才有结果。")
        return {}
    present = set(R['person'].unique())
    mp = sorted((p for p in pid_of if p in present))
    n = len(mp)
    rep.add(f'  能对上 CBDB 人物的刻者(高置信度、唯一): {n} 人 → 可比较的人物对 {n * (n - 1) // 2}')
    by_id = defaultdict(list)
    for p in mp:
        by_id[pid_of[p]].append(p)

    def to_person_pairs(idpairs):
        out = set()
        for a, b in idpairs:
            for x in by_id.get(a, ()):
                for y in by_id.get(b, ()):
                    out.add((x, y) if x < y else (y, x))
        return out
    kin_p, assoc_p = (to_person_pairs(kin), to_person_pairs(assoc))
    n_pairs = n * (n - 1) // 2
    rep.add(f'  其中有 CBDB 亲属记录的 {len(kin_p)} 对, 有社会关系记录的 {len(assoc_p)} 对(基线: 随机一对人有亲属关系的概率 {len(kin_p) / max(n_pairs, 1):.5%}, 有社会关系 {len(assoc_p) / max(n_pairs, 1):.5%})')
    if len(kin_p) < 30:
        rep.add(f'  [注意] 亲属对只有 {len(kin_p)} 个, 只能看方向, 不能下统计结论')
    mset = set(mp)
    Em = E[E['人物A'].isin(mset) & E['人物B'].isin(mset)]
    score = {(a, b): s for a, b, s in zip(Em['人物A'], Em['人物B'], Em['综合强度'])}
    layer_score = {c: {(a, b): s for a, b, s in zip(Em['人物A'], Em['人物B'], Em[c]) if s > 0} for c in LAYERS}
    res = {}
    for tag, pos in [('亲属', kin_p), ('社会关系', assoc_p)]:
        if not pos:
            continue
        sp = [score.get(p, 0.0) for p in pos]
        neg_edge = [s for p, s in score.items() if p not in pos]
        a_all = auc_of(sp, neg_edge, n_pairs - len(pos))
        res[f'AUC_{tag}'] = a_all
        line = f'  {tag}: 综合强度的 AUC = {a_all:.3f}(0.5=和随机一样, 越接近1越好)'
        per = []
        for c in LAYERS:
            ls = layer_score[c]
            sc = [ls.get(p, 0.0) for p in pos]
            if sum((1 for x in sc if x > 0)):
                ne = [s for p, s in ls.items() if p not in pos]
                per.append(f'{c} {auc_of(sc, ne, n_pairs - len(pos)):.3f}')
        if per:
            line += '; 分层: ' + ', '.join(per)
        rep.add(line)
    rep.add('  按综合强度分段(宇宙 = 上述可比较人物对):')
    rep.add(f"    {'强度段':<14}{'人物对数':>10}{'亲属对':>8}{'亲属率':>9}{'社会关系对':>10}{'社会率':>9}   (与基线相比: 倍)")
    vals = np.array(list(score.values()))
    n_edge_pairs = len(score)
    for lo, hi in STRENGTH_BINS:
        if hi == 0:
            keys = None
            cnt = n_pairs - n_edge_pairs
            kk = len(kin_p) - sum((1 for p in kin_p if p in score))
            aa = len(assoc_p) - sum((1 for p in assoc_p if p in score))
            lab = '无边'
        else:
            keys = {p for p, s in score.items() if lo <= s < hi}
            cnt = len(keys)
            kk = sum((1 for p in kin_p if p in keys))
            aa = sum((1 for p in assoc_p if p in keys))
            lab = f'[{(lo if lo > 1e-06 else 0):g},{min(hi, 1):g})'
        kr = kk / cnt if cnt else float('nan')
        ar = aa / cnt if cnt else float('nan')
        kl = kr / (len(kin_p) / n_pairs) if cnt and kin_p else float('nan')
        al = ar / (len(assoc_p) / n_pairs) if cnt and assoc_p else float('nan')
        rep.add(f'    {lab:<14}{cnt:>10}{kk:>8}{kr:>9.3%}{aa:>10}{ar:>9.3%}   {kl:.1f}× / {al:.1f}×')
    jg, kkd = person_info(R)
    by_sn = defaultdict(list)
    for p in mp:
        if p in surname:
            by_sn[surname[p]].append(p)
    rows = []
    for s, ps in by_sn.items():
        for a, b in itertools.combinations(sorted(ps), 2):
            la, lb = (jg.get(a), jg.get(b))
            t = None
            if la and lb:
                ts = [x for x in (idx.get_by_coord(u[0], u[1], v[0], v[1]) for u in la for v in lb) if x is not None]
                t = min(ts) if ts else None
            rows.append((t, (a, b) in kin_p, (a, b) in assoc_p))
    n_same = len(rows)
    n_diff = n_pairs - n_same
    kin_same = sum((1 for r in rows if r[1]))
    rep.add(f'\n  同姓是否本身就有信息: 同姓人物对 {n_same} 个, 亲属 {kin_same}({kin_same / max(n_same, 1):.3%}); 异姓/姓不明 {n_diff} 个, 亲属 {len(kin_p) - kin_same}({(len(kin_p) - kin_same) / max(n_diff, 1):.4%})')
    rep.add('  同姓人物对按籍贯耗时分段(描述: CBDB 亲属记录随籍贯耗时怎么分布; 选 τ 和 p 时可作参考, 注意样本量):')
    rep.add(f"    {'籍贯耗时(h)':<14}{'同姓对数':>10}{'亲属':>6}{'亲属率':>9}{'社会关系':>9}{'社会率':>9}")
    known = [r for r in rows if r[0] is not None]
    for lo, hi in DIST_BINS:
        sel = [r for r in known if lo <= r[0] < hi]
        if not sel:
            continue
        k = sum((1 for r in sel if r[1]))
        a = sum((1 for r in sel if r[2]))
        lab = f'{lo:g}–{hi:g}' if hi < 100000000.0 else f'>={lo:g}'
        rep.add(f'    {lab:<14}{len(sel):>10}{k:>6}{k / len(sel):>9.3%}{a:>9}{a / len(sel):>9.3%}')
    rep.add(f'    (另有 {n_same - len(known)} 个同姓对缺籍贯坐标, 未计入)')
    return res

def robustness(rep, version, E, idx):
    rep.add('\n  参数稳健性: τ 减半 / 加倍后, 边的强度排序与前 N 条边变不变')
    keep = {k: getattr(B, k) for k in ('TAU_SHOP', 'TAU_SURNAME_JG', 'TAU_SURNAME_KKD')}
    old_log = B.log
    B.log = lambda *a, **k: None
    out = {}
    try:
        base = E.set_index(['人物A', '人物B'])['综合强度']
        topn = min(1000, max(len(base) // 10, 10))

        def top_set(x):
            cut = x.sort_values(ascending=False).iloc[min(topn, len(x)) - 1]
            return set(x[x >= cut - 1e-09].index)
        top0 = top_set(base)
        for f in (0.5, 2.0):
            for k, v in keep.items():
                setattr(B, k, v * f)
            E2 = B.build(version, idx)[0]
            s2 = E2.set_index(['人物A', '人物B'])['综合强度']
            u = base.index.union(s2.index)
            a, b = (base.reindex(u).fillna(0), s2.reindex(u).fillna(0))
            rho = a.rank().corr(b.rank())
            top1 = top_set(s2)
            jac = len(top0 & top1) / len(top0 | top1)
            h0 = set(base.sort_values(ascending=False).head(topn).index)
            h1 = set(s2.sort_values(ascending=False).head(topn).index)
            jac_h = len(h0 & h1) / len(h0 | h1)
            out[f] = (rho, jac, len(s2), jac_h)
    finally:
        for k, v in keep.items():
            setattr(B, k, v)
        B.log = old_log
    for f, (rho, jac, n, jac_h) in out.items():
        rep.add(f'    τ×{f:g}: 边数 {n}(基准 {len(E)}), 强度排序相关 Spearman={rho:.3f}, 前{topn}条边重合度 Jaccard: 含并列(实际 {len(top0)} 条) {jac:.3f} / 严格取{topn}条 {jac_h:.3f}')
    rep.add("    (强度有大量并列值时(如许多同地边恰好是 0.3、0.51、0.657), '严格取N条'会在并列值里随机截断, 以'含并列'为准)")
    rep.add("    (经验: Spearman>0.9 且 Jaccard>0.7 说明排序对 τ 不敏感; 明显低于此, 结论要写成'依赖 τ 的假设')")
    return out

def write_sample_safely(df, path):
    judge_cols = [x for x in df.columns if '判断' in x]
    if os.path.exists(path):
        try:
            old = pd.read_csv(path, encoding='utf-8-sig')
            filled = any((old[x].notna().any() and (old[x].astype(str).str.strip() != '').any() for x in old.columns if '判断' in x or '备注' in x))
        except Exception:
            filled = False
        if filled:
            new_path = path[:-4] + '_新.csv'
            df.to_csv(new_path, index=False, encoding='utf-8-sig')
            log(f'  [保护] {os.path.basename(path)} 里已有你填过的判断或备注, 没有覆盖; 新抽样另存为 {os.path.basename(new_path)}')
            return new_path
    df.to_csv(path, index=False, encoding='utf-8-sig')
    return path

def make_sample(rep, version, E, R, surname):
    rng = np.random.default_rng(SEED)
    jg, kkd = person_info(R)
    names = R.groupby('person').agg(籍贯=('jg_name', lambda s: '/'.join(sorted({str(x) for x in s if pd.notna(x)}))[:40]), 刊刻地=('kkd_name', lambda s: '/'.join(sorted({str(x) for x in s if pd.notna(x)}))[:40]))
    raw = R.groupby('person')['person_raw'].agg(lambda s: '/'.join(sorted(set(s))))
    rows = []

    def take(df, n, tag, basis):
        if not len(df):
            return
        df = df.iloc[rng.permutation(len(df))[:n]]
        for _, r in df.iterrows():
            a, b = (r['人物A'], r['人物B'])
            rows.append({'类别': '边', '层': tag, '对象1': a, '对象2': b, '强度': r['综合强度'], '依据': basis(r, a, b), '判断': '', '备注': ''})

    def who(p):
        tag = '(仅姓节点, 多条记录的合称)' if B.surname_only(p, surname) else ''
        return f"{p}{tag}: 籍贯 {names['籍贯'].get(p, '') or '无'}; 刊刻地 {names['刊刻地'].get(p, '') or '无'}"

    def pl(a, b):
        return f'【A】{who(a)}  【B】{who(b)}'

    def by_strength(df, col, n, tag, basis):
        d = df[df[col] > 0].sort_values(col)
        h = len(d) // 2
        take(d.iloc[h:], n - n // 2, tag + '(强)', basis)
        take(d.iloc[:h], n // 2, tag + '(弱)', basis)
    if '同刻题名' in E:
        take(E[E['同刻一书'] > 0], SAMPLE_N['同刻一书'], '同刻一书', lambda r, a, b: f"同刻题名: {r['同刻题名']}")
    if '同书坊耗时h' in E:
        sh = E[E['同书坊'] > 0]
        take(sh[sh['同书坊耗时h'] < 1], SAMPLE_N['同书坊_同地'], '同书坊_同地', lambda r, a, b: f"堂号 {r['同书坊堂号']}, 耗时 {r['同书坊耗时h']}h")
        take(sh[sh['同书坊耗时h'] >= 1], SAMPLE_N['同书坊_异地'], '同书坊_异地', lambda r, a, b: f"堂号 {r['同书坊堂号']}, 耗时 {r['同书坊耗时h']}h; {pl(a, b)}")
    by_strength(E, '同姓籍贯', SAMPLE_N['同姓籍贯'], '同姓籍贯', lambda r, a, b: f"姓{r['姓']}, 籍贯耗时 {r['籍贯耗时h']}h, 年代差 {r['年代差']}; {pl(a, b)}")
    by_strength(E, '同姓刊刻地', SAMPLE_N['同姓刊刻地'], '同姓刊刻地', lambda r, a, b: f"姓{r['姓']}, 刊刻地耗时 {r['刊刻地耗时h']}h, 年代差 {r['年代差']}; {pl(a, b)}")
    take(E[E['可画'] == '兜底'], SAMPLE_N['兜底'], '兜底', lambda r, a, b: pl(a, b))
    sp = [p for p in surname if '氏' in raw.get(p, '') or len(p) >= 3]
    pick = [sp[i] for i in rng.permutation(len(sp))[:SAMPLE_N['姓氏判定']]]
    for p in pick:
        rows.append({'类别': '姓氏', '层': '姓氏判定', '对象1': p, '对象2': '', '强度': '', '依据': f"原文写法 {raw.get(p, '')}  → 判定姓 {surname[p]}", '判断': '', '备注': ''})
    S = pd.DataFrame(rows)
    path = write_sample_safely(S, os.path.join(B.OUT_ROOT, version, SAMPLE_FILE))
    rep.add(f'\n四、人工抽样表: {path}  共 {len(S)} 行')
    rep.add("    请对着原始著录填'判断'列: 对(数据无误且关系说得通) / 数据错(同人异名、人名分割错、姓判错、地点错) / 存疑")
    rep.add('    填完运行: python 05_check_edges.py --score')

def score_sample(version):
    path = os.path.join(B.OUT_ROOT, version, SAMPLE_FILE)
    S0 = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
    for c in ['判断', '备注']:
        S0[c] = S0[c].fillna('').astype(str).str.strip() if c in S0 else ''
    lead = S0['备注'].str.extract('^(数据错|存疑|对)', expand=False).fillna('')
    took = (S0['判断'] == '') & (lead != '')
    if took.any():
        S0.loc[took, '判断'] = lead[took]
        log(f"  有 {int(took.sum())} 行'判断'为空, 已取备注开头的 对/数据错/存疑 作为判断")
    notes = S0[S0['备注'] != '']
    if len(notes):
        npath = os.path.join(B.OUT_ROOT, version, '抽样备注汇总.csv')
        notes.to_csv(npath, index=False, encoding='utf-8-sig')
        log(f'\n抽样表里写了备注的 {len(notes)} 行(已另存 {npath}):')
        for _, r in notes.iterrows():
            log(f"  [{r['层']}] {r['对象1']} — {r.get('对象2', '')}  判断={r['判断'] or '(空)'}  备注: {r['备注']}")
    odd = S0[(S0['判断'] != '') & ~S0['判断'].isin(['对', '数据错', '存疑'])]
    if len(odd):
        log(f"\n[注意] 有 {len(odd)} 行'判断'不是 对/数据错/存疑 之一, 不计入统计: " + ', '.join(sorted(set(odd['判断'])))[:200])
    S = S0[S0['判断'].isin(['对', '数据错', '存疑'])]
    if S.empty:
        log(f"{path} 里'判断'列还没有有效填写(对/数据错/存疑), 先填表。")
        return
    log(f'\n人工抽样结果({version}): 共 {len(S)} 条已判断')
    log(f"{'层':<16}{'已判':>5}{'对':>5}{'数据错':>7}{'存疑':>6}{'数据错率':>10}   Wilson 95%上界")
    for tag, g in S.groupby('层'):
        n_ok = int((g['判断'] == '对').sum())
        n_bad = int((g['判断'] == '数据错').sum())
        n_q = int((g['判断'] == '存疑').sum())
        den = n_ok + n_bad
        rate = n_bad / den if den else float('nan')
        up = 1 - wilson_low(den - n_bad, den) if den else float('nan')
        log(f'{tag:<16}{len(g):>5}{n_ok:>5}{n_bad:>7}{n_q:>6}{rate:>10.1%}   {up:>8.1%}')
    log("  读法: 数据错率 = 数据错 /(对+数据错), 存疑不计入分母但要看占比; 上界是'抽样这么少, 真实错误率最高可能到多少'。")

def progression(src='L1', dst='L2b_F', n_sample=100):
    rd = lambda v: pd.read_csv(os.path.join(B.DATA_DIR, B.VERSION_FILES[v]), dtype=str, low_memory=False).set_index('ID')
    a, b = (rd(src), rd(dst))
    log(f'\n=============== 递进对照: {src} → {dst} ===============')
    assert a.index.equals(b.index), '两个版本的记录 ID 不一致, 不能逐条对照'
    nop = a['刊刻者'].isna()
    gain = nop & b['刊刻者'].notna()
    has_h = a['书坊堂号'].notna()
    has_p = a['刊刻地'].notna()
    log(f'  {src} 无刻者记录 {int(nop.sum())} 条, {dst} 为其中 {int(gain.sum())} 条补上了刻者')
    kinds = {'堂号+刊刻地': has_h & has_p, '仅堂号': has_h & ~has_p, '仅刊刻地': ~has_h & has_p, '两者皆无': ~has_h & ~has_p}
    for k, m in kinds.items():
        log(f'    {k:<8} {src}无刻者 {int((nop & m).sum()):>6} 条, 其中 {dst} 补上刻者 {int((gain & m).sum()):>5} 条')
    log(f"  → 带有 {src} 自身线索(堂号或刊刻地)的对照案例共 {int((gain & (has_h | has_p)).sum())} 条; {int((gain & ~has_h & ~has_p).sum())} 条在 {src} 里毫无线索(只是'新增的刻者', 无从对照)")
    sp = a[a['刊刻者'].notna()].copy()
    sp['p'] = sp['刊刻者'].map(B.person_name)
    sp = sp[sp['p'].notna()]
    sp['hk'] = sp['书坊堂号'].map(lambda s: B.shop_key(s) if pd.notna(s) else None)
    sp['pl'] = sp['刊刻地_配准_CHGIS名'].fillna(sp['刊刻地'])
    by_hall = sp.dropna(subset=['hk']).groupby('hk')['p'].agg(lambda s: sorted(set(s)))
    by_place = sp.dropna(subset=['pl']).groupby('pl')['p'].agg(lambda s: sorted(set(s)))
    sn = lambda x: x[:2] if x[:2] in B.COMPOUND_SURNAMES else x[:1]
    surname_freq = pd.Series([sn(p) for p in sp['p'].unique()]).value_counts(normalize=True)
    rows = []
    for rid in a.index[gain & (has_h | has_p)]:
        r = a.loc[rid]
        truth = B.norm(b.loc[rid, '刊刻者'])
        hk = B.shop_key(r['书坊堂号']) if pd.notna(r['书坊堂号']) else None
        pl = r['刊刻地_配准_CHGIS名'] if pd.notna(r.get('刊刻地_配准_CHGIS名')) else r['刊刻地']
        kind = '堂号+刊刻地' if has_h[rid] and has_p[rid] else '仅堂号' if has_h[rid] else '仅刊刻地'
        cand_h = by_hall.get(hk, []) if hk else []
        cand_p = by_place.get(pl, []) if pd.notna(pl) else []
        rows.append({'ID': rid, '题名': r['题名'], '类型': kind, f'{src}堂号': r['书坊堂号'], '堂号可识别': hk is not None, f'{src}刊刻地': pl, f'{dst}补上的刻者': truth, '同堂号候选数': len(cand_h), '同堂号_同名一致': truth in cand_h, '同堂号_同姓一致': any((sn(x) == sn(truth) for x in cand_h)) if cand_h else None, '同堂号_随机基线': 1 - (1 - surname_freq.get(sn(truth), 0)) ** len(cand_h) if cand_h else None, '同地候选数': len(cand_p), '同地_同名一致': truth in cand_p, '同地_同姓一致': any((sn(x) == sn(truth) for x in cand_p)) if cand_p else None, '同地_随机基线': 1 - (1 - surname_freq.get(sn(truth), 0)) ** len(cand_p) if cand_p else None})
    T = pd.DataFrame(rows)
    if T.empty:
        log('  没有可对照的案例。')
        return
    log('\n  ① 堂号 → 刻者: 源版本里与该堂号同堂号的刻者, 和目标版本补上的刻者是什么关系')
    t = T[T['堂号可识别']]
    h = t[t['同堂号候选数'] > 0]
    log(f'    有可识别堂号的案例 {len(t)} 条; 其中该堂号在 {src} 里还出现在有刻者的记录上、能给出候选的 {len(h)} 条')
    if len(h):
        base = float(h['同堂号_随机基线'].mean())
        log(f"    候选里有同名者: {int(h['同堂号_同名一致'].sum())}/{len(h)}({h['同堂号_同名一致'].mean():.0%}); 候选里有同姓者: {int(h['同堂号_同姓一致'].sum())}/{len(h)}({h['同堂号_同姓一致'].mean():.0%}); 随机凑同样人数的候选、碰巧有同姓的基线 {base:.1%}(候选平均 {h['同堂号候选数'].mean():.1f} 人)")
        log("    读法: '同名一致'低、'同姓一致'明显高于随机基线 → 同堂号的人群往往同姓, 但并非同一个人。(只描述, 不下'同族'结论。)")
    log('\n  ② 刊刻地 → 刻者: 源版本里在同一地点刻书的刻者, 和目标版本补上的刻者是什么关系')
    q = T[T['同地候选数'] > 0]
    if len(q):
        log(f"    案例 {len(q)} 条(该地点在 {src} 里有刻者); 候选里有同名者: {int(q['同地_同名一致'].sum())}/{len(q)}({q['同地_同名一致'].mean():.0%}); 有同姓者: {int(q['同地_同姓一致'].sum())}/{len(q)}({q['同地_同姓一致'].mean():.0%}, 随机基线 {q['同地_随机基线'].mean():.0%}); 平均候选 {q['同地候选数'].mean():.0f} 人")
        log("    读法: 同地候选通常有几十人, 一致率高也不说明地点本身带有多少信息, 只说明'同城同姓'会多次出现; 所以刊刻地只用来算距离, 不用来推人。")
    log('\n  ③ 分类型明细(案例数 / 堂号可识别 / 同堂号同姓一致):')
    for k, g in T.groupby('类型'):
        gh = g[g['同堂号候选数'] > 0]
        log(f"    {k:<8}{len(g):>5}  可识别堂号 {int(g['堂号可识别'].sum()):>4}  有同堂号候选 {len(gh):>3}  同姓一致 {(int(gh['同堂号_同姓一致'].sum()) if len(gh) else 0):>3}")
    root = os.path.join(B.DATA_DIR, '边表')
    out = os.path.join(root, f'递进对照_{src}到{dst}.csv')
    os.makedirs(root, exist_ok=True)
    T.to_csv(out, index=False, encoding='utf-8-sig')
    rng = np.random.default_rng(SEED)
    samp = T.iloc[rng.permutation(len(T))[:n_sample]].copy()
    samp['你的判断(对/错/存疑)'] = ''
    write_sample_safely(samp, os.path.join(root, f'递进对照_{src}到{dst}_抽样{len(samp)}.csv'))
    log(f'\n  已写出: {out}\n  另有随机 {len(samp)} 条的抽样表(可人工看 {dst} 补上的人和 {src} 的堂号线索是否对得上)')
    log(f"  提示: {src} 和 {dst} 的边表都生成后, 这批记录涉及的刻者在两个版本边表里的边数/强度变化, 就是'递进'的网络层面表现。")

def check_version(version, idx, fast=False):
    rep = Report()
    rep.add(f'=============== 边表质量报告: {version}  (建模分叉: {B.FORK}) ===============')
    E, REV, R = load_all(version)
    persons = R['person'].unique().tolist()
    surname, _ = B.build_surname_index(persons)
    hard_checks(rep, version, E, R, surname, idx)
    structure(rep, E, R, REV, surname)
    ext = external(rep, version, E, R, surname, idx)
    rob = {}
    if not fast:
        rob = robustness(rep, version, E, idx)
    make_sample(rep, version, E, R, surname)
    rep.add(f'\n总结: 硬检查 {rep.total - rep.fail}/{rep.total} 通过' + ('; 可以把同样的参数推到其余版本。' if rep.fail == 0 else '; 有失败项, 先修再推其余版本。'))
    with open(os.path.join(B.OUT_ROOT, version, '质量报告.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(rep.lines))
    d = {'分叉': B.FORK, '版本': version, '刻者数': len(persons), '边数': len(E), '可画边': int((E['可画'] == '是').sum()), '有边人物占比': round(len(set(pd.unique(E[['人物A', '人物B']].values.ravel()))) / len(persons), 3), '姓氏待核占比': round(len(REV) / len(persons), 3), '硬检查失败项': rep.fail}
    d.update({k: round(v, 3) for k, v in ext.items()})
    if rob:
        d['排序相关_τ减半'] = round(rob[0.5][0], 3)
        d['排序相关_τ加倍'] = round(rob[2.0][0], 3)
    return d

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--score', action='store_true')
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--progress', action='store_true')
    ap.add_argument('--version', help='只查这一个版本, 如 L1_CBDB_F(默认 L1)')
    ap.add_argument('--src', default='L1')
    ap.add_argument('--dst', default='L2b_F')
    ap.add_argument('--data-dir')
    ap.add_argument('--fork', default='基准', help='基准(默认) / 收紧 / 补地只作籍贯 / 排除粗粒度地名 / 缺年代推断不计 / 排除跨代同名 / both(前两个) / all')
    args = ap.parse_args()
    forks = list(B.FORKS) if args.fork == 'all' else ['基准', '收紧'] if args.fork == 'both' else [args.fork]
    B.use_fork(forks[0], args.data_dir)
    if args.progress:
        progression(args.src, args.dst)
        return
    versions = args.version.split(',') if args.version else list(B.VERSION_FILES) if args.all else [B.TEST_VERSION]
    idx = None if args.score else B.DistanceIndex()
    summary = []
    for fk in forks:
        B.use_fork(fk, args.data_dir)
        log(f'\n================ 分叉: {fk} ================')
        for v in versions:
            if args.score:
                if os.path.exists(os.path.join(B.OUT_ROOT, v, SAMPLE_FILE)):
                    score_sample(v)
                continue
            if not os.path.exists(os.path.join(B.OUT_ROOT, v, '边表.csv')):
                log(f'[跳过] {fk}/{v}: 还没有边表, 先运行 04_build_edges.py' + (' --all' if args.all else ''))
                continue
            summary.append(check_version(v, idx, fast=args.fast))
    if args.all and summary:
        S = pd.DataFrame(summary)
        tag = '' if forks == ['基准'] else '_' + '_'.join(forks)
        out = os.path.join(B.DATA_DIR, '边表', f'质量汇总{tag}.csv')
        S.to_csv(out, index=False, encoding='utf-8-sig')
        log('\n' + S.to_string(index=False))
        log(f'\n已写出: {out}')
if __name__ == '__main__':
    main()


# ===== 06_compare_versions.py =====
import os
import re
import sys
import argparse
import importlib
from collections import Counter, defaultdict
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
log = B.log
BASE = 'L1'
ATTR_DEFAULT = ['L2a_F', 'L2b_F', 'L3_F', 'L1_CBDB_F']
TOP_N = 20
DELTA = 0.01
KEY_FU = ['应天府', '建宁府', '苏州府', '杭州府', '徽州府', '常州府', '湖州府', '松江府']

def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    n, s = (len(x), x.sum())
    if n == 0 or s <= 0:
        return float('nan')
    return float(2 * np.sum(np.arange(1, n + 1) * x) / (n * s) - (n + 1) / n)

def jaccard(a, b):
    u = len(a | b)
    return len(a & b) / u if u else float('nan')

def rkey(c):
    return (round(c[0], 4), round(c[1], 4))
FU_TABLE = '全项目_坐标_府_CHGIS1580.csv'

def coord_to_fu():
    p = os.path.join(B.DATA_DIR, FU_TABLE)
    if os.path.exists(p):
        t = pd.read_csv(p, encoding='utf-8-sig')
        t = t[t['府_1580'] != '未归府']
        log(f'  府: 用 {FU_TABLE}(CHGIS V6, 1580 年府级政区, 点在面内)')
        return {rkey((lo, la)): f for lo, la, f in zip(t['经度'], t['纬度'], t['府_1580'])}
    log(f"  [提示] 没有 {FU_TABLE}, 府按'刊刻地_府级'投票(覆盖较差, 未归府会偏多)")
    votes = defaultdict(Counter)
    for f in B.VERSION_FILES.values():
        p = os.path.join(B.DATA_DIR, f)
        if not os.path.exists(p):
            continue
        d = pd.read_csv(p, dtype=str, low_memory=False, usecols=lambda c: c in ('刊刻地_府级', '刊刻地_有坐标', '刊刻地_配准_经度', '刊刻地_配准_纬度'))
        if '刊刻地_府级' not in d:
            continue
        d = d[d['刊刻地_府级'].notna() & (d['刊刻地_有坐标'] == 'True')]
        d = d[d['刊刻地_府级'].str.endswith(('府', '州'))]
        for lo, la, fu in zip(d['刊刻地_配准_经度'], d['刊刻地_配准_纬度'], d['刊刻地_府级']):
            votes[rkey((float(lo), float(la)))][fu] += 1
    return {k: c.most_common(1)[0][0] for k, c in votes.items()}
COORD_NAMES = defaultdict(Counter)

def person_attrs(version):
    R, _ = B.load_version(os.path.join(B.DATA_DIR, B.VERSION_FILES[version]))
    for c, n in zip(R['kkd'], R['kkd_name']):
        if c and isinstance(n, str):
            COORD_NAMES[rkey(c)][n] += 1
    for c, n in zip(R['jg'], R['jg_name']):
        if c and isinstance(n, str):
            COORD_NAMES[rkey(c)][n] += 1
    A = {}
    for p, g in R.groupby('person'):
        A[p] = {'jg': frozenset((rkey(c) for c in g['jg'] if c)), 'kkd': Counter((rkey(c) for c in g['kkd'] if c)), 'year': frozenset((int(y) for y in g['year'] if y is not None and y == y)), 'shop': frozenset((B.norm(s) for s in g['shop_raw'] if s)), 'n': len(g)}
    return A

def fu_of(a, c2f, mode='混合'):
    use_k = mode in ('混合', '只按刊刻地')
    use_j = mode in ('混合', '只按籍贯')
    cnt = Counter()
    if use_k:
        for c, k in a['kkd'].items():
            if c in c2f:
                cnt[c2f[c]] += k
    if not cnt and use_j:
        for c in a['jg']:
            if c in c2f:
                cnt[c2f[c]] += 1
    if cnt:
        return cnt.most_common(1)[0][0]
    has = use_k and a['kkd'] or (use_j and a['jg'])
    return '未归府' if has else '无坐标'

def load_edges(version, root=None):
    p = os.path.join(root or B.OUT_ROOT, version, '边表.csv')
    if not os.path.exists(p):
        return None
    E = pd.read_csv(p, encoding='utf-8-sig', low_memory=False, usecols=lambda c: c in ('人物A', '人物B', '综合强度', '可画', '同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓', '同伴之伴', '同时代著者', '同书异版', '共用刊工'))
    E['key'] = list(zip(E['人物A'], E['人物B']))
    return E

def node_table(E, nodes):
    e = E[E['人物A'].isin(nodes) & E['人物B'].isin(nodes)]
    s = np.concatenate([e['综合强度'].values, e['综合强度'].values])
    x = pd.DataFrame({'person': np.concatenate([e['人物A'].values, e['人物B'].values]), 's': s, 's02': s >= 0.2, 's05': s >= 0.5, 'd': np.concatenate([(e['可画'] == '是').values] * 2)})
    T = x.groupby('person').agg(边数=('s', 'size'), 强度之和=('s', 'sum'), 强度02=('s02', 'sum'), 强度05=('s05', 'sum'), 可画边数=('d', 'sum'))
    T = T.reindex(sorted(nodes)).fillna(0)
    return (T, e)

def core_metrics(E, nodes, sname, only):
    T, e = node_table(E, nodes)
    has = T['边数'] > 0
    s_all = T['强度之和']
    total = s_all.sum()
    e_no = e[~e['人物A'].map(only).fillna(False).astype(bool) & ~e['人物B'].map(only).fillna(False).astype(bool)]
    T_no, _ = node_table(e_no, {p for p in nodes if not only.get(p)})
    top = T[has].sort_values(['强度之和', '边数'], ascending=False).head(TOP_N)
    top_s = Counter((sname.get(p) or '待核' for p in top.index))
    by_s = s_all.groupby(lambda p: sname.get(p) or '待核').sum().sort_values(ascending=False)
    m = {'L1范围_边数': len(e), 'L1范围_可画边': int((e['可画'] == '是').sum()), 'L1范围_有边人数': int(has.sum()), 'L1范围_有边比例': round(has.mean(), 4), 'L1范围_有可画边比例': round((T['可画边数'] > 0).mean(), 4), '强度>=0.5边数': int((e['综合强度'] >= 0.5).sum()), '强度>=0.2边数': int((e['综合强度'] >= 0.2).sum()), '基尼_度数_全体': round(gini(T['边数']), 4), '基尼_强度_全体': round(gini(s_all), 4), '基尼_强度_有边者': round(gini(s_all[has]), 4), '基尼_强度_有边者_去仅姓': round(gini(T_no.loc[T_no['边数'] > 0, '强度之和']), 4), f'前{TOP_N}强度占比': round(top['强度之和'].sum() / total, 4) if total else float('nan'), f'前{TOP_N}姓氏数': len(top_s), f'前{TOP_N}最多的姓': top_s.most_common(1)[0][0] if top_s else '', f'前{TOP_N}最多姓人数': top_s.most_common(1)[0][1] if top_s else 0, f'前{TOP_N}中仅姓节点': int(sum((bool(only.get(p)) for p in top.index))), '强度最大的姓': by_s.index[0] if total else '', '该姓强度占比': round(by_s.iloc[0] / total, 4) if total else float('nan'), '前2姓强度占比': round(by_s.iloc[:2].sum() / total, 4) if total else float('nan'), '仅姓节点强度占比': round(s_all[[p for p in T.index if only.get(p)]].sum() / total, 4) if total else float('nan')}
    return (m, T, e, top)

def fu_tables(v, E, A_v, A1, nodes, T, c2f):
    fu_v = {p: fu_of(a, c2f) for p, a in A_v.items()}
    fu_1 = {p: fu_of(A1[p], c2f) for p in nodes}
    full = pd.concat([pd.DataFrame({'p': E['人物A'], 's': E['综合强度']}), pd.DataFrame({'p': E['人物B'], 's': E['综合强度']})]).groupby('p')['s'].sum()
    rows = []

    def src(p):
        if p not in A_v:
            return '本版无此人'
        if fu_1[p] == fu_v[p]:
            return '同L1'
        return 'L1时无坐标' if fu_1[p] == '无坐标' else 'L1时他府或未归府'
    t = pd.DataFrame({'府': [fu_v.get(p, '本版无此人') for p in T.index], '府来源': [src(p) for p in T.index], '强度之和': T['强度之和'].values, '有边': (T['边数'] > 0).values})
    tot = t['强度之和'].sum()
    for (f, s), g in t.groupby(['府', '府来源']):
        rows.append({'版本': v, '范围': 'L1范围', '府': f, '府来源': s, '人数': len(g), '有边人数': int(g['有边'].sum()), '强度之和': round(g['强度之和'].sum(), 3), '强度占比': round(g['强度之和'].sum() / tot, 4) if tot else np.nan})
    for mode in ('只按刊刻地', '只按籍贯'):
        fm = {p: fu_of(A_v[p], c2f, mode) if p in A_v else '本版无此人' for p in T.index}
        g = pd.DataFrame({'府': [fm[p] for p in T.index], 's': T['强度之和'].values, 'h': (T['边数'] > 0).values})
        for f, gg in g.groupby('府'):
            rows.append({'版本': v, '范围': f'L1范围_{mode}', '府': f, '府来源': '', '人数': len(gg), '人数占比': round(len(gg) / len(g), 4), '有边人数': int(gg['h'].sum()), '强度之和': round(gg['s'].sum(), 3), '强度占比': round(gg['s'].sum() / tot, 4) if tot else np.nan})
    newp = [p for p in A_v if p not in nodes]
    for scope, ps in (('新增刻者', newp), ('全网', list(A_v))):
        g = pd.DataFrame({'府': [fu_v[p] for p in ps], 's': [full.get(p, 0.0) for p in ps]})
        n_all, s_all = (len(g), g['s'].sum())
        for f, gg in g.groupby('府'):
            rows.append({'版本': v, '范围': scope, '府': f, '府来源': '', '人数': len(gg), '人数占比': round(len(gg) / n_all, 4) if n_all else np.nan, '有边人数': int((gg['s'] > 0).sum()), '强度之和': round(gg['s'].sum(), 3), '强度占比': round(gg['s'].sum() / s_all, 4) if s_all else np.nan})
    F = pd.DataFrame(rows)
    cols = {}
    L = F[F['范围'] == 'L1范围'].groupby('府')['强度占比'].sum()
    N = F[F['范围'] == '新增刻者'].set_index('府')
    W = F[F['范围'] == '全网'].set_index('府')
    n_new_loc = N.drop(index=['无坐标'], errors='ignore')['人数'].sum()
    for f in KEY_FU + ['未归府']:
        cols[f'{f}强度占比'] = round(float(L.get(f, 0.0)), 4)
    for f in KEY_FU + ['未归府']:
        cols[f'全网_{f}强度占比'] = round(float(W['强度占比'].get(f, 0.0)), 4) if len(W) else np.nan
    for f in KEY_FU:
        cols[f'新增刻者_{f}人数占比(有坐标者)'] = round(float(N['人数'].get(f, 0)) / n_new_loc, 4) if n_new_loc else np.nan
    cols['新增刻者_有坐标人数'] = int(n_new_loc)
    cols['新增刻者强度占全网'] = round(float(sum((full.get(p, 0.0) for p in newp)) / full.sum()), 4) if full.sum() else np.nan
    for f in ('应天府', '建宁府', '苏州府'):
        cols[f'{f}强度之和(L1范围)'] = round(float(F[(F['范围'] == 'L1范围') & (F['府'] == f)]['强度之和'].sum()), 2)
    for mode in ('只按刊刻地', '只按籍贯'):
        Lm = F[F['范围'] == f'L1范围_{mode}'].set_index('府')
        for f in ('应天府', '建宁府', '苏州府', '徽州府'):
            cols[f'{f}强度占比_{mode}'] = round(float(Lm['强度占比'].get(f, 0.0)), 4) if len(Lm) else np.nan
    m = F[F['范围'] == 'L1范围']
    for s in ('L1时无坐标', 'L1时他府或未归府'):
        cols[f'L1范围_强度来自{s}的人'] = round(float(m.loc[m['府来源'] == s, '强度占比'].sum()), 4)
    return (F, cols)

def giant(e):
    par = {}

    def f(x):
        while par.setdefault(x, x) != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in zip(e['人物A'], e['人物B']):
        ra, rb = (f(a), f(b))
        if ra != rb:
            par[ra] = rb
    return max(Counter((f(x) for x in par)).values()) if par else 0

def top_persons(T, only, n=TOP_N):
    x = T[(T['边数'] > 0) & ~T.index.map(lambda p: bool(only.get(p)))]
    return x.sort_values(['强度之和', '边数'], ascending=False).head(n)

def version_metrics(v, E, A_v, A1, nodes, only, sname, nrec, c2f, E1, top1, T1=None):
    m0, T, e, top = core_metrics(E, nodes, sname, only)
    single = [p for p in nodes if nrec[p] == 1]
    multi = [p for p in nodes if nrec[p] >= 4]
    k1, kv = (set(E1['key']), set(e['key']))
    d1 = set(E1.loc[E1['可画'] == '是', 'key'])
    dv = set(e.loc[e['可画'] == '是', 'key'])
    both = E1.merge(e[['key', '综合强度']], on='key', suffixes=('_1', '_v'))
    rho = both['综合强度_1'].rank().corr(both['综合强度_v'].rank()) if len(both) > 2 else float('nan')
    persons_v = set(A_v)
    new_p = persons_v - nodes
    has_v = set(E['人物A']) | set(E['人物B'])
    m = {'版本': v, 'L1刻者仍在': len(nodes & persons_v), '本版刻者数': len(persons_v), '新增刻者': len(new_p), '新增刻者中有边': len(new_p & has_v)}
    m.update(m0)
    m[f'前{TOP_N}与L1重合'] = round(jaccard(set(top.index), top1), 4)
    if T1 is not None:
        tp, tp1 = (top_persons(T, only), top_persons(T1, only))
        m[f'前{TOP_N}与L1重合_具体人物'] = round(jaccard(set(tp.index), set(tp1.index)), 4)
        s1, sv = (T1['强度之和'], T['强度之和'].reindex(T1.index))
        m['强度排序相关_对L1_全体'] = round(s1.rank().corr(sv.rank()), 4)
        both_ = (s1 > 0) & (sv > 0)
        if both_.sum() > 2:
            r1 = s1[both_].rank(ascending=False)
            rv = sv[both_].rank(ascending=False)
            m['强度排序相关_对L1_两版都有边者'] = round(r1.corr(rv), 4)
            m['名次变化中位数_两版都有边者'] = float((r1 - rv).abs().median())
    m['最大连通块人数_全部边'] = giant(e)
    m['最大连通块人数_可画边'] = giant(e[e['可画'] == '是'])
    m.update({'单记录刻者有边比例': round(float((T.loc[single, '边数'] > 0).mean()), 4) if single else float('nan'), '4条以上记录刻者有边比例': round(float((T.loc[multi, '边数'] > 0).mean()), 4) if multi else float('nan'), 'L1边保留率': round(len(k1 & kv) / len(k1), 4) if k1 else float('nan'), 'L1可画边保留率': round(len(d1 & dv) / len(d1), 4) if d1 else float('nan'), '新增边(对L1)': len(kv - k1), '消失边(对L1)': len(k1 - kv), '保留边强度排序相关': round(rho, 4)})
    F, cols = fu_tables(v, E, A_v, A1, nodes, T, c2f)
    m.update(cols)
    top_rows = pd.DataFrame({'版本': v, '名次': range(1, len(top) + 1), '刻者': top.index, '姓': [sname.get(p) or '待核' for p in top.index], '仅姓节点': ['是' if only.get(p) else '' for p in top.index], '强度之和': top['强度之和'].round(3).values, '边数': top['边数'].astype(int).values, '强度>=0.5边数': top['强度05'].astype(int).values})
    return (m, T, e, F, top_rows)
LAYERS = ['同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓', '同伴之伴', '同时代著者', '同书异版', '共用刊工']

def attribute(e1, ev, A1, Av, sname):
    cols = ['综合强度'] + [c for c in LAYERS if c in e1.columns and c in ev.columns]
    a = e1.set_index('key')[cols]
    b = ev.set_index('key')[cols]
    J = a.join(b, how='outer', lsuffix='_L1', rsuffix='_本版')
    s1, sv = (J['综合强度_L1'].fillna(0), J['综合强度_本版'].fillna(0))
    J['状态'] = np.where(J['综合强度_L1'].isna(), '新增', np.where(J['综合强度_本版'].isna(), '消失', np.where(sv - s1 > DELTA, '变强', np.where(s1 - sv > DELTA, '变弱', '基本不变'))))
    J = J[J['状态'] != '基本不变'].copy()
    for c in cols:
        J[f'{c}_L1'] = J[f'{c}_L1'].fillna(0)
        J[f'{c}_本版'] = J[f'{c}_本版'].fillna(0)
        J[f'{c}_变化'] = (J[f'{c}_本版'] - J[f'{c}_L1']).round(4)
    lay = [c for c in cols if c != '综合强度']
    D = J[[f'{c}_变化' for c in lay]].abs()
    D.columns = lay
    J['主要变化层'] = np.where(D.max(axis=1) > 0, D.idxmax(axis=1), '无(只因合成方式)')

    def changed(p):
        x, y = (A1.get(p), Av.get(p))
        if y is None:
            return ({'gone'}, False)
        out = set()
        if x['jg'] != y['jg']:
            out.add('jg')
        if set(x['kkd']) != set(y['kkd']):
            out.add('kkd')
        elif x['kkd'] != y['kkd'] or x['n'] != y['n']:
            out.add('n')
        if x['year'] != y['year']:
            out.add('year')
        if x['shop'] != y['shop']:
            out.add('shop')
        copied = bool(set(y['kkd']) - set(x['kkd']) & set(y['jg']))
        return (out, copied)
    cache = {}
    fields, copied, newpair = ([], [], [])
    for (pa, pb), st in zip(J.index, J['状态']):
        (fa, ca), (fb, cb) = (cache.setdefault(pa, changed(pa)), cache.setdefault(pb, changed(pb)))
        ch = fa | fb
        fields.append('、'.join(sorted(ch)) if ch else '')
        copied.append('是' if ca or cb else '')
        no_coord = lambda p: not A1[p]['jg'] and (not A1[p]['kkd'])
        newpair.append('是' if st == '新增' and (no_coord(pa) or no_coord(pb)) else '')
    J['两人变化的字段'] = fields
    J['新增刊刻地与籍贯同点'] = copied
    J['新可能对'] = newpair
    J.insert(0, '人物A', [k[0] for k in J.index])
    J.insert(1, '人物B', [k[1] for k in J.index])
    J.insert(2, '姓', [sname.get(k[0]) or '' for k in J.index])
    J.insert(3, '状态', J.pop('状态'))
    J.insert(4, '主要变化层', J.pop('主要变化层'))
    J['强度变化'] = (sv - s1).reindex(J.index).round(4)
    return J.reset_index(drop=True)

def fr_identity(versions):
    rows = []
    for v in versions:
        if '_F' not in v:
            continue
        r = v.replace('_F', '_R')
        if r not in versions:
            continue
        a, _ = B.load_version(os.path.join(B.DATA_DIR, B.VERSION_FILES[v]))
        b, _ = B.load_version(os.path.join(B.DATA_DIR, B.VERSION_FILES[r]))
        ps = sorted(set(a['person']) | set(b['person']))
        sn, _ = B.build_surname_index(ps)
        J = a[['rid', 'person']].merge(b[['rid', 'person']], on='rid', how='outer', suffixes=('_F', '_R'))

        def cat(x, y):
            if pd.isna(x):
                return 'F无刻者、R有'
            if pd.isna(y):
                return 'F有、R无刻者'
            if x == y:
                return '未变'
            return '改名·同姓' if sn.get(x) and sn.get(x) == sn.get(y) else '改名·改姓或姓待核'
        c = Counter((cat(x, y) for x, y in zip(J['person_F'], J['person_R'])))
        pf, pr = (set(a['person']), set(b['person']))
        rows.append({'F版': v, 'R版': r, '记录行': len(J), **c, '人物_只在F': len(pf - pr), '人物_只在R': len(pr - pf), '人物_两版都有': len(pf & pr)})
    return pd.DataFrame(rows).fillna(0)
COLUMN_NOTES = '\n【汇总.csv 各列】(L1 范围 = 两端都是 L1 刻者的边; 强度 = 04 的综合强度)\n  L1刻者仍在 / 本版刻者数 / 新增刻者 / 新增刻者中有边: R 版改写人名后, 部分 L1 刻者在本版不存在\n  L1范围_有边比例 / 有可画边比例: 分母是 L1 全部刻者\n  强度>=0.5 / >=0.2 边数: 多而弱的边在这里会明显缩水\n  基尼_度数_全体 / 基尼_强度_全体: 含没有边的人(0); 主要反映覆盖面\n  基尼_强度_有边者: 只在有边的人里比, 反映有边的人之间强度是否集中\n  基尼_强度_有边者_去仅姓: 把王氏、張氏这类合称节点及其边拿掉后再算\n  前20强度占比 / 前20与L1重合(Jaccard) / 前20姓氏数 / 前20最多的姓及人数 / 前20中仅姓节点\n  前20与L1重合_具体人物: 排名时去掉仅姓节点(合称不与具体人物同列)\n  强度排序相关_对L1_全体 / _两版都有边者; 名次变化中位数_两版都有边者: 不只看前 20, 看全体名次变了多少\n  最大连通块人数_全部边 / _可画边\n  强度最大的姓 / 该姓强度占比 / 前2姓强度占比: 大姓成团的直接度量(同姓层的配对随人数平方增长)\n  仅姓节点强度占比\n  单记录刻者有边比例 / 4条以上记录刻者有边比例: 长尾(只出现一次的刻者)与高产者的对照\n  L1边保留率 / L1可画边保留率: L1 的边在本版还在的比例\n  新增边 / 消失边(对L1); 保留边强度排序相关(Spearman)\n  地域三个范围(府由坐标反查, 先刊刻地后籍贯; 反查表 = CHGIS V6 1580 年府级政区, 见 coord_to_fu;\n    未归府 = 有坐标但反查表里没有这个点, 清单见 未归府坐标.csv):\n    XX府强度占比_只按刊刻地 / _只按籍贯  单一口径归府(不混合活动地与原籍), 应天/建宁/苏州/徽州\n    XX府强度占比                 L1 范围: L1 原有的人在本版的强度按府加总(回答"原有的人被定位到哪里")\n    L1范围_强度来自L1时无坐标的人  上一项里, 来自 L1 时还没有坐标、本版才有坐标的人的部分\n    全网_XX府强度占比             本版全部刻者、全部边\n    新增刻者_XX府人数占比(有坐标者) 本版新出现的刻者来自哪里(回答"新增的人来自哪里"; 分母不含无坐标者)\n    新增刻者强度占全网             新增刻者的强度之和 / 全网强度之和\n    应天府/建宁府/苏州府强度之和(L1范围)  绝对量; 占比下降可能只是分母变大\n  府级构成.csv 里\'强度占比\'\'人数占比\'的分母都在各自范围之内(L1范围 / 新增刻者 / 全网 各自合计为 1)\n  府级构成.csv: 长表, 范围 = L1范围 / 新增刻者 / 全网; L1范围另按 府来源 拆\n    (同L1 / L1时无坐标 / L1时他府或未归府 / 本版无此人)\n【变化归因】按层报告(2026-10-03 第三版; 旧版按"籍贯 → 刊刻地"先后顺序归一类, 会把两者同时变的边全记成籍贯, 已废弃):\n  每条变化的边给出 同刻一书/同书坊/同姓籍贯/同姓刊刻地 四层在 L1 与本版的强度及变化量, \'主要变化层\' = 变化绝对值最大的层。\n  \'两人变化的字段\': jg 籍贯坐标 / kkd 刊刻地坐标 / n 同地题名数或著录数 / year 年代 / shop 堂号 / gone 本版无此人。\n  \'新增刊刻地与籍贯同点\': 有人在本版新增的刊刻地坐标恰好等于他的籍贯坐标(工具书把一个地名同时写进两栏的典型情形)。\n  \'新可能对\' = 新增边中, L1 时至少一方完全没有坐标(那时根本不可能有推断边)。\n  变化归因汇总.csv: 版本×状态×主要变化层 的边数、上述两类的条数、各层强度变化合计。\n  年代变化可能让边变弱或消失(\'信息增加, 边反而减少\'), 不可读成关系被否定。\n'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fork', default='基准', help='基准(默认) / 收紧 / 补地只作籍贯 / 排除粗粒度地名 / 缺年代推断不计 / 排除跨代同名')
    ap.add_argument('--attr', default=','.join(ATTR_DEFAULT), help='做变化归因的版本, 逗号分隔; all = 全部')
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    B.use_fork(args.fork, args.data_dir)
    out = os.path.join(B.DATA_DIR, '版本对照', args.fork)
    os.makedirs(out, exist_ok=True)
    versions = [v for v in B.VERSION_FILES if os.path.exists(os.path.join(B.OUT_ROOT, v, '边表.csv'))]
    missing = [v for v in B.VERSION_FILES if v not in versions]
    if BASE not in versions:
        sys.exit(f'没有 {BASE} 的边表({B.OUT_ROOT}), 先运行 04_build_edges.py')
    if missing:
        log(f"[提示] 这些版本还没有边表, 跳过: {', '.join(missing)}")
    attr_vs = versions if args.attr == 'all' else [v for v in args.attr.split(',') if v in versions]
    log('读 L1 刻者、姓氏、坐标→府反查表 ...')
    A1 = person_attrs(BASE)
    nodes = set(A1)
    surname, _ = B.build_surname_index(sorted(nodes))
    only = {p: B.surname_only(p, surname) for p in nodes}
    nrec = {p: A1[p]['n'] for p in nodes}
    c2f = coord_to_fu()
    log(f'  L1 刻者 {len(nodes)} 人(仅姓节点 {sum(only.values())}); 反查表 {len(c2f)} 个坐标点')
    E1 = load_edges(BASE)
    T1, e1 = node_table(E1, nodes)
    top1 = set(T1[T1['边数'] > 0].sort_values(['强度之和', '边数'], ascending=False).head(TOP_N).index)
    summary, fu_all, top_all, edge_sets, draw_sets, wide, attr_sum, A_cache = ([], [], [], {}, {}, {}, [], {})
    for v in versions:
        log(f'  {v} ...')
        E = load_edges(v)
        A_v = A1 if v == BASE else person_attrs(v)
        A_cache[v] = A_v
        m, T, e, fu_rows, top_rows = version_metrics(v, E, A_v, A1, nodes, only, surname, nrec, c2f, e1, top1, T1)
        summary.append(m)
        fu_all.append(fu_rows)
        top_all.append(top_rows)
        edge_sets[v] = set(e['key'])
        draw_sets[v] = set(e.loc[e['可画'] == '是', 'key'])
        wide[f'{v}_强度之和'] = T['强度之和'].round(3)
        wide[f'{v}_边数'] = T['边数'].astype(int)
        if v in attr_vs and v != BASE:
            J = attribute(e1, e, A1, A_v, surname)
            J.to_csv(os.path.join(out, f'变化归因_L1到{v}.csv'), index=False, encoding='utf-8-sig')
            agg = {'边数': ('人物A', 'size'), '其中新可能对': ('新可能对', lambda x: int((x == '是').sum())), '其中新增刊刻地与籍贯同点': ('新增刊刻地与籍贯同点', lambda x: int((x == '是').sum()))}
            for c in LAYERS:
                if f'{c}_变化' in J:
                    agg[f'{c}强度变化合计'] = (f'{c}_变化', 'sum')
            g = J.groupby(['状态', '主要变化层']).agg(**agg).reset_index().round(3)
            g.insert(0, '版本', v)
            attr_sum.append(g)
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(out, '汇总.csv'), index=False, encoding='utf-8-sig')
    order = {v: i for i, v in enumerate(versions)}
    F = pd.concat(fu_all)
    F = F.assign(_v=F['版本'].map(order)).sort_values(['_v', '范围', '强度之和'], ascending=[True, True, False])
    F.drop(columns='_v').to_csv(os.path.join(out, '府级构成.csv'), index=False, encoding='utf-8-sig')
    old = os.path.join(out, '府级占比.csv')
    if os.path.exists(old):
        os.remove(old)
    unmapped = Counter()
    for v in versions:
        for p, a in A_cache[v].items():
            if fu_of(a, c2f) == '未归府':
                for c in list(a['kkd']) + list(a['jg']):
                    if c not in c2f:
                        unmapped[c] += 1
    U = pd.DataFrame([{'经度': c[0], '纬度': c[1], 'CHGIS名': '、'.join((n for n, _ in COORD_NAMES[c].most_common(3))), '涉及刻者人次(19版累计)': k} for c, k in unmapped.most_common()])
    U.to_csv(os.path.join(out, '未归府坐标.csv'), index=False, encoding='utf-8-sig')
    pd.concat(top_all).to_csv(os.path.join(out, f'前{TOP_N}名单.csv'), index=False, encoding='utf-8-sig')
    W = pd.DataFrame(wide)
    W.insert(0, 'L1记录数', [nrec[p] for p in W.index])
    W.insert(0, '仅姓节点', ['是' if only.get(p) else '' for p in W.index])
    W.insert(0, '姓', [surname.get(p) or '待核' for p in W.index])
    W.index.name = '刻者'
    W.to_csv(os.path.join(out, '刻者强度_各版本.csv'), encoding='utf-8-sig')
    for name, sets in (('全部', edge_sets), ('可画', draw_sets)):
        M = pd.DataFrame([[round(jaccard(sets[a], sets[b]), 4) for b in versions] for a in versions], index=versions, columns=versions)
        M.to_csv(os.path.join(out, f'边集重合_{name}.csv'), encoding='utf-8-sig')
    if attr_sum:
        pd.concat(attr_sum).to_csv(os.path.join(out, '变化归因汇总.csv'), index=False, encoding='utf-8-sig')
    FR = fr_identity(versions)
    if len(FR):
        FR.to_csv(os.path.join(out, 'F到R人名变化.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(out, '说明.txt'), 'w', encoding='utf-8') as f:
        f.write(f"分叉: {args.fork}\n比较的版本: {', '.join(versions)}\n做变化归因的版本: {', '.join(attr_vs)}\nL1 刻者 {len(nodes)} 人; 前N = {TOP_N}; 强度变化 < {DELTA} 算基本不变\n" + COLUMN_NOTES)
    show = ['版本', 'L1范围_边数', 'L1范围_有边比例', '强度>=0.5边数', '基尼_强度_有边者', '基尼_强度_有边者_去仅姓', f'前{TOP_N}与L1重合', f'前{TOP_N}最多的姓', f'前{TOP_N}最多姓人数', '强度最大的姓', '该姓强度占比', 'L1边保留率', '应天府强度占比', '建宁府强度占比', '苏州府强度占比']
    show2 = ['版本', '新增刻者', '新增刻者_有坐标人数', '新增刻者_应天府人数占比(有坐标者)', '新增刻者_建宁府人数占比(有坐标者)', '新增刻者_苏州府人数占比(有坐标者)', '全网_应天府强度占比', '全网_建宁府强度占比', '全网_苏州府强度占比', '应天府强度之和(L1范围)', 'L1范围_强度来自L1时无坐标的人', '新增刻者强度占全网']
    pd.set_option('display.width', 250)
    log('\n' + S[show].to_string(index=False))
    log('\n地域(三个范围):\n' + S[show2].to_string(index=False))
    log(f'\n未归府坐标 {len(U)} 个(见 未归府坐标.csv; 想补府可人工对照 CHGIS 名)')
    if attr_sum:
        A = pd.concat(attr_sum)
        log('\n变化归因(按主要变化层, 边数):\n' + A.pivot_table(index=['版本', '状态'], columns='主要变化层', values='边数', aggfunc='sum', fill_value=0).to_string())
        lay_cols = [c for c in A.columns if c.endswith('强度变化合计')]
        log('\n各层强度变化合计(L1 范围; 正 = 本版更强):\n' + A.groupby('版本')[lay_cols + ['其中新增刊刻地与籍贯同点']].sum().round(1).to_string())
    log(f'\n已写出到: {out}')
if __name__ == '__main__':
    main()


# ===== 07_check_compare.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
B = importlib.import_module('04_build_edges')
log = B.log
TOL = 0.001

class Checker:

    def __init__(self):
        self.n = self.fail = 0

    def check(self, name, ok, detail=''):
        self.n += 1
        self.fail += not ok
        log(f"  [{('通过' if ok else '失败')}] {name}" + (f' —— {detail}' if detail else ''))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fork', default='基准')
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    B.use_fork(args.fork, args.data_dir)
    out = os.path.join(B.DATA_DIR, '版本对照', args.fork)
    if not os.path.exists(os.path.join(out, '汇总.csv')):
        sys.exit(f'没有 {out}\\汇总.csv, 先运行 06_compare_versions.py')
    rd = lambda f, **k: pd.read_csv(os.path.join(out, f), encoding='utf-8-sig', **k)
    S = rd('汇总.csv').set_index('版本')
    W = rd('刻者强度_各版本.csv').set_index('刻者')
    TOP = rd('前20名单.csv')
    FU = rd('府级构成.csv')
    nodes = set(W.index)
    versions = list(S.index)
    C = Checker()
    log(f'检查 {out}  ({len(versions)} 个版本, L1 刻者 {len(nodes)} 人)')
    bad1, bad2, bad3 = ([], [], [])
    for v in versions:
        E = pd.read_csv(os.path.join(B.OUT_ROOT, v, '边表.csv'), encoding='utf-8-sig', low_memory=False, usecols=['人物A', '人物B', '综合强度', '可画'])
        e = E[E['人物A'].isin(nodes) & E['人物B'].isin(nodes)]
        r = S.loc[v]
        if not (len(e) == r['L1范围_边数'] and int((e['可画'] == '是').sum()) == r['L1范围_可画边'] and (int((e['综合强度'] >= 0.5).sum()) == r['强度>=0.5边数'])):
            bad1.append(v)
        sc, dc = (f'{v}_强度之和', f'{v}_边数')
        has = set(e['人物A']) | set(e['人物B'])
        if not (abs(W[sc].sum() - 2 * e['综合强度'].sum()) < 0.002 * len(W) + TOL and int((W[dc] > 0).sum()) == len(has) == r['L1范围_有边人数']):
            bad2.append(v)
        t = TOP[TOP['版本'] == v]
        ref = W[W[dc] > 0].sort_values([sc, dc], ascending=False).head(len(t))
        if not np.allclose(t['强度之和'].values, ref[sc].values, atol=0.002):
            bad3.append(v)
    C.check('汇总的边数/可画边/强度>=0.5 与边表直接计数一致', not bad1, '不一致: ' + ', '.join(bad1) if bad1 else '')
    C.check('刻者强度表合计 = 2×边强度之和, 有边人数一致', not bad2, '不一致: ' + ', '.join(bad2) if bad2 else '')
    C.check('前20名单与刻者强度表重排一致', not bad3, '不一致: ' + ', '.join(bad3) if bad3 else '')
    bad = []
    for (v, sc), g in FU.groupby(['版本', '范围']):
        tot_s = g['强度占比'].sum()
        if g['强度之和'].sum() > 0 and abs(tot_s - 1) > 0.003:
            bad.append(f'{v}/{sc} 强度占比合计 {tot_s:.4f}')
        if sc != 'L1范围' and abs(g['人数占比'].sum() - 1) > 0.003:
            bad.append(f"{v}/{sc} 人数占比合计 {g['人数占比'].sum():.4f}")
        if sc == 'L1范围' and g['人数'].sum() != len(nodes):
            bad.append(f"{v}/L1范围 人数 {g['人数'].sum()} ≠ {len(nodes)}")
        if sc == '新增刻者' and g['人数'].sum() != S.loc[v, '新增刻者']:
            bad.append(f"{v}/新增刻者 人数 {g['人数'].sum()} ≠ 汇总 {S.loc[v, '新增刻者']}")
    C.check('府级构成: 各范围占比合计为 1; L1 范围人数 = L1 刻者数; 新增刻者人数 = 汇总', not bad, '; '.join(bad[:5]))
    for name in ('全部', '可画'):
        M = rd(f'边集重合_{name}.csv', index_col=0)
        ok = np.allclose(M.values, M.values.T, equal_nan=True) and np.allclose(np.diag(M.values), 1) and (np.nanmin(M.values) >= 0) and (np.nanmax(M.values) <= 1)
        C.check(f'边集重合_{name}: 对称、对角线=1、在[0,1]', ok)
    for f in sorted(os.listdir(out)):
        if not f.startswith('变化归因_L1到'):
            continue
        v = f[len('变化归因_L1到'):-4]
        J = rd(f)
        cnt = J['状态'].value_counts()
        ok = cnt.get('新增', 0) == S.loc[v, '新增边(对L1)'] and cnt.get('消失', 0) == S.loc[v, '消失边(对L1)']
        load = lambda x: pd.read_csv(os.path.join(B.OUT_ROOT, x, '边表.csv'), encoding='utf-8-sig', low_memory=False, usecols=['人物A', '人物B', '综合强度'])
        e1, ev = (load('L1'), load(v))
        k1 = dict(zip(zip(e1['人物A'], e1['人物B']), e1['综合强度']))
        kv = dict(zip(zip(ev['人物A'], ev['人物B']), ev['综合强度']))
        wrong = 0
        for a, b, st in zip(J['人物A'], J['人物B'], J['状态']):
            in1, inv = ((a, b) in k1, (a, b) in kv)
            exp = '新增' if not in1 else '消失' if not inv else '变强' if kv[a, b] > k1[a, b] else '变弱'
            wrong += exp != st
        C.check(f'变化归因 L1→{v}: 新增/消失条数与汇总一致, 每条状态与边表一致', ok and wrong == 0, f'状态不符 {wrong} 条' if wrong else '')
    C.check('L1 自身: 边保留率=1, 前20与L1重合=1', S.loc['L1', 'L1边保留率'] == 1 and S.loc['L1', '前20与L1重合'] == 1)
    ex = os.path.join(B.DATA_DIR, '实验结果', '姓氏置换', args.fork)
    E8 = importlib.import_module('08_experiments')
    D = E8.read_all(ex, '置换明细.csv') if os.path.exists(ex) else pd.DataFrame()
    if len(D) and os.path.exists(os.path.join(ex, '置换汇总.csv')):
        log('\n08 姓氏置换:')
        X = pd.read_csv(os.path.join(ex, '置换汇总.csv'), encoding='utf-8-sig')
        dup = int(D.duplicated(['版本', '方式', '次序']).sum())
        C.check('置换明细: 没有重复的 版本×方式×次序', dup == 0, f'重复 {dup} 行' if dup else '')
        n_ok = all((X.loc[(X['版本'] == v) & (X['方式'] == m), '置换次数'].eq(len(g)).all() for (v, m), g in D.groupby(['版本', '方式'])))
        C.check('置换汇总的次数 = 明细行数', n_ok)
        bad = []
        for m in ('L1范围_边数', 'L1范围_有边比例', '强度>=0.5边数', '基尼_强度_有边者'):
            for v, val in X[X['指标'] == m].groupby('版本')['实际值'].first().items():
                if v in S.index and abs(float(val) - float(S.loc[v, m])) > 1e-06:
                    bad.append(f'{v}/{m}')
        C.check('08 的实际值与 06 汇总一致(同一函数、同一边表)', not bad, ', '.join(bad[:5]))
        same = D.groupby(['版本', '方式'])['L1范围_边数'].nunique()
        C.check('置换确实改变了网络(每组置换的边数不全相同)', bool((same > 1).all()) or len(D) < 2, ', '.join((f'{k[0]}/{k[1]}' for k, x in same.items() if x <= 1)))
    log(f'\n合计: {C.n - C.fail}/{C.n} 通过' + ('' if C.fail == 0 else ' —— 有失败项, 先修 06 再用其数字'))
if __name__ == '__main__':
    main()


# ===== seg_flow.py =====
import numpy as np
CELL = 2000.0
STEP = 1000.0
WEAK_SOLID = 0.1
TIE_CLASSES = [(0.05, 0.1, '#E6D85A', 0.6), (0.1, 0.2, '#F0E442', 0.85), (0.2, 0.35, '#EBC21C', 0.9), (0.35, 0.5, '#E69F00', 0.95), (0.5, 0.7, '#DE7F00', 0.95), (0.7, 1.01, '#D55E00', 0.95)]
SUM_WIDTHS = [(0.3, 0.65), (1.0, 0.95), (3.0, 1.35), (10.0, 1.9), (1000000000000.0, 2.7)]
TIE_WIDTH = [0.65, 0.85, 1.1, 1.3, 1.75, 2.3]
DASH = (0, (4.0, 2.4))

def tie_class(v):
    for k, (lo, hi, *_r) in enumerate(TIE_CLASSES):
        if v < hi:
            return k
    return len(TIE_CLASSES) - 1

def width_class(v):
    for k, (hi, _w) in enumerate(SUM_WIDTHS):
        if v < hi:
            return k
    return len(SUM_WIDTHS) - 1

def style(key):
    k, j = key
    lo, hi, col, al = TIE_CLASSES[k]
    return (col, max(SUM_WIDTHS[j][1], TIE_WIDTH[k]), al, DASH if hi <= WEAK_SOLID + 1e-09 else '-')

def _cells(g):
    g = np.asarray(g, dtype=float)
    pts = [g[0]]
    for a, b in zip(g[:-1], g[1:]):
        d = float(np.hypot(*b - a))
        n = max(1, int(np.ceil(d / STEP)))
        t = np.arange(1, n + 1)[:, None] / n
        pts.extend(a + (b - a) * t)
    pts = np.asarray(pts)
    c = np.round(pts / CELL).astype(np.int64)
    keep = np.ones(len(c), bool)
    keep[1:] = np.any(c[1:] != c[:-1], axis=1)
    return [(tuple(x), tuple(y)) for x, y in zip(c[keep], pts[keep])]

def build(geoms, sums, maxes):
    seqs, acc, mx = ([], {}, {})
    for g, v, m in zip(geoms, sums, maxes):
        cs = _cells(g)
        seqs.append(cs)
        seen = set()
        for (a, _xa), (b, _xb) in zip(cs[:-1], cs[1:]):
            k = (a, b) if a < b else (b, a)
            if k in seen:
                continue
            seen.add(k)
            acc[k] = acc.get(k, 0.0) + float(v)
            mx[k] = max(mx.get(k, 0.0), float(m))
    return (seqs, acc, mx)

def polylines(seqs, acc, mx):
    drawn, out = (set(), [])
    for cs in seqs:
        cur, ck, last = ([], None, None)
        for (a, xa), (b, xb) in zip(cs[:-1], cs[1:]):
            k = (a, b) if a < b else (b, a)
            if k in drawn:
                if len(cur) > 1:
                    out.append((ck, np.asarray(cur)))
                cur, ck, last = ([], None, None)
                continue
            drawn.add(k)
            kk = (tie_class(mx[k]), width_class(acc[k]))
            if ck is not None and kk == ck and cur and (last == a):
                cur.append(xb)
            else:
                if len(cur) > 1:
                    out.append((ck, np.asarray(cur)))
                cur, ck = ([xa, xb], kk)
            last = b
        if len(cur) > 1:
            out.append((ck, np.asarray(cur)))
    return out


# ===== 09_common.py =====
import os
import importlib
import numpy as np
P = importlib.import_module('09_plot')
GROUPS = [('L1', ['L1', 'L1_CBDB_F', 'L1_CBDB_R'], ['L1', 'F(CBDB)', 'R(CBDB)']), ('L2a', ['L2a_F', 'L2a_R', 'L2a_F_CBDB', 'L2a_R_CBDB'], ['F', 'R', 'F_F(CBDB)', 'R_F(CBDB)']), ('L2b', ['L2b_F', 'L2b_R', 'L2b_F_CBDB', 'L2b_R_CBDB'], ['F', 'R', 'F_F(CBDB)', 'R_F(CBDB)']), ('L2c', ['L2c_F', 'L2c_R', 'L2c_F_CBDB', 'L2c_R_CBDB'], ['F', 'R', 'F_F(CBDB)', 'R_F(CBDB)']), ('L3', ['L3_F', 'L3_R', 'L3_F_CBDB', 'L3_R_CBDB'], ['F', 'R', 'F_F(CBDB)', 'R_F(CBDB)'])]
ALL19 = [v for _, vs, _ in GROUPS for v in vs]
MAIN = {g: vs[0] for g, vs, _ in GROUPS}
COL = {g: P.GRID_FRAME[g] for g, _, _ in GROUPS}

def group_of(v):
    for g, vs, _ in GROUPS:
        if v in vs:
            return g
    return None

def variant_of(v):
    if v == 'L1':
        return 'F'
    c = '+C' if 'CBDB' in v else ''
    return ('R' if '_R' in v else 'F') + c
LINESTYLE = {'F': '-', 'R': (0, (4, 2)), 'F+C': (0, (1, 1.4)), 'R+C': (0, (1, 1.4))}
PROV_ORDER = ['南直隶', '浙江', '福建', '江西', '湖广', '北直隶', '山东', '河南', '山西', '陕西', '四川', '广东', '广西', '云南', '贵州']
PROV_EN = {'南直隶': 'S. Zhili', '浙江': 'Zhejiang', '福建': 'Fujian', '江西': 'Jiangxi', '湖广': 'Huguang', '北直隶': 'N. Zhili', '山东': 'Shandong', '河南': 'Henan', '山西': 'Shanxi', '陕西': 'Shaanxi', '四川': 'Sichuan', '广东': 'Guangdong', '广西': 'Guangxi', '云南': 'Yunnan', '贵州': 'Guizhou'}

def en(zh):
    if not isinstance(zh, str):
        return ''
    return P.en_name(zh)

def version_axis(ax, versions_present=None, y_label_offset=-0.3, fs=6.2, mono=True, group_gap=0.8):
    xs, x = ({}, 0.0)
    ticks, labs, centers = ([], [], [])
    for gi, (g, vs, sub) in enumerate(GROUPS):
        start = x
        for v, s_ in zip(vs, sub):
            xs[v] = x
            ticks.append(x)
            labs.append(s_)
            x += 1
        centers.append((g, (start + x - 1) / 2))
        x += group_gap
    ax.set_xticks(ticks)
    ax.set_xticklabels(labs, fontsize=fs - 0.8, rotation=45, ha='right', rotation_mode='anchor')
    for g, c in centers:
        ax.text(c, y_label_offset, g, transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=fs + 1.2, fontweight='bold', color='#1a1a1a' if mono else COL[g])
    ax.set_xlim(-0.8, x - group_gap - 0.2)
    return xs

def place_order(items):
    fu_tot = {}
    for k, pv, fu, n in items:
        fu_tot[pv, fu] = fu_tot.get((pv, fu), 0) + (n or 0)
    prov_tot = {}
    for (pv, fu), n in fu_tot.items():
        prov_tot[pv] = prov_tot.get(pv, 0) + n

    def key(t):
        k, pv, fu, n = t
        pi = PROV_ORDER.index(pv) if pv in PROV_ORDER else len(PROV_ORDER) + -prov_tot.get(pv, 0) / 1000000.0
        return (pi, -fu_tot.get((pv, fu), 0), fu, -(n or 0), str(k))
    return sorted(items, key=key)

def segment_axis(ax, rows, fs=5.8, label_fu=True, fu_min_width=2, labels=True, prov_y=-0.3):
    n = len(rows)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_xticks([])
    prev_p, prev_f, sp, sf = (None, None, 0, 0)

    def close_fu(a, b, fu):
        if labels and label_fu:
            ax.text((a + b) / 2, -0.03, en(fu), transform=ax.get_xaxis_transform(), rotation=90, ha='center', va='top', fontsize=fs if b - a + 1 >= fu_min_width else fs - 0.8, color='#444444')

    def close_prov(a, b, pv):
        if not labels or b - a + 1 < 4:
            return
        ax.text((a + b) / 2, prov_y, PROV_EN.get(pv, pv), transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=fs + 1.2, fontweight='bold')
    for i, r in enumerate(rows + [(None, None, None)]):
        pv, fu = (r[1], r[2])
        if i == n or fu != prev_f or pv != prev_p:
            if prev_f is not None:
                close_fu(sf, i - 1, prev_f)
                if i < n:
                    ax.axvline(i - 0.5, color='#d6d6d6', linewidth=0.5, zorder=0)
            sf = i
        if i == n or pv != prev_p:
            if prev_p is not None:
                close_prov(sp, i - 1, prev_p)
                if i < n:
                    ax.axvline(i - 0.5, color='#555555', linewidth=1.0, zorder=0)
            sp = i
        prev_p, prev_f = (pv, fu)


# ===== 09_plot.py =====
import os
import re
import sys
import argparse
from collections import Counter
import numpy as np
import shapely
from shapely import affinity
import pandas as pd
import geopandas as gpd
from shapely import wkt as shp_wkt
from shapely.geometry import LineString, Point, Polygon, box
from shapely.ops import transform as shp_transform
from pyproj import Transformer
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seg_flow as SF
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Polygon as MplPolygon, Rectangle
DATA_DIR = 'E:\\MINGDATA'
MING_PATH = 'D:\\OCR\\新建文件夹\\v6_time_pref_pgn_utf_wgs84.shp'
MING_PROV_PATH = ''
MING_OUTLINE_PATH = 'D:\\OCR\\ming\\ming.shp'
MING_YEAR = 1580
CN_DIRNAME = '中国省界_shp'
NE_FILE = 'ne_50m_admin_0_countries.geojson'
NE_URL = 'https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_50m_admin_0_countries.geojson'
ROUTE_FILE = '全项目_地点对_路线.csv'
OUT_SUBDIR = '图'
SEGMENT_MODE = True
CRS = '+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +x_0=0 +y_0=0 +ellps=GRS80 +units=m +no_defs'
MAIN_PAD = 0.3
MAIN_PAD_KM = (35, 35, 130, 35)
NINE_DASH_SCALE = 1.35
MAP_H = 11.0
LOCATOR_EXTENT = (73.0, 3.0, 136.0, 54.0)
LOCATOR_POS = 'auto'
LOCATOR_FRAC = (0.2, 0.13)
LOCATOR_XPAD_KM = 200
AUDIT_NO = ''
ZOOMS = [('Jinling (Nanjing, Zhenjiang, Yangzhou)', 117.6, 31.45, 119.62, 32.6), ('Wulin, Wuxing & Suzhou', 119.75, 29.75, 122.0, 31.65), ('Huizhou (Shexian, Xiuning)', 117.0, 29.12, 119.3, 30.3), ('Min-Jian (Jianyang to Fuzhou)', 117.3, 25.9, 120.1, 27.9)]
ZOOM_MARKS = '①②③④⑤⑥'
ZOOM_SCALE_KM = (50, 100)
MAIN_SCALE_KM = 300
DRAW_MIN = 0.05
OI = {'orange': '#E69F00', 'skyblue': '#56B4E9', 'green': '#009E73', 'yellow': '#F0E442', 'blue': '#0072B2', 'vermillion': '#D55E00', 'purple': '#CC79A7', 'grey': '#999999', 'black': '#000000'}
CLASSES = [(0.05, 0.1, '#E6D85A', 0.5, 0.6, (0, (5.0, 2.6))), (0.1, 0.2, OI['yellow'], 0.75, 0.8, '-'), (0.2, 0.35, '#EBC21C', 1.1, 0.95, '-'), (0.35, 0.5, OI['orange'], 1.3, 0.95, '-'), (0.5, 0.7, '#DE7F00', 1.75, 0.95, '-'), (0.7, 1.01, OI['vermillion'], 2.3, 0.95, '-')]
LINE_CASING = '#333333'
FADE_BELOW = 0.35
FADE_KM = 400.0
FADE_MIN = 0.3
NODE_COLORS = [OI['skyblue'], OI['blue'], OI['purple']]
NODE_ALPHA = (0.55, 0.9)
HOLLOW_EDGE = OI['skyblue']
DOT_SCALE = 1.0
C_MING = '#b4b4b4'
C_MING_OUTLINE = '#CC3311'
C_MING_PREF = '#cfcfcf'
MODERN_DASH = (0, (3.0, 2.6))
C_SEA = '#dcebf3'
C_NEIGHBOR = '#ececec'
C_NEIGHBOR_EDGE = '#a8a8a8'
C_PROV_EDGE = '#222222'
GRID_L1 = ['L1', 'L1_CBDB_F', 'L1_CBDB_R']
GRID_L2 = [['L2a_F', 'L2a_R', 'L2a_F_CBDB', 'L2a_R_CBDB'], ['L2b_F', 'L2b_R', 'L2b_F_CBDB', 'L2b_R_CBDB'], ['L2c_F', 'L2c_R', 'L2c_F_CBDB', 'L2c_R_CBDB']]
GRID_L3 = ['L3_R', 'L3_F_CBDB', 'L3_R_CBDB']
GRID_FRAME = {'L1': '#7f7f7f', 'L2a': '#1B9E77', 'L2b': '#7570B3', 'L2c': '#A6761D', 'L3': '#E7298A'}
GRID_GAP = 0.12
GRID_NODE_SCALE = 0.25
GRID_LINE_SCALE = 0.75
GRID_LINE_ALPHA = 0.0
GRID_ORDER = GRID_L1 + [v for row in GRID_L2 for v in row] + GRID_L3
ALL_VERSIONS = ['L3_F'] + GRID_ORDER
MODERN_TO_MING = {'北京市': '北直隶', '天津市': '北直隶', '河北省': '北直隶', '江苏省': '南直隶', '安徽省': '南直隶', '上海市': '南直隶', '山东省': '山东', '山西省': '山西', '河南省': '河南', '陕西省': '陕西', '甘肃省': '陕西', '宁夏回族自治区': '陕西', '青海省': '陕西', '浙江省': '浙江', '江西省': '江西', '湖北省': '湖广', '湖南省': '湖广', '四川省': '四川', '重庆市': '四川', '福建省': '福建', '广东省': '广东', '海南省': '广东', '广西壮族自治区': '广西', '云南省': '云南', '贵州省': '贵州'}
PINYIN_FIX = {'六安': "Lu'an", '单': 'Shan', '番阳': 'Poyang', '鄱阳': 'Poyang', '乐清': 'Yueqing', '蔚': 'Yu', '莘': 'Shen', '洪洞': 'Hongtong', '解': 'Xie', '长': 'Chang', '盱眙': 'Xuyi', '泌阳': 'Biyang'}
N_LABELS = 12
N_LABELS_ZOOM = 8
plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Source Han Sans SC', 'WenQuanYi Micro Hei', 'Noto Sans CJK JP', 'WenQuanYi Zen Hei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
T_PROJ = Transformer.from_crs(4326, CRS, always_xy=True)
T_INV = Transformer.from_crs(CRS, 4326, always_xy=True)
try:
    from pypinyin import lazy_pinyin
except ImportError:
    import subprocess
    print('未找到 pypinyin, 正在自动安装 ...', flush=True)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'pypinyin'])
    from pypinyin import lazy_pinyin

def log(*a):
    print(*a, flush=True)

def en_name(zh):
    if not isinstance(zh, str) or not zh:
        return ''
    zh = re.sub('\\(.*?\\)|（.*?）', '', zh).strip()
    m = re.match('^(.+?)(县|州|府|厅|卫|所|司|军)?$', zh)
    stem, suf = (m.group(1), m.group(2) or '')
    if stem in PINYIN_FIX:
        py = PINYIN_FIX[stem]
    else:
        syl = lazy_pinyin(stem)
        py = (syl[0] + ''.join(("'" + x if x[:1] in 'aeo' else x for x in syl[1:]))).capitalize()
    if suf == '州':
        return py + 'zhou'
    if suf == '县' and len(stem) == 1:
        return py + 'xian'
    return py

def _year_filter(g, year):
    cols = {c.lower(): c for c in g.columns}
    b, e = (cols.get('beg_yr'), cols.get('end_yr'))
    if b and e:
        return g[(pd.to_numeric(g[b], errors='coerce') <= year) & (pd.to_numeric(g[e], errors='coerce') >= year)]
    log('  [提示] 明代政区图层没有 BEG_YR/END_YR 字段, 不按年份筛选')
    return g

def load_ming(prov_cn):
    if not os.path.exists(MING_PATH):
        log(f'  [提示] 没找到明代政区 {MING_PATH}, 本次不画(改 09 顶部 MING_PATH 即可)')
        return (None, None)
    pref = gpd.read_file(MING_PATH)
    if pref.crs is None:
        pref = pref.set_crs(4326)
    pref = _year_filter(pref, MING_YEAR).to_crs(CRS)
    pref = pref[pref.geometry.notna() & ~pref.geometry.is_empty]
    log(f'  明代政区: {MING_YEAR} 年有效的府级面 {len(pref)} 个')
    if MING_PROV_PATH and os.path.exists(MING_PROV_PATH):
        mp = gpd.read_file(MING_PROV_PATH)
        mp = _year_filter(mp.set_crs(4326) if mp.crs is None else mp, MING_YEAR).to_crs(CRS)
        return (pref, mp)
    pts = gpd.GeoDataFrame(geometry=pref.geometry.representative_point(), crs=CRS)
    j = gpd.sjoin(pts, prov_cn[['name', 'geometry']], how='left', predicate='within')
    j = j[~j.index.duplicated()]
    pref = pref.assign(布政司=j['name'].map(MODERN_TO_MING).reindex(pref.index).values)
    n_bad = int(pref['布政司'].isna().sum())
    if n_bad:
        log(f'  [提示] {n_bad} 个府的代表点不在可归并的今省内(关外、边疆等), 不参与布政司界')
    try:
        mp = pref.dropna(subset=['布政司']).dissolve(by='布政司').reset_index()
    except Exception as ex:
        log(f'  [提示] 布政司溶解失败({ex}), 只画府界')
        mp = None
    return (pref, mp)

def load_ming_outline():
    p = MING_OUTLINE_PATH
    if not p or not os.path.exists(p):
        log(f'  [提示] 找不到明代疆域文件 {p}, 区位图不画明代疆域')
        return None
    try:
        g = gpd.read_file(p)
    except Exception as e:
        log(f'  [提示] 明代疆域文件读不了({e}), 区位图不画')
        return None
    g = g[g.geometry.notna() & ~g.geometry.is_empty]
    b = g.total_bounds
    if g.crs is None:
        if -180 <= b[0] <= 180 and -90 <= b[1] <= 90 and (b[2] <= 180) and (b[3] <= 90):
            g = g.set_crs(4326)
            log('  [提示] 明代疆域文件没有坐标系(.prj), 按经纬度(WGS84)读')
        else:
            log(f'  [提示] 明代疆域文件没有坐标系, 坐标范围 {b.round(0)} 不像经纬度, 区位图不画; 请补 .prj')
            return None
    types = g.geom_type.value_counts().to_dict()
    g = g.to_crs(CRS)
    poly = g[g.geom_type.isin(['Polygon', 'MultiPolygon'])]
    lines = g[g.geom_type.isin(['LineString', 'MultiLineString'])]
    parts = []
    if len(poly):
        u = shapely.union_all(shapely.make_valid(poly.geometry.values))
        parts.append(u.boundary)
    parts += list(lines.geometry)
    if not parts:
        log(f'  [提示] 明代疆域文件里没有面或线({types}), 区位图不画')
        return None
    out = gpd.GeoSeries(parts, crs=CRS)
    bb = gpd.GeoSeries(parts, crs=CRS).to_crs(4326).total_bounds
    log(f'  明代疆域: {len(g)} 个要素 {types}, 范围 经度 {bb[0]:.1f}–{bb[2]:.1f}, 纬度 {bb[1]:.1f}–{bb[3]:.1f}')
    return out

def load_basemaps(no_ming=False):
    cn = os.path.join(DATA_DIR, CN_DIRNAME)
    prov = gpd.read_file(os.path.join(cn, '中国省级行政区.shp')).to_crs(CRS)
    line = gpd.read_file(os.path.join(cn, '中国境界线.shp')).to_crs(CRS)
    if NINE_DASH_SCALE != 1.0:

        def stretch(g):
            gb = gpd.GeoSeries([g], crs=CRS).to_crs(4326).total_bounds
            if not (gb[1] < 10 and gb[3] < 26):
                return g
            ps = list(getattr(g, 'geoms', [g]))
            return shapely.MultiLineString([affinity.scale(p, NINE_DASH_SCALE, NINE_DASH_SCALE, origin='centroid') for p in ps])
        line['geometry'] = line.geometry.map(stretch)
    ne = None
    nf = os.path.join(DATA_DIR, NE_FILE)
    if not os.path.exists(nf):
        try:
            import urllib.request
            log(f'  下载周边国家底图(Natural Earth 1:50m)→ {nf}')
            urllib.request.urlretrieve(NE_URL, nf)
        except Exception as e:
            log(f'  [提示] 周边国家底图下载失败({e}), 本次不画周边国家')
    if os.path.exists(nf):
        ne = gpd.read_file(nf)
        col = 'ADMIN' if 'ADMIN' in ne else 'admin' if 'admin' in ne else None
        if col:
            ne = ne[~ne[col].isin(['China', 'Taiwan', 'Hong Kong S.A.R.', 'Macao S.A.R.'])]
        ne = ne.to_crs(CRS)
    ming = (None, None) if no_ming else load_ming(prov)
    try:
        outline = prov.dissolve().boundary
    except Exception:
        outline = None
    mo = None if no_ming else load_ming_outline()
    return {'prov': prov, 'line': line, 'ne': ne, 'outline': outline, 'ming_pref': ming[0], 'ming_prov': ming[1], 'ming_outline': mo}

def densified(ext, n=20):
    lo0, la0, lo1, la1 = ext
    return [(lo, la0) for lo in np.linspace(lo0, lo1, n)] + [(lo1, la) for la in np.linspace(la0, la1, n)] + [(lo, la1) for lo in np.linspace(lo1, lo0, n)] + [(lo0, la) for la in np.linspace(la1, la0, n)]

def proj_box(ext):
    xs, ys = T_PROJ.transform(*zip(*densified(ext, 30)))
    return (min(xs), min(ys), max(xs), max(ys))

def draw_base(ax, B, ext, lw=1.0, ming_pref=True, ming_prov=True, pbox=None):
    x0, y0, x1, y1 = pbox or proj_box(ext)
    clip = box(x0 - 200000.0, y0 - 200000.0, x1 + 200000.0, y1 + 200000.0)
    ax.set_facecolor(C_SEA)
    if B['ne'] is not None:
        n = B['ne'][B['ne'].intersects(clip)]
        if len(n):
            n.plot(ax=ax, color=C_NEIGHBOR, edgecolor=C_NEIGHBOR_EDGE, linewidth=0.3 * lw, zorder=1)
    B['prov'].plot(ax=ax, color='white', edgecolor='none', zorder=2)
    if ming_pref and B['ming_pref'] is not None:
        v = B['ming_pref'][B['ming_pref'].intersects(clip)]
        if len(v):
            v.boundary.plot(ax=ax, color=C_MING_PREF, linewidth=0.3 * lw, zorder=3)
    B['prov'].boundary.plot(ax=ax, color=C_PROV_EDGE, linewidth=0.6 * lw, linestyle=MODERN_DASH, zorder=4)
    if B['outline'] is not None:
        B['outline'].plot(ax=ax, color=C_PROV_EDGE, linewidth=0.8 * lw, zorder=5)
    B['line'].plot(ax=ax, color=C_PROV_EDGE, linewidth=0.9 * lw, zorder=5)
    ax.set_xlim(x0, x1)
    ax.set_ylim(y0, y1)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')

def rk(lo, la):
    return (round(float(lo), 6), round(float(la), 6))

def cls_of(s):
    for k, (lo, hi, *_r) in enumerate(CLASSES):
        if lo <= s < hi:
            return k
    return len(CLASSES) - 1
LAYER_COLS = ('同刻一书', '同书坊', '同姓籍贯', '同姓刊刻地', '同城异姓')

def tie_field(r):
    g = lambda k: float(r.get(k, 0) or 0) if r.get(k, 0) == r.get(k, 0) else 0.0
    fact, jg, kk, city = (max(g('同刻一书'), g('同书坊')), g('同姓籍贯'), g('同姓刊刻地'), g('同城异姓'))
    if fact > 0 and fact >= max(jg, kk, city):
        return ('刊刻地', True)
    if jg > max(kk, city):
        return ('籍贯', False)
    return ('刊刻地', False)

def build_layers(version, fork):
    d = os.path.join(DATA_DIR, '边表', fork, version)
    E = pd.read_csv(os.path.join(d, '边表.csv'), encoding='utf-8-sig', low_memory=False, usecols=lambda c: c in ('人物A', '人物B', '综合强度', '事实强度', '仅姓节点', '可画', '关系来源', '关系地A', '关系地B') + LAYER_COLS)
    P = pd.read_csv(os.path.join(d, '人地表_同地异姓层.csv'), encoding='utf-8-sig')
    P['key'] = [rk(a, b) for a, b in zip(P['经度'], P['纬度'])]
    main = {}
    for p, g in P.groupby('人物'):
        k = g[g['字段'] == '刊刻地']
        g2 = k if len(k) else g[g['字段'] == '籍贯']
        if len(g2):
            main[p] = g2.sort_values('题名数', ascending=False)['key'].iloc[0]
    locs = P.groupby('人物')['key'].apply(lambda s: list(dict.fromkeys(s))).to_dict()
    names = P.groupby('key')['地名'].agg(lambda s: Counter(s).most_common(1)[0][0]).to_dict()
    keys = sorted(set(P['key']))
    xs, ys = T_PROJ.transform([k[0] for k in keys], [k[1] for k in keys])
    XY = {k: np.array((x, y)) for k, x, y in zip(keys, xs, ys)}
    locs_f = {fld: P[P['字段'] == fld].groupby('人物')['key'].apply(lambda s: list(dict.fromkeys(s))).to_dict() for fld in ('刊刻地', '籍贯')}
    ka, kb = ([], [])
    for r in E[['人物A', '人物B'] + [c for c in LAYER_COLS if c in E]].to_dict('records'):
        a, b = (r['人物A'], r['人物B'])
        fld, strict = tie_field(r)
        la, lb = (locs_f[fld].get(a), locs_f[fld].get(b))
        if (not la or not lb) and (not strict):
            la, lb = (locs.get(a), locs.get(b))
        if not la or not lb:
            (ka.append(None), kb.append(None))
            continue
        A = np.array([XY[k] for k in la])
        Bm = np.array([XY[k] for k in lb])
        dd = ((A[:, None, :] - Bm[None, :, :]) ** 2).sum(-1)
        i, j = np.unravel_index(int(dd.argmin()), dd.shape)
        (ka.append(la[i]), kb.append(lb[j]))
    if '关系来源' in E and '关系地A' in E:
        allk = set(XY)
        to_k = lambda v: rk(*map(float, v.split(','))) if isinstance(v, str) and v else None
        for i, (src, qa, qb) in enumerate(zip(E['关系来源'], E['关系地A'], E['关系地B'])):
            if src != '非地理为主':
                continue
            a_, b_ = (to_k(qa), to_k(qb))
            if a_ in allk and b_ in allk:
                ka[i], kb[i] = (a_, b_)
            else:
                ka[i], kb[i] = (None, None)
    E['ka'], E['kb'] = (ka, kb)
    ok = E['ka'].notna()
    drawable = E['可画'].fillna('') == '是' if '可画' in E else E['综合强度'] >= DRAW_MIN
    same_mask = ok & (E['ka'] == E['kb'])
    st = pd.concat([pd.DataFrame({'key': E.loc[ok, 'ka'], 's': E.loc[ok, '综合强度']}), pd.DataFrame({'key': E.loc[ok, 'kb'], 's': E.loc[ok, '综合强度']})]).groupby('key')['s'].sum()
    same = E[same_mask].groupby('ka')['综合强度'].sum()
    same_max = E[same_mask & drawable].groupby('ka')['综合强度'].max()
    same_dsum = E[same_mask & drawable].groupby('ka')['综合强度'].sum()
    nper = Counter(main.values())
    allk = sorted(set(st.index) | set(nper))
    N = pd.DataFrame({'key': allk})
    N['刻者数'] = N['key'].map(nper).fillna(0).astype(int)
    N['强度之和'] = N['key'].map(st).fillna(0.0)
    N['同地边强度'] = N['key'].map(same).fillna(0.0)
    N['同地最强'] = N['key'].map(same_max).fillna(0.0)
    N['同地可画和'] = N['key'].map(same_dsum).fillna(0.0)
    N['地名'] = N['key'].map(names)
    N['经度'], N['纬度'] = (N['key'].map(lambda k: k[0]), N['key'].map(lambda k: k[1]))
    N['x'], N['y'] = (N['key'].map(lambda k: XY[k][0]), N['key'].map(lambda k: XY[k][1]))
    D = E[drawable & ok & (E['ka'] != E['kb'])].copy()
    D['pair'] = [tuple(sorted((a, b))) for a, b in zip(D['ka'], D['kb'])]
    D['fact'] = D['事实强度'].fillna(0) > 0
    D['nongeo'] = D['关系来源'] == '非地理为主' if '关系来源' in D else False
    D = D.sort_values('综合强度', ascending=False)
    L = D.groupby('pair').agg(边数=('综合强度', 'size'), 强度之和=('综合强度', 'sum'), 最强=('综合强度', 'max'), 含事实边=('fact', 'any'), 非地理=('nongeo', 'first')).reset_index()
    L['km'] = [float(np.hypot(*XY[a] - XY[b])) / 1000 for a, b in L['pair']]
    L['档'] = L['最强'].map(cls_of)
    stats = {'刻者(有主地点)': len(main), '地点': len(N), '可画边': int(drawable.sum()), '可画边_同地(圆心点)': int((same_mask & drawable).sum()), '可画边_跨地(成线)': len(D), '地点对连线': len(L), '可画边_一端无坐标(不画)': int((drawable & ~ok).sum())}
    return (N, L, stats)

def load_routes():
    p = os.path.join(DATA_DIR, ROUTE_FILE)
    if not os.path.exists(p):
        return {}
    R = pd.read_csv(p, encoding='utf-8-sig')
    out = {}
    for a1, b1, a2, b2, w in zip(R['经度A'], R['纬度A'], R['经度B'], R['纬度B'], R['路线WKT']):
        if isinstance(w, str) and w:
            out[tuple(sorted((rk(a1, b1), rk(a2, b2))))] = shp_wkt.loads(w)
    return out

def line_geoms(L, routes, straight):
    out, n_route = ([], 0)
    for q in L['pair']:
        g = None if straight else routes.get(q)
        if g is not None:
            gx = shp_transform(lambda x, y, z=None: T_PROJ.transform(x, y), g)
            out.append(np.asarray(gx.coords))
            n_route += 1
        elif straight or not routes:
            a, b = q
            out.append(np.array([T_PROJ.transform(*a), T_PROJ.transform(*b)]))
        else:
            out.append(None)
    n_miss = sum((g is None for g in out))
    if n_miss:
        log(f'  [注意] {n_miss} 对地点还没有路线, 本次不画; 运行 python run_all_pics.py --only 03c 补算后再画图')
    return (out, n_route)

def size_of(n, nmax):
    return 8 + 400 * np.sqrt(np.asarray(n, dtype=float) / nmax)

def node_norm(smax):
    return LogNorm(vmin=max(smax / 1000, 0.05), vmax=smax, clip=True)

def node_style(strength, smax):
    cmap = LinearSegmentedColormap.from_list('oi_node', NODE_COLORS)
    v = node_norm(smax)(np.maximum(np.asarray(strength, dtype=float), 1e-09))
    rgba = cmap(np.asarray(v))
    rgba[:, 3] = NODE_ALPHA[0] + (NODE_ALPHA[1] - NODE_ALPHA[0]) * np.asarray(v)
    return rgba
_SEG_CACHE = {}

def draw_network(ax, N, L, geoms, smax_n, nmax, labels=None, label_size=7.5, show_count=False, node_scale=1.0, line_scale=1.0, line_alpha_add=0.0):
    none = N[(N['强度之和'] <= 0) & (N['刻者数'] > 0)].sort_values('刻者数')
    ax.scatter(none['x'], none['y'], s=size_of(none['刻者数'], nmax) * node_scale, facecolors='none', edgecolors=HOLLOW_EDGE, linewidths=0.8 * max(node_scale, 0.6), zorder=7)
    has = N[N['强度之和'] > 0].sort_values('刻者数')
    ax.scatter(has['x'], has['y'], s=size_of(has['刻者数'].clip(lower=1), nmax) * node_scale, c=node_style(has['强度之和'], smax_n), edgecolors='white', linewidths=0.4, zorder=8)
    case_w = 0.6 * max(line_scale, 0.6)
    if SEGMENT_MODE:
        key = id(geoms)
        if key not in _SEG_CACHE:
            ok_ = [i for i, g in enumerate(geoms) if g is not None]
            seqs, acc, mx = SF.build([geoms[i] for i in ok_], L['强度之和'].values[ok_], L['最强'].values[ok_])
            _SEG_CACHE[key] = SF.polylines(seqs, acc, mx)
        for kk, g in sorted(_SEG_CACHE[key], key=lambda t: t[0]):
            col, lw, al, ls = SF.style(kk)
            w = max(lw * line_scale, 0.3)
            eff = [] if ls != '-' else [pe.Stroke(linewidth=w + case_w, foreground=LINE_CASING, alpha=0.25), pe.Normal()]
            ax.plot(g[:, 0], g[:, 1], color=col, linewidth=w, alpha=min(1.0, al + line_alpha_add), linestyle=ls, solid_capstyle='round', dash_capstyle='round', solid_joinstyle='round', zorder=9, path_effects=eff)
    for i in [] if SEGMENT_MODE else np.argsort(L['最强'].values):
        k = int(L['档'].values[i])
        lo, hi, col, lw, al, ls = CLASSES[k]
        g = geoms[i]
        if g is None:
            continue
        fade = 1.0
        if lo < FADE_BELOW and 'km' in L:
            fade = max(FADE_MIN, float(np.exp(-L['km'].values[i] / FADE_KM)))
        w = max(lw * line_scale * max(0.6, fade), 0.3)
        eff = [] if k == 0 or fade < 0.7 else [pe.Stroke(linewidth=w + case_w, foreground=LINE_CASING, alpha=0.25), pe.Normal()]
        ax.plot(g[:, 0], g[:, 1], color=col, linewidth=w, alpha=min(1.0, al * fade + line_alpha_add), linestyle=ls, solid_capstyle='round', dash_capstyle='round', solid_joinstyle='round', zorder=9, path_effects=eff)
    inn = N[N['同地最强'] >= DRAW_MIN].copy()
    if len(inn):
        ks = inn['同地最强'].map(cls_of).values
        cols = [CLASSES[k][2] for k in ks]
        if SEGMENT_MODE:
            sizes = [(max(SF.SUM_WIDTHS[SF.width_class(v)][1] * line_scale, 0.4) * DOT_SCALE * 1.6) ** 2 for v in inn['同地可画和']]
        else:
            sizes = [(max(CLASSES[k][3] * line_scale, 0.4) * DOT_SCALE) ** 2 for k in ks]
        o = np.argsort(ks)
        ax.scatter(inn['x'].values[o], inn['y'].values[o], s=np.asarray(sizes)[o], c=np.asarray(cols)[o], edgecolors='none', alpha=0.9, zorder=10)
    if labels is not None:
        x0, x1 = ax.get_xlim()
        dx = 0.012 * (x1 - x0)
        for _, r in labels.iterrows():
            t = en_name(r['地名'])
            if show_count and r['刻者数'] > 0:
                t += f" ({int(r['刻者数'])})"
            ax.text(r['x'] + dx, r['y'] + dx * 0.6, t, fontsize=label_size, zorder=11, clip_on=True, bbox=dict(boxstyle='round,pad=0.12', facecolor='white', edgecolor='none', alpha=0.75))

def scalebar_line(ax, km, loc=(0.8, 0.04), fontsize=6.5):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = x0 + loc[0] * (x1 - x0)
    y = y0 + loc[1] * (y1 - y0)
    Lm = km * 1000
    h = 0.006 * (y1 - y0)
    ax.plot([x, x + Lm], [y, y], color='black', linewidth=1.0, solid_capstyle='butt', zorder=20)
    for f, t in [(0, '0'), (0.5, f'{km / 2:g}'), (1, f'{km} km')]:
        ax.plot([x + f * Lm] * 2, [y, y + h], color='black', linewidth=0.8, zorder=20)
        ax.text(x + f * Lm, y + 1.6 * h, t, ha='center', va='bottom', fontsize=fontsize, zorder=20)

def north_arrow(ax, loc=(0.95, 0.9)):
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x = x0 + loc[0] * (x1 - x0)
    y = y0 + loc[1] * (y1 - y0)
    w, h = (0.012 * (x1 - x0), 0.0375 * (y1 - y0))
    ax.add_patch(MplPolygon([[x - w, y - h], [x, y], [x, y - 0.7 * h]], closed=True, facecolor='black', zorder=20))
    ax.add_patch(MplPolygon([[x + w, y - h], [x, y], [x, y - 0.7 * h]], closed=True, facecolor='white', edgecolor='black', linewidth=0.6, zorder=20))
    ax.text(x, y + 0.008 * (y1 - y0), 'N', ha='center', va='bottom', fontsize=10, fontweight='bold', zorder=20)

def inside(N, ext):
    lo0, la0, lo1, la1 = ext
    return N[(N['经度'] >= lo0) & (N['经度'] <= lo1) & (N['纬度'] >= la0) & (N['纬度'] <= la1)]

def full_extent(NN):
    sub = NN[(NN['刻者数'] > 0) | (NN['强度之和'] > 0)]
    return (sub['经度'].min() - MAIN_PAD, sub['纬度'].min() - MAIN_PAD, sub['经度'].max() + MAIN_PAD, sub['纬度'].max() + MAIN_PAD)

def bottom_legend(fig, rect_in, W, H, nmax, smax, routed):
    x, y, w, h = rect_in
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis('off')
    fs, fs_t = (7.0, 7.6)
    ytitle = h - 0.13
    x1 = 0.05
    if SEGMENT_MODE:
        return _legend_segments(ax, fig, x1, ytitle, h, fs, fs_t, nmax, smax)
    CL = CLASSES
    ax.text(x1, ytitle, 'Ties between places: colour = strongest tie' + (' (along least-cost routes)' if routed else ''), fontsize=fs_t, fontweight='bold', va='center')
    sw = 0.34
    for k, (lo, hi, col, lw, al, ls) in enumerate(CL):
        xx = x1 + k * (sw + 0.1)
        yy = h * 0.5
        eff = [] if k == 0 else [pe.Stroke(linewidth=lw + 0.6, foreground=LINE_CASING, alpha=0.25), pe.Normal()]
        ax.plot([xx, xx + sw], [yy, yy], color=col, linewidth=lw, linestyle=ls, solid_capstyle='round', dash_capstyle='round', path_effects=eff)
        lab = f'<{hi:g}' if k == 0 else f'≥{lo:g}' if k == len(CL) - 1 else f'{lo:g}–{hi:g}'
        ax.text(xx + sw / 2, yy - 0.16, lab, ha='center', va='top', fontsize=fs)
    x_end1 = x1 + len(CL) * (sw + 0.1)
    xx = x_end1 + 0.05
    for j, k in enumerate((1, 3, 5)):
        ax.scatter([xx + j * 0.13], [h * 0.5], s=(CL[k][3] * DOT_SCALE) ** 2, c=CL[k][2], edgecolors='none', alpha=0.9)
    ax.text(xx + 0.4, h * 0.5, 'ties within one place\n(a dot at centre;\nsame colours, widths)', va='center', fontsize=fs)
    x_end1 = xx + 0.4 + 1.15
    xx = x_end1
    for j, f in enumerate((1.0, 0.6, FADE_MIN)):
        ax.plot([xx + j * 0.115, xx + j * 0.115 + 0.09], [h * 0.5] * 2, color=CLASSES[1][2], linewidth=CLASSES[1][3] * max(0.6, f), alpha=CLASSES[1][4] * f, solid_capstyle='round')
    ax.text(xx + sw + 0.06, h * 0.5, f'< {FADE_BELOW:g}: fainter\nwhen farther', va='center', fontsize=fs)
    x_end1 = xx + 1.3
    return _legend_rest(ax, fig, x_end1, ytitle, h, fs, fs_t, nmax, smax)

def _legend_segments(ax, fig, x1, ytitle, h, fs, fs_t, nmax, smax):
    ax.text(x1, ytitle, 'Ties along routes, per route segment', fontsize=fs_t, fontweight='bold', va='center')
    sw = 0.3
    yy = h * 0.6
    ax.text(x1, yy + 0.13, f'colour = strongest single tie (dashed if < {SF.WEAK_SOLID:g})', fontsize=fs, va='center')
    for k, (lo, hi, col, al) in enumerate(SF.TIE_CLASSES):
        xx = x1 + k * (sw + 0.14)
        ax.plot([xx, xx + sw], [yy, yy], color=col, linewidth=1.3, alpha=al, solid_capstyle='round', dash_capstyle='round', linestyle=SF.DASH if hi <= SF.WEAK_SOLID + 1e-09 else '-')
        lab = f'<{hi:g}' if k == 0 else f'≥{lo:g}' if k == len(SF.TIE_CLASSES) - 1 else f'{lo:g}–{hi:g}'
        ax.text(xx + sw / 2, yy - 0.07, lab, ha='center', va='top', fontsize=fs - 0.5)
    yy = h * 0.2
    ax.text(x1, yy + 0.12, 'width = sum of tie strengths using the segment', fontsize=fs, va='center')
    prev = 0.05
    for j, (hi, lw) in enumerate(SF.SUM_WIDTHS):
        xx = x1 + j * 0.55
        ax.plot([xx, xx + 0.2], [yy, yy], color='#8a8a8a', linewidth=lw, solid_capstyle='butt')
        lab = f'≥{prev:g}' if hi > 1000000000.0 else f'<{hi:g}' if j == 0 else f'{prev:g}–{hi:g}'
        ax.text(xx + 0.23, yy, lab, va='center', fontsize=fs - 0.5)
        prev = hi
    x_end1 = x1 + max(len(SF.TIE_CLASSES) * (sw + 0.14), len(SF.SUM_WIDTHS) * 0.55) + 0.05
    xx = x_end1
    for j, k in enumerate((1, 3, 5)):
        ax.scatter([xx + j * 0.13], [h * 0.5], s=(CLASSES[k][3] * DOT_SCALE * 1.6) ** 2, c=CLASSES[k][2], edgecolors='none', alpha=0.9)
    ax.text(xx + 0.4, h * 0.5, 'ties within one place\n(colour = strongest;\nsize = sum)', va='center', fontsize=fs)
    return _legend_rest(ax, fig, xx + 0.4 + 1.0, ytitle, h, fs, fs_t, nmax, smax)

def _legend_rest(ax, fig, x_end1, ytitle, h, fs, fs_t, nmax, smax):
    x2 = x_end1 + 0.2
    ax.text(x2, ytitle, 'Places: size = printers; colour & opacity = place strength', fontsize=fs_t, fontweight='bold', va='center')
    vals = sorted({1, max(1, round(nmax / 30)), max(1, round(nmax / 5)), nmax})
    xx = x2 + 0.12
    for v in vals:
        r_in = np.sqrt(size_of(v, nmax)) / 72 / 2
        ax.scatter([xx + r_in], [h * 0.52], s=size_of(v, nmax), facecolors='none', edgecolors='#444444', linewidths=0.6)
        ax.text(xx + r_in, h * 0.52 - max(r_in, 0.06) - 0.05, f'{v}', ha='center', va='top', fontsize=fs)
        xx += 2 * r_in + 0.18
    ax.text(xx - 0.05, h * 0.52, 'printers', va='center', fontsize=fs)
    xx += 0.55
    norm = node_norm(smax)
    bw, bh = (1.35, 0.11)
    vals_c = np.logspace(np.log10(norm.vmin), np.log10(norm.vmax), 200)
    rgba = node_style(vals_c, smax)
    for i in range(len(vals_c)):
        ax.add_patch(Rectangle((xx + bw * i / len(vals_c), h * 0.52 - bh / 2), bw / len(vals_c) + 0.002, bh, facecolor=rgba[i], edgecolor='none'))
    ax.add_patch(Rectangle((xx, h * 0.52 - bh / 2), bw, bh, facecolor='none', edgecolor='#444444', linewidth=0.5))
    for t in [1, 10, 100, 1000]:
        if norm.vmin <= t <= norm.vmax:
            fx = (np.log10(t) - np.log10(norm.vmin)) / (np.log10(norm.vmax) - np.log10(norm.vmin))
            ax.plot([xx + bw * fx] * 2, [h * 0.52 - bh / 2 - 0.03, h * 0.52 - bh / 2], color='#444444', linewidth=0.5)
            ax.text(xx + bw * fx, h * 0.52 - bh / 2 - 0.05, f'{t:g}', ha='center', va='top', fontsize=fs)
    ax.text(xx + bw / 2, h * 0.52 + bh / 2 + 0.04, 'place strength', ha='center', va='bottom', fontsize=fs)
    xx += bw + 0.3
    ax.scatter([xx], [h * 0.52], s=size_of(1, nmax) * 1.6, facecolors='none', edgecolors=HOLLOW_EDGE, linewidths=0.9)
    ax.text(xx + 0.12, h * 0.52, 'printers, no tie\n(hollow; size = printers)', va='center', fontsize=fs)
    x_end2 = xx + 1.25
    x3 = x_end2 + 0.2
    ax.text(x3, ytitle, 'Boundaries', fontsize=fs_t, fontweight='bold', va='center')
    items = [(C_PROV_EDGE, 0.6, MODERN_DASH, 'Province (present)'), (C_MING_PREF, 0.3, '-', f'Ming prefecture, {MING_YEAR}')]
    for j, (c, lw, ls, t) in enumerate(items):
        yy = h * 0.66 - j * 0.17
        ax.plot([x3, x3 + 0.35], [yy, yy], color=c, linewidth=lw * 1.4, linestyle=ls)
        ax.text(x3 + 0.42, yy, t, va='center', fontsize=fs)
    return ax

def prepare_context(fork, versions, no_ming=False, straight=False):
    ctx = {'fork': fork, 'straight': straight, 'layers': {}}
    ctx['base'] = load_basemaps(no_ming)
    ctx['routes'] = {} if straight else load_routes()
    for v in versions:
        if not os.path.exists(os.path.join(DATA_DIR, '边表', fork, v, '边表.csv')):
            log(f'  [跳过] {v} · {fork}: 没有边表')
            continue
        N, L, st = build_layers(v, fork)
        geoms, n_route = line_geoms(L, ctx['routes'], straight)
        ctx['layers'][v] = (N, L, geoms)
        log(f"  {v}: 地点 {len(N)}, 连线 {len(L)}(沿路线 {n_route}), 同地内部连接地点 {int((N['同地最强'] >= DRAW_MIN).sum())}")
    allN = pd.concat([x[0] for x in ctx['layers'].values()])
    ctx['allN'] = allN
    ctx['nmax'] = max(int(allN['刻者数'].max()), 1)
    ctx['smax'] = max(float(allN['强度之和'].max()), 1e-09)
    ctx['ext'] = full_extent(allN)
    sub = allN[(allN['刻者数'] > 0) | (allN['强度之和'] > 0)]
    pw, ps, pe_, pn = (v * 1000 for v in MAIN_PAD_KM)
    ctx['pbox'] = (sub['x'].min() - pw, sub['y'].min() - ps, sub['x'].max() + pe_, sub['y'].max() + pn)
    ctx['zboxes'] = zoom_boxes()
    zx0, zy0 = (min((b[0] for b in ctx['zboxes'])), min((b[1] for b in ctx['zboxes'])))
    zx1, zy1 = (max((b[2] for b in ctx['zboxes'])), max((b[3] for b in ctx['zboxes'])))
    p = ctx['pbox']
    ctx['pbox'] = (min(p[0], zx0 - 5000.0), min(p[1], zy0 - 5000.0), max(p[2], zx1 + 5000.0), max(p[3], zy1 + 5000.0))
    log(f"  统一尺度: 人数上限 {ctx['nmax']}, 地点强度上限 {ctx['smax']:.1f}; 主图范围(全部地点): " + ', '.join((f'{v:.2f}' for v in ctx['ext'])))
    return ctx

def zoom_boxes():
    out = [proj_box(z[1:]) for z in ZOOMS]
    for i in range(len(out)):
        for j in range(i + 1, len(out)):
            a, b = (out[i], out[j])
            if a[0] < b[2] and b[0] < a[2] and (a[1] < b[3]) and (b[1] < a[3]):
                log(f'  [提示] 放大框 {ZOOM_MARKS[i]} 与 {ZOOM_MARKS[j]} 有重叠, 请微调 ZOOMS')
    return out

def zoom_scale_km(b):
    w_km = (b[2] - b[0]) / 1000
    return min(ZOOM_SCALE_KM, key=lambda km: abs(km - w_km / 4))

def pinside(N, pb):
    return N[(N['x'] >= pb[0]) & (N['x'] <= pb[2]) & (N['y'] >= pb[1]) & (N['y'] <= pb[3])]

def rect_poly(pb):
    return [(pb[0], pb[1]), (pb[2], pb[1]), (pb[2], pb[3]), (pb[0], pb[3])]

def map_version(version='L3_F', fork='基准', locator_pos=None, ctx=None, prefix=None):
    log(f'网络地图: {version} · {fork}')
    locator_pos = locator_pos or LOCATOR_POS
    B = ctx['base']
    routes = ctx['routes']
    N, L, geoms = ctx['layers'][version]
    main_ext, smax_n, nmax = (ctx['ext'], ctx['smax'], ctx['nmax'])
    prefix = prefix or ('图2_网络地图' if version == 'L3_F' else '附图_网络地图')
    mx0, my0, mx1, my1 = pbox = ctx['pbox']
    Hm, m, gap, zgap, leg_h = (MAP_H, 0.15, 0.14, 0.1, 0.95)
    Wm = Hm * (mx1 - mx0) / (my1 - my0)
    zb = ctx['zboxes']
    asp = [(b[3] - b[1]) / (b[2] - b[0]) for b in zb]
    Wp = (Hm - zgap * (len(ZOOMS) - 1)) / sum(asp) if ZOOMS else 0
    W = m + Wm + (gap + Wp if ZOOMS else 0) + m
    H = m + leg_h + gap + Hm + m
    fig = plt.figure(figsize=(W, H))
    y_map = m + leg_h + gap
    ax = fig.add_axes([m / W, y_map / H, Wm / W, Hm / H])
    draw_base(ax, B, main_ext, pbox=pbox)
    inz = set()
    for b in zb:
        inz |= set(pinside(N, b)['key'])
    lab = N[(N['强度之和'] > 0) & ~N['key'].isin(inz)]
    lab = pinside(lab, pbox).sort_values('强度之和', ascending=False).head(N_LABELS)
    draw_network(ax, N, L, geoms, smax_n, nmax, labels=lab)
    for k, b in enumerate(zb):
        poly = rect_poly(b)
        ax.add_patch(MplPolygon(poly, closed=True, facecolor='none', edgecolor='black', linewidth=0.55, zorder=12))
        xs, ys = zip(*poly)
        ax.text(min(xs), max(ys), ZOOM_MARKS[k], ha='right', va='bottom', fontsize=10, fontweight='bold', zorder=12)
    _, ly0, _, ly1 = proj_box(LOCATOR_EXTENT)
    cb = B['prov'].total_bounds
    lb = B['line'].total_bounds
    lpb = (min(cb[0], lb[0]) - LOCATOR_XPAD_KM * 1000, ly0, max(cb[2], lb[2]) + LOCATOR_XPAD_KM * 1000, ly1)
    l_asp = (lpb[3] - lpb[1]) / (lpb[2] - lpb[0])

    def geom(c, fy):
        fx = fy * Hm / l_asp / Wm
        return ({'tl': (0, 1 - fy), 'tr': (1 - fx, 1 - fy), 'br': (1 - fx, 0)}[c], fx)

    def covered(c, fy, NN):
        (ux, uy), fx = geom(c, fy)
        cx0, cy0 = (mx0 + ux * (mx1 - mx0), my0 + uy * (my1 - my0))
        cx1, cy1 = (cx0 + fx * (mx1 - mx0), cy0 + fy * (my1 - my0))
        return NN[(NN['x'] >= cx0) & (NN['x'] <= cx1) & (NN['y'] >= cy0) & (NN['y'] <= cy1)]
    if 'locator' not in ctx:
        NN = ctx['allN'][(ctx['allN']['刻者数'] > 0) | (ctx['allN']['强度之和'] > 0)]
        cands = [locator_pos] if locator_pos in ('tl', 'tr', 'br') else ['tl', 'tr']
        best = None
        for fy in np.arange(LOCATOR_FRAC[0], LOCATOR_FRAC[1] - 1e-09, -0.005):
            for c in cands:
                n_hid = len(covered(c, fy, NN))
                if best is None or n_hid < best[0]:
                    best = (n_hid, c, fy)
            if best[0] == 0:
                break
        ctx['locator'] = best[1:]
    locator_pos, fy = ctx['locator']
    (ux, uy), fx = geom(locator_pos, fy)
    lw_in, lh_in = (fx * Wm, fy * Hm)
    hid = covered(locator_pos, fy, N[(N['刻者数'] > 0) | (N['强度之和'] > 0)])
    log(f'  区位图放在 {locator_pos}, 高 = 主图 × {fy:.3f}' + (f"; 压住 {len(hid)} 个地点: {', '.join((en_name(n) for n in hid['地名'].head(8)))}" if len(hid) else '(没有压住地点)'))
    lx = fig.add_axes([(m + ux * Wm) / W, (y_map + uy * Hm) / H, lw_in / W, lh_in / H])
    draw_base(lx, B, LOCATOR_EXTENT, lw=0.5, ming_pref=False, pbox=lpb)
    pts = N[N['刻者数'] > 0]
    lx.scatter(pts['x'], pts['y'], s=1.2, color=OI['blue'], linewidths=0, zorder=11)
    if B.get('ming_outline') is not None:
        B['ming_outline'].plot(ax=lx, color=C_MING_OUTLINE, linewidth=0.5, zorder=10)
    for s_ in lx.spines.values():
        s_.set_linewidth(0.9)
    if AUDIT_NO:
        lx.text(0.5, 0.01, f'Map approval No.: {AUDIT_NO}', transform=lx.transAxes, ha='center', va='bottom', fontsize=6)
    scalebar_line(ax, MAIN_SCALE_KM, loc=(0.8, 0.03))
    north_arrow(ax, loc=(0.95, 0.9) if locator_pos != 'tr' else (0.05, 0.9))
    if version != 'L3_F':
        ax.text(0.99, 0.995, version.replace('_', ' '), transform=ax.transAxes, ha='right', va='top', fontsize=9, fontweight='bold', zorder=20, bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.85))
    y = y_map + Hm
    for k, (z, b, a_) in enumerate(zip(ZOOMS, zb, asp)):
        zh = Wp * a_
        y -= zh
        zx = fig.add_axes([(m + Wm + gap) / W, y / H, Wp / W, zh / H])
        draw_base(zx, B, z[1:], lw=1.0, pbox=b)
        zl = pinside(N, b)
        zl = zl[zl['强度之和'] > 0].sort_values('强度之和', ascending=False).head(N_LABELS_ZOOM)
        draw_network(zx, N, L, geoms, smax_n, nmax, labels=zl, label_size=6.8, show_count=True)
        zx.text(0.02, 0.98, f'{ZOOM_MARKS[k]} {z[0]}', transform=zx.transAxes, ha='left', va='top', fontsize=8.5, fontweight='bold', zorder=20, bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.85))
        scalebar_line(zx, zoom_scale_km(b), loc=(0.05, 0.05))
        for s_ in zx.spines.values():
            s_.set_linewidth(0.9)
        y -= zgap
    bottom_legend(fig, (m, m, W - 2 * m, leg_h), W, H, nmax, smax_n, routed=bool(routes) and (not ctx['straight']))
    od = os.path.join(DATA_DIR, OUT_SUBDIR)
    os.makedirs(od, exist_ok=True)
    stem = os.path.join(od, f'{prefix}_{version}_{fork}')
    fig.savefig(stem + '.png', dpi=300)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    log(f'  已写出: {stem}.png / .pdf')
    export_shp(version, fork, N, L, routes, ctx['straight'], pbox, zb, geoms)

def grid_figure(ctx):
    B = ctx['base']
    mx0, my0, mx1, my1 = ctx['pbox']
    pw = 2.5
    ph = pw * (my1 - my0) / (mx1 - mx0)
    g, m = (GRID_GAP, 0.1)
    W = 2 * m + 6 * pw + 5 * g
    H = 2 * m + 3 * ph + 2 * g
    fig = plt.figure(figsize=(W, H))
    renderer = fig.canvas.get_renderer()

    def panel(v, c, r, group):
        ax = fig.add_axes([(m + c * (pw + g)) / W, (H - m - (r + 1) * ph - r * g) / H, pw / W, ph / H])
        draw_base(ax, B, ctx['ext'], lw=0.5, pbox=ctx['pbox'])
        if v in ctx['layers']:
            N, L, geoms = ctx['layers'][v]
            draw_network(ax, N, L, geoms, ctx['smax'], ctx['nmax'], node_scale=GRID_NODE_SCALE, line_scale=GRID_LINE_SCALE, line_alpha_add=GRID_LINE_ALPHA)
        else:
            ax.text(0.5, 0.5, '(no edge table)', transform=ax.transAxes, ha='center', fontsize=8)
        rest = v[len(group):].replace('_CBDB', ' + CBDB').replace('_', ' ').strip()
        t1 = ax.text(0.03, 0.97, group, transform=ax.transAxes, ha='left', va='top', fontsize=8.5, fontweight='bold', color=GRID_FRAME[group], zorder=21)
        bb = t1.get_window_extent(renderer=renderer).transformed(ax.transAxes.inverted())
        ax.text(bb.x1 + 0.012, 0.97, rest, transform=ax.transAxes, ha='left', va='top', fontsize=8.5, fontweight='bold', color='black', zorder=21)
        for s_ in ax.spines.values():
            s_.set_edgecolor(GRID_FRAME[group])
            s_.set_linewidth(2.4)
    for r, v in enumerate(GRID_L1):
        panel(v, 0, r, 'L1')
    for r, row in enumerate(GRID_L2):
        for c, v in enumerate(row):
            panel(v, 1 + c, r, ['L2a', 'L2b', 'L2c'][r])
    for r, v in enumerate(GRID_L3):
        panel(v, 5, r, 'L3')
    od = os.path.join(DATA_DIR, OUT_SUBDIR)
    os.makedirs(od, exist_ok=True)
    stem = os.path.join(od, f"图3_其余18个版本组图_{ctx['fork']}")
    fig.savefig(stem + '.png', dpi=300)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    log(f'  已写出: {stem}.png / .pdf(图例见图 2, 尺度相同)')

def export_shp(version, fork, N, L, routes, straight, pbox, zb, geoms=None):
    gd = os.path.join(DATA_DIR, OUT_SUBDIR, 'GIS', f'{version}_{fork}')
    os.makedirs(gd, exist_ok=True)
    gn = gpd.GeoDataFrame({'name': N['地名'].astype(str), 'name_en': N['地名'].map(en_name), 'lon': N['经度'], 'lat': N['纬度'], 'n_person': N['刻者数'], 'strength': N['强度之和'].round(4), 'same_str': N['同地边强度'].round(4), 'same_max': N['同地最强'].round(4)}, geometry=[Point(a, b) for a, b in zip(N['经度'], N['纬度'])], crs=4326)
    geo = [(None if straight else routes.get(q)) or LineString(q) for q in L['pair']]
    gl = gpd.GeoDataFrame({'n_edges': L['边数'], 'sum_str': L['强度之和'].round(4), 'max_str': L['最强'].round(4), 'cls': L['档'] + 1, 'has_fact': L['含事实边'].astype(int), 'routed': [int(not straight and q in routes) for q in L['pair']], 'drawn': [int(g is not None) for g in (geoms if geoms is not None else [1] * len(L))], 'lonA': [q[0][0] for q in L['pair']], 'latA': [q[0][1] for q in L['pair']], 'lonB': [q[1][0] for q in L['pair']], 'latB': [q[1][1] for q in L['pair']]}, geometry=geo, crs=4326)
    frames = [pbox] + list(zb)
    gf = gpd.GeoDataFrame({'frame': ['main'] + [f'zoom{k + 1}' for k in range(len(zb))], 'title': ['Main map'] + [z[0] for z in ZOOMS]}, geometry=[Polygon(rect_poly(b)).segmentize((b[2] - b[0]) / 30) for b in frames], crs=CRS).to_crs(4326)
    layers_ = [(gn, 'nodes'), (gl, 'links'), (gf, 'frames')]
    if SEGMENT_MODE and geoms is not None:
        ok_ = [i for i, g in enumerate(geoms) if g is not None]
        seqs, acc, mx = SF.build([geoms[i] for i in ok_], L['强度之和'].values[ok_], L['最强'].values[ok_])
        segs = SF.polylines(seqs, acc, mx)
        rng = lambda lo, hi: f'{lo:g}-{hi:g}' if hi < 1000000000.0 else f'>={lo:g}'
        wlo = [0.05] + [h for h, _w in SF.SUM_WIDTHS[:-1]]
        gs = gpd.GeoDataFrame({'col_cls': [k + 1 for (k, j), _g in segs], 'max_rng': [rng(SF.TIE_CLASSES[k][0], SF.TIE_CLASSES[k][1]) for (k, j), _g in segs], 'wid_cls': [j + 1 for (k, j), _g in segs], 'sum_rng': [rng(wlo[j], SF.SUM_WIDTHS[j][0]) for (k, j), _g in segs], 'dashed': [int(SF.style(kk)[3] != '-') for kk, _g in segs]}, geometry=[LineString(g) for _kk, g in segs], crs=CRS).to_crs(4326)
        layers_.append((gs, 'segments'))
    for g_, name in layers_:
        g_.to_file(os.path.join(gd, f'{name}.shp'), encoding='utf-8')
    pd.DataFrame(gl.drop(columns='geometry')).to_csv(os.path.join(gd, '地点对连线.csv'), index=False, encoding='utf-8-sig')
    gn.drop(columns='geometry').to_csv(os.path.join(gd, '地点.csv'), index=False, encoding='utf-8-sig')
    with open(os.path.join(gd, '字段说明.txt'), 'w', encoding='utf-8') as f:
        f.write(f"{version} · {fork} 网络地图图层(09_plot.py 生成; WGS84 经纬度, EPSG:4326; 编码 UTF-8)\nnodes.shp 地点(坐标点, 多为县治)\n  name     地名(CHGIS 名)\n  name_en  拼音地名(地图标注用)\n  lon/lat  经度/纬度\n  n_person 以该地为主地点的刻者人数(主地点 = 刊刻地题名最多的一处, 无刊刻地坐标时用籍贯)\n  strength 该地的边强度之和(每条边记到两端所在地点; 端点 = 两人地点里相距最近的一对)\n  same_str 其中两端都在本地的边(同地边)强度之和\n  same_max 本地同地边中最强一条的综合强度(>= {DRAW_MIN} 才记; 地图圆心点的颜色与大小用它)\nlinks.shp 两地之间的连线(只含综合强度 >= {DRAW_MIN} 的跨地边; 同一对地点的多条边合并)\n  n_edges  合并的边数\n  sum_str  强度之和\n  max_str  最强一条边的综合强度(地图颜色用它)\n  cls      分档 1–{len(CLASSES)}: {', '.join((f'{k + 1}={lo:g}–{min(hi, 1):g}' for k, (lo, hi, *_r) in enumerate(CLASSES)))}\n  has_fact 是否含事实边(同刻一书/同书坊), 1=是\n  routed   1 = 几何为最小成本路线(03c), 0 = 直线(没有路线; 有路线文件时这类连线不画在图上)\n  drawn    1 = 画在了图上\n  lonA/latA/lonB/latB 两端坐标\nframes.shp 主图与放大图的范围框(frame: main / zoom1…; title)\nsegments.shp 地图上实际画出的路段(分段累加画法; 只在默认画法时有): 连线沿路线切成约 2 km 的路段, 同样式相邻路段串成一条\n  col_cls  颜色档 1–{len(SF.TIE_CLASSES)} = 这段路上最强的单条关系(max_rng 为其范围); < {SF.WEAK_SOLID:g} 的画虚线\n  wid_cls  线宽档 1–{len(SF.SUM_WIDTHS)} = 这段路上所有关系强度之和(sum_rng 为其范围)\n  dashed   1 = 虚线\n地点对连线.csv、地点.csv: links / nodes 的属性表(不含几何), Excel 可直接打开\n")
    log(f'  shapefile: {gd}(nodes {len(gn)}, links {len(gl)}, frames {len(gf)}; 字段说明.txt)')

def main():
    global DATA_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--version', help='只画这一个版本(如 L3_F); 不给参数时默认画全部(= --all)')
    ap.add_argument('--fork', default='基准')
    ap.add_argument('--all', action='store_true', help='图 2(L3_F) + 附录其余 18 张完整地图 + 图 3 组图, 统一尺度')
    ap.add_argument('--grid', action='store_true', help='只画图 3 组图(仍按 19 个版本统一尺度)')
    ap.add_argument('--no-ming', action='store_true', help='不画明代政区')
    ap.add_argument('--straight', action='store_true', help='连线一律画直线')
    ap.add_argument('--per-pair', action='store_true', help='旧画法: 每对地点一条线, 颜色 = 最强一条(不分段累加)')
    ap.add_argument('--locator', choices=['auto', 'tl', 'tr', 'br'], help='区位图位置, 默认 auto')
    ap.add_argument('--data-dir')
    ap.add_argument('--out-dir', help='输出子文件夹名(在数据目录下), 默认 图')
    args = ap.parse_args()
    if args.data_dir:
        DATA_DIR = args.data_dir
    global SEGMENT_MODE, OUT_SUBDIR
    if args.out_dir:
        OUT_SUBDIR = args.out_dir
        os.makedirs(os.path.join(DATA_DIR, OUT_SUBDIR), exist_ok=True)
    log(f"画法: {('分段累加(seg_flow)' if not args.per_pair else '每对地点一条线(旧)')}; 输出: {os.path.join(DATA_DIR, OUT_SUBDIR)}")
    if args.per_pair:
        SEGMENT_MODE = False
    ctx = prepare_context(args.fork, ALL_VERSIONS, args.no_ming, args.straight)
    if not (args.version or args.grid):
        args.all = True
    if args.all:
        for v in ALL_VERSIONS:
            if v in ctx['layers']:
                map_version(v, args.fork, locator_pos=args.locator, ctx=ctx)
        grid_figure(ctx)
    elif args.grid:
        grid_figure(ctx)
    else:
        map_version(args.version, args.fork, locator_pos=args.locator, ctx=ctx)
if __name__ == '__main__':
    main()


# ===== 09b_fig4_info.py =====
import os
import sys
import argparse
import importlib
import re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
E = importlib.import_module('04_build_edges')
G = importlib.import_module('09_common')
FIELDS = [('刊刻者', 'Printer name count'), ('刊刻地', 'Printing place count'), ('刊刻者籍贯', 'Native place count'), ('书坊堂号', 'Shop name count')]
PARTS = [('L1原有', 'In L1 (unchanged)', '#c8c8c8', None, None), ('工具书替换', 'Replaced by the reference work', '#5b7a99', None, None), ('CBDB替换', 'Replaced from CBDB', '#b8925a', '....', '#5c4422'), ('工具书填空', 'Filled by the reference work', '#adc4db', None, None), ('CBDB填空', 'Filled from CBDB', '#efe2c4', '....', '#8a7350')]
EDGE_LW = 0.4
plt.rcParams['hatch.linewidth'] = 0.25

def src_series(d, field):
    for c in (field + '_来源', field + '_L3来源'):
        if c in d.columns:
            return d[c].fillna('').astype(str)
    return pd.Series('', index=d.index)
UNIQ_COL = '#1a1a1a'

def group_max_style(S, col):
    out = {}
    for g, vs, _ in G.GROUPS:
        tot = S[col].reindex(vs).dropna()
        if len(tot) < 2 or tot.nunique() == 1:
            continue
        top_v = tot[tot == tot.max()].index
        for v in top_v:
            out[v] = dict(color='#c0392b', fontweight='bold' if len(top_v) == 1 else 'normal')
    return out
SRC3 = ['L2a', 'L2b', 'L2c']
SPLIT_KEYS = ['重合一致', '重合不一致', 'L2a独有', 'L2b独有', 'L2c独有']
AGREE_KM = 30

def _vals(d, f):
    v = d[f].fillna('').astype(str).str.strip() if f in d.columns else pd.Series('', index=d.index)
    if f == '刊刻者':
        return v.map(E.norm)
    if f == '书坊堂号':
        return v.map(lambda x: E.shop_key(x) or E.norm(x) if x else '')
    lon = pd.to_numeric(d.get(f + '_配准_经度'), errors='coerce') if f + '_配准_经度' in d.columns else pd.Series(np.nan, index=d.index)
    lat = pd.to_numeric(d.get(f + '_配准_纬度'), errors='coerce') if f + '_配准_纬度' in d.columns else pd.Series(np.nan, index=d.index)
    return pd.Series(list(zip(lon, lat, v.map(E.norm))), index=d.index)

def _same(xs):
    xs = list(xs)
    for i in range(len(xs)):
        for j in range(i + 1, len(xs)):
            a, b = (xs[i], xs[j])
            if isinstance(a, tuple):
                if np.isfinite(a[0]) and np.isfinite(b[0]):
                    km = np.hypot((a[0] - b[0]) * 111 * np.cos(np.radians(a[1])), (a[1] - b[1]) * 111)
                    if km >= AGREE_KM:
                        return False
                elif a[2] != b[2]:
                    return False
            elif a != b:
                return False
    return True

def l2_info(D, L1has):
    out = {}
    for rd in ('F', 'R'):
        for g in SRC3:
            fn = os.path.join(D, E.VERSION_FILES[f'{g}_{rd}'])
            if not os.path.exists(fn):
                continue
            d = pd.read_csv(fn, dtype=str, low_memory=False).set_index('ID')
            m = {}
            for f, _ in FIELDS:
                has = d[f].notna() if f in d.columns else pd.Series(False, index=d.index)
                tool = src_series(d, f).str.contains('L2')
                l1 = L1has[f].reindex(d.index).fillna(False).astype(bool)
                m[f] = (has & tool & ~l1, has & tool & l1, _vals(d, f))
            out[rd, g] = m
    return out

def split_l3(mask, f, rd, L2, which):
    res = dict.fromkeys(SPLIT_KEYS, 0)
    if not mask.any():
        return res
    idx = mask[mask].index
    got = {g: L2[rd, g][f][which].reindex(idx).fillna(False).astype(bool) for g in SRC3 if (rd, g) in L2}
    vals = {g: L2[rd, g][f][2].reindex(idx) for g in got}
    n = sum((got[g].astype(int) for g in got))
    for g in got:
        res[f'{g}独有'] = int((got[g] & (n == 1)).sum())
    multi = idx[(n >= 2).values]
    for combo in (('L2a', 'L2b'), ('L2a', 'L2c'), ('L2b', 'L2c'), ('L2a', 'L2b', 'L2c')):
        if all((g in got for g in combo)):
            hit = pd.Series(True, index=idx)
            for g in SRC3:
                if g in got:
                    hit &= got[g] if g in combo else ~got[g]
            res['重合_' + '+'.join((c[-1].upper() for c in combo))] = int(hit.sum())
    same = 0
    for i in multi:
        same += _same((vals[g].at[i] for g in got if got[g].at[i]))
    res['重合一致'], res['重合不一致'] = (int(same), int(len(multi) - same))
    lost = int((n == 0).sum())
    if lost:
        res['L2b独有'] += lost
    return res

def tally(D, v, L1has, L2=None):
    d = pd.read_csv(os.path.join(D, E.VERSION_FILES[v]), dtype=str, low_memory=False).set_index('ID')
    out = []
    rd = 'R' if '_R' in v else 'F'
    for f, lab in FIELDS:
        val = f + '_含CBDB' if f == '刊刻者籍贯' and f + '_含CBDB' in d.columns else f
        has = d[val].notna() if val in d.columns else pd.Series(False, index=d.index)
        tool = src_series(d, f).str.contains('L2')
        cs = d[f + '_含CBDB_来源'].fillna('') if f == '刊刻者籍贯' and f + '_含CBDB_来源' in d.columns else pd.Series('', index=d.index)
        cb_fill, cb_rep = (cs.eq('CBDB补空'), cs.eq('CBDB替换'))
        l1 = L1has[f].reindex(d.index).fillna(False).astype(bool)
        filled = has & tool & ~l1 & ~cb_fill & ~cb_rep
        replaced = has & tool & l1 & ~cb_fill & ~cb_rep
        cf, cr = (has & cb_fill, has & cb_rep)
        orig = has & ~filled & ~replaced & ~cf & ~cr
        vals = d.loc[has, val].astype(str).str.strip() if val in d.columns else pd.Series(dtype=str)
        if f == '刊刻者':
            vals = vals.map(E.norm)
        row = {'版本': v, '信息项': lab, '记录数': len(d), 'L1原有': int(orig.sum()), '工具书替换': int(replaced.sum()), 'CBDB替换': int(cr.sum()), '工具书填空': int(filled.sum()), 'CBDB填空': int(cf.sum()), '合计': int(has.sum()), '不重复值数': int(vals.nunique())}
        if v.startswith('L3') and L2:
            for pre, msk, w in (('填空_', filled, 0), ('替换_', replaced, 1)):
                for k_, n_ in split_l3(msk, f, rd, L2, w).items():
                    row[pre + k_] = n_
        out.append(row)
    return out
MAIN5 = [('L1', 'L1'), ('L2a_F', 'L2a'), ('L2b_F', 'L2b'), ('L2c_F', 'L2c'), ('L3_F', 'L3')]
FIELD_TITLE = {'Printer name count': 'Printer name', 'Printing place count': 'Printing place', 'Native place count': 'Native place', 'Shop name count': 'Shop name'}

def plot_main(T, od):
    from matplotlib.lines import Line2D
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.35), sharey=True)
    n_rec = int(T['记录数'].iloc[0])
    xmax = max(T[T['版本'].isin([v for v, _ in MAIN5])]['合计']) / n_rec
    xmax = min(1.0, np.ceil(xmax * 1.22 * 10) / 10)
    ys = np.arange(len(MAIN5))[::-1]
    for k, (f, lab) in enumerate(FIELDS):
        ax = axs[k]
        S = T[T['信息项'] == lab].set_index('版本')
        for (v, g), y in zip(MAIN5, ys):
            if v not in S.index:
                continue
            r = S.loc[v]
            c = G.COL[g]
            base, add = (r['L1原有'] / n_rec, r['工具书填空'] / n_rec)
            ax.barh(y, base, height=0.58, color='#cfcfcf', zorder=2)
            if add > 0:
                ax.barh(y, add, left=base, height=0.58, color=c, zorder=2)
            tot = int(r['合计'])
            txt = f'{tot:,}' + (f"  (+{int(r['工具书填空']):,})" if r['工具书填空'] > 0 else '')
            ax.text(base + add + xmax * 0.02, y, txt, va='center', fontsize=4.9, color='#222222')
            ax.scatter(r['不重复值数'] / n_rec, y, marker='D', s=9, facecolor='white', edgecolor='#222222', linewidths=0.5, zorder=4)
        ax.set_xlim(0, xmax)
        ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.1))
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_title(f"({'abcd'[k]}) {FIELD_TITLE[lab]}", fontsize=7.6, loc='left')
        ax.tick_params(labelsize=6, length=2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', color='#ececec', linewidth=0.5)
        ax.set_axisbelow(True)
    axs[0].set_yticks(ys)
    axs[0].set_yticklabels([g for _, g in MAIN5], fontsize=6.6)
    for tl, (_, g) in zip(axs[0].get_yticklabels(), MAIN5):
        tl.set_color(G.COL[g])
        tl.set_fontweight('bold')
    axs[0].set_ylim(-0.6, len(MAIN5) - 0.4)
    fig.supxlabel(f'Share of all {n_rec:,} book records with the item filled (labels: records, + filled by the reference work)', fontsize=6.2, y=0.085)
    items = [Patch(facecolor='#cfcfcf', label='In L1'), Patch(facecolor=G.COL['L2a'], label='Filled by reference work A'), Patch(facecolor=G.COL['L2b'], label='… B'), Patch(facecolor=G.COL['L2c'], label='… C'), Patch(facecolor=G.COL['L3'], label='… A + B + C (L3)'), Line2D([], [], marker='D', ls='none', markersize=3.2, markerfacecolor='white', markeredgecolor='#222222', markeredgewidth=0.5, label='Distinct values')]
    fig.legend(handles=items, loc='upper center', ncol=6, fontsize=6.0, frameon=False, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=1.1, handletextpad=0.4)
    fig.text(0.5, 0.012, 'F versions (fill blank information), without CBDB. R versions (reference work replaces L1 values) and CBDB versions in the appendix.', ha='center', fontsize=5.4, color='#555555')
    fig.subplots_adjust(left=0.055, right=0.985, top=0.8, bottom=0.25, wspace=0.16)
    stem = os.path.join(od, '图4_工具书放了什么')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')

def plot_all19(T, od):
    fig, axs = plt.subplots(2, 2, figsize=(7.4, 6.2))
    axs = axs.ravel()
    for k, (f, lab) in enumerate(FIELDS):
        ax = axs[k]
        xs = G.version_axis(ax, y_label_offset=-0.24, fs=6.6)
        S = T[T['信息项'] == lab].set_index('版本')
        top = S['合计'].max() if len(S) else 1
        style = group_max_style(S, '合计')
        ustyle = group_max_style(S, '不重复值数')
        for v, x in xs.items():
            if v not in S.index:
                continue
            r = S.loc[v]
            b = 0
            for key, _, fc, hatch, hc in PARTS:
                h = r[key]
                if h <= 0:
                    continue
                kw = dict(hatch=hatch, hatchcolor=hc) if hatch else {}
                try:
                    ax.bar(x, h, 1.0, bottom=b, facecolor=fc, edgecolor='black', linewidth=EDGE_LW, **kw)
                except (TypeError, AttributeError):
                    ax.bar(x, h, 1.0, bottom=b, facecolor=fc, edgecolor='black', linewidth=EDGE_LW, hatch=hatch)
                b += h
            st = style.get(v, {})
            ax.text(x, b + top * 0.012, f"{int(r['合计']):,}", ha='center', va='bottom', fontsize=4.9, rotation=90, **st)
        for g, vs, _ in G.GROUPS:
            pv = [(xs[v], S.at[v, '不重复值数']) for v in vs if v in S.index and v in xs]
            if pv:
                px, py = zip(*pv)
                ax.plot(px, py, color=UNIQ_COL, linewidth=0.7, zorder=4)
                ax.scatter(px, py, s=9, color=UNIQ_COL, edgecolors='white', linewidths=0.4, zorder=5)
            for v in vs:
                if v in S.index and v in xs:
                    st = ustyle.get(v, {})
                    ax.text(xs[v], S.at[v, '不重复值数'] + top * 0.018, f"{int(S.at[v, '不重复值数']):,}", ha='center', va='bottom', fontsize=4.6, rotation=90, zorder=6, color=st.get('color', '#111111'), fontweight=st.get('fontweight', 'normal'), path_effects=[pe.withStroke(linewidth=1.3, foreground='white')])
        ax.set_ylim(0, top * 1.2)
        ax.set_title(f"({'abcd'[k]}) {lab}", fontsize=8.4, loc='left')
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
        ax.tick_params(axis='y', labelsize=7)
        ax.tick_params(axis='x', length=0, pad=1.5)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='y', color='#e8e8e8', linewidth=0.5)
        ax.set_axisbelow(True)
    for i in (0, 2):
        axs[i].set_ylabel('Records', fontsize=7.4)
    items = []
    for _, name, fc, hatch, hc in PARTS:
        kw = dict(hatch=hatch) if hatch else {}
        items.append(Patch(facecolor=fc, edgecolor='black', linewidth=EDGE_LW, label=name, **kw))
    from matplotlib.lines import Line2D
    items.append(Line2D([], [], color=UNIQ_COL, linewidth=0.7, marker='o', markersize=3.2, markeredgecolor='white', markeredgewidth=0.4, label='Distinct values'))
    fig.legend(handles=items, loc='lower center', ncol=6, fontsize=6.0, frameon=False, handlelength=1.3, bbox_to_anchor=(0.5, 0.022), columnspacing=1.0, handletextpad=0.4)
    fig.text(0.5, 0.008, 'F = fill blank information; R = replace information (L1 group: by CBDB; L2, L3 groups: by the reference work). Red = highest in its group (bold if unique). Bars = records; dots = distinct values.', ha='center', fontsize=5.4, color='#555555')
    fig.subplots_adjust(left=0.09, right=0.99, top=0.965, bottom=0.165, hspace=0.5, wspace=0.2)
    stem = os.path.join(od, '附图_工具书放了什么_全部版本')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    print(f'已写出: {stem}.png / .pdf')

def _tint(hexc, a):
    import matplotlib.colors as mc
    r = np.array(mc.to_rgb(hexc))
    return tuple(r * a + (1 - a) * np.ones(3))
C_L1 = '#dedede'
C_CB = {'fill': '#a8a8a8', 'rep': '#5e5e5e'}
TINT = 0.5

def _pair(g):
    return {'fill': _tint(G.COL[g], TINT), 'rep': G.COL[g]}

def segments(v, r):
    g = G.group_of(v)
    seg = [(r['L1原有'], C_L1), (r['CBDB替换'], C_CB['rep'])]
    for kind, pre, key in (('rep', '替换_', '工具书替换'), ('fill', '填空_', '工具书填空')):
        if g == 'L3' and pd.notna(r.get(f'{pre}L2a独有')):
            seg.append((r[f'{pre}重合一致'] + r[f'{pre}重合不一致'], _pair('L3')[kind]))
            seg += [(r[f'{pre}{s_}独有'], _pair(s_)[kind]) for s_ in SRC3]
        else:
            seg.append((r[key], _pair(g)[kind]))
    seg.append((r['CBDB填空'], C_CB['fill']))
    return [x for x in seg if x[0] > 0]

def plot_fig4(T, od):
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    gap = 0.9
    xs, x, spans = ({}, 0.0, [])
    for g, vs, _ in G.GROUPS:
        st = x
        for v in vs:
            xs[v] = x
            x += 1
        spans.append((g, vs, st, x - 1))
        x += gap
    x_max = x - gap
    fig, axs = plt.subplots(4, 1, figsize=(7.4, 5.55), sharex=True)
    for k, (f, lab) in enumerate(FIELDS):
        ax = axs[k]
        S = T[T['信息项'] == lab].set_index('版本')
        top = S['合计'].max() if len(S) else 1
        ymax = top * 1.11
        style = group_max_style(S, '合计')
        ustyle = group_max_style(S, '不重复值数')
        bounds = {}
        for v, xv in xs.items():
            if v not in S.index:
                continue
            r = S.loc[v]
            b, bd = (0, [0])
            for h, fc in segments(v, r):
                ax.bar(xv, h, 0.86, bottom=b, color=fc, edgecolor='white', linewidth=0.25, zorder=2)
                b += h
                bd.append(b)
            bounds[v] = bd
            st = style.get(v, {})
            ax.text(xv, b + top * 0.02, f"{int(r['合计']):,}", ha='center', va='bottom', fontsize=4.2, color=st.get('color', '#333333'), fontweight=st.get('fontweight', 'normal'), zorder=6)
        need = ymax * 0.075
        for g, vs, _, _ in spans:
            pv = [(xs[v], S.at[v, '不重复值数']) for v in vs if v in S.index]
            if pv:
                px, py = zip(*pv)
                ax.plot(px, py, color=UNIQ_COL, linewidth=0.55, zorder=4)
                ax.scatter(px, py, s=5, color=UNIQ_COL, edgecolors='white', linewidths=0.35, zorder=5)
            for v in vs:
                if v not in S.index:
                    continue
                uy = S.at[v, '不重复值数']
                bd = bounds[v]
                lo = max([y for y in bd if y <= uy], default=0)
                hi = min([y for y in bd if y > uy], default=bd[-1])
                room_dn, room_up = (uy - lo, hi - uy)
                if uy > bd[-1]:
                    room_up, room_dn = (1000000000.0, 0)
                below = (room_dn >= need and (room_dn >= room_up or room_dn >= need * 1.6)) and uy > need * 1.3
                if room_dn < need and room_up < need:
                    seg_h = [bd[t + 1] - bd[t] for t in range(len(bd) - 1)]
                    i = bd.index(lo)
                    cross_dn, t = (room_dn, i - 1)
                    while t >= 0 and seg_h[t] < need:
                        cross_dn += seg_h[t]
                        t -= 1
                    if t < 0:
                        cross_dn = 1000000000.0
                    cross_up, t = (room_up, i + 1)
                    while t < len(seg_h) and seg_h[t] < need:
                        cross_up += seg_h[t]
                        t += 1
                    below = cross_dn < cross_up and uy > need * 1.3
                st = ustyle.get(v, {})
                ax.text(xs[v], uy - ymax * 0.03 if below else uy + ymax * 0.03, f'{int(uy):,}', ha='center', va='top' if below else 'bottom', fontsize=3.8, zorder=6, color=st.get('color', '#222222'), fontweight=st.get('fontweight', 'normal'), path_effects=[pe.withStroke(linewidth=1.0, foreground='white')])
        ax.set_ylim(0, ymax)
        ax.set_xlim(-0.7, x_max - 0.3)
        ax.set_title(f"({'abcd'[k]}) {lab}", fontsize=6.8, loc='left', pad=2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:,.0f}'))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        ax.tick_params(axis='y', labelsize=5.4, length=2, pad=1.5)
        ax.tick_params(axis='x', length=0)
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_linewidth(0.6)
        ax.grid(axis='y', color='#e6e6e6', linewidth=0.45)
        ax.set_axisbelow(True)
        ax.set_ylabel('Records', fontsize=5.8, labelpad=2)
    ax = axs[-1]
    ax.set_xticks([])
    tr = ax.get_xaxis_transform()
    for g, vs, x0, x1 in spans:
        sub, cb, cb_lab = (['L1', 'F', 'R'], vs[1:], 'CBDB') if g == 'L1' else (['F', 'R', 'F', 'R'], vs[2:], '+ CBDB')
        for v, s_ in zip(vs, sub):
            ax.text(xs[v], -0.05, s_, transform=tr, ha='center', va='top', fontsize=5.4, color='#333333')
        a_, b_ = (xs[cb[0]] - 0.4, xs[cb[-1]] + 0.4)
        ax.plot([a_, a_, b_, b_], [-0.155, -0.18, -0.18, -0.155], transform=tr, color='#777777', lw=0.45, clip_on=False)
        ax.text((a_ + b_) / 2, -0.19, cb_lab, transform=tr, ha='center', va='top', fontsize=4.6, color='#666666')
        ax.text((x0 + x1) / 2, -0.27, g, transform=tr, ha='center', va='top', fontsize=7.0, fontweight='bold', color=G.COL[g])

    def pair(d):
        return (Patch(facecolor=d['fill'], edgecolor='none'), Patch(facecolor=d['rep'], edgecolor='none'))
    items = [Patch(facecolor=C_L1, edgecolor='none'), pair(C_CB), pair(_pair('L2a')), pair(_pair('L2b')), pair(_pair('L2c')), pair(_pair('L3')), Line2D([], [], color=UNIQ_COL, linewidth=0.55, marker='o', markersize=2.4, markeredgecolor='white', markeredgewidth=0.35)]
    labels = ['In L1', 'Fill / replace by CBDB', 'by work A', 'by work B', 'by work C', 'by ≥ 2 works (L3)', 'Distinct values']
    fig.legend(items, labels, handler_map={tuple: HandlerTuple(ndivide=None, pad=0)}, loc='upper center', ncol=7, fontsize=5.6, frameon=False, bbox_to_anchor=(0.5, 0.998), handlelength=2.0, columnspacing=1.3, handletextpad=0.45)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.935, bottom=0.085, hspace=0.21)
    stem = os.path.join(od, '图4_工具书放了什么')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    L1 = pd.read_csv(os.path.join(D, E.VERSION_FILES['L1']), dtype=str, low_memory=False).set_index('ID')
    L1has = {f: L1[f].notna() for f, _ in FIELDS}
    L2 = l2_info(D, L1has)
    rows = []
    for v in G.ALL19:
        if not os.path.exists(os.path.join(D, E.VERSION_FILES[v])):
            print(f'  [跳过] 没有 {E.VERSION_FILES[v]}')
            continue
        rows += tally(D, v, L1has, L2)
    T = pd.DataFrame(rows)
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    T.to_csv(os.path.join(od, '图4_工具书放了什么_数据.csv'), index=False, encoding='utf-8-sig')
    plot_fig4(T, od)
    print(T[T['版本'].isin(['L1', 'L1_CBDB_R', 'L2a_F', 'L2a_R', 'L2b_F', 'L2b_R', 'L3_F'])][['版本', '信息项', '工具书填空', '工具书替换', 'CBDB填空', 'CBDB替换', '合计']].to_string(index=False))
if __name__ == '__main__':
    main()


# ===== 09e_fig_places.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
YEAR = 1580
SIMPLIFY_M = 1500
CHINA_PATH = 'D:\\OCR\\chinadis.shp'
RAMP = ['#f7eea3', '#a9d7c8', '#56B4E9', '#3a78b7', '#3d4a9a', '#4b2a73', '#8e2a83', '#d6337f']
BREAKS = {'人数': [1, 5, 10, 20, 50, 100, 250, 500, 1000, 2500], '强度': [0.1, 1, 5, 20, 50, 100, 250, 500, 1000, 2500, 5000]}
C_EMPTY = '#ffffff'
C_EDGE = '#a0a0a0'
PAD = 0.04

def load_prefs(path):
    g = gpd.read_file(path)
    if g.crs is None:
        g = g.set_crs(4326)
    g = g[(pd.to_numeric(g['BEG_YR'], errors='coerce') <= YEAR) & (pd.to_numeric(g['END_YR'], errors='coerce') >= YEAR)]
    name_col = 'NAME_CH' if 'NAME_CH' in g else g.columns[0]
    py_col = 'NAME_PY' if 'NAME_PY' in g else None
    g = g[[name_col] + ([py_col] if py_col else []) + ['geometry']].rename(columns={name_col: '府'})
    g['府_en'] = g[py_col].str.replace('\\s+(Fu|Zhou|Jun|Wei)$', '', regex=True) if py_col else g['府']
    g = g.reset_index(drop=True)
    return g

def home_points(D, v):
    f = os.path.join(D, '边表', '基准', v, '人地表_同地异姓层.csv')
    if not os.path.exists(f):
        return None
    T = pd.read_csv(f, encoding='utf-8-sig')
    T = T[T['字段'] == '刊刻地'].sort_values('题名数', ascending=False).drop_duplicates('人物')
    return gpd.GeoDataFrame(T[['人物']], geometry=gpd.points_from_xy(T['经度'], T['纬度']), crs=4326)

def pref_stats(D, v, prefs):
    pts = home_points(D, v)
    if pts is None:
        return None
    j = gpd.sjoin(pts, prefs[['府', 'geometry']], how='inner', predicate='within')
    j = j[~j.index.duplicated()]
    who = dict(zip(j['人物'].astype(str), j['府']))
    n = j.groupby('府').size()
    S = pd.Series(0.0, index=n.index)
    fe = os.path.join(D, '边表', '基准', v, '边表.csv')
    if os.path.exists(fe):
        X = pd.read_csv(fe, encoding='utf-8-sig', usecols=['人物A', '人物B', '综合强度'])
        fa, fb = (X['人物A'].astype(str).map(who), X['人物B'].astype(str).map(who))
        s1 = X['综合强度'].groupby(fa).sum()
        s2 = X.loc[fb != fa, '综合强度'].groupby(fb[fb != fa]).sum()
        S = s1.add(s2, fill_value=0.0)
    return pd.DataFrame({'人数': n, '强度': S}).fillna(0.0)

def classes(values, key):
    vmax = max(values) if len(values) else 1
    br = [b for b in BREAKS[key] if b <= vmax] or BREAKS[key][:1]
    cmap = LinearSegmentedColormap.from_list('pref', RAMP)
    cols = [cmap(i / max(len(br) - 1, 1)) for i in range(len(br))]
    labs = [f'{a:g}–{b:g}' if key == '强度' else f'{a:g}' if b - a == 1 else f'{a:g}–{b - 1:g}' for a, b in zip(br[:-1], br[1:])] + [f'≥{br[-1]:g}']
    return (br, cols, labs)

def color_of(v, br, cols):
    if not v == v or v <= 0 or v < br[0]:
        return None
    k = int(np.searchsorted(br, v, side='right')) - 1
    return cols[min(k, len(cols) - 1)]

def draw_map(ax, prefs, values, br, cols, extent, base):
    ax.set_facecolor(P.C_SEA if base['china'] is not None else '#f2f2f2')
    if base['china'] is not None:
        base['china'].plot(ax=ax, color='white', edgecolor='#333333', linewidth=0.3)
    c = [color_of(values.get(f, np.nan), br, cols) for f in prefs['府']]
    has = np.array([x is not None for x in c])
    prefs[~has].plot(ax=ax, color=C_EMPTY, edgecolor=C_EDGE, linewidth=0.12)
    if has.any():
        prefs[has].plot(ax=ax, color=[x for x in c if x is not None], edgecolor=C_EDGE, linewidth=0.12)
    if base['china'] is not None:
        base['china'].boundary.plot(ax=ax, color='#333333', linewidth=0.35)
    if base['dash'] is not None:
        base['dash'].plot(ax=ax, color='#333333', linewidth=0.45)
    ax.set_xlim(extent[0], extent[2])
    ax.set_ylim(extent[1], extent[3])
    ax.set_xlabel('')
    ax.set_ylabel('')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect('equal')

def load_base(D):
    from shapely.geometry import box
    out = {'china': None, 'dash': None}
    if os.path.exists(CHINA_PATH):
        g = gpd.read_file(CHINA_PATH)
        out['china'] = (g.set_crs(4326) if g.crs is None else g).to_crs(P.CRS)
        out['china']['geometry'] = out['china'].geometry.simplify(SIMPLIFY_M)
    else:
        print(f'  [提示] 找不到中国融合轮廓 {CHINA_PATH}, 不画底图与国界(改本文件顶部 CHINA_PATH)')
    lf = os.path.join(D, P.CN_DIRNAME, '中国境界线.shp')
    if os.path.exists(lf):
        L = gpd.read_file(lf)
        L = L.set_crs(4326) if L.crs is None else L
        L84 = L.to_crs(4326)
        sea = L84[L84.bounds['miny'] < 12]
        out['dash'] = sea.to_crs(P.CRS) if len(sea) else None
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--ming', help='府级政区面 shapefile(默认 09_plot.MING_PATH)')
    ap.add_argument('--china', help='中国融合轮廓 shapefile(默认 CHINA_PATH)')
    ap.add_argument('--cbdb', action='store_true')
    args = ap.parse_args()
    global CHINA_PATH
    if args.china:
        CHINA_PATH = args.china
    D = args.data_dir or P.DATA_DIR
    mp = args.ming or P.MING_PATH
    if not os.path.exists(mp):
        print(f'  [停止] 找不到府级政区面 {mp}(改 09_plot.py 顶部 MING_PATH, 或用 --ming 指定)')
        return
    prefs = load_prefs(mp)
    print(f'  {YEAR} 年府级面 {len(prefs)} 个')
    nrow = 4 if args.cbdb else 2
    grid = {}
    for c, (g, vs, labs) in enumerate(G.GROUPS):
        keep = [(v, l) for v, l in zip(vs, labs) if args.cbdb or 'CBDB' not in v]
        for r, (v, l) in enumerate(keep):
            grid[r, c] = (v, g, l)
    stats = {}
    for (r, c), (v, g, l) in grid.items():
        s = pref_stats(D, v, prefs)
        if s is None:
            print(f'  [跳过] {v}: 没有人地表(先跑 04)')
            continue
        stats[v] = s
        print(f"  {v}: {int(s['人数'].sum())} 位刻者落在 {len(s)} 个府")
    if not stats:
        print('  [停止] 没有任何版本的人地表')
        return
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    pd.concat({v: s for v, s in stats.items()}, names=['版本', '府']).reset_index().to_csv(os.path.join(od, '附图_刊刻地_数据.csv'), index=False, encoding='utf-8-sig')
    prefs_p = prefs.to_crs(P.CRS)
    prefs_p['geometry'] = prefs_p.geometry.simplify(SIMPLIFY_M)
    used = set().union(*[set(s.index[s['人数'] > 0]) for s in stats.values()])
    b = prefs_p[prefs_p['府'].isin(used)].total_bounds
    w, h = (b[2] - b[0], b[3] - b[1])
    extent = (b[0] - PAD * w, b[1] - PAD * h, b[2] + PAD * w, b[3] + PAD * h)
    base = load_base(D)
    asp = (extent[3] - extent[1]) / (extent[2] - extent[0])
    cw, gap, m, ttl, bgap = (1.42, 0.05, 0.08, 0.2, 0.12)
    chh = cw * asp
    blk = ttl + nrow * chh + (nrow - 1) * gap
    W = 2 * m + 5 * cw + 4 * gap
    H = 2 * m + 2 * blk + bgap
    fig = plt.figure(figsize=(W, H))
    blocks = [('人数', '(a) Printers per prefecture', 'Printers'), ('强度', '(b) Network strength per prefecture', 'Sum of tie strengths')]
    for bi, (key, title, unit) in enumerate(blocks):
        top = H - m - bi * (blk + bgap)
        fig.text(m / W, (top - 0.02) / H, title, fontsize=8.2, va='top')
        br, cols, labs = classes([v for s in stats.values() for v in s[key].values], key)
        for (r, c), (v, g, l) in grid.items():
            y = top - ttl - (r + 1) * chh - r * gap
            ax = fig.add_axes([(m + c * (cw + gap)) / W, y / H, cw / W, chh / H])
            if v in stats:
                draw_map(ax, prefs_p, stats[v][key].to_dict(), br, cols, extent, base)
            else:
                ax.axis('off')
            ax.text(0.03, 0.97, 'L1' if l == 'L1' else f'{g} {l}', transform=ax.transAxes, ha='left', va='top', fontsize=6.2, fontweight='bold', color='#1a1a1a')
            for s_ in ax.spines.values():
                s_.set_edgecolor(G.COL[g])
                s_.set_linewidth(1.5)
        y0 = top - ttl - 2 * chh - gap
        lx = fig.add_axes([(m + 0.06) / W, (y0 + 0.04) / H, (cw - 0.1) / W, (chh - 0.08) / H])
        lx.axis('off')
        n = len(cols)
        for i, (cc, lb) in enumerate(zip(cols, labs)):
            yy = 1 - (i + 1) / (n + 2.2)
            lx.add_patch(plt.Rectangle((0.02, yy), 0.16, 0.8 / (n + 2.2), facecolor=cc, edgecolor='#666666', linewidth=0.3, transform=lx.transAxes))
            lx.text(0.24, yy + 0.4 / (n + 2.2), lb, fontsize=5.4, va='center', transform=lx.transAxes)
        lx.text(0.02, 1.0, unit, fontsize=5.8, fontweight='bold', va='bottom', transform=lx.transAxes)
        if bi == 0:
            lx.text(0.02, 0.0, f'Ming prefectures, {YEAR} (CHGIS V6)\nF = fill blank information\nR = replace information', fontsize=5.0, color='#444444', va='bottom', transform=lx.transAxes)
    stem = os.path.join(od, '附图_刊刻地')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')
if __name__ == '__main__':
    main()


# ===== 09f_fig7_results.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
import networkx as nx
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
DRAW_MIN = 0.05
STRONG = 0.5
N_BOOT = 500
SEED = 1
STEM = '图6_网络敏感性'
MAIN_VERS = ['L1', 'L2a_F', 'L2b_F', 'L2c_F', 'L3_F']
N_SURNAMES = 30
MK_BASE, MK_ALT, MK_S = ('D', 'o', 18)
MK_L1 = 's'
ALPHA_L2 = 0.45
LAB_BASE = 'Baseline reading: places as recorded'
LAB_ALT = 'Native-place-only reading: coincident printing places read as native places only'
FORKS = [('基准', 'baseline'), ('补地只作籍贯', 'native-place-only reading')]
GROUP_COL = dict(G.COL)
ALPHA = 0.78
L1_EDGE = dict(edgecolors='#333333', linewidths=0.35)

def is_surname_only(p):
    p = str(p)
    return len(p) <= 3 and p.endswith('氏')

def l1_people(D):
    f = os.path.join(D, '版本对照', '基准', '刻者强度_各版本.csv')
    if os.path.exists(f):
        S = pd.read_csv(f, encoding='utf-8-sig')
        if '仅姓节点' in S:
            S = S[S['仅姓节点'].astype(str) != '是']
        return set(S['刻者'].astype(str))
    E4 = importlib.import_module('04_build_edges')
    d = pd.read_csv(os.path.join(D, E4.VERSION_FILES['L1']), dtype=str, low_memory=False, usecols=['刊刻者'])
    ppl = set(d['刊刻者'].map(E4.person_name).dropna().astype(str))
    return {p for p in ppl if not is_surname_only(p)}

def load_edges(D, v, people, fork='基准'):
    f = os.path.join(D, '边表', fork, v, '边表.csv')
    if not os.path.exists(f):
        return None
    X = pd.read_csv(f, encoding='utf-8-sig', usecols=lambda c: c in ('人物A', '人物B', '综合强度', '可画'))
    X['人物A'], X['人物B'] = (X['人物A'].astype(str), X['人物B'].astype(str))
    return X[X['人物A'].isin(people) & X['人物B'].isin(people)]

def strength(X, order):
    s = pd.concat([X.groupby('人物A')['综合强度'].sum(), X.groupby('人物B')['综合强度'].sum()]).groupby(level=0).sum()
    return s.reindex(order).fillna(0.0).values

def keyset(X, thr):
    Y = X[X['综合强度'] >= thr]
    return {a + '|' + b if a < b else b + '|' + a for a, b in zip(Y['人物A'], Y['人物B'])}

def gini(x):
    x = np.sort(np.asarray(x, dtype=float))
    x = x[x > 0]
    if len(x) < 2:
        return np.nan
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))

def rank_biserial(d):
    d = d[d != 0]
    if len(d) == 0:
        return 0.0
    r = stats.rankdata(np.abs(d))
    return float((r[d > 0].sum() - r[d < 0].sum()) / r.sum())

def structure(X, n_people):
    Y = X[X['可画'].fillna('') == '是'] if '可画' in X else X[X['综合强度'] >= DRAW_MIN]
    g = nx.Graph()
    g.add_weighted_edges_from(zip(Y['人物A'], Y['人物B'], Y['综合强度']))
    out = {'强边数': int((X['综合强度'] >= STRONG).sum())}
    if g.number_of_nodes() == 0:
        return {**out, '最大连通块占比': 0.0, '平均聚类系数': np.nan, '模块度': np.nan}
    out['最大连通块占比'] = max((len(c) for c in nx.connected_components(g))) / n_people
    out['平均聚类系数'] = nx.average_clustering(g)
    comm = nx.community.louvain_communities(g, weight='weight', seed=SEED)
    out['模块度'] = nx.community.modularity(g, comm, weight='weight')
    return out

def bh(p):
    p = np.asarray(p, dtype=float)
    ok = ~np.isnan(p)
    q = np.full_like(p, np.nan)
    pv = p[ok]
    n = len(pv)
    if n:
        o = np.argsort(pv)
        r = pv[o] * n / np.arange(1, n + 1)
        r = np.minimum.accumulate(r[::-1])[::-1].clip(max=1)
        tmp = np.empty(n)
        tmp[o] = r
        q[ok] = tmp
    return q

def edge_vectors(X, X1, idx):

    def key(Y):
        a = Y['人物A'].map(idx).values
        b = Y['人物B'].map(idx).values
        lo, hi = (np.minimum(a, b), np.maximum(a, b))
        return pd.Series(Y['综合强度'].values, index=lo.astype(np.int64) * 100000 + hi).groupby(level=0).max()
    s, s1 = (key(X), key(X1))
    u = s.index.union(s1.index)
    w, w1 = (s.reindex(u).fillna(0).values, s1.reindex(u).fillna(0).values)
    return ((u.values // 100000).astype(int), (u.values % 100000).astype(int), w, w1)

def boot_counts(rng, n):
    return np.bincount(rng.integers(0, n, n), minlength=n).astype(float)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    people = sorted(l1_people(D))
    if not people:
        print('  [停止] 找不到 L1 刻者名单(先跑 04)')
        return
    n = len(people)
    idx = {p: i for i, p in enumerate(people)}
    pset = set(people)
    print(f'  L1 刻者(不含仅姓节点, 含强度为 0 者) {n} 人')
    X1 = load_edges(D, 'L1', pset)
    if X1 is None:
        print('  [停止] 没有基准 L1 边表')
        return
    S1 = strength(X1, people)
    L1_ = np.log1p(S1)
    rng = np.random.default_rng(SEED)
    B = np.array([boot_counts(rng, n) for _ in range(N_BOOT)])
    rows, E_base = ([], {})
    if not os.path.isdir(os.path.join(D, '边表', '补地只作籍贯')):
        print('  [提示] 没有 边表\\补地只作籍贯, 空心点(第二种读法)不画; 先运行 python 04_build_edges.py --fork 补地只作籍贯 --all')
    for fork, _ in FORKS:
        for v in G.ALL19:
            X = load_edges(D, v, pset, fork)
            if X is None:
                if fork == '基准':
                    print(f'  [跳过] {v}: 没有边表')
                continue
            if fork == '基准':
                E_base[v] = X
            s = strength(X, people)
            d = np.log1p(s) - L1_
            r = {'版本': v, '读法': fork, '人数': n, '有边者占比': float((s > 0).mean()), 'Δ均值': float(d.mean()), 'Δ中位数': float(np.median(d)), '变强人数': int((d > 1e-09).sum()), '变弱人数': int((d < -1e-09).sum())}
            bm = B @ d / n
            r['Δ均值_2.5%'], r['Δ均值_97.5%'] = np.percentile(bm, [2.5, 97.5])
            r['倍数e^Δ'] = float(np.exp(r['Δ均值']))
            if np.any(np.abs(d) > 1e-12):
                try:
                    r['Wilcoxon_p'] = float(stats.wilcoxon(s, S1, zero_method='zsplit').pvalue)
                except ValueError:
                    r['Wilcoxon_p'] = np.nan
            else:
                r['Wilcoxon_p'] = np.nan
            r['效应量r'] = rank_biserial(d)
            aff = (S1 > 0) | (s > 0)
            da = d[aff]
            r['受影响人数'] = int(aff.sum())
            if len(da):
                r['Δ_5%'], r['Δ_25%'], r['Δ中位数_受影响'], r['Δ_75%'], r['Δ_95%'] = np.percentile(da, [5, 25, 50, 75, 95])
                bmed = [np.median(da[rng.integers(0, len(da), len(da))]) for _ in range(300)]
                r['Δ中位数_2.5%'], r['Δ中位数_97.5%'] = np.percentile(bmed, [2.5, 97.5])
            con = np.where(S1 > 0)[0]
            if np.ptp(s[con]) > 0:
                r['Spearman_rho_L1有边者'] = stats.spearmanr(S1[con], s[con]).statistic
                bc = []
                for _ in range(300):
                    ix = con[rng.integers(0, len(con), len(con))]
                    bc.append(stats.spearmanr(S1[ix], s[ix]).statistic)
                r['rhoC_2.5%'], r['rhoC_97.5%'] = np.nanpercentile(bc, [2.5, 97.5])
            r['L1有边人数'] = len(con)
            rho = stats.spearmanr(S1, s).statistic if np.ptp(s) > 0 else np.nan
            boot = []
            for k in range(min(N_BOOT, 200)):
                ix = np.repeat(np.arange(n), B[k].astype(int))
                boot.append(stats.spearmanr(S1[ix], s[ix]).statistic)
            r['Spearman_rho'] = rho
            r['rho_2.5%'], r['rho_97.5%'] = np.nanpercentile(boot, [2.5, 97.5]) if v != 'L1' or fork != '基准' else (1, 1)
            a, b, w, w1 = edge_vectors(X, X1, idx)
            mn, mx = (np.minimum(w, w1), np.maximum(w, w1))
            r['加权Jaccard'] = float(mn.sum() / mx.sum()) if mx.sum() > 0 else np.nan
            ww = B[:, a] * B[:, b]
            jb = ww @ mn / np.where(ww @ mx > 0, ww @ mx, np.nan)
            r['WJ_2.5%'], r['WJ_97.5%'] = np.nanpercentile(jb, [2.5, 97.5])
            st, st1 = ((w >= STRONG).astype(float), (w1 >= STRONG).astype(float))
            r['强边数'], r['L1强边数'] = (int(st.sum()), int(st1.sum()))
            r['强边倍数'] = r['强边数'] / r['L1强边数'] if r['L1强边数'] else np.nan
            fb = ww @ st / np.where(ww @ st1 > 0, ww @ st1, np.nan)
            r['强边倍数_2.5%'], r['强边倍数_97.5%'] = np.nanpercentile(fb, [2.5, 97.5])
            rows.append(r)
            print(f"  {fork} {v}: 有边 {r['有边者占比']:.1%}, Δ均值 {r['Δ均值']:+.3f}(×{r['倍数e^Δ']:.2f}), WJ {r['加权Jaccard']:.2f}, 强边 {r['强边数']}(×{r['强边倍数']:.2f}), ρ全体={rho:.2f}, ρ L1有边者={r.get('Spearman_rho_L1有边者', np.nan):.2f}")
    T = pd.DataFrame(rows)
    m = ~((T['版本'] == 'L1') & (T['读法'] == '基准'))
    T.loc[m, 'BH校正p'] = bh(T.loc[m, 'Wilcoxon_p'].values)
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    T.round(4).to_csv(os.path.join(od, f'{STEM}_数据.csv'), index=False, encoding='utf-8-sig')
    Z = load_z(D)
    if len(Z):
        Z.to_csv(os.path.join(od, f'{STEM}_姓氏z_数据.csv'), index=False, encoding='utf-8-sig')
    draw_main(T, Z, os.path.join(od, STEM))
    draw_z_all(Z, os.path.join(od, '附图_姓氏z_全部'))
    draw_full(T, os.path.join(od, '附图_网络敏感性_全部版本'))
    draw_appendix(E_base, S1, people, n, os.path.join(od, '附图_网络结构'))

def vlab(v):
    for g, vs, labs in G.GROUPS:
        if v in vs:
            l = labs[vs.index(v)]
            return l if l == 'L1' else f'{g} {l}'
    return v

def style(ax, title):
    ax.set_title(title, fontsize=7.4, loc='left')
    ax.tick_params(axis='y', labelsize=6)
    ax.tick_params(axis='x', length=0, pad=1)
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis='y', color='#ececec', linewidth=0.5)
    ax.set_axisbelow(True)

def pts(ax, xs, T, col, lo, hi, ref=None):
    have2 = (T['读法'] == '补地只作籍贯').any()
    for fork, dx, hollow in (('基准', -0.17 if have2 else 0, False), ('补地只作籍贯', 0.17, True)):
        Tf = T[T['读法'] == fork].set_index('版本')
        for v, x in xs.items():
            if v not in Tf.index or pd.isna(Tf.at[v, col]):
                continue
            c = GROUP_COL[G.group_of(v)]
            if lo and pd.notna(Tf.at[v, lo]):
                ax.plot([x + dx] * 2, [Tf.at[v, lo], Tf.at[v, hi]], color=c, linewidth=0.9, solid_capstyle='butt')
            _pt(ax, x + dx, Tf.at[v, col], v, hollow=hollow, s=14, z=3)
    if ref is not None:
        ax.axhline(ref, color='#888888', linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)

def load_z(D):
    out = []
    for fork, _ in FORKS:
        f = os.path.join(D, '实验结果', '姓氏置换', fork, '置换汇总_按姓.csv')
        if not os.path.exists(f):
            print(f'  [提示] 没有 {f}' + ('' if fork == '基准' else '; (c) 的空心点要先运行 python 08_experiments.py --fork 补地只作籍贯 --versions L3_F'))
            continue
        A = pd.read_csv(f, encoding='utf-8-sig')
        A = A[A['方式'] == 'global'].copy()
        if 'z' not in A:
            continue
        A['读法'] = fork
        keep = [c for c in ('读法', '版本', '姓', '可置换人数', '置换次数', 'z', '单侧经验p', 'FDR_q', '实际/置换均值') if c in A]
        out.append(A[keep])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

def _pt(ax, x, y, v, hollow=False, s=None, z=4, alpha=None):
    c = GROUP_COL[G.group_of(v)]
    kw = dict(s=s or MK_S, zorder=z, alpha=alpha or ALPHA)
    if hollow:
        ax.scatter([x], [y], marker=MK_ALT, facecolors='white', edgecolors=c, linewidths=0.9, **kw)
    elif v == 'L1':
        ax.scatter([x], [y], marker=MK_L1, color=c, **L1_EDGE, **kw)
    else:
        ax.scatter([x], [y], marker=MK_BASE, color=c, linewidths=0, **kw)

def draw_main(T, Z, stem):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    S = importlib.import_module('09d_fig_surnames')
    fig = plt.figure(figsize=(7.4, 6.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1], height_ratios=[1, 1.05], hspace=0.42, wspace=0.34, left=0.085, right=0.945, top=0.855, bottom=0.1)
    TB = T[T['读法'] == '基准'].set_index('版本')
    TA = T[T['读法'] == '补地只作籍贯'].set_index('版本')
    vers = [v for v in MAIN_VERS if v in TB.index]
    short = {v: 'L1' if v == 'L1' else v.split('_')[0] for v in vers}
    ax = fig.add_subplot(gs[0, 0])
    DX = 0.07
    gaps = {}
    for i, v in enumerate(vers):
        c = GROUP_COL[G.group_of(v)]
        yb = TB.at[v, '强边倍数']
        ya = TA.at[v, '强边倍数'] if v in TA.index and v != 'L1' else np.nan
        pairs = [(yb, TB.at[v, '强边倍数_2.5%'], TB.at[v, '强边倍数_97.5%'], False, i - (DX if np.isfinite(ya) else 0))]
        if np.isfinite(ya):
            pairs.append((ya, TA.at[v, '强边倍数_2.5%'], TA.at[v, '强边倍数_97.5%'], True, i + DX))
            gaps[v] = yb - ya
        for y_, lo, hi, hollow, xx in pairs:
            ax.errorbar([xx], [y_], yerr=[[y_ - lo], [hi - y_]], fmt='none', ecolor=c, elinewidth=0.7, capsize=2.0, capthick=0.7, alpha=ALPHA, zorder=2)
            _pt(ax, xx, y_, v, hollow)
        if v != 'L1':
            close = np.isfinite(ya) and abs(yb - ya) < 0.25
            ax.text(i - DX - 0.09, yb + (0.07 if close else 0), f'×{yb:.2f}', fontsize=5.6, va='center', ha='right', color='#222222')
            if np.isfinite(ya):
                ax.text(i + DX + 0.09, ya - (0.07 if close else 0), f'×{ya:.2f}', fontsize=5.6, va='center', ha='left', color='#555555')
    for i in range(len(vers) - 1):
        ax.axvline(i + 0.5, color='#e0e0e0', linewidth=0.8, zorder=0)
    ax.axhline(1, color='#888888', linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)
    ax.set_xticks(range(len(vers)))
    ax.set_xticklabels([short[v] + (f'\nΔ {gaps[v]:.2f}' if v in gaps else '\n') for v in vers], fontsize=6.4, linespacing=1.5)
    for t, v in zip(ax.get_xticklabels(), vers):
        t.set_color(GROUP_COL[G.group_of(v)])
    ax.set_xlim(-0.6, len(vers) - 0.4)
    ax.set_ylim(0, max(1.2, TB.loc[vers, '强边倍数_97.5%'].max() * 1.08))
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'×{y:g}'))
    style(ax, '(a) Network expansion: strong ties (≥ 0.5) vs L1')
    ax.grid(axis='x', visible=False)
    ax.tick_params(axis='x', length=0, pad=2)
    ax.set_ylabel('Strong ties ÷ L1', fontsize=6.4)
    ax.text(0.01, 0.98, 'Δ under each level = baseline − native-place-only', transform=ax.transAxes, fontsize=5.0, color='#777777', ha='left', va='top')
    bx = fig.add_subplot(gs[1, 0])
    pos, posA = ({}, {})
    for v in vers:
        if pd.notna(TB.loc[v].get('Spearman_rho_L1有边者', np.nan)):
            pos[v] = (1 - TB.at[v, '加权Jaccard'], 1 - TB.at[v, 'Spearman_rho_L1有边者'])
        if v in TA.index and v != 'L1' and pd.notna(TA.loc[v].get('Spearman_rho_L1有边者', np.nan)):
            posA[v] = (1 - TA.at[v, '加权Jaccard'], 1 - TA.at[v, 'Spearman_rho_L1有边者'])
    for a_, b_ in [('L1', 'L2a_F'), ('L1', 'L2b_F'), ('L1', 'L2c_F'), ('L2a_F', 'L3_F'), ('L2b_F', 'L3_F'), ('L2c_F', 'L3_F')]:
        if a_ in pos and b_ in pos:
            bx.annotate('', xy=pos[b_], xytext=pos[a_], arrowprops=dict(arrowstyle='-|>', color='#c4c4c4', linewidth=0.6, mutation_scale=5, shrinkA=3, shrinkB=3), zorder=1)
    for v in vers:
        if v not in pos:
            continue
        c = GROUP_COL[G.group_of(v)]
        x0, y0 = pos[v]
        if v != 'L1':
            bx.errorbar([x0], [y0], xerr=[[TB.at[v, 'WJ_97.5%'] - TB.at[v, '加权Jaccard']], [TB.at[v, '加权Jaccard'] - TB.at[v, 'WJ_2.5%']]], yerr=[[TB.at[v, 'rhoC_97.5%'] - TB.at[v, 'Spearman_rho_L1有边者']], [TB.at[v, 'Spearman_rho_L1有边者'] - TB.at[v, 'rhoC_2.5%']]], fmt='none', ecolor=c, elinewidth=0.6, capsize=1.6, capthick=0.6, alpha=0.6, zorder=2)
        _pt(bx, x0, y0, v)
        if v in posA:
            bx.plot([x0, posA[v][0]], [y0, posA[v][1]], color=c, linewidth=0.6, linestyle=(0, (1.5, 1.5)), alpha=0.7, zorder=2)
            _pt(bx, posA[v][0], posA[v][1], v, hollow=True)
    style(bx, '(b) Who is tied to whom vs who matters')
    bx.grid(axis='x', color='#ececec', linewidth=0.5)
    bx.tick_params(axis='x', labelsize=6, length=2)
    bx.set_xlabel('Ties replaced vs L1: 1 − weighted Jaccard\n(0 = same ties as L1)', fontsize=6.0)
    bx.set_ylabel('Rank change vs L1: 1 − Spearman ρ\n(printers already tied in L1; 0 = same order)', fontsize=6.0)
    allp = list(pos.values()) + list(posA.values())
    bx.set_xlim(-0.02, max(0.5, max((p[0] for p in allp)) * 1.1))
    bx.set_ylim(-0.005, max(0.1, max((p[1] for p in allp)) * 1.35))
    bx.text(0.98, 0.97, 'L1 at the origin; arrows: L1 → L2a / L2b / L2c → L3', transform=bx.transAxes, fontsize=5.0, color='#777777', ha='right', va='top')
    cx = fig.add_subplot(gs[:, 1])
    style(cx, '(c) Same-surname clustering vs random')
    cx.grid(axis='y', visible=False)
    cx.grid(axis='x', color='#ececec', linewidth=0.5)
    if len(Z) and ((Z['读法'] == '基准') & (Z['版本'] == 'L3_F')).any():
        zb = {v: Z[(Z['读法'] == '基准') & (Z['版本'] == v)].set_index('姓') for v in vers}
        za = {v: Z[(Z['读法'] == '补地只作籍贯') & (Z['版本'] == v)].set_index('姓') for v in vers if v != 'L1'}
        z3 = zb['L3_F']
        top = z3.sort_values('可置换人数', ascending=False).head(N_SURNAMES).sort_values('z', ascending=True)
        names = list(top.index)
        cx.axvspan(-100, 1.96, color='#f2f2f2', zorder=0)
        cx.axvline(1.96, color='#777777', linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
        cx.axvline(0, color='#bbbbbb', linewidth=0.5, zorder=1)
        vals = []
        for j, k in enumerate(names):
            cx.axhline(j, color='#ececec', linewidth=0.4, zorder=0)
            for v in vers:
                big = v == 'L3_F'
                al = ALPHA if big or v == 'L1' else ALPHA_L2
                if k in zb[v].index and np.isfinite(zb[v].at[k, 'z']):
                    _pt(cx, zb[v].at[k, 'z'], j, v, s=MK_S if big else 9, z=5 if big else 3, alpha=al)
                    vals.append(zb[v].at[k, 'z'])
                if v in za and k in za[v].index and np.isfinite(za[v].at[k, 'z']):
                    _pt(cx, za[v].at[k, 'z'], j, v, hollow=True, s=MK_S if big else 9, z=4 if big else 2, alpha=al)
                    vals.append(za[v].at[k, 'z'])
        cx.set_yticks(range(len(names)))
        cx.set_yticklabels([f"{S.py_tone(k)} ({int(top.at[k, '可置换人数'])})" for k in names], fontsize=5.4)
        if '单侧经验p' in top:
            cx.text(1.005, 1.0, 'P (L3)', transform=cx.transAxes, fontsize=4.8, ha='left', va='bottom', color='#555555')
            for j, k in enumerate(names):
                pv = top.at[k, '单侧经验p']
                if pv == pv:
                    cx.text(1.005, j, f'{pv:.3f}', transform=cx.get_yaxis_transform(), fontsize=4.6, ha='left', va='center', color='#555555')
        cx.tick_params(axis='y', length=0, pad=1.5)
        cx.tick_params(axis='x', labelsize=6, length=2)
        v_ = np.array(vals)
        cx.set_xlim(min(-1.5, np.nanmin(v_) - 0.5), max(3, np.nanmax(v_) + 0.8))
        cx.set_ylim(-0.7, len(names) - 0.3)
        cx.set_xlabel(f'z = (observed − shuffled mean) ÷ SD, same-surname tie strength\ntop {N_SURNAMES} surnames by located printers in L3 F (n); P = one-sided permutation P (L3 F); all in appendix', fontsize=5.8)
        h2 = [Patch(facecolor='#f2f2f2', edgecolor='none', label='z < 1.96: not above random'), Line2D([], [], marker=MK_BASE, linestyle='', markersize=2.8, color='#666666', alpha=0.6, label='small = L1, L2a, L2b, L2c; large = L3')]
        cx.legend(handles=h2, loc='lower right', fontsize=5.2, frameon=True, framealpha=0.95, edgecolor='#dddddd', handletextpad=0.4, borderpad=0.5, labelspacing=0.4)
    else:
        cx.set_axis_off()
        cx.text(0.5, 0.5, 'no surname-shuffle result yet\n(python 08_experiments.py --versions all)', ha='center', va='center', fontsize=6, color='#777777', transform=cx.transAxes)
    hb = Line2D([], [], marker=MK_BASE, linestyle='', markersize=5.5, markerfacecolor='#555555', markeredgecolor='#555555', label=LAB_BASE + ' (L1: square)')
    ha = Line2D([], [], marker=MK_ALT, linestyle='', markersize=5.5, markerfacecolor='white', markeredgecolor='#555555', markeredgewidth=1.1, label=LAB_ALT)
    fig.legend(handles=[hb, ha], loc='upper center', ncol=2, fontsize=7.4, frameon=False, bbox_to_anchor=(0.5, 0.997), columnspacing=2.2, handletextpad=0.4)
    names_g = {'L1': 'L1  book records only', 'L2a': 'L2a  + reference work A', 'L2b': 'L2b  + reference work B', 'L2c': 'L2c  + reference work C', 'L3': 'L3  all three'}
    hc = [Line2D([], [], marker=MK_L1 if g == 'L1' else MK_BASE, linestyle='', markersize=5, color=GROUP_COL[g], alpha=ALPHA, markeredgecolor='#333333' if g == 'L1' else GROUP_COL[g], markeredgewidth=0.35 if g == 'L1' else 0, label=names_g[g]) for g in GROUP_COL]
    fig.legend(handles=hc, loc='upper center', ncol=5, fontsize=6.2, frameon=False, bbox_to_anchor=(0.5, 0.955), columnspacing=1.6, handletextpad=0.3)
    fig.text(0.5, 0.905, 'F versions (fill blank information), without CBDB; R and CBDB versions in the appendix.', ha='center', fontsize=5.6, color='#666666')
    n = int(T['人数'].iloc[0])
    fig.text(0.085, 0.012, f'(a)(b): the same {n:,} L1 printers in every version; whiskers = 95% intervals from resampling printers.  (c): z from 100 surname shuffles among located printers (08).', fontsize=5.2, color='#555555')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')

def draw_z_all(Z, stem):
    if not len(Z) or not ((Z['读法'] == '基准') & (Z['版本'] == 'L3_F')).any():
        return
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    S = importlib.import_module('09d_fig_surnames')
    vers = ['L1', 'L2a_F', 'L2b_F', 'L2c_F', 'L3_F']
    ZB = {v: Z[(Z['读法'] == '基准') & (Z['版本'] == v)].set_index('姓') for v in vers}
    ZA = {v: Z[(Z['读法'] == '补地只作籍贯') & (Z['版本'] == v)].set_index('姓') for v in vers if v != 'L1'}
    zb = ZB['L3_F'].dropna(subset=['z'])
    order = list(zb.sort_values('z', ascending=False).index)
    ncol = 3
    per = int(np.ceil(len(order) / ncol))
    allv = np.concatenate([d['z'].dropna().values for d in list(ZB.values()) + list(ZA.values()) if len(d)])
    lo, hi = (min(-2.5, np.nanmin(allv) - 0.5), max(3, np.nanmax(allv) + 0.8))
    c3 = GROUP_COL['L3']
    fig, axs = plt.subplots(1, ncol, figsize=(7.4, 0.115 * per + 1.0), sharex=True)
    for k, ax in enumerate(np.atleast_1d(axs)):
        names = order[k * per:(k + 1) * per]
        ax.axvspan(lo, 1.96, color='#f2f2f2', zorder=0)
        ax.axvline(1.96, color='#777777', linewidth=0.6, linestyle=(0, (3, 2)))
        ax.axvline(0, color='#bbbbbb', linewidth=0.4)
        for j, nm in enumerate(names):
            for v in vers:
                big = v == 'L3_F'
                al = ALPHA if big or v == 'L1' else ALPHA_L2
                if nm in ZB[v].index and np.isfinite(ZB[v].at[nm, 'z']):
                    _pt(ax, ZB[v].at[nm, 'z'], j, v, s=9 if big else 4, z=5 if big else 3, alpha=al)
                if v in ZA and nm in ZA[v].index and np.isfinite(ZA[v].at[nm, 'z']):
                    _pt(ax, ZA[v].at[nm, 'z'], j, v, hollow=True, s=9 if big else 4, z=4 if big else 2, alpha=al)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels([f"{S.py_tone(nm)} ({int(zb.at[nm, '可置换人数'])})" for nm in names], fontsize=4.6)
        ax.set_ylim(per - 0.4, -0.6)
        ax.set_xlim(lo, hi)
        ax.tick_params(axis='y', length=0, pad=1)
        ax.tick_params(axis='x', labelsize=5.5, length=2)
        ax.spines[['top', 'right']].set_visible(False)
        ax.grid(axis='x', color='#ececec', linewidth=0.4)
        ax.set_axisbelow(True)
    h = [Line2D([], [], marker=MK_BASE, linestyle='', markersize=3.4, color='#666666', label='Baseline'), Line2D([], [], marker=MK_ALT, linestyle='', markersize=3.4, markerfacecolor='white', markeredgecolor='#666666', label='Native-place-only reading'), Line2D([], [], marker=MK_L1, linestyle='', markersize=2.6, color=GROUP_COL['L1'], markeredgecolor='#333333', markeredgewidth=0.35, label='L1')] + [Line2D([], [], marker=MK_BASE, linestyle='', markersize=2.6, color=GROUP_COL[g_], label=g_) for g_ in ('L2a', 'L2b', 'L2c')] + [Line2D([], [], marker=MK_BASE, linestyle='', markersize=3.6, color=c3, label='L3 (larger)'), Patch(facecolor='#f2f2f2', edgecolor='none', label='z < 1.96')]
    fig.legend(handles=h, loc='upper center', ncol=8, fontsize=5.2, frameon=False, bbox_to_anchor=(0.5, 0.995))
    fig.text(0.5, 0.005, f'All {len(order)} surnames tested in L3 F (≥ 3 located printers; number in brackets), ordered by baseline z. z = (observed − shuffled mean) ÷ SD of same-surname tie strength, 100 shuffles.', ha='center', fontsize=5.2, color='#555555')
    fig.subplots_adjust(left=0.08, right=0.99, top=1 - 0.35 / (0.115 * per + 1.0), bottom=0.45 / (0.115 * per + 1.0), wspace=0.45)
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')

def draw_full(T, stem):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(7.4, 7.0))
    gs = fig.add_gridspec(3, 2, height_ratios=[1.1, 1, 1.2], hspace=0.62, wspace=0.22, left=0.075, right=0.985, top=0.965, bottom=0.07)
    have2 = (T['读法'] == '补地只作籍贯').any()
    off = {'基准': -0.18 if have2 else 0.0, '补地只作籍贯': 0.18}
    ax = fig.add_subplot(gs[0, :])
    xs = G.version_axis(ax, y_label_offset=-0.3, fs=5.6)
    for fork in ('基准', '补地只作籍贯'):
        Tf = T[T['读法'] == fork].set_index('版本')
        for v, x in xs.items():
            if v not in Tf.index or pd.isna(Tf.loc[v].get('Δ_25%', np.nan)) or (v == 'L1' and fork == '基准'):
                continue
            r, c, xx = (Tf.loc[v], GROUP_COL[G.group_of(v)], x + off[fork])
            hollow = fork != '基准'
            bw = 0.3
            ax.plot([xx, xx], [r['Δ_5%'], r['Δ_25%']], color=c, linewidth=0.6)
            ax.plot([xx, xx], [r['Δ_75%'], r['Δ_95%']], color=c, linewidth=0.6)
            ax.add_patch(plt.Rectangle((xx - bw / 2, r['Δ_25%']), bw, r['Δ_75%'] - r['Δ_25%'], linewidth=0.7, facecolor='white' if hollow else c, edgecolor=c, alpha=1 if hollow else 0.55))
            ax.plot([xx - bw / 2, xx + bw / 2], [r['Δ中位数_受影响']] * 2, color='#111111' if not hollow else c, linewidth=1.0)
            ax.plot([xx, xx], [r['Δ中位数_2.5%'], r['Δ中位数_97.5%']], color='#111111' if not hollow else c, linewidth=1.8, solid_capstyle='butt', zorder=4)
    ax.axhline(0, color='#888888', linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)
    style(ax, '(a) Node importance: Δ log(1 + printer strength) relative to L1')
    ax.set_ylabel('Δ log(1+S)', fontsize=6.4)
    ax.set_xlim(min(xs.values()) - 0.7, max(xs.values()) + 0.7)
    ax.set_ylim(min(-0.1, T['Δ_5%'].min() - 0.05), T['Δ_95%'].max() * 1.35)
    ax.text(0.005, 0.97, 'Box = 25–75%, whiskers = 5–95% of printers with ≥ 1 tie in L1 or the version; bar = median with 95% CI. Paired Wilcoxon p (BH-adjusted) in the data table.', transform=ax.transAxes, fontsize=5.0, color='#666666', va='top')
    bx = fig.add_subplot(gs[1, 0])
    xs = G.version_axis(bx, y_label_offset=-0.33, fs=4.8)
    pts(bx, xs, T, '加权Jaccard', 'WJ_2.5%', 'WJ_97.5%', ref=1)
    style(bx, '(b) Tie identity: weighted Jaccard similarity to L1')
    bx.set_ylim(0, 1.05)
    bx.text(0.99, 0.02, '1 = identical to L1', transform=bx.transAxes, fontsize=5.0, color='#666666', ha='right', va='bottom')
    cx = fig.add_subplot(gs[1, 1])
    xs = G.version_axis(cx, y_label_offset=-0.33, fs=4.8)
    pts(cx, xs, T, '强边倍数', '强边倍数_2.5%', '强边倍数_97.5%', ref=1)
    style(cx, '(c) Network expansion: strong ties (≥ 0.5) / L1')
    cx.set_ylim(0, max(1.2, T['强边倍数_97.5%'].max() * 1.12))
    cx.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'×{y:g}'))
    dx_ = fig.add_subplot(gs[2, 0])
    for fork in ('基准', '补地只作籍贯'):
        hollow = fork != '基准'
        for _, r in T[T['读法'] == fork].iterrows():
            if pd.isna(r.get('Spearman_rho_L1有边者', np.nan)):
                continue
            c = GROUP_COL[G.group_of(r['版本'])]
            x0, y0 = (r['加权Jaccard'], r['Spearman_rho_L1有边者'])
            dx_.plot([r['WJ_2.5%'], r['WJ_97.5%']], [y0, y0], color=c, linewidth=0.5, alpha=0.7)
            dx_.plot([x0, x0], [r['rhoC_2.5%'], r['rhoC_97.5%']], color=c, linewidth=0.5, alpha=0.7)
            _pt(dx_, x0, y0, r['版本'], hollow=hollow, s=14, z=3)
            if not hollow and r['版本'] in ('L3_F', 'L2b_F', 'L2a_F', 'L1_CBDB_F'):
                dx_.annotate(vlab(r['版本']), (x0, y0), xytext=(-5, 6), textcoords='offset points', fontsize=5.0, color='#333333', ha='right', bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none', alpha=0.8), zorder=6)
    style(dx_, '(d) Rank stability vs tie similarity')
    dx_.grid(axis='x', color='#ececec', linewidth=0.5)
    dx_.tick_params(axis='x', labelsize=6, length=2)
    dx_.set_xlabel('Weighted Jaccard similarity to L1 (tie identity)', fontsize=6.0)
    dx_.set_ylabel('Spearman ρ with L1\n(printers with ties in L1)', fontsize=6.0)
    lo = np.nanmin(T.get('rhoC_2.5%', pd.Series([0.5])))
    dx_.set_xlim(0, 1.03)
    dx_.set_ylim(max(0, min(0.7, lo - 0.03)), 1.01)
    dx_.text(0.02, 0.04, 'Who matters stays similar;\nwho is tied to whom changes.', transform=dx_.transAxes, fontsize=5.4, color='#444444', va='bottom')
    sub = gs[2, 1].subgridspec(2, 1, height_ratios=[0.8, 1.2], hspace=0.35)
    ex = fig.add_subplot(sub[0])
    q = T[T['版本'] == 'L3_F'].set_index('读法')
    items = [(f, lab) for f, lab in (('基准', 'Baseline reading'), ('补地只作籍贯', 'Native-place-only reading')) if f in q.index]
    for i, (f, lab) in enumerate(items):
        v, lo_, hi_ = (q.at[f, '强边倍数'], q.at[f, '强边倍数_2.5%'], q.at[f, '强边倍数_97.5%'])
        c = GROUP_COL['L3']
        ex.barh(i, v, 0.42, color=c if f == '基准' else 'white', edgecolor=c, linewidth=0.8)
        ex.plot([lo_, hi_], [i, i], color='#888888' if f == '基准' else c, linewidth=0.8)
        ex.text(max(v, hi_) + 0.08, i, f'×{v:.2f}', va='center', fontsize=6.4, fontweight='bold')
    for i, (_, l) in enumerate(items):
        ex.text(0.03, i - 0.36, l.replace('\n', ' '), fontsize=5.3, va='bottom', color='#333333')
    ex.set_yticks([])
    ex.set_ylim(len(items) - 0.5, -0.85)
    ex.axvline(1, color='#888888', linewidth=0.6, linestyle=(0, (3, 2)))
    ex.set_xlim(0, max(1.2, q['强边倍数_97.5%'].max() * 1.3))
    ex.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda y, _: f'×{y:g}'))
    ex.tick_params(axis='x', labelsize=5.6, length=2)
    ex.tick_params(axis='y', length=0)
    ex.spines[['top', 'right']].set_visible(False)
    t = '(e) L3 F strong-tie expansion, two readings'
    if len(items) == 2:
        t += f"  (Δ = {q.at['基准', '强边倍数'] - q.at['补地只作籍贯', '强边倍数']:.2f})"
    ex.set_title(t, fontsize=7.0, loc='left')
    lx = fig.add_subplot(sub[1])
    lx.axis('off')
    h = [Line2D([], [], marker=MK_L1 if g == 'L1' else MK_BASE, linestyle='', markersize=4.2, markerfacecolor=GROUP_COL[g], markeredgecolor='#333333' if g == 'L1' else GROUP_COL[g], markeredgewidth=0.35 if g == 'L1' else 0, label=g) for g in GROUP_COL]
    h += [Line2D([], [], marker=MK_BASE, linestyle='', markersize=4.2, markerfacecolor='#555555', markeredgecolor='#555555', label='Baseline (L1: square)'), Line2D([], [], marker=MK_ALT, linestyle='', markersize=4.2, markerfacecolor='white', markeredgecolor='#555555', label='Native-place-only reading')]
    lx.legend(handles=h, loc='upper left', fontsize=5.4, frameon=False, ncol=3, handletextpad=0.2, columnspacing=0.8, labelspacing=0.4, bbox_to_anchor=(-0.02, 1.05))
    n = int(T['人数'].iloc[0])
    lx.text(0.0, 0.4, f'Same {n:,} L1 printers in every version (strength 0 included); reference = L1, baseline.\nIntervals: 95%, resampling printers (ties weighted by both ends).\nF = fill blank information;  R = replace information.', fontsize=5.0, va='top', color='#444444', transform=lx.transAxes, linespacing=1.35)
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')

def draw_appendix(E, S1, people, n, stem):
    rows = []
    for v in G.ALL19:
        if v not in E:
            continue
        r = {'版本': v, **structure(E[v], n), '强度基尼': gini(strength(E[v], people))}
        rows.append(r)
    T = pd.DataFrame(rows).set_index('版本')
    T.round(4).to_csv(stem + '_数据.csv', encoding='utf-8-sig')
    fig = plt.figure(figsize=(7.4, 4.4))
    gs = fig.add_gridspec(2, 2, hspace=0.75, wspace=0.2, left=0.07, right=0.99, top=0.94, bottom=0.17)
    spec = [('最大连通块占比', '(a) Largest component, share of L1 printers', None), ('平均聚类系数', '(b) Average clustering', (0, 1)), ('模块度', '(c) Modularity (Louvain)', (0, 1)), ('强度基尼', '(d) Gini of printer strength (printers with ≥ 1 tie)', (0, 1))]
    for (col, title, yl), cell in zip(spec, [gs[0, 0], gs[0, 1], gs[1, 0], gs[1, 1]]):
        a = fig.add_subplot(cell)
        xs = G.version_axis(a, y_label_offset=-0.33, fs=4.8)
        for v, x in xs.items():
            if v in T.index and pd.notna(T.at[v, col]):
                c = GROUP_COL[G.group_of(v)]
                a.scatter([x], [T.at[v, col]], s=15, color=c, edgecolors='white', linewidths=0.4, zorder=3)
        if 'L1' in T.index:
            a.axhline(T.at['L1', col], color='#bbbbbb', linewidth=0.6, linestyle=(0, (3, 2)), zorder=0)
        style(a, title)
        lo = 0 if yl is None else yl[0]
        a.set_ylim(lo, yl[1] if yl else max(a.get_ylim()[1], 0.001))
    fig.text(0.07, 0.015, 'Network of L1 printers (ties ≥ 0.05, weighted), baseline reading. Dashed line = L1. F = fill blank information;  R = replace information.', fontsize=5.4, color='#555555')
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')
if __name__ == '__main__':
    main()


# ===== 09g_appendix.py =====
import os
import sys
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
STRONG = 0.5
SETS = [('L1', 'L1'), ('L2a_F', 'L2a'), ('L2b_F', 'L2b'), ('L2c_F', 'L2c')]
FU_EN = {'应天府': 'Yingtian', '苏州府': 'Suzhou', '徽州府': 'Huizhou', '建宁府': 'Jianning', '杭州府': 'Hangzhou', '常州府': 'Changzhou', '湖州府': 'Huzhou', '松江府': 'Songjiang', '嘉兴府': 'Jiaxing', '绍兴府': 'Shaoxing', '宁国府': 'Ningguo', '扬州府': 'Yangzhou', '镇江府': 'Zhenjiang', '福州府': 'Fuzhou', '吉安府': "Ji'an", '南昌府': 'Nanchang', '开封府': 'Kaifeng', '顺天府': 'Shuntian', '济南府': 'Jinan', '广州府': 'Guangzhou', '成都府': 'Chengdu', '泉州府': 'Quanzhou', '兴化府': 'Xinghua', '宁波府': 'Ningbo', '池州府': 'Chizhou'}

def save(fig, od, name):
    stem = os.path.join(od, name)
    fig.savefig(stem + '.png', dpi=600)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png / .pdf')

def strong_keys(D, fork, v, people):
    f = os.path.join(D, '边表', fork, v, '边表.csv')
    if not os.path.exists(f):
        return None
    X = pd.read_csv(f, encoding='utf-8-sig', usecols=['人物A', '人物B', '综合强度'])
    X = X[X['综合强度'] >= STRONG]
    a, b = (X['人物A'].astype(str), X['人物B'].astype(str))
    m = a.isin(people) & b.isin(people)
    return {x + '|' + y if x < y else y + '|' + x for x, y in zip(a[m], b[m])}

def fig_sources(D, od):
    people = set(pd.read_csv(os.path.join(D, '版本对照', '基准', '刻者强度_各版本.csv'), encoding='utf-8-sig', usecols=['刻者'])['刻者'].astype(str))
    L3 = strong_keys(D, '基准', 'L3_F', people)
    L3n = strong_keys(D, '补地只作籍贯', 'L3_F', people) or set()
    if L3 is None:
        print('  [跳过] 边的来源组合: 没有 L3_F 边表')
        return
    S = {lab: strong_keys(D, '基准', v, people) or set() for v, lab in SETS}
    rows = []
    for k in L3:
        combo = tuple((lab for _, lab in SETS if k in S[lab]))
        rows.append({'combo': ' + '.join(combo) if combo else 'only in L3 (merged)', 'kept': k in L3n})
    T = pd.DataFrame(rows)
    G = T.groupby('combo').agg(n=('kept', 'size'), kept=('kept', 'sum')).sort_values('n', ascending=False)
    if len(G) > 10:
        other = G.iloc[10:].sum()
        G = pd.concat([G.iloc[:10], pd.DataFrame([other], index=['other combinations'])])
    G.to_csv(os.path.join(od, '附图_边的来源组合_数据.csv'), encoding='utf-8-sig')
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(G) + 1.2))
    y = np.arange(len(G))[::-1]
    ax.barh(y, G['kept'], color='#5a5a5a', height=0.6, label='Still strong when added places are native place only')
    ax.barh(y, G['n'] - G['kept'], left=G['kept'], color=P.OI['vermillion'], hatch='////', edgecolor='white', height=0.6, label='Strong only through a coincident printing place')
    for yy, n in zip(y, G['n']):
        ax.text(n, yy, f'  {int(n):,}', va='center', fontsize=6.6)
    ax.set_yticks(y)
    ax.set_yticklabels([f'strong also in: {c}' if not c.startswith(('only', 'other')) else c for c in G.index], fontsize=6.8)
    ax.spines[['top', 'right', 'left']].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', labelsize=6.6)
    ax.set_xlabel('Strong ties in L3 (strength ≥ 0.5, between L1 printers)', fontsize=7)
    ax.legend(fontsize=6.4, frameon=False, loc='lower right')
    fig.tight_layout()
    save(fig, od, '附图_边的来源组合')

def fig_rank_scatter(D, od):
    S = pd.read_csv(os.path.join(D, '版本对照', '基准', '刻者强度_各版本.csv'), encoding='utf-8-sig')
    S = S[S['仅姓节点'].astype(str) != '是']
    S = S[(S['L1_强度之和'] > 0) | (S['L3_F_强度之和'] > 0)].copy()
    n = len(S)
    S['r1'] = S['L1_强度之和'].where(S['L1_强度之和'] > 0).rank(ascending=False, method='first').fillna(n)
    S['r3'] = S['L3_F_强度之和'].where(S['L3_F_强度之和'] > 0).rank(ascending=False, method='first').fillna(n)
    S['d'] = np.log(S['r1']) - np.log(S['r3'])
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    sz = 4 + 60 * np.sqrt(S['L3_F_强度之和'] / max(S['L3_F_强度之和'].max(), 1e-09))
    ax.scatter(S['r1'], S['r3'], s=sz, color=P.GRID_FRAME['L3'], alpha=0.35, linewidths=0)
    ax.plot([1, n], [1, n], color='#999999', linewidth=0.7, linestyle=(0, (3, 2)))
    for _, r in pd.concat([S.nlargest(6, 'd'), S.nsmallest(6, 'd')]).iterrows():
        ax.annotate(r['刻者'], (r['r1'], r['r3']), xytext=(3, 2), textcoords='offset points', fontsize=5.6, color=P.OI['blue'] if r['d'] > 0 else P.OI['vermillion'])
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlim(n * 1.3, 0.8)
    ax.set_ylim(n * 1.3, 0.8)
    ax.set_xlabel('Rank in L1 (no tie = last)', fontsize=7)
    ax.set_ylabel('Rank in L3, baseline reading', fontsize=7)
    ax.tick_params(labelsize=6.4)
    ax.text(0.03, 0.97, 'above diagonal: rises in L3', transform=ax.transAxes, fontsize=6, color=P.OI['blue'], va='top')
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    save(fig, od, '附图_全体刻者名次散点')

def fig_region_heat(D, od):
    F = pd.read_csv(os.path.join(D, '版本对照', '基准', '府级构成.csv'), encoding='utf-8-sig')
    F = F[(F['范围'] == 'L1范围') & ~F['府'].isin(['无坐标', '未归府'])]
    W = F.groupby(['府', '版本'])['强度占比'].sum().unstack()
    vers = [v for v in ['L1', 'L1_CBDB_F', 'L1_CBDB_R'] + [x for g in P.GRID_L2 for x in g] + ['L3_F', 'L3_R', 'L3_F_CBDB', 'L3_R_CBDB'] if v in W.columns]
    top = W.max(axis=1).sort_values(ascending=False).head(12).index
    M = W.loc[top, vers].fillna(0).values * 100
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    im = ax.imshow(M, aspect='auto', cmap='Blues')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=4.8, color='white' if M[i, j] > M.max() * 0.55 else '#333333')
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([FU_EN.get(f, f) for f in top], fontsize=6.6)
    ax.set_xticks(range(len(vers)))
    ax.set_xticklabels([v.replace('_CBDB', '+C').replace('_', ' ') for v in vers], fontsize=5.4, rotation=60, ha='right')
    for t, v in zip(ax.get_xticklabels(), vers):
        g = 'L1' if v.startswith('L1') else v[:3] if v.startswith('L2') else 'L3'
        t.set_color(P.GRID_FRAME.get(g, '#333333'))
    ax.tick_params(length=0)
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01)
    cb.ax.tick_params(labelsize=6)
    cb.set_label('Share of tie strength (%)', fontsize=6.6)
    fig.tight_layout()
    save(fig, od, '附图_地域构成热图')

def fig_region_mosaic(D, od):
    F = pd.read_csv(os.path.join(D, '版本对照', '基准', '府级构成.csv'), encoding='utf-8-sig')
    F = F[(F['范围'] == 'L1范围') & (F['府'] != '无坐标')]
    vers = [('L1', 'L1'), ('L2a_F', 'L2a'), ('L2b_F', 'L2b'), ('L2c_F', 'L2c'), ('L3_F', 'L3')]
    A = F.groupby(['版本', '府'])['强度之和'].sum()
    fus = ['应天府', '苏州府', '徽州府', '建宁府', '杭州府', '常州府', '湖州府', '松江府']
    cols = [P.OI['vermillion'], P.OI['blue'], P.OI['green'], P.OI['purple'], P.OI['orange'], P.OI['skyblue'], '#8c6d46', '#999999']
    tot = {v: A.loc[v].sum() for v, _ in vers if v in A.index.get_level_values(0)}
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    x = 0
    scale = 1 / max(tot.values())
    for v, lab in vers:
        if v not in tot:
            continue
        w = tot[v] * scale * 3.0
        bottom = 0
        for f, c in zip(fus + ['其他'], cols + ['#dddddd']):
            share = (A.loc[v].get(f, 0) if f != '其他' else tot[v] - sum((A.loc[v].get(g, 0) for g in fus))) / tot[v]
            ax.bar(x + w / 2, share * 100, w, bottom=bottom, color=c, edgecolor='white', linewidth=0.5)
            bottom += share * 100
        ax.text(x + w / 2, 101.5, f'{lab}\n{tot[v]:,.0f}', ha='center', va='bottom', fontsize=6.4)
        x += w + 0.15
    ax.set_xlim(-0.1, x)
    ax.set_ylim(0, 112)
    ax.set_xticks([])
    ax.set_ylabel('Share of tie strength (%)', fontsize=7)
    ax.tick_params(labelsize=6.4)
    ax.spines[['top', 'right', 'bottom']].set_visible(False)
    hs = [Patch(color=c, label=FU_EN.get(f, f)) for f, c in zip(fus, cols)] + [Patch(color='#dddddd', label='Other')]
    ax.legend(handles=hs, fontsize=6, frameon=False, loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.text(0, -6, 'Bar width = total tie strength of the version (number above); segment area = absolute strength', fontsize=6, color='#555555')
    fig.tight_layout()
    save(fig, od, '附图_地域构成马赛克')

def fig_overlap(D, od):
    vers = [v for g, vs, _ in G.GROUPS for v in vs]
    labs = [lab if g == 'L1' and lab == 'L1' else g + ' ' + lab for g, vs, labs_ in G.GROUPS for v, lab in zip(vs, labs_)]
    Ms = []
    for name, ttl in (('全部', '(a) All stored ties'), ('可画', '(b) Drawn ties (strength ≥ 0.05)')):
        f = os.path.join(D, '版本对照', '基准', f'边集重合_{name}.csv')
        if os.path.exists(f):
            X = pd.read_csv(f, encoding='utf-8-sig', index_col=0)
            vv = [v for v in vers if v in X.index]
            Ms.append((X.loc[vv, vv].values * 100, vv, ttl))
    if not Ms:
        print('  [提示] 没有 06 的 边集重合_*.csv, 跳过 附图_关系重合')
        return
    lab_of = dict(zip(vers, labs))
    fig, axs = plt.subplots(1, len(Ms), figsize=(7.4, 3.9))
    axs = np.atleast_1d(axs)
    for ax, (M, vv, ttl) in zip(axs, Ms):
        im = ax.imshow(M, cmap='Blues', vmin=0, vmax=100)
        for i in range(len(vv)):
            for j in range(len(vv)):
                if i != j:
                    ax.text(j, i, f'{M[i, j]:.0f}', ha='center', va='center', fontsize=3.0, color='white' if M[i, j] > 60 else '#333333')
        ax.set_xticks(range(len(vv)))
        ax.set_yticks(range(len(vv)))
        ax.set_xticklabels([lab_of[v] for v in vv], fontsize=4.2, rotation=90)
        ax.set_yticklabels([lab_of[v] for v in vv], fontsize=4.2)
        for t, v in zip(ax.get_xticklabels(), vv):
            t.set_color(G.COL[G.group_of(v)])
        for t, v in zip(ax.get_yticklabels(), vv):
            t.set_color(G.COL[G.group_of(v)])
        ax.tick_params(length=0, pad=1)
        ax.set_title(ttl, fontsize=6.6, loc='left')
    fig.subplots_adjust(left=0.1, right=0.89, top=0.93, bottom=0.2, wspace=0.45)
    cb = fig.colorbar(im, cax=fig.add_axes([0.925, 0.3, 0.012, 0.55]))
    cb.ax.tick_params(labelsize=5.5)
    cb.set_label('Tie overlap between versions, Jaccard (%)', fontsize=6)
    fig.text(0.01, 0.01, 'Ties among L1 printers only; baseline reading. 100 = identical sets of ties.', fontsize=5.2, color='#555555')
    save(fig, od, '附图_关系重合')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    for f in (fig_sources, fig_region_heat, fig_region_mosaic, fig_overlap):
        try:
            f(D, od)
        except Exception as e:
            print(f'  [出错, 跳过] {f.__name__}: {e}')
if __name__ == '__main__':
    main()


# ===== 09j_table1.py =====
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
E = importlib.import_module('04_build_edges')
import new_layers as NL
G = importlib.import_module('09_common')
F4 = importlib.import_module('09b_fig4_info')
FLD = [('刊刻者', 'Printer'), ('刊刻地', 'Printing place'), ('刊刻者籍贯', 'Native place'), ('书坊堂号', 'Shop name')]
OTHER = {'坊主字': 'courtesy name', '坊主号': 'sobriquet', '身份类型': 'status', '功名': 'degree', '官职': 'office', '书坊所在地': 'shop location'}
COMBOS = ['A+B', 'A+C', 'B+C', 'A+B+C']

def read(D, v):
    fn = os.path.join(D, E.VERSION_FILES[v])
    return pd.read_csv(fn, dtype=str, low_memory=False).set_index('ID') if os.path.exists(fn) else None

def src_cols(d):
    return [c for c in d.columns if c.endswith('_来源') or c.endswith('_L3来源')]

def by_tool(d, f):
    return F4.src_series(d, f).str.contains('L2')

def located(d):
    ok = pd.Series(False, index=d.index)
    for f in ('刊刻地', '刊刻者籍贯'):
        for pre in (f + '_含CBDB', f):
            if pre + '_有坐标' in d.columns:
                st = d[pre + '_配准_状态'] if pre + '_配准_状态' in d.columns else pd.Series('已定', index=d.index)
                ok |= d[pre + '_有坐标'].eq('True') & st.eq('已定')
                break
    return ok

def printers(d, mask=None):
    s = d['刊刻者'] if mask is None else d.loc[mask, '刊刻者']
    return s.dropna().map(E.norm).loc[lambda x: x != ''].nunique()

def same_place_both(d, mask_k, mask_j):
    m = mask_k & mask_j
    if not m.any():
        return 0
    f = lambda c: pd.to_numeric(d.loc[m, c], errors='coerce')
    try:
        lo1, la1, lo2, la2 = (f('刊刻地_配准_经度'), f('刊刻地_配准_纬度'), f('刊刻者籍贯_配准_经度'), f('刊刻者籍贯_配准_纬度'))
    except KeyError:
        return 0
    km = np.hypot((lo1 - lo2) * 111 * np.cos(np.radians(la1)), (la1 - la2) * 111)
    return int((km < 1).sum())

def touched(*ds):
    t = None
    for x in ds:
        if x is None:
            continue
        m = pd.Series(False, index=x.index)
        for c in src_cols(x):
            m |= x[c].fillna('').str.contains('L2')
        t = m if t is None else t | m.reindex(t.index).fillna(False)
    return t

def pct(m):
    return f'{int(m.sum()):,} ({m.mean():.1%})'

def priority(D):
    L3 = read(D, 'L3_F')
    ds = {g: read(D, f'{g}_F') for g in F4.SRC3}
    cnt = {}
    for f in ('刊刻地', '刊刻者籍贯', '书坊堂号'):
        got = pd.DataFrame({g: by_tool(ds[g], f).reindex(L3.index).fillna(False) for g in ds if ds[g] is not None})
        m = got.sum(axis=1) >= 2
        for k_, n_ in L3.loc[m, f + '_L3来源'].fillna('?').value_counts().items():
            cnt[k_] = cnt.get(k_, 0) + int(n_)
    name = {'L2a': 'A', 'L2b': 'B', 'L2c': 'C'}
    return ', '.join((f'{name.get(k, k)} {v:,}' for k, v in sorted(cnt.items(), key=lambda x: -x[1])))

def _val(T, v, f, col):
    S = T[(T['版本'] == v) & (T['信息项'] == dict(F4.FIELDS)[f])]
    return int(S[col].iloc[0]) if len(S) and col in S and pd.notna(S[col].iloc[0]) else 0
T1_ROWS = [('L1', 'L1', None), ('L2a (L1 + work A)', 'L2a_F', None), ('L2b (L1 + work B)', 'L2b_F', None), ('L2c (L1 + work C)', 'L2c_F', None), ('L3 (L1 + A + B + C)', 'L3_F', None), ('L1 + CBDB', 'L1_CBDB_F', 'cbdb')]
PLACES = [('刊刻地', 'Printing place'), ('刊刻者籍贯', 'Native place')]

def _geo(d, f, cbdb=False):
    pre = f + '_含CBDB' if cbdb and f == '刊刻者籍贯' and (f + '_含CBDB' in d.columns) else f
    rec = d[pre].notna() if pre in d.columns else pd.Series(False, index=d.index)
    st = d[pre + '_配准_状态'].fillna('') if pre + '_配准_状态' in d.columns else pd.Series('', index=d.index)
    return (rec, st)

def build_t1(D):
    rows, stat = ([], {})
    n_all = None
    for lab, v, kind in T1_ROWS:
        d = read(D, v)
        if d is None:
            continue
        n_all = len(d)
        r = {'Layer': lab}
        for f, en in PLACES:
            rec, st = _geo(d, f, kind == 'cbdb')
            geo = st.eq('已定')
            r[en, 'Recorded'] = f'{int(rec.sum()):,}'
            r[en, 'Geocoded'] = f'{int(geo.sum()):,}'
            r[en, 'Success rate'] = f'{geo.sum() / max(rec.sum(), 1):.1%}'
            r[en, 'Corpus coverage'] = f'{geo.mean():.1%}'
            stat[lab, en] = {k: int(st.eq(k).sum()) for k in ('已定_省治粗粒度', '未匹配', '非地名')}
        loc = located(d) if kind != 'cbdb' else located(d)
        r['Printers', 'Named'] = f'{printers(d):,}'
        r['Printers', 'Located'] = f'{printers(d, loc):,}'
        rows.append(r)
    cols = ['Layer'] + [(en, k) for _, en in PLACES for k in ('Recorded', 'Geocoded', 'Success rate', 'Corpus coverage')] + [('Printers', 'Named'), ('Printers', 'Located')]
    A = pd.DataFrame(rows).reindex(columns=cols)
    L1, L3 = (read(D, 'L1'), read(D, 'L3_F'))
    add = []
    for f, en in PLACES:
        rec1, st1 = _geo(L1, f)
        rec3, st3 = _geo(L3, f)
        m = rec3 & by_tool(L3, f) & ~rec1.reindex(L3.index).fillna(False)
        add.append(f"{en.lower()} {st3[m].eq('已定').mean():.1%} of {int(m.sum()):,} (L1: {st1[rec1].eq('已定').mean():.1%} of {int(rec1.sum()):,})")
    fsn = os.path.join(D, '版本对照', '基准', '刻者强度_各版本.csv')
    if os.path.exists(fsn):
        n_so = int((pd.read_csv(fsn, encoding='utf-8-sig')['仅姓节点'].astype(str) == '是').sum())
    else:
        nm = sorted(set(L1['刊刻者'].map(E.person_name).dropna()) - {''})
        sn, _ = E.build_surname_index(nm)
        n_so = sum((bool(E.surname_only(x, sn)) for x in nm))
    U = pd.DataFrame([{'Layer': lab, 'Field': en, 'Province-level only (not used for distances)': v_.get('已定_省治粗粒度', 0), 'Unmatched': v_.get('未匹配', 0), 'Not a place name': v_.get('非地名', 0)} for (lab, en), v_ in stat.items()])
    U.to_csv(os.path.join(D, '图', '附表_未配准地名.csv'), index=False, encoding='utf-8-sig')
    notes = [f'All layers contain the same {n_all:,} book records. Recorded = records with a value; geocoded = matched to a CHGIS county or prefecture seat and used for travel times. Success rate = geocoded ÷ recorded; corpus coverage = geocoded ÷ all records. The two rates answer different questions and are not combined.', 'Places added by reference works (in L3) are geocoded more often than places recorded in L1: ' + '; '.join(add) + '. Places not geocoded (province-level only, unmatched, not a place name) are listed in the appendix.', f'Printers: distinct names, including {n_so:,} surname-only names (e.g. 王氏) that Figure 6 leaves out; located = with a geocoded printing place or native place. CBDB adds native places only. F versions.']
    return (A, notes)

def build_t2(D, T):

    def fr(fill, rep, same_f=None, same_r=None):
        if fill == 0 and rep == 0:
            return '–'
        a = f'{fill:,}' + (f' ({same_f:,})' if same_f is not None and fill else '')
        b = f'{rep:,}' + (f' ({same_r:,})' if same_r is not None and rep else '')
        return f'{a} / {b}'
    V = lambda v, f, c: _val(T, v, f, c)
    rows = []
    for g in F4.SRC3:
        dF = read(D, f'{g}_F')
        r = {'Source': f'Work {g[-1].upper()} alone ({g})'}
        for f, en in FLD:
            r[en] = fr(V(f'{g}_F', f, '工具书填空'), V(f'{g}_R', f, '工具书替换'))
        r['Same place'] = f"{same_place_both(dF, by_tool(dF, '刊刻地'), by_tool(dF, '刊刻者籍贯')):,}"
        rows.append(r)
    dF = read(D, 'L3_F')
    r = {'Source': 'Works A + B + C merged (L3)'}
    for f, en in FLD:
        r[en] = fr(V('L3_F', f, '工具书填空'), V('L3_R', f, '工具书替换'))
    r['Same place'] = f"{same_place_both(dF, by_tool(dF, '刊刻地'), by_tool(dF, '刊刻者籍贯')):,}"
    rows.append(r)
    for g in F4.SRC3:
        r = {'Source': f'    from work {g[-1].upper()} only'}
        for f, en in FLD:
            r[en] = fr(V('L3_F', f, f'填空_{g}独有'), V('L3_R', f, f'替换_{g}独有'))
        rows.append(r)
    r = {'Source': '    from 2 or more works (same value)'}
    combo_note = []
    for f, en in FLD:
        nf = V('L3_F', f, '填空_重合一致') + V('L3_F', f, '填空_重合不一致')
        nr = V('L3_R', f, '替换_重合一致') + V('L3_R', f, '替换_重合不一致')
        r[en] = fr(nf, nr, V('L3_F', f, '填空_重合一致'), V('L3_R', f, '替换_重合一致'))
        parts = [f"{c} {V('L3_F', f, '填空_重合_' + c):,}" for c in COMBOS if V('L3_F', f, '填空_重合_' + c)]
        if parts:
            combo_note.append(f"{en.lower()} {', '.join(parts)}")
    rows.append(r)
    r = {'Source': 'CBDB, added to L1'}
    for f, en in FLD:
        r[en] = fr(V('L1_CBDB_F', f, 'CBDB填空'), V('L1_CBDB_R', f, 'CBDB替换'))
    rows.append(r)
    for g, lab in (('L2a', 'L2a'), ('L2b', 'L2b'), ('L2c', 'L2c'), ('L3', 'L3')):
        r = {'Source': f'    added to {lab}'}
        for f, en in FLD:
            n_ = V(f'{g}_F_CBDB', f, 'CBDB填空')
            r[en] = f'{n_:,} / ·' if n_ else '–'
        rows.append(r)
    B = pd.DataFrame(rows).reindex(columns=['Source'] + [en for _, en in FLD] + ['Same place']).fillna('')
    pr = priority(D)
    notes = ['Each cell: records filled (blank in L1) / records whose L1 value was replaced (R versions); – = none; · = not applicable (CBDB only fills blanks on top of the reference works). Same place = records in which the source supplied both printing place and native place, geocoded to the same point.', '"Work A alone" counts what A adds on its own; "from work A only" counts, within L3, the records that only A filled. "From 2 or more works": the same record was filled by more than one work; in brackets, of which they give the same value (places: within 30 km; shop names: same shop-name key; printers: same normalised name). By combination: ' + '; '.join(combo_note) + '.', f'When two or more works fill the same printing place, native place or shop name, L3 keeps one value by a fixed order of works; over those records it kept {pr}' + ('' if 'B ' in pr + ' ' else ' (work B never took precedence)') + '.']
    return (B, notes)

def _rules(table, rows_with_bottom):
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement
    tbl = table._tbl
    pr = tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for side in ('top', 'bottom'):
        e = OxmlElement(f'w:{side}')
        e.set(qn('w:val'), 'single')
        e.set(qn('w:sz'), '8')
        e.set(qn('w:color'), '000000')
        b.append(e)
    for side in ('left', 'right', 'insideH', 'insideV'):
        e = OxmlElement(f'w:{side}')
        e.set(qn('w:val'), 'nil')
        b.append(e)
    pr.append(b)
    for i in rows_with_bottom:
        for cell in table.rows[i].cells:
            tcPr = cell._tc.get_or_add_tcPr()
            bd = OxmlElement('w:tcBorders')
            e = OxmlElement('w:bottom')
            e.set(qn('w:val'), 'single')
            e.set(qn('w:sz'), '4')
            e.set(qn('w:color'), '000000')
            bd.append(e)
            tcPr.append(bd)

def _cell(cell, text, bold=False, align='left', size=8, italic=False, color=None):
    from docx.shared import Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    cell.text = ''
    p = cell.paragraphs[0]
    p.alignment = {'left': WD_ALIGN_PARAGRAPH.LEFT, 'right': WD_ALIGN_PARAGRAPH.RIGHT, 'center': WD_ALIGN_PARAGRAPH.CENTER}[align]
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    run = p.add_run(str(text))
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    if color:
        run.font.color.rgb = RGBColor.from_string(color)

def _widths(t, cm):
    from docx.shared import Cm
    t.autofit = False
    for row in t.rows:
        for j, c in enumerate(row.cells):
            if j < len(cm):
                c.width = Cm(cm[j])

def _inference_cfg(D):
    import json
    import re as _re
    cfg = dict(p=dict(shop=3.0, author=1.0, kkd=1.0, jg=1.0), tau=dict(shop=24.0, kkd=12.0, jg=24.0), geo_min=0.05, strong=2.5, bins=['<1.5', '1.5–2.5', '2.5–3.5', '3.5–4.5', '≥4.5'])
    fj = os.path.join(D, '实验结果', '推测比较', '评分方案.json')
    if os.path.exists(fj):
        with open(fj, encoding='utf-8') as fh:
            j = json.load(fh)
        cfg['p'].update(j.get('p', {}))
        cfg['bins'] = j.get('bins', cfg['bins'])
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), '10_inference.py')
    if os.path.exists(src):
        t = open(src, encoding='utf-8').read()
        m = _re.search('^TAU\\s*=\\s*dict\\(([^)]*)\\)', t, _re.M)
        if m:
            for k, v in _re.findall('(\\w+)\\s*=\\s*([\\d.]+)', m.group(1)):
                cfg['tau'][k] = float(v)
        for name, key in (('GEO_MIN', 'geo_min'), ('STRONG', 'strong')):
            m = _re.search(f'^{name}\\s*=\\s*([\\d.]+)', t, _re.M)
            if m:
                cfg[key] = float(m.group(1))
    return cfg

def build_edge_model(D):
    tf = f'none if ≤ {E.TIME_FREE_YEARS} yr apart; beyond that e^(−(gap − {E.TIME_FREE_YEARS})/{E.TIME_DECAY_YEARS})'
    c = _inference_cfg(D)
    g = lambda x: f'{x:g}'
    dd = lambda h: f'{h / 8:g} d'
    PSC, CFN = (getattr(E, 'P_SAME_CITY', 0.05), getattr(E, 'CITY_FULL_N', 10))
    PFX, FFN = (getattr(E, 'P_FELLOW_EXTRA', 0.1), getattr(E, 'FELLOW_FULL_N', 10))
    rows = [['A. Tie strength between two printers (networks, Figures 2–6 and 9)', '', '', '', '', ''], ['Co-printing', 'Both named in the same book record', g(E.P_CO_PRINT), 'none', 'none', 'once per distinct title'], ['Same shop', 'Both printed under the same shop name', g(E.P_SHOP), f'e^(−t / {dd(E.TAU_SHOP)})', 'none' if not E.TIME_FOR_SHOP else tf, 'once per distinct shop name'], ['Same surname + native place', 'Same surname, native places close', g(E.P_SURNAME_JG), f'e^(−t / {dd(E.TAU_SURNAME_JG)})', tf, 'nearest pair of native places'], ['Same surname + printing place', 'Same surname, printing places close', g(E.P_SURNAME_KKD), f'e^(−t / {dd(E.TAU_SURNAME_KKD)})', tf, f'per pair of places, min(titles of A, titles of B) there, up to {E.MAX_K}'], ['Same city, different surnames', 'Printing places at the same point, different surnames (native place not used)', f'{g(PSC)}; × {CFN} / (n − 1) if n > {CFN + 1}', 'none (same point only)', tf, 'once per pair; n = printers who printed at that place'], ['    + fellow natives from elsewhere', 'Also native places at the same point, away from the printing place', f'+ up to {g(PFX)} (pair ≤ {g(PSC + PFX)}); × {FFN} / (m − 1) if m > {FFN + 1}', f'rises with distance from home: × (1 − e^(−t_home / {dd(E.TAU_SURNAME_JG)}))', 'as above', 'added to the same-city value; m = printers there from that native place'], ['Four weaker layers (inferred)', '', '', '', '', ''], ['Shared partner', 'A and C each have a documented tie (co-printing or shop) with B; A–C has none', f'{g(NL.P_TRIAD_FOCUS)} if A, C share a printing place, else {g(NL.P_TRIAD_NOFOCUS)}; × {NL.FULL_N} / (d − 1) if d > {NL.FULL_N + 1}', f'none if a shared place; else e^(−t / {dd(NL.TAU_NEW)})', tf, f'per bridge B: 1 − (1 − p)^k, k = min(ties A–B, B–C) ≤ {NL.TRIAD_K_MAX}; cap {g(NL.CAP_TRIAD_FOCUS)} / {g(NL.CAP_TRIAD_NOFOCUS)}; d = documented partners of B; bridge never an "X shi" node'], ['Same contemporary author', 'Both printed works by the same Ming author (not the same edition)', f'{g(NL.P_AUTHOR)}; × {NL.FULL_N} / (n − 1) if n > {NL.FULL_N + 1}', f"e^(−t / {dd(NL.TAU_NEW)}) between the books' places", tf + '; also author vs each printer', f"per author; × (1 + e^(−t_home / {dd(NL.TAU_NEW)})) if both books were printed near the author's native place (CBDB); cap {g(NL.CAP_AUTHOR)}; n = printers of that author; author dated by CBDB life span (else earliest printing of their works)"], ['Rival editions', 'Both printed the same title in different editions', f'{g(NL.P_RIVAL)}; × {NL.FULL_N} / (n − 1) if n > {NL.FULL_N + 1}', f"e^(−t / {dd(NL.TAU_NEW)}) between the editions' places", tf, f'per title; cap {g(NL.CAP_RIVAL)}; n = printers of that title'], ['Shared woodblock cutter', 'Books of both list the same named Ming cutter (Li Guoqing, in versions with L2c; Qu Mianliang, in versions with L2a)', f'{g(NL.P_CUTTER)}; × {NL.FULL_N} / (n − 1) if n > {NL.FULL_N + 1}', f"e^(−t / {dd(NL.TAU_NEW)}) between the books' places", tf, f'per cutter; cap {g(NL.CAP_CUTTER)}; n = printers the cutter worked for; cutters are not nodes'], ['B. Evidence score for the printer of a book (Figures 7–8)', '', '', '', '', ''], ['Same shop', "Candidate printed under the book's shop name", g(c['p']['shop']), f"e^(−t / {dd(c['tau']['shop'])})", 'none', 'once'], ['Same author', "Candidate printed a title by the book's author (any dynasty)", g(c['p']['author']), 'none', tf, 'once'], ['Printing place', "Book's place close to where the candidate printed", g(c['p']['kkd']), f"e^(−t / {dd(c['tau']['kkd'])})", tf, 'nearest place'], ['Native place', "Book's place close to candidate's native place", g(c['p']['jg']), f"e^(−t / {dd(c['tau']['jg'])})", tf, 'nearest place']]
    T = pd.DataFrame(rows, columns=['Layer', 'Evidence', 'Weight (A: p; B: points)', 'Geographic decay', 'Time factor', 'Counted'])
    notes = [f"""A: pieces of evidence and layers are combined as 1 − Π(1 − p), the probability that at least one holds. Printing evidence = co-printing and same shop; the surname layers and the same-city layer are inferred. "Same surname + place": both conditions must hold; the place factor and the time factor then multiply p. Same city uses printing places only (a shared native place says nothing about knowing each other as printers), and its two parts move in opposite directions. The base value falls as a place grows crowded: printers of one trade in a small place were likely to know each other, in a dense printing centre much less so (the constant {getattr(E, 'CITY_FULL_N', 10)} is set, not estimated: one printer's same-city strength adds up to at most about {getattr(E, 'P_SAME_CITY', 0.05):g} × {getattr(E, 'CITY_FULL_N', 10)}, as if he knew {getattr(E, 'CITY_FULL_N', 10)} fellow printers there). The fellow-native boost rises with distance from home: two printers whose native places are geocoded to the same point (the criterion for coincident printing places) and who worked far from it were likely to seek each other out; locals gain nothing, so a coincident printing place is never boosted. t_home = travel time from that native place to the printing place, on the native-place scale of the surname layer. n and m are counted once over all 19 versions, so they do not drift between versions. Ties resting on the same-city layer alone count in all network measures but are not drawn on the maps. Ties below {E.STORE_MIN} are not stored; ties ≥ {E.DRAW_MIN} are drawn on the maps (a printer whose ties are all weaker keeps the strongest one); strong tie = strength ≥ 0.5. The same rules are applied to all 19 versions.""", f"B: points are added and used only to rank candidates for one book; they are not tie strengths. The 3 : 1 ratio of shop to place evidence mirrors the 0.9 : 0.3 ratio in A; the author point has no counterpart in A and is a predefined weight, checked by masked validation. A place factor below {c['geo_min']:g} counts as no evidence. Score bands (s = score): s < 1.5, 1.5 ≤ s < 2.5, 2.5 ≤ s < 3.5, 3.5 ≤ s < 4.5, s ≥ 4.5. Strong candidate: top score ≥ {c['strong']:g} and strictly ahead of the second.", "Masked validation for B (strict): when a record's printer is withheld, the same title, near-identical titles and other titles by the same author within ±2 years (the same printing project) are also withheld.", "t = least-cost travel time between the two places (hours; for same shop, between the two shop locations); gap = years between the nearest dated titles (in B, the candidate's titles at that place); undated pairs are not discounted. Native-place-only reading: a printing place written by a reference work and geocoded to the same point as the native place it wrote for the same record is used as a native place only."]
    return (T, notes)
T4_V = [('L1', 'L1'), ('L2a_F', 'L2a'), ('L2b_F', 'L2b'), ('L2c_F', 'L2c'), ('L3_F', 'L3')]
FORKS = ['基准', '补地只作籍贯']
READ_EN = {'基准': 'Baseline', '补地只作籍贯': 'Native-place-only'}

def _l1_names(D):
    d = read(D, 'L1')
    return set(d['刊刻者'].map(E.person_name).dropna()) - {''}

def _fact_share(D, fork, v, names):
    fn = os.path.join(D, '边表', fork, v, '边表.csv')
    if not os.path.exists(fn):
        return None
    e = pd.read_csv(fn, usecols=['人物A', '人物B', '综合强度', '事实强度'], low_memory=False)
    e = e[e['人物A'].isin(names) & e['人物B'].isin(names) & (e['综合强度'] >= 0.5)]
    return (e['事实强度'] > 0).mean() if len(e) else None

def _layer_sum(D, fork, v, names):
    fn = os.path.join(D, '边表', fork, v, '边表.csv')
    if not os.path.exists(fn):
        return None
    e = pd.read_csv(fn, usecols=lambda c: c in ('人物A', '人物B', '同姓刊刻地', '同姓籍贯', '同城异姓', '同乡加成', '同城时间因子'), low_memory=False)
    e = e[e['人物A'].isin(names) & e['人物B'].isin(names)]
    out = {k: float(e[k].sum()) if k in e else 0.0 for k in ('同姓刊刻地', '同姓籍贯', '同城异姓')}
    out['同乡'] = float((e['同乡加成'].fillna(0) * e['同城时间因子'].fillna(1)).sum()) if '同乡加成' in e and '同城时间因子' in e else 0.0
    return out

def build_t4(D):
    S, A, PM = ({}, {}, {})
    for fk in FORKS:
        fn = os.path.join(D, '版本对照', fk, '汇总.csv')
        if not os.path.exists(fn):
            return (None, [f'缺 {fn}; 先运行 06_compare_versions.py --fork {fk}'])
        S[fk] = pd.read_csv(fn).set_index('版本')
        fn = os.path.join(D, '版本对照', fk, '变化归因汇总.csv')
        A[fk] = pd.read_csv(fn).groupby('版本').sum(numeric_only=True) if os.path.exists(fn) else None
        fn = os.path.join(D, '实验结果', '姓氏置换', fk, '置换汇总.csv')
        if os.path.exists(fn):
            x = pd.read_csv(fn)
            PM[fk] = x[x['方式'] == 'global'].set_index(['版本', '指标'])
    names = _l1_names(D)
    base_sum = _layer_sum(D, '基准', 'L1', names)
    rows = []
    fellow = {}
    for v, lab in T4_V:
        for fk in FORKS[:1] if v == 'L1' else FORKS:
            sv = S[fk].loc[v] if v in S[fk].index else S['基准'].loc[v]
            pm = PM.get(fk if v != 'L1' else '基准')
            ratio = '–'
            if pm is not None and (v, '强度>=0.5边数') in pm.index:
                r = pm.loc[v, '强度>=0.5边数']
                ratio = f"{r['实际值'] / r['置换均值']:.1f}×" + (f" (P = {r['双侧经验p']:.3f})" if '双侧经验p' in r and r['双侧经验p'] == r['双侧经验p'] else '')
            fs = _fact_share(D, fk, v, names)
            ls_v, ls_1 = (_layer_sum(D, fk, v, names), base_sum)
            inc = lambda lay: '–' if v == 'L1' or ls_v is None or ls_1 is None else f'{ls_v[lay] - ls_1[lay]:+,.0f}'
            if v != 'L1' and ls_v is not None and (ls_1 is not None):
                fellow[v, fk] = (ls_v['同城异姓'] - ls_1['同城异姓'], ls_v['同乡'] - ls_1['同乡'])
            rows.append([lab if fk == '基准' else '', 'L1 as recorded' if v == 'L1' else READ_EN[fk], f"{sv['L1范围_有边比例']:.1%}", f"{int(sv['最大连通块人数_可画边']):,}" if '最大连通块人数_可画边' in sv else '–', f"{sv['应天府强度占比']:.1%}" if '应天府强度占比' in sv else '–', f"{sv['强度排序相关_对L1_全体']:.2f}" if '强度排序相关_对L1_全体' in sv else '–', f"{int(sv['强度>=0.5边数']):,}", ratio, '–' if fs is None else f'{fs:.0%}', inc('同姓刊刻地'), inc('同姓籍贯'), inc('同城异姓')])
    T = pd.DataFrame(rows, columns=[('', 'Version'), ('', 'Reading'), ('Network', 'Printers with ≥ 1 tie'), ('Network', 'Largest component'), ('Network', 'Nanjing share of strength'), ('Network', 'Rank ρ with L1'), ('Strong ties (≥ 0.5)', 'n'), ('Strong ties (≥ 0.5)', 'Times the random baseline'), ('Strong ties (≥ 0.5)', '% with printing evidence'), ('Tie strength added vs L1, by layer', 'Printing-place layer'), ('Tie strength added vs L1, by layer', 'Native-place layer'), ('Tie strength added vs L1, by layer', 'Same-city layer')])
    k = sorted({int(PM[fk]['置换次数'].iloc[0]) for fk in PM})
    n_l1 = int(S['基准'].at['L1', 'L1刻者仍在']) if 'L1刻者仍在' in S['基准'] else None
    notes = [f'All {n_l1:,} L1 printer names (surname-only names included; Figure 6 leaves them out), so every row has the same people and differs only in what the reference works added. Baseline: places added by reference works used as recorded. Native-place-only: a printing place a reference work wrote at the same point as the native place it wrote is used as a native place only.', f"Printers with ≥ 1 tie: share with at least one stored tie of any strength. Largest component: L1 printers in the largest connected group of mapped ties (≥ 0.05, not resting on the same-city layer alone). Nanjing share: share of the summed strength of L1 printers that falls on printers located in Yingtian prefecture. Rank ρ with L1: Spearman correlation of printers' strength with their strength in L1, all L1 printers. Times the random baseline: how many times more strong ties there are than in the same network rebuilt after surnames are shuffled at random among located printers (places, dates and records kept; mean of {' / '.join(map(str, k))} runs). 2.7× = 2.7 times as many strong ties as chance alone would give. P = two-sided empirical permutation P, (1 + number of shuffled networks at least as far from the shuffled mean as the observed one) ÷ (runs + 1); with {min(k)} runs the smallest attainable P is {1 / (min(k) + 1):.4f}. % with printing evidence: share of the strong ties in that row that include co-printing or same shop; it rises under the native-place-only reading because inferred ties drop out, not because printing evidence grows.", 'Tie strength added: sum, over ties, of the strength each layer gains relative to L1 (the printing-place and native-place layers are the two same-surname layers); layers can support the same tie, so the columns are not added to a network total.' + (f" Of the same-city gain in L3 (baseline), {fellow['L3_F', '基准'][1]:+,.0f} comes from the fellow-native boost." if ('L3_F', '基准') in fellow else '')]
    return (T, notes)

def write_docx(blocks, path):
    from docx import Document
    from docx.shared import Pt, Cm
    from docx.enum.section import WD_ORIENT
    doc = Document()
    sec = doc.sections[0]
    sec.orientation = WD_ORIENT.LANDSCAPE
    sec.page_width, sec.page_height = (Cm(29.7), Cm(21.0))
    for side in ('left_margin', 'right_margin', 'top_margin', 'bottom_margin'):
        setattr(sec, side, Cm(1.8))
    st = doc.styles['Normal']
    st.font.name = 'Arial'
    st.font.size = Pt(9)

    def title(t):
        p = doc.add_paragraph()
        r = p.add_run(t)
        r.bold = True
        r.font.size = Pt(10)
        p.paragraph_format.space_after = Pt(4)
        p.paragraph_format.keep_with_next = True

    def notes(ns):
        for k, s_ in enumerate(ns):
            p = doc.add_paragraph()
            r = p.add_run(('Note. ' if k == 0 else '') + s_)
            r.font.size = Pt(7.5)
            p.paragraph_format.space_after = Pt(1)
    for bi, (ttl, X, ns, sty) in enumerate(blocks):
        if bi:
            doc.add_page_break()
        title(ttl)
        cols = list(X.columns)
        groups = [c[0] if isinstance(c, tuple) else '' for c in cols]
        heads = [c[1] if isinstance(c, tuple) else c for c in cols]
        n_head = 2 if any(groups) or sty.get('sub') else 1
        t = doc.add_table(rows=n_head + len(X), cols=len(cols))
        left = sty.get('left', 1)
        if any(groups):
            j = 0
            while j < len(groups):
                k = j
                while k + 1 < len(groups) and groups[k + 1] == groups[j] and groups[j]:
                    k += 1
                c = t.cell(0, j).merge(t.cell(0, k)) if k > j else t.cell(0, j)
                for p_ in c.paragraphs[1:]:
                    p_._element.getparent().remove(p_._element)
                _cell(c, groups[j], bold=True, align='center' if groups[j] else 'left')
                j = k + 1
            for j, h in enumerate(heads):
                _cell(t.cell(1, j), h, bold=True, align='left' if j < left else 'right')
        else:
            for j, h in enumerate(heads):
                _cell(t.cell(0, j), h, bold=True, align='left' if j < left else 'right')
            if sty.get('sub'):
                for j, h in enumerate(sty['sub']):
                    _cell(t.cell(1, j), h, italic=True, align='left' if j < left else 'right', size=7, color='555555')
        for i, (_, row) in enumerate(X.iterrows()):
            first = str(row.iloc[0])
            is_sec = all((str(v) == '' for v in row.values[1:])) and first != ''
            sub_row = first.startswith('   ')
            for j, v in enumerate(row.values):
                txt = str(v)
                if j == 0 and sub_row:
                    txt = '      ' + txt.strip()
                _cell(t.cell(n_head + i, j), txt, bold=is_sec, italic=is_sec and False, align='left' if j < left else 'right', size=8, color='444444' if sub_row else None)
            if is_sec and len(cols) > 1:
                m = t.cell(n_head + i, 0).merge(t.cell(n_head + i, len(cols) - 1))
                for p_ in m.paragraphs[1:]:
                    p_._element.getparent().remove(p_._element)
        _rules(t, [n_head - 1])
        if sty.get('widths'):
            _widths(t, sty['widths'])
        notes(ns)
    doc.save(path)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    args = ap.parse_args()
    D = args.data_dir or P.DATA_DIR
    od = os.path.join(D, '图')
    f4 = os.path.join(od, '图4_工具书放了什么_数据.csv')
    if not os.path.exists(f4):
        print(f'  [停止] 没有 {f4}; 先运行 python 09b_fig4_info.py')
        return
    T = pd.read_csv(f4)
    A, n1 = build_t1(D)
    M, nm = build_edge_model(D)
    B, n2 = build_t2(D, T)
    R, nr = build_t4(D)
    A1 = A.copy()
    A1.columns = [' · '.join(c) if isinstance(c, tuple) else c for c in A.columns]
    A1.to_csv(os.path.join(od, '表1_覆盖与配准.csv'), index=False, encoding='utf-8-sig')
    M.to_csv(os.path.join(od, '表2_边模型.csv'), index=False, encoding='utf-8-sig')
    B.to_csv(os.path.join(od, '表3_加工结果.csv'), index=False, encoding='utf-8-sig')
    for old in ('表2_加工结果.csv', '表1_表2.docx'):
        if os.path.exists(os.path.join(od, old)):
            os.remove(os.path.join(od, old))
    blocks = [('Supplementary Table S10  Coverage and geocoding of places, by version', A, n1, dict(widths=[3.6] + [2.2] * (len(A.columns) - 1))), ('Supplementary Table S8  Weights and conditions for ties between printers (A) and for attributing books (B)', M, nm, dict(left=6, widths=[4.4, 5.6, 2.4, 4.0, 5.4, 4.2])), ('Supplementary Table S11  What the reference works and CBDB added (parts too small to read in Supplementary Fig. S1.3)', B, n2, dict(sub=['', 'fill / replace', 'fill / replace', 'fill / replace', 'fill / replace', 'records'], widths=[4.6, 3.2, 3.8, 3.8, 3.4, 4.0]))]
    if R is not None:
        R2 = R.copy()
        R2.columns = [' · '.join(c).strip(' ·') for c in R.columns]
        R2.to_csv(os.path.join(od, '表4_强边来源.csv'), index=False, encoding='utf-8-sig')
        if os.path.exists(os.path.join(od, '表4_网络层面结果.csv')):
            os.remove(os.path.join(od, '表4_网络层面结果.csv'))
        blocks.append(('Table 2  Network measures and where the strong ties come from, main sequence (all 19 versions in Supplementary Table S7)', R, nr, dict(left=2, widths=[1.8, 3.4, 2.4, 1.8, 2.8, 2.8, 2.8, 2.8, 2.8])))
    else:
        print('  [提示] 表 4 跳过: ' + nr[0])
    try:
        import docx
    except ImportError:
        import subprocess
        print('未找到 python-docx, 正在自动安装 ...', flush=True)
        try:
            subprocess.check_call([sys.executable, '-m', 'pip', 'install', 'python-docx'])
        except Exception as e:
            print(f'  [出错] 自动安装失败({e}); 请手动运行: pip install python-docx')
    docx_ok = False
    try:
        write_docx(blocks, os.path.join(od, '表1-4.docx'))
        docx_ok = True
        print('已写出: 表1-4.docx 及各表 CSV')
    except ImportError:
        print('  [出错] 没有 python-docx(pip install python-docx), 只写了 CSV, 没有写 Word')
    except PermissionError:
        import time
        alt = os.path.join(od, f"表1-4_{time.strftime('%Y%m%d_%H%M')}.docx")
        write_docx(blocks, alt)
        docx_ok = True
        print(f'  [注意] 表1-4.docx 正在被占用(多半是在 Word 里打开), 新表另存为: {alt}')
    for ttl, X, ns, _ in blocks:
        print('\n' + ttl)
        print(X.to_string(index=False))
        print('\n'.join(ns))
    return 0 if docx_ok else 1
if __name__ == '__main__':
    sys.exit(main() or 0)


# ===== 11_person_cards.py =====
import os
import re
import sys
import math
import argparse
import importlib
import time
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
P = importlib.import_module('09_plot')
G = importlib.import_module('09_common')
VERS = ['L1', 'L2a_F', 'L2b_F', 'L2c_F', 'L3_F']
L3V = 'L3_F'
SET = 'F'
DRAW, STRONG = (0.05, 0.5)
MAX_ALTERS = 30
C_CASE = '#1a1a1a'
N_LABEL = 6
CL_KM = 150
MAX_PANELS = 3
STRIP_MAX = 16
W_SCALE = 1.2
ROUTE_WORKERS = 3
MK_L1, MK_D = ('s', 'D')
from matplotlib.path import Path as _Path
import matplotlib.patheffects as pe
BUST = _Path([(0.434, -0.5), (-0.434, -0.496), (-0.358, -0.307), (-0.297, -0.201), (-0.233, -0.129), (-0.138, -0.057), (-0.165, -0.008), (-0.21, -0.015), (-0.278, -0.061), (-0.343, -0.057), (-0.275, 0.072), (-0.259, 0.148), (-0.282, 0.178), (-0.237, 0.239), (-0.214, 0.307), (-0.134, 0.386), (-0.044, 0.394), (0.009, 0.379), (0.051, 0.413), (0.066, 0.458), (0.116, 0.5), (0.161, 0.5), (0.203, 0.466), (0.21, 0.405), (0.195, 0.375), (0.131, 0.348), (0.097, 0.299), (0.119, 0.201), (0.097, 0.133), (0.059, 0.087), (0.059, 0.064), (0.07, 0.045), (0.108, 0.053), (0.131, -0.008), (0.229, -0.061), (0.316, -0.155), (0.377, -0.277), (0.422, -0.413), (0.434, -0.5)])
MIN_SPAN = 1.2
FIG_DPI = 600
MAP_RATIO = 1.45
NAME_LINES = 5
NAME_FS = 3.5
NOLOC_LINES = 8
BUST_S, BUST_ALPHA = (46, 0.6)
STRAIGHT_FALLBACK = False
LEFT_H = [40, 27, 13, 35, 9]
CJK = None

def cjk():
    global CJK
    if CJK is None:
        names = {f.name for f in font_manager.fontManager.ttflist}
        for n in ('Microsoft YaHei', 'SimHei', 'Noto Sans CJK SC', 'Noto Sans CJK TC', 'Source Han Sans SC', 'SimSun', 'PingFang SC', 'Noto Serif CJK SC'):
            if n in names:
                CJK = font_manager.FontProperties(family=n)
                break
        else:
            CJK = font_manager.FontProperties()
    return CJK

def strict_top1(pot, thresh=3.0):
    if pot is None or not len(pot):
        return pot
    s2 = pot[pot['候选名次'] == 2].set_index('ID')['分数']
    t = pot[pot['候选名次'] == 1].copy()
    t['与第2名差距'] = t['分数'] - t['ID'].map(s2).fillna(0)
    return t[(t['分数'] >= thresh) & (t['与第2名差距'] > 0)]

def is_only(p):
    return isinstance(p, str) and len(p) <= 3 and p.endswith('氏')

def load_edges(D, fork, v):
    f = os.path.join(D, '边表', fork, v, '边表.csv')
    if not os.path.exists(f):
        return None
    X = pd.read_csv(f, encoding='utf-8-sig', usecols=lambda c: c in ('人物A', '人物B', '综合强度', '事实强度', '推断强度', '可画') or c in P.LAYER_COLS)
    X = X[X['可画'].fillna('') == '是'] if '可画' in X else X[X['综合强度'] >= DRAW]
    X = X[~X['人物A'].map(is_only) & ~X['人物B'].map(is_only)]
    return X

def strength(X):
    return pd.concat([X.groupby('人物A')['综合强度'].sum(), X.groupby('人物B')['综合强度'].sum()]).groupby(level=0).sum()
DISP_FIX = {'余象鬥': ('余象斗', 'Yú Xiàng Dǒu')}

def disp(p):
    if p in DISP_FIX:
        return DISP_FIX[p]
    py = importlib.import_module('09d_fig_surnames').py_tone
    m = re.match('^([^氏]{1,2}氏)(.+)$', p)
    if m:
        return (f'{m.group(1)}（{m.group(2)}）', ' '.join((py(c) for c in m.group(1))) + ' (' + ' '.join((py(c) for c in m.group(2))) + ')')
    return (p, ' '.join((py(c) for c in p)))

def ego(X, p):
    a = X[X['人物A'] == p].set_index('人物B')
    b = X[X['人物B'] == p].set_index('人物A')
    cols = ['综合强度', '事实强度', '推断强度'] + [c for c in P.LAYER_COLS if c in X]
    return pd.concat([a, b])[cols].groupby(level=0).max()

def places(D, v):
    f = os.path.join(D, '边表', '基准', v, '人地表_同地异姓层.csv')
    if not os.path.exists(f):
        return {}
    T = pd.read_csv(f, encoding='utf-8-sig')
    T['序'] = T['字段'].map({'刊刻地': 0, '籍贯': 1}).fillna(2)
    T = T.sort_values(['人物', '序', '题名数'], ascending=[True, True, False]).drop_duplicates('人物')
    return {p: (lo, la, n) for p, lo, la, n in zip(T['人物'], T['经度'], T['纬度'], T['地名'])}

def places_all(D, v):
    f = os.path.join(D, '边表', '基准', v, '人地表_同地异姓层.csv')
    if not os.path.exists(f):
        return {}
    T = pd.read_csv(f, encoding='utf-8-sig')
    out = defaultdict(list)
    for p, lo, la, n in zip(T['人物'], T['经度'], T['纬度'], T['地名']):
        if (lo, la, n) not in out[p]:
            out[p].append((lo, la, n))
    return out

def places_by_field(D, v):
    f = os.path.join(D, '边表', '基准', v, '人地表_同地异姓层.csv')
    out = defaultdict(lambda: {'刊刻地': [], '籍贯': []})
    if not os.path.exists(f):
        return out
    T = pd.read_csv(f, encoding='utf-8-sig')
    for p, fld, lo, la, n in zip(T['人物'], T['字段'], T['经度'], T['纬度'], T['地名']):
        if fld in ('刊刻地', '籍贯') and (lo, la, n) not in out[p][fld]:
            out[p][fld].append((lo, la, n))
    return out
PF = None

def km(a, b):
    return 6371 * 2 * math.asin(math.sqrt(math.sin(math.radians(b[1] - a[1]) / 2) ** 2 + math.cos(math.radians(a[1])) * math.cos(math.radians(b[1])) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2))

def rank_have(S):
    s = S[S > 0]
    return (s.rank(ascending=False, method='min'), len(s))

def rank_pct(R, n):
    return 100 * (1 - (R - 1) / n) if n else R * np.nan

def wjacc(e1, e3):
    k = set(e1.index) | set(e3.index)
    if not k:
        return np.nan
    a = e1['综合强度'].reindex(k).fillna(0)
    b = e3['综合强度'].reindex(k).fillna(0)
    return float(np.minimum(a, b).sum() / np.maximum(a, b).sum())

def matrix(D, E, EA, pot):
    S = {v: strength(E[v]) for v in VERS if v in E}
    SA = {v: strength(x) for v, x in EA.items()}
    RK = {v: rank_have(S[v]) for v in S}
    RP = {v: rank_pct(*RK[v]) for v in S}
    uni = sorted(set(S['L1'].index) | set(S[L3V].index))
    deg = {v: pd.concat([E[v]['人物A'], E[v]['人物B']]).value_counts() for v in ('L1', L3V)}
    Ex = {v: E[v][E[v]['综合强度'] >= STRONG] for v in ('L1', L3V)}
    sdeg = {v: pd.concat([Ex[v]['人物A'], Ex[v]['人物B']]).value_counts() for v in ('L1', L3V)}
    inf1 = pot['候选人'].value_counts() if pot is not None else pd.Series(dtype=int)
    R1, R3 = (RK['L1'][0], RK[L3V][0])
    sa3 = SA.get(L3V)
    rows = []
    for p in uni:
        s1, s3 = (S['L1'].get(p, 0.0), S[L3V].get(p, 0.0))
        sa = sa3.get(p, 0.0) if sa3 is not None else np.nan
        dS = s3 - s1
        sens = (s3 - sa) / dS if dS > 1e-09 and sa == sa else np.nan
        rows.append({'刻者': p, 'S_L1': s1, 'S_L3': s3, 'S_L3_只作籍贯': sa, '名次_L1': R1.get(p, np.nan), '名次_L3': R3.get(p, np.nan), '名次百分位_L1': RP['L1'].get(p, np.nan), '名次百分位_L3': RP[L3V].get(p, np.nan), 'ΔS': dS, '读法敏感度': min(max(sens, 0), 1) if sens == sens else np.nan, '度_L1': int(deg['L1'].get(p, 0)), '度_L3': int(deg[L3V].get(p, 0)), '强边_L1': int(sdeg['L1'].get(p, 0)), '强边_L3': int(sdeg[L3V].get(p, 0)), 'L1推测书数': int(inf1.get(p, 0))})
    M = pd.DataFrame(rows).set_index('刻者')
    M['Δ名次百分位'] = M['名次百分位_L3'] - M['名次百分位_L1']
    M['一跳换手率'] = np.where(M['度_L3'] > 0, 1.0, np.nan)
    for p in M.index[M['度_L1'] >= 1]:
        M.at[p, '一跳换手率'] = 1 - wjacc(ego(E['L1'], p), ego(E[L3V], p))
    return (M, S, SA, RK, RP)

def profile(p, E, S, SA, RP):
    s1 = S['L1'].get(p, 0.0)
    e1 = ego(E['L1'], p) if s1 > 0 else None
    out = {}
    for v in VERS:
        if v not in S:
            continue
        sv = S[v].get(p, 0.0)
        rp = RP[v].get(p, np.nan)
        if v == 'L1':
            out[v] = (rp, np.nan, np.nan, np.nan)
            continue
        new = min(max((sv - s1) / sv, 0), 1) * 100 if sv > 0 else np.nan
        sa = SA[v].get(p, 0.0) if v in SA else np.nan
        cs = min(max((sv - sa) / (sv - s1), 0), 1) * 100 if sv - s1 > 1e-09 and sa == sa else np.nan
        tr = (1 - wjacc(e1, ego(E[v], p))) * 100 if e1 is not None else 100.0 if sv > 0 else np.nan
        out[v] = (rp, new, cs, tr)
    return out
H_DEFAULT = '余象斗:Best-known printer'
VARIANT = str.maketrans({'斗': '鬥', '鬥': '斗', '于': '於', '於': '于'})

def find_name(nm, idx):
    if not nm or nm in idx:
        return nm
    alt = nm.translate(VARIANT)
    return alt if alt in idx else nm

def fmt_rank(x):
    return 'N/A' if x != x else f'{x:.0f}'

def fmt_pct(x):
    return 'N/A' if x != x else f'{x:.0%}'

def mean_tie_km(E3, p, PA):
    e = ego(E3, p)
    if p not in PA or not len(e):
        return np.nan
    d = [min((km(u, w) for u in PA[p] for w in PA[q])) for q in e.index if q in PA]
    return float(np.mean(d)) if d else np.nan
TYPES = [('Gain rests on coincident printing places', 'copy'), ('Rewired', 'rewired'), ('Rose to the centre', 'rise'), ('Held its place', 'stable')]
GAIN_Q = (0.9, 0.8, 0.7)
FAMOUS = ['余象斗|余象鬥', '吳勉學', '陳仁錫', '閔齊伋', '凌濛初', '胡文煥', '汪廷訥|汪延訥', '熊體齋|熊体斋', '毛晉']
N_MOST, N_FAMOUS = (4, 0)
FAMOUS_KM = 50
COMPOUND = ('歐陽', '司馬', '上官', '諸葛', '皇甫', '東方', '公孫', '令狐', '慕容', '宇文', '長孫', '尉遲', '夏侯', '端木', '澹臺')

def surname(p):
    return p[:2] if p[:2] in COMPOUND else p[:1]

def place_py(n):
    py = importlib.import_module('09d_fig_surnames').py_tone
    n = str(n)
    if len(n) > 2 and n[-1] in '县縣府州':
        n = n[:-1]
    fix = {'长': 'cháng', '長': 'cháng'}
    return ''.join((fix.get(c, py(c)) for c in n)).capitalize()

def select(M, Z, PA, pl, famous=None):
    base = M[(M['度_L1'] >= 1) & (M['度_L3'] >= 3) & (M['强边_L3'] >= 2) & (M['ΔS'] > 0) & M.index.map(lambda p: p in PA and (not is_only(p)))]
    E1, E3 = (Z['E']['L1'], Z['E'][L3V])
    share = {}
    for p in base.index:
        e1, e3 = (ego(E1, p)['综合强度'], ego(E3, p)['综合强度'])
        old = (e3.reindex(e1.index).fillna(0) - e1).clip(lower=0).sum()
        share[p] = float(min(max(old / base.at[p, 'ΔS'], 0), 1))
    base = base.assign(旧伙伴增量份额=pd.Series(share))
    M['旧伙伴增量份额'] = pd.Series(share)
    picked, why = ([], {})
    for lab, typ in TYPES:
        got = None
        for q in GAIN_Q:
            pool = base[base['ΔS'] >= base['ΔS'].quantile(q)]
            pool = pool[~pool.index.isin(picked) & ~pool.index.map(lambda p: any((surname(p) == surname(x) for x in picked)))]
            pool = pool.assign(_nm=pool.index, _dr=(pool['名次_L3'] - pool['名次_L1']).abs())
            if typ == 'copy':
                pool, key, asc = (pool[pool['读法敏感度'] >= 0.5], '读法敏感度', False)
            elif typ == 'rewired':
                key, asc = ('一跳换手率', False)
            elif typ == 'rise':
                pool = pool.assign(_up=pool['名次_L1'] - pool['名次_L3'])
                key, asc = ('_up', False)
            else:
                key, asc = ('_dr', True)
            pool = pool.dropna(subset=[key])
            if len(pool):
                got = pool.sort_values([key, 'ΔS', '_nm'], ascending=[asc, False, True], kind='mergesort').index[0]
                if q != GAIN_Q[0]:
                    print(f'  [提示] {lab}: 增量前 {round((1 - GAIN_Q[0]) * 100)}% 里没有合格者, 放宽到前 {round((1 - q) * 100)}%')
                break
        if got is None:
            print(f'  [提示] {lab}: 放宽到前 {round((1 - GAIN_Q[-1]) * 100)}% 仍无合格者, 这一格空缺')
            continue
        picked.append(got)
        why[got] = (lab, False)
    print(f"  大增量池: {len(base)} 人合格, 前 10% 门槛 ΔS ≥ {base['ΔS'].quantile(GAIN_Q[0]):.2f}" if len(base) else '  大增量池为空')
    letters = 'abcdefghijklmnop'
    return (picked, {p: (letters[i].upper(), why[p][0], why[p][1]) for i, p in enumerate(picked)})

def famous_people(M, PA, famous=None):
    out = []
    for x in famous if famous is not None else FAMOUS:
        p = next((find_name(n_, M.index) for n_ in x.split('|') if find_name(n_, M.index) in M.index), None)
        if p is None or p not in PA or M.at[p, '度_L3'] < 1:
            print(f'  [提示] 知名刻书家 {x}: 网络里找不到、没有坐标或 L3 没有边, 附录不收')
            continue
        out.append(p)
    return out

def book_lists(D, p, pot):
    import importlib as _il
    B = _il.import_module('04_build_edges')
    f1 = os.path.join(D, B.VERSION_FILES['L1'])
    f3 = os.path.join(D, B.VERSION_FILES[L3V])
    L1 = pd.read_csv(f1, dtype=str, low_memory=False, usecols=['ID', '题名', '刊刻者', '刊刻者籍贯', '刊刻地', '书坊堂号'])
    L3 = pd.read_csv(f3, dtype=str, low_memory=False, usecols=['ID', '题名', '刊刻者', '刊刻者籍贯', '刊刻地', '书坊堂号'])
    L1['p'] = L1['刊刻者'].map(B.person_name)
    L3['p'] = L3['刊刻者'].map(B.person_name)
    own1 = L1[L1['p'] == p]
    m = L3.set_index('ID')
    l1i = L1.set_index('ID')
    add = m[(m['p'] == p) & l1i['p'].reindex(m.index).isna()]
    inf = pot[pot['候选人'] == p] if pot is not None else pd.DataFrame()
    changes = []
    for fld, lab in (('刊刻者籍贯', 'Native place'), ('刊刻地', 'Printing place'), ('书坊堂号', 'Shop')):
        a = own1[fld].dropna().value_counts()
        rows3 = m[m['p'] == p]
        b = rows3[fld].dropna()
        b_new = b[l1i[fld].reindex(b.index).isna()]
        if fld == '书坊堂号':
            k_old = {B.shop_key(x) for x in a.index} - {None}
            b_new = b_new[b_new.map(lambda x: B.shop_key(x) is not None and B.shop_key(x) not in k_old)]
        if len(b_new):
            v = b_new.value_counts().index[0]
            old = a.index[0] if len(a) else '—'
            changes.append((lab, old, v, len(b_new)))
    return (own1, add, inf, changes)
FLOW_BINS = [(0.05, 0.2), (0.2, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1000000000.0)]
FLOW_CLS = [(lo, hi, P.CLASSES[k][3] * W_SCALE, P.CLASSES[k][2]) for k, (lo, hi) in enumerate(FLOW_BINS)]
FLOW_TAPER = 4.0
_FA = np.log([lo for lo, _hi in FLOW_BINS])

def flow_w(x):
    return np.interp(np.log(np.maximum(np.asarray(x, float), 1e-06)), _FA, [w for _lo, _hi, w, _c in FLOW_CLS])

def flow_c(x):
    from matplotlib.colors import to_rgb
    rgb = np.array([to_rgb(c) for _lo, _hi, _w, c in FLOW_CLS])
    lx = np.log(np.maximum(np.asarray(x, float), 1e-06))
    return np.stack([np.interp(lx, _FA, rgb[:, j]) for j in range(3)] + [np.full(len(lx), 0.95)], axis=1)

def flow_k(x):
    for k, (lo, hi, _w, _c) in enumerate(FLOW_CLS):
        if x < hi:
            return k
    return len(FLOW_CLS) - 1
WCLS = [(lo, hi, lw * W_SCALE, col) for lo, hi, col, lw, _a, _l in P.CLASSES]

def cls_k(x):
    for k, (lo, hi, _w, _c) in enumerate(WCLS):
        if lo <= x < hi:
            return k
    return len(WCLS) - 1

def lw_of(x):
    return WCLS[cls_k(x)][2]

def col_of(x):
    return WCLS[cls_k(x)][3]
DASH_NEW = (0, (3.2, 1.8))

def _cluster(pts):
    cl = [[p] for p in pts]

    def dmin(x, y):
        return min((km(u, w) for u in x for w in y))
    while len(cl) > 1:
        best = min(((dmin(cl[i], cl[j]), i, j) for i in range(len(cl)) for j in range(i + 1, len(cl))))
        if best[0] > CL_KM and len(cl) <= MAX_PANELS:
            break
        _, i, j = best
        cl[i] += cl[j]
        del cl[j]
    return sorted(cl, key=lambda c: np.mean([u[0] for u in c]))

def plan_person(p, E1, E3, EA, PA, single=False, vlabel=None, only=None):
    e1, e3 = (ego(E1, p), ego(E3, p))
    ea = ego(EA, p) if EA is not None else None
    alters = []
    for q in e3.index:
        s3 = e3['综合强度'].get(q, 0.0)
        if s3 <= 0:
            continue
        s1 = e1['综合强度'].get(q, 0.0)
        new = s1 == 0
        copy = bool(new or s3 > s1) and ea is not None and (ea['综合强度'].get(q, 0.0) < 0.5 * s3)
        fld = P.tie_field(e3.loc[q].to_dict())
        alters.append(dict(q=q, s1=s1, s3=s3, new=new, copy=copy, fld=fld))
    alters.sort(key=lambda a: -a['s3'])
    pl = dict(p=p, ok=p in PA, n_all=len(alters), n_copy=sum((a['copy'] for a in alters)), panels=[], noloc=[], keys=set(), vlabel=vlabel or f'L3 {SET}')
    if not pl['ok']:
        return pl
    pl['noloc'] = [a for a in alters if a['q'] not in PA]
    show = [a for a in alters if a['q'] in PA]
    show = [a for a in show if a['q'] in only] if only is not None else show[:MAX_ALTERS]
    keep = []
    for a in show:
        fld, strict = a['fld']
        U = PF[p][fld] if PF is not None else []
        W = PF[a['q']][fld] if PF is not None else []
        if not (U and W):
            if strict:
                pl['noloc'].append(a)
                continue
            U, W = (PA[p], PA[a['q']])
        keep.append(a)
        best = min(((km(u, w), u, w) for u in U for w in W), key=lambda t: t[0])
        a['from'], a['to'] = (best[1], best[2])
        if (a['from'][0], a['from'][1]) != (a['to'][0], a['to'][1]):
            pl['keys'].add(tuple(sorted((P.rk(a['from'][0], a['from'][1]), P.rk(a['to'][0], a['to'][1])))))
    show = keep
    froms = sorted({(a['from'][0], a['from'][1]) for a in show}) or [(PA[p][0][0], PA[p][0][1])]
    for c in [froms] if single else _cluster(froms):
        cs = set(c)
        pl['panels'].append(dict(froms=c, alters=[a for a in show if (a['from'][0], a['from'][1]) in cs]))
    return pl

def ensure_routes(D, keys):
    try:
        routes = P.load_routes()
    except Exception:
        routes = {}
    missing = sorted((k for k in keys if k not in routes))
    print(f'  最小成本路线: 文件里已有 {len(routes)} 条; 本图需要 {len(keys)} 对, 缺 {len(missing)} 对')
    if not missing:
        return routes
    try:
        import rasterio
        from rasterio.transform import rowcol
        from concurrent.futures import ProcessPoolExecutor, as_completed
        R = importlib.import_module('03c_route_paths')
        R.DATA_DIR = D
        cost_path = os.path.join(D, R.COST_NAME)
        if not os.path.exists(cost_path):
            print(f'  [提示] 找不到成本面 {cost_path}, 缺的 {len(missing)} 对只能画直线')
            return routes
        mask_path = os.path.join(D, R.MASK_NAME)
        if not os.path.exists(mask_path):
            sea, cell_km = R.slow_sea_mask(cost_path, os.path.join(D, R.TERRAIN_NAME))
            np.savez_compressed(mask_path, m=np.packbits(sea.ravel()), cell_km=cell_km)
            del sea
        with rasterio.open(cost_path) as fr:
            tr, Hh, Ww = (fr.transform, fr.height, fr.width)
        rcs = {}
        for q in {k for pr in missing for k in pr}:
            r, c = rowcol(tr, q[0], q[1])
            if 0 <= r < Hh and 0 <= c < Ww:
                rcs[q] = (int(r), int(c))
        todo = [pr for pr in missing if pr[0] in rcs and pr[1] in rcs]
        cnt = Counter((k for pr in todo for k in pr))
        groups = {}
        for a_, b_ in todo:
            s_, t_ = (a_, b_) if cnt[a_] >= cnt[b_] else (b_, a_)
            groups.setdefault(s_, []).append((t_, rcs[t_]))
        tasks = [[s_, rcs[s_], tg] for s_, tg in groups.items()]
        print(f'  补算路线: {len(todo)} 对, 起点 {len(tasks)} 个, 并行 {ROUTE_WORKERS} 进程' + (f'; 端点在成本面外而跳过 {len(missing) - len(todo)} 对' if len(todo) < len(missing) else ''), flush=True)
        out_path = os.path.join(D, R.OUT_NAME)
        header = not os.path.exists(out_path)
        t0, n = (time.time(), 0)
        with ProcessPoolExecutor(max_workers=ROUTE_WORKERS, initializer=R._init, initargs=(cost_path, mask_path)) as ex:
            futs = [ex.submit(R._one_source, t) for t in tasks]
            for fu in as_completed(futs):
                _s, rows, dt = fu.result()
                pd.DataFrame(rows).to_csv(out_path, mode='a', index=False, header=header, encoding='utf-8-sig')
                header = False
                n += 1
                if n % 10 == 0 or n == len(tasks):
                    el = time.time() - t0
                    print(f'    {n}/{len(tasks)} 个起点完成; 已用 {el / 60:.1f} 分钟, 还需约 {el / n * (len(tasks) - n) / 60:.0f} 分钟', flush=True)
        routes = P.load_routes()
    except Exception as e:
        print(f'  [提示] 补算路线出错({type(e).__name__}: {e}); 缺的地点对只能画直线。可单独跑 03c_route_paths.py 后重画')
    return routes

def _route_xy(routes, a_, b_):
    g = routes.get(tuple(sorted((P.rk(a_[0], a_[1]), P.rk(b_[0], b_[1]))))) if routes else None
    if g is None:
        return None
    cs = np.asarray(g.coords)[:, :2]
    if np.hypot(*cs[0] - np.array(a_[:2])) > np.hypot(*cs[-1] - np.array(a_[:2])):
        cs = cs[::-1]
    return cs

def place_size(n):
    return 9 + 30 * math.sqrt(n)

def draw_panel(ax, pl, panel, routes, prefs, smax, first=False):
    fig = ax.figure
    froms = panel['froms']
    fk = [(round(u[0], 6), round(u[1], 6)) for u in froms]
    grp = defaultdict(list)
    for a in panel['alters']:
        same = abs(a['from'][0] - a['to'][0]) + abs(a['from'][1] - a['to'][1]) < 1e-06
        key = (round(a['to'][0], 6), round(a['to'][1], 6))
        grp[key].append(a)
        a['_same'] = same
    lines = {}
    for a in panel['alters']:
        if not a['_same']:
            k2 = ((round(a['from'][0], 6), round(a['from'][1], 6)), (round(a['to'][0], 6), round(a['to'][1], 6)))
            lines[k2] = lines.get(k2, 0.0) + a['s3']
    geo, miss = ({}, 0)
    for k2 in lines:
        cs = _route_xy(routes, k2[0], k2[1])
        if cs is None and STRAIGHT_FALLBACK:
            cs = np.array([k2[0], k2[1]])
        if cs is None:
            miss += 1
        else:
            geo[k2] = cs
    panel['_miss'] = miss
    xs = [u[0] for u in fk] + [k[0] for k in grp] + [x for cs in geo.values() for x in cs[:, 0]]
    ys = [u[1] for u in fk] + [k[1] for k in grp] + [y for cs in geo.values() for y in cs[:, 1]]
    strip = pl['noloc'] if first else []
    xmin, xmax, ymin, ymax = (min(xs), max(xs), min(ys), max(ys))
    cx, cy = ((xmin + xmax) / 2, (ymin + ymax) / 2)
    if panel.get('center') is not None:
        cx, cy = (panel['center'][0], panel['center'][1])
    asp = 1 / math.cos(math.radians(cy))
    bb = ax.get_position()
    ratio = bb.width * fig.get_figwidth() / (bb.height * fig.get_figheight())
    if panel.get('center') is not None:
        dx = max((abs(x - cx) for x in xs))
        dy = max((abs(y - cy) for y in ys))
        wdeg = max(MIN_SPAN * 0.5, 2 * dx * 1.3 + 0.25, 2 * dy * 1.3 * asp * ratio + 0.25)
    else:
        wdeg = max(MIN_SPAN, (xmax - xmin) * 1.45 + 0.3, (ymax - ymin) * 1.45 * asp * ratio + 0.3)
    if strip:
        wdeg = wdeg / 0.8
        if panel.get('center') is None:
            cx = cx - 0.1 * wdeg
    hdeg = wdeg / (ratio * asp)
    ext = (cx - wdeg / 2, cx + wdeg / 2, cy - hdeg / 2, cy + hdeg / 2)
    if panel.get('ext') is not None:
        ext = panel['ext']
        wdeg = ext[1] - ext[0]
    panel['_ext'] = ext
    if prefs is not None:
        prefs.boundary.plot(ax=ax, color='#dcdcdc', linewidth=0.3, zorder=0)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect(asp, adjustable='box')
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel('')
    ax.set_ylabel('')
    for s_ in ax.spines.values():
        s_.set_color('#c8c8c8')
        s_.set_linewidth(0.5)
    cell = wdeg / 160
    dens = {}
    for k2, cs in geo.items():
        seg = [cs[0]]
        for p0, p1 in zip(cs[:-1], cs[1:]):
            n_ = max(1, int(math.hypot(*p1 - p0) / (cell / 2)))
            seg.extend(p0 + (p1 - p0) * np.linspace(0, 1, n_ + 1)[1:, None])
        dens[k2] = np.asarray(seg)
    cflow = defaultdict(float)
    for k2, d_ in dens.items():
        for c_ in {(int(math.floor(x / cell)), int(math.floor(y / cell))) for x, y in d_}:
            cflow[c_] += lines[k2]
    from matplotlib.collections import LineCollection
    step_pt = cell / 2 / wdeg * ax.get_window_extent(fig.canvas.get_renderer()).width / (fig.dpi / 72)
    win = max(1, int(round(FLOW_TAPER / max(step_pt, 1e-06))))
    allseg = []
    for k2, d_ in dens.items():
        v = np.array([cflow[int(math.floor(x / cell)), int(math.floor(y / cell))] for x, y in d_])
        if len(v) > 2 and win > 1:
            pad_ = np.r_[np.full(win, v[0]), v, np.full(win, v[-1])]
            v = np.convolve(pad_, np.ones(2 * win + 1) / (2 * win + 1), mode='same')[win:-win]
        vm = (v[:-1] + v[1:]) / 2
        segs = np.stack([d_[:-1], d_[1:]], axis=1)
        for sg, x in zip(segs, vm):
            allseg.append((x, sg))
    if allseg:
        allseg.sort(key=lambda t: t[0])
        fl = np.array([t[0] for t in allseg])
        sg = np.array([t[1] for t in allseg])
        ws, cs_ = (flow_w(fl), flow_c(fl))
        ax.add_collection(LineCollection(sg, linewidths=ws + 0.5, colors=P.LINE_CASING, alpha=0.18, zorder=3.9, capstyle='round', joinstyle='round'))
        ax.add_collection(LineCollection(sg, linewidths=ws, colors=cs_, zorder=4, capstyle='round', joinstyle='round'))
    ssum = {k: sum((a['s3'] for a in v)) for k, v in grp.items()}
    keys = sorted(grp, key=lambda k: -len(grp[k]))
    if keys:
        cols = P.node_style([ssum[k] for k in keys], smax)
        for k, c in zip(keys, cols):
            ax.scatter([k[0]], [k[1]], s=place_size(len(grp[k])), color=c, edgecolors='white', linewidths=0.4, zorder=5)
    for u in fk:
        n0 = len(grp.get(u, []))
        if n0:
            k_ = flow_k(sum((a['s3'] for a in grp[u])))
            ax.scatter([u[0]], [u[1]], s=(FLOW_CLS[k_][2] * 1.2) ** 2, color=FLOW_CLS[k_][3], edgecolors='none', zorder=7)
        ax.scatter([u[0]], [u[1]], s=BUST_S, marker=BUST, color='black', alpha=BUST_ALPHA, edgecolors='none', zorder=8)
    n_pts = len(set(grp) | set(fk))
    if n_pts == 1 and grp:
        n_al = sum((len(v) for v in grp.values()))
        import textwrap
        ax.text(0.03, 0.9, textwrap.fill(f'All {n_al} located ties fall on this one point: places are mapped to county seats, so counties sharing one seat coincide', 48), transform=ax.transAxes, ha='left', va='top', fontsize=3.4, color='#555555', zorder=9, linespacing=1.15, bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.6))
    ax.apply_aspect()
    rend = fig.canvas.get_renderer()
    T = ax.transData
    segs = [T.transform(np.c_[np.interp(np.linspace(0, len(cs) - 1, max(2, len(cs) * 3)), np.arange(len(cs)), cs[:, 0]), np.interp(np.linspace(0, len(cs) - 1, max(2, len(cs) * 3)), np.arange(len(cs)), cs[:, 1])]) for cs in geo.values()]
    pts = np.vstack(segs) if segs else np.zeros((0, 2))
    if len(pts):
        dense = []
        for sg in segs:
            for p0, p1 in zip(sg[:-1], sg[1:]):
                n_ = max(1, int(np.hypot(*p1 - p0) / 2))
                dense.append(p0 + (p1 - p0) * np.linspace(0, 1, n_ + 1)[:, None])
        pts = np.vstack(dense)
    circ = [(T.transform(k), math.sqrt(place_size(len(grp[k]))) / 2 * fig.dpi / 72) for k in grp] + [(T.transform(u), math.sqrt(BUST_S) / 2 * fig.dpi / 72) for u in fk if u not in grp]
    abox = ax.get_window_extent(rend)
    taken = []
    pxpt = fig.dpi / 72
    if first:
        t0 = ax.text(0.02, 0.975, f"{pl['n_all']} ties in ", transform=ax.transAxes, fontsize=5.0, ha='left', va='top', color='#333333', zorder=9)
        e0 = t0.get_window_extent(rend)
        vk = pl.get('vkey') or L3V
        vcol = G.COL.get(G.group_of(vk), '#333333') if G.group_of(vk) else '#333333'
        x1 = ax.transAxes.inverted().transform((e0.x1, e0.y1))[0]
        t0b = ax.text(x1, 0.975, pl.get('vlabel', 'L3 ' + SET), transform=ax.transAxes, fontsize=5.0, ha='left', va='top', color=vcol, fontweight='bold', zorder=9)
        e0b = t0b.get_window_extent(rend)
        taken.append((e0.x0, min(e0.y0, e0b.y0), e0b.x1, max(e0.y1, e0b.y1)))
    if strip:
        nm = [disp(a['q'])[1] for a in strip[:NOLOC_LINES]]
        if len(strip) > NOLOC_LINES:
            nm.append(f'+{len(strip) - NOLOC_LINES} more')
        t0 = ax.text(0.02, 0.9, f'No location ({len(strip)})', transform=ax.transAxes, fontsize=4.6, ha='left', va='top', color='#555555', zorder=9)
        e0 = t0.get_window_extent(rend)
        t1 = ax.annotate('\n'.join(nm), (0.02, 0.9), xycoords='axes fraction', xytext=(0, -e0.height / pxpt - 1.2), textcoords='offset points', fontsize=NAME_FS, linespacing=1.0, ha='left', va='top', color='#333333', zorder=9)
        e1 = t1.get_window_extent(rend)
        taken.append((min(e0.x0, e1.x0), e1.y0, max(e0.x1, e1.x1), e0.y1))
    kpd = 111.32 * math.cos(math.radians(cy))
    want = wdeg * kpd * 0.12
    kmb = min((10, 25, 50, 100, 200, 300), key=lambda v: abs(math.log(v / want)))
    deg = kmb / kpd
    bx, by = (ext[1] - 0.05 * wdeg - deg, ext[2] + 0.05 * hdeg)
    ax.plot([bx, bx + deg], [by, by], color='#444444', lw=0.9, zorder=8)
    t0 = ax.text(bx + deg / 2, by + 0.012 * hdeg, f'{kmb} km', fontsize=4.6, ha='center', va='bottom', color='#444444', zorder=8)
    e0 = t0.get_window_extent(rend)
    q0, q1 = (T.transform((bx, by)), T.transform((bx + deg, by)))
    taken.append((min(q0[0], e0.x0), q0[1] - 2, max(q1[0], e0.x1), e0.y1))
    PADPT = 1.1
    pad = PADPT * pxpt
    m = 1.0 * pxpt
    order = sorted(grp, key=lambda k: (k not in fk, -ssum[k]))
    for k in order:
        lst = sorted(grp[k], key=lambda a: -a['s3'])
        c0 = T.transform(k)
        r0 = math.sqrt(max(place_size(len(grp[k])), BUST_S if k in fk else 0)) / 2 * pxpt
        best, t = (None, None)
        for nshow in dict.fromkeys((NAME_LINES, 3, 1)):
            names = [disp(a['q'])[1] for a in lst[:nshow]]
            if len(lst) > nshow:
                names.append(f'+{len(lst) - nshow} more')
            if t is not None:
                t.remove()
            t = ax.text(0, 0, '\n'.join(names), fontsize=NAME_FS, linespacing=1.0, color='#333333', ha='left', va='bottom', zorder=9)
            tb = t.get_window_extent(rend)
            w_, h_ = (tb.width + 2 * pad, tb.height + 2 * pad)
            for dist in (2, 7, 14, 24, 36):
                for j in range(16):
                    ang = 2 * math.pi * j / 16 + 0.2
                    ux, uy = (math.cos(ang), math.sin(ang))
                    ax_, ay_ = (c0[0] + (r0 + dist * pxpt) * ux, c0[1] + (r0 + dist * pxpt) * uy)
                    x0 = ax_ if ux > 0.3 else ax_ - w_ if ux < -0.3 else ax_ - w_ / 2
                    y0 = ay_ if uy > 0.3 else ay_ - h_ if uy < -0.3 else ay_ - h_ / 2
                    x1, y1 = (x0 + w_, y0 + h_)
                    if x0 < abox.x0 + 2 or x1 > abox.x1 - 2 or y0 < abox.y0 + 2 or (y1 > abox.y1 - 2):
                        continue
                    sc = dist * 0.15
                    if len(pts):
                        sc += 6 * int(((pts[:, 0] > x0 - m) & (pts[:, 0] < x1 + m) & (pts[:, 1] > y0 - m) & (pts[:, 1] < y1 + m)).sum())
                    for bx0, by0, bx1, by1 in taken:
                        if x0 < bx1 + m and x1 > bx0 - m and (y0 < by1 + m) and (y1 > by0 - m):
                            sc += 400
                    for cc, rr in circ:
                        qx, qy = (min(max(cc[0], x0), x1), min(max(cc[1], y0), y1))
                        if math.hypot(qx - cc[0], qy - cc[1]) < rr + m:
                            sc += 80
                    if best is None or sc < best[0]:
                        best = (sc, x0, y0, x1, y1, ux, uy)
                if best is not None and best[0] < 3:
                    break
            if best is not None and best[0] < 400:
                break
        if best is None:
            t.remove()
            continue
        _, x0, y0, x1, y1, ux, uy = best
        t.set_position(T.inverted().transform((x0 + pad, y0 + pad)))
        t.set_bbox(dict(boxstyle=f'square,pad={PADPT / NAME_FS:.3f}', fc='white', ec='#d4d4d4', lw=0.3, alpha=0.88))
        taken.append((x0, y0, x1, y1))
        qx, qy = (min(max(c0[0], x0), x1), min(max(c0[1], y0), y1))
        sx, sy = (c0[0] + r0 * ux, c0[1] + r0 * uy)
        if math.hypot(qx - sx, qy - sy) > 2.0 * pxpt:
            inv = T.inverted()
            (lx0, ly0), (lx1, ly1) = (inv.transform((sx, sy)), inv.transform((qx, qy)))
            ax.plot([lx0, lx1], [ly0, ly1], color='#888888', lw=0.3, zorder=8)
    return ext
CIRC = '①②③'

def card(fig, cell, p, why, M, Z, idx, left_share=0.42):
    k, lab = (why[0], why[1])
    star = len(why) > 2 and why[2]
    r = M.loc[p]
    f = cjk()
    S, SA, E, RP = (Z['S'], Z['SA'], Z['E'], Z['RP'])
    g = cell.subgridspec(1, 2, width_ratios=[left_share, 1 - left_share], wspace=0.0)
    lo = g[0, 0].subgridspec(1, 2, width_ratios=[0.035, 0.965], wspace=0.0)[0, 1]
    left = lo.subgridspec(5, 1, height_ratios=LEFT_H, hspace=0.0)
    pad = [0.1, 0.84, 0.06]
    h = fig.add_subplot(left[0])
    h.axis('off')
    t1 = h.text(0, 1.0, f'({k.lower()}) ' if k else '', fontsize=7.4, fontweight='bold', va='top', transform=h.transAxes)
    fig.canvas.draw()
    bb = t1.get_window_extent().transformed(h.transAxes.inverted())
    zh, pyin = disp(p)
    zh = zh + ('*' if star else '')
    t2 = h.text(bb.x1, 1.0, zh, fontproperties=f, fontsize=7.4, fontweight='bold', va='top', transform=h.transAxes)
    bb = t2.get_window_extent().transformed(h.transAxes.inverted())
    h.text(bb.x1 + 0.02, 0.99, pyin, fontsize=6.0, va='top', color='#262626', transform=h.transAxes)
    h.annotate(lab, (0, 1.0), xytext=(0, -10.2), textcoords='offset points', fontsize=5.3, va='top', color='#7a7a7a', xycoords='axes fraction')
    r1, r3 = (r['名次_L1'], r['名次_L3'])
    arrow = ''
    if r1 == r1 and r3 == r3 and (r1 != r3):
        arrow = f"  ({('↑' if r3 < r1 else '↓')}{abs(r1 - r3):.0f})"
    lines = [f'Rank  {fmt_rank(r1)} → {fmt_rank(r3)}{arrow}', f"Strength  {r['S_L1']:.1f} → {r['S_L3']:.1f}  ({r['ΔS']:+.1f})", f"Copy-sensitive {fmt_pct(r['读法敏感度'])}  ·  Ties replaced {fmt_pct(r['一跳换手率'])}"]
    dy0, step, ind = (16.8, 6.2, 11.0)
    for i, txt in enumerate(lines):
        h.annotate(txt, (0, 1.0), xytext=(ind, -dy0 - step * i), textcoords='offset points', fontsize=5.3, va='top', color='#222222', xycoords='axes fraction')
    ymid = -dy0 - step * 1.5 + 0.2
    h.annotate(f'L1→L3{SET}', (0, 1.0), xytext=(3.4, ymid), textcoords='offset points', fontsize=4.3, rotation=90, ha='center', va='center', color='#555555', xycoords='axes fraction')
    from matplotlib.transforms import offset_copy
    tr2 = offset_copy(h.transAxes, fig=fig, x=7.4, y=-dy0 - step * 3 + 0.8, units='points')
    tr1 = offset_copy(h.transAxes, fig=fig, x=7.4, y=-dy0 + 0.2, units='points')
    h.annotate('', xy=(0, 1.0), xycoords=tr2, xytext=(0, 1.0), textcoords=tr1, arrowprops=dict(arrowstyle='-', color='#bbbbbb', lw=0.5))
    b1 = fig.add_subplot(left[1].subgridspec(1, 3, width_ratios=pad, wspace=0.0)[0, 1])
    xs = list(range(len(VERS)))
    yb = [S[v].get(p, 0.0) if v in S else np.nan for v in VERS]
    b1.plot([0, len(VERS) - 1], [yb[0], yb[-1]], color='#cccccc', lw=0.7, zorder=1)
    ya = []
    for x_, y_, v in zip(xs, yb, VERS):
        c = G.COL[G.group_of(v)]
        b1.scatter([x_], [y_], marker=MK_L1 if v == 'L1' else MK_D, s=15, color=c, zorder=3, edgecolors='#333333' if v == 'L1' else 'none', linewidths=0.35, clip_on=False)
        if v in SA:
            a_ = SA[v].get(p, 0.0)
            ya.append(a_)
            b1.scatter([x_ + 0.3], [a_], s=13, facecolors='white', edgecolors=c, linewidths=0.75, zorder=3, clip_on=False)
    b1.set_xticks(xs)
    b1.set_xticklabels(['L1', 'L2a', 'L2b', 'L2c', 'L3'], fontsize=5.0)
    for t, v in zip(b1.get_xticklabels(), VERS):
        t.set_color(G.COL[G.group_of(v)])
    b1.set_xlim(-0.45, len(VERS) - 0.4)
    ytop = max([v for v in yb + ya if v == v] + [1e-06])
    b1.set_ylim(0, ytop * 1.15)
    b1.tick_params(labelsize=5.0, length=1.5, pad=1)
    b1.spines[['top', 'right']].set_visible(False)
    b1.set_ylabel('① Strength', fontsize=5.0, labelpad=1)
    b2 = fig.add_subplot(left[3].subgridspec(1, 3, width_ratios=pad, wspace=0.0)[0, 1])
    pr = profile(p, E, S, SA, RP)
    items = ['Rank (percentile)', 'New strength', 'Copy-sensitive', 'Ties replaced']
    off = {v: (j - 2) * 0.05 for j, v in enumerate(VERS)}
    for i, lab_ in enumerate(items):
        b2.plot([0, 100], [i, i], color='#e6e6e6', lw=0.7, zorder=1)
        b2.text(0, i - 0.22, lab_, fontsize=4.5, va='bottom', color='#555555', zorder=4, path_effects=[pe.withStroke(linewidth=1.2, foreground='white')])
        for v, vals in pr.items():
            x_ = vals[i]
            if x_ == x_:
                b2.scatter([x_], [i + off[v]], marker='s', s=4.5, color=G.COL[G.group_of(v)], linewidths=0, zorder=3 if v != L3V else 3.5, clip_on=False)
    b2.set_yticks([])
    b2.set_ylim(len(items) - 0.55, -0.85)
    b2.set_xlim(-2, 102)
    b2.set_xticks([0, 50, 100])
    b2.set_xticklabels(['0', '50', '100%'])
    b2.tick_params(axis='x', labelsize=4.6, length=1.5, pad=1)
    b2.spines[['top', 'right', 'left']].set_visible(False)
    b2.spines['bottom'].set_bounds(0, 100)
    b2.text(-0.075, 0.5, '② %', fontsize=5.0, rotation=90, transform=b2.transAxes, ha='center', va='center')
    for ax_ in (h, b1, b2):
        ax_.set_zorder(3)
        ax_.patch.set_alpha(0)
    return g[0, 1]

def load_prefs():
    try:
        import geopandas as gpd
        g = gpd.read_file(P.MING_PATH)
        g = g[(g['BEG_YR'] <= 1580) & (g['END_YR'] >= 1580)]
        g = g.set_crs(4326) if g.crs is None else g.to_crs(4326)
        g['geometry'] = g.geometry.simplify(0.02)
        return g
    except Exception as e:
        print(f'  [提示] 读不到明代府界({e}), 地图不画底图')
        return None

def make_figure(D, people, why, M, Z, prefs, routes, plans, stem, ncol=2, W=10.0, left_share=0.42):
    n = len(people)
    rows = math.ceil(n / ncol)
    H = W * 3 / 4 if rows == 4 and ncol == 2 else rows * 1.875 + 0.5
    fig = plt.figure(figsize=(W, H))
    bot = 0.3 / H
    gs = fig.add_gridspec(rows, ncol, wspace=0.0, hspace=0.0, left=0.0, right=1.0, top=1.0, bottom=bot)
    specs = []
    for i, p in enumerate(people):
        specs.append(card(fig, gs[i // ncol, i % ncol], p, why[p], M, Z, idx=i, left_share=left_share))
    maps = []
    for i, p in enumerate(people):
        k = max(1, len(plans[p]['panels']))
        if k == 1:
            axs = [fig.add_subplot(specs[i])]
        else:
            sg = specs[i].subgridspec(1, k, wspace=0.012)
            axs = [fig.add_subplot(sg[0, j]) for j in range(k)]
        for ax_ in axs:
            ax_.set_zorder(1)
        maps.append((i, p, axs))
    fig.canvas.draw()
    smax = max([sum((a['s3'] for a in pn['alters'] if (round(a['to'][0], 6), round(a['to'][1], 6)) == key)) for p in people for pn in plans[p]['panels'] for key in {(round(a['to'][0], 6), round(a['to'][1], 6)) for a in pn['alters']}] + [1.0])
    for i, p, axs in maps:
        pl = plans[p]
        if not pl['ok']:
            axs[0].text(0.5, 0.5, 'no coordinates', ha='center', va='center', transform=axs[0].transAxes, fontsize=6)
            axs[0].set_xticks([])
            axs[0].set_yticks([])
            continue
        for j, (ax_, panel) in enumerate(zip(axs, pl['panels'])):
            draw_panel(ax_, pl, panel, routes, prefs, smax, first=j == 0)
    a0 = maps[0][2][0]
    a0.text(0.985, 0.975, CIRC[2], fontsize=7.0, transform=a0.transAxes, ha='right', va='top', zorder=10, bbox=dict(fc='white', ec='none', alpha=0.85, pad=0.5))
    for i in range(1, rows):
        for j in range(ncol):
            pos = gs[i, j].get_position(fig)
            fig.add_artist(Line2D([pos.x0 + 0.01, pos.x0 + left_share * (pos.x1 - pos.x0)], [pos.y1, pos.y1], color='#e6e6e6', lw=0.6, transform=fig.transFigure))
    fig.add_artist(Line2D([0, 1], [bot, bot], color='#c8c8c8', lw=0.5, transform=fig.transFigure))
    hw = [Line2D([], [], color=c, lw=w, solid_capstyle='butt', label=f'{lo:g}' if hi < 100000000.0 else f'≥ {lo:g}') for lo, hi, w, c in FLOW_CLS]
    ncol_ = P.node_style([smax * 0.02, smax * 0.2, smax], smax)
    hk = [Line2D([], [], ls='', label='Summed tie strength along route (continuous):')] + hw + [Line2D([], [], ls='', label="   Linked printers' places:"), Line2D([], [], marker='o', ls='', ms=math.sqrt(place_size(1)), mfc=ncol_[0], mec='white', label='1 person'), Line2D([], [], marker='o', ls='', ms=math.sqrt(place_size(5)), mfc=ncol_[1], mec='white', label='5'), Line2D([], [], marker='o', ls='', ms=math.sqrt(place_size(10)), mfc=ncol_[2], mec='white', label='10  (colour = summed strength, blue → pink)'), Line2D([], [], marker=BUST, ls='', ms=math.sqrt(BUST_S) * 1.1, color='black', alpha=BUST_ALPHA, label='Printer (dot = summed same-place ties)')]
    fig.legend(handles=hk, loc='center', bbox_to_anchor=(0.5, bot * 0.5), ncol=len(hk), fontsize=4.8, frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=0.9, borderpad=0.1)
    if SET == 'R':
        fig.text(0.997, 0.997, 'R versions: reference works replace L1 values', ha='right', va='top', fontsize=5.5, color='#555555')
    fig.savefig(stem + '.png', dpi=FIG_DPI)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    miss = sum((pn.get('_miss', 0) for p in people for pn in plans[p]['panels']))
    print(f'已写出: {stem}.png ({int(W * FIG_DPI)} × {int(H * FIG_DPI)} 像素, {FIG_DPI} dpi) / .pdf' + (f'; 缺路线而未画的线 {miss} 条' if miss else ''))
L2_NAME = {}
APP_PER_PAGE = 6

def best_l2(p, S):
    s1 = S['L1'].get(p, 0.0)
    cand = [(S[v].get(p, 0.0) - s1, v) for v in VERS[1:-1] if v in S]
    return max(cand)[1] if cand else None

def make_triptych(D, people, why, M, Z, prefs, routes, PA, EAv, stem, W=10.0, left_share=0.28, extent='centered', pmain=None):
    E = Z['E']
    rows = len(people)
    H = rows * 2.05 + 0.32
    fig = plt.figure(figsize=(W, H))
    bot = 0.3 / H
    gs = fig.add_gridspec(rows, 1, hspace=0.0, left=0.0, right=1.0, top=1.0, bottom=bot)
    plans3 = {}
    for p in people:
        v2 = best_l2(p, Z['S'])
        vs = ['L1'] + ([v2] if v2 else []) + [L3V]
        lab = {v: v.replace('_F', ' F').replace('_R', ' R') + (f' ({L2_NAME[v[:3]]})' if v[:3] in L2_NAME else '') for v in vs}
        only = {q for v in vs for q in ego(E[v], p).index if q in PA}
        plans3[p] = [(v, dict(plan_person(p, E['L1'], E[v], EAv.get(v), PA, single=True, vlabel=lab[v], only=only), vkey=v)) for v in vs]
    keys = set().union(*[pl['keys'] for p in people for _v, pl in plans3[p]])
    miss = [k for k in keys if k not in routes]
    if miss:
        routes = ensure_routes(D, keys) if not STRAIGHT_FALLBACK else routes
    smax = max([sum((a['s3'] for a in pn['alters'] if (round(a['to'][0], 6), round(a['to'][1], 6)) == key)) for p in people for _v, pl in plans3[p] for pn in pl['panels'] for key in {(round(a['to'][0], 6), round(a['to'][1], 6)) for a in pn['alters']}] + [1.0])
    for i, p in enumerate(people):
        spec = card(fig, gs[i, 0], p, why[p], M, Z, idx=i, left_share=left_share)
        sg = spec.subgridspec(1, 3, wspace=0.012)
        axs = [fig.add_subplot(sg[0, j]) for j in range(3)]
        for ax_ in axs:
            ax_.set_zorder(1)
        fig.canvas.draw()
        trip = plans3[p]
        l3 = trip[-1][1]
        if not l3['ok'] or not l3['panels']:
            for ax_ in axs:
                ax_.axis('off')
            continue
        for _v, pl in trip:
            if not pl['panels']:
                pl['panels'] = [dict(froms=[(PA[p][0][0], PA[p][0][1])], alters=[])]
        ext = None
        ctr = (pmain[p][0], pmain[p][1]) if extent == 'centered' and pmain and (p in pmain) else None
        if extent == 'union':
            un = dict(froms=sorted({u for _v, pl in trip for u in pl['panels'][0]['froms']}), alters=[a for _v, pl in trip for a in pl['panels'][0]['alters']])
            tmp = fig.add_axes(axs[-1].get_position())
            draw_panel(tmp, dict(l3, noloc=[]), un, routes, None, smax, first=False)
            ext = un['_ext']
            tmp.remove()
        for ax_, (v, pl) in zip(axs[3 - len(trip):] if len(trip) == 3 else [axs[0], axs[2]], trip):
            pl['panels'][0]['ext'] = ext
            pl['panels'][0]['center'] = ctr
            draw_panel(ax_, pl, pl['panels'][0], routes, prefs, smax, first=True)
        if len(trip) == 2:
            axs[1].axis('off')
    for i in range(1, rows):
        pos = gs[i, 0].get_position(fig)
        fig.add_artist(Line2D([0.01, left_share], [pos.y1, pos.y1], color='#e6e6e6', lw=0.6, transform=fig.transFigure))
    fig.add_artist(Line2D([0, 1], [bot, bot], color='#c8c8c8', lw=0.5, transform=fig.transFigure))
    hw = [Line2D([], [], color=c, lw=w, solid_capstyle='butt', label=f'{lo:g}' if hi < 100000000.0 else f'≥ {lo:g}') for lo, hi, w, c in FLOW_CLS]
    ncol_ = P.node_style([smax * 0.02, smax * 0.2, smax], smax)
    hk = [Line2D([], [], ls='', label='Summed tie strength along route:')] + hw + [Line2D([], [], ls='', label="   Linked printers' places:"), Line2D([], [], marker='o', ls='', ms=math.sqrt(place_size(1)), mfc=ncol_[0], mec='white', label='1 person'), Line2D([], [], marker='o', ls='', ms=math.sqrt(place_size(5)), mfc=ncol_[1], mec='white', label='5'), Line2D([], [], marker='o', ls='', ms=math.sqrt(place_size(10)), mfc=ncol_[2], mec='white', label='10'), Line2D([], [], marker=BUST, ls='', ms=math.sqrt(BUST_S) * 1.1, color='black', alpha=BUST_ALPHA, label='Printer'), Line2D([], [], ls='', label='   Maps: L1 → the reference work that added most to him → L3' + (', same extent' if extent == 'union' else ', printer at the centre, each map at its own scale'))]
    fig.legend(handles=hk, loc='center', bbox_to_anchor=(0.5, bot * 0.5), ncol=len(hk), fontsize=4.8, frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=0.9, borderpad=0.1)
    fig.savefig(stem + '.png', dpi=FIG_DPI)
    fig.savefig(stem + '.pdf')
    plt.close(fig)
    print(f'已写出: {stem}.png(正文三联图, {rows} 人)/ .pdf')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--set', default='F', choices=['F', 'R'], help='R = 附录 R 版本人物卡(与正文同一批人, 只画 附图_图9_R版本)')
    ap.add_argument('--famous', help='正文知名刻书家名单(覆盖 FAMOUS), 逗号分隔, 按优先级; 同一人几种写法用 | 隔开')
    ap.add_argument('--appendix-all', action='store_true', help='附录: 凡 L3 有边、有坐标的人都画人物卡(很多页, 很慢)')
    ap.add_argument('--h', default=H_DEFAULT, help='(h) 格用指定的人, 可带备注: 余象斗 或 余象斗:Most books printed(否则 = L1 推测书最多者)')
    ap.add_argument('--min-deg', type=int, default=30, help='附录人物卡: L3 一跳关系数 ≥ 这个数的人(默认 30; 0 = 不画附录卡)')
    ap.add_argument('--max-appendix', type=int, default=200, help='附录最多收多少人(按关系数从多到少)')
    ap.add_argument('--no-route-compute', action='store_true', help='缺的路线不补算(只画已有路线, 其余直线)')
    ap.add_argument('--straight-fallback', action='store_true', help=argparse.SUPPRESS)
    ap.add_argument('--people', help='附录: 另外指定的人, 逗号分隔, 可带备注 人名:备注; 排在附录最前')
    args = ap.parse_args()
    global STRAIGHT_FALLBACK, VERS, L3V, SET
    STRAIGHT_FALLBACK = args.straight_fallback
    if args.set == 'R':
        SET, L3V = ('R', 'L3_R')
        VERS = ['L1', 'L2a_R', 'L2b_R', 'L2c_R', 'L3_R']
        args.min_deg, args.appendix_all = (0, False)
    D = args.data_dir or P.DATA_DIR
    P.DATA_DIR = D
    B = importlib.import_module('04_build_edges')
    B.DATA_DIR = D
    E = {v: load_edges(D, '基准', v) for v in VERS}
    if E['L1'] is None or E[L3V] is None:
        print('  [停止] 缺 L1 或 L3_F 的基准边表(先跑 04)')
        return
    E = {v: x for v, x in E.items() if x is not None}
    EAv = {v: load_edges(D, '补地只作籍贯', v) for v in VERS if v != 'L1'}
    EAv = {v: x for v, x in EAv.items() if x is not None}
    EA = EAv.get(L3V)
    if EA is None:
        print('  [提示] 没有 补地只作籍贯 的 L3_F 边表, 读法敏感度为 N/A, 空心符号不画')
    pot = None
    M, S, SA, RK, RP = matrix(D, E, EAv, pot)
    Z = dict(S=S, SA=SA, RK=RK, RP=RP, E=E)
    L1raw = pd.read_csv(os.path.join(D, B.VERSION_FILES['L1']), dtype=str, low_memory=False, usecols=['题名', '刊刻者'])
    L1raw['p'] = L1raw['刊刻者'].map(B.person_name)
    books1 = L1raw.dropna(subset=['p']).groupby('p')['题名'].nunique().to_dict()
    pl = places(D, L3V)
    PA = places_all(D, L3V)
    global PF
    PF = places_by_field(D, L3V)
    fam = [x.strip() for x in args.famous.split(',') if x.strip()] if args.famous else None
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    pick_f = os.path.join(od, '图9_入选.csv')
    if SET == 'R' and os.path.exists(pick_f):
        K = pd.read_csv(pick_f, encoding='utf-8-sig', dtype=str).fillna('')
        K = K[K['人物'].isin(M.index)]
        people = list(K['人物'])
        why = {r['人物']: (r['格'], r['理由'], r['知名'] == '是') for _, r in K.iterrows()}
        print(f'  R 版本: 沿用正文的 {len(people)} 人({pick_f})')
    else:
        if SET == 'R':
            print('  [提示] 没有 图9_入选.csv(先跑正文 11), R 版本按规则重新选人')
        people, why = select(M, Z, PA, pl, fam)
    if SET == 'F':
        pd.DataFrame([dict(人物=p, 格=why[p][0], 理由=why[p][1], 知名='是' if why[p][2] else '') for p in people]).to_csv(pick_f, index=False, encoding='utf-8-sig')
    M['入选'] = M.index.map(lambda p: why.get(p, ('', ''))[0])
    if SET == 'F':
        M.sort_values('ΔS', ascending=False).to_csv(os.path.join(od, '图9_候选矩阵.csv'), encoding='utf-8-sig')
    for p in people:
        r = M.loc[p]
        print(f"  {why[p][0]} {p}{('*' if why[p][2] else '')}({why[p][1]}): 名次 {fmt_rank(r['名次_L1'])} → {fmt_rank(r['名次_L3'])}, ΔS {r['ΔS']:+.2f}, 读法敏感度 {fmt_pct(r['读法敏感度'])}, 一跳换手率 {fmt_pct(r['一跳换手率'])}, 度 {r['度_L1']}/{r['度_L3']}")
    import unicodedata

    def key_py(p):
        return unicodedata.normalize('NFKD', disp(p)[1]).encode('ascii', 'ignore').decode().lower()
    has = M[(M['S_L3'] > 0) & M.index.map(lambda p: p in PA)]
    cards = has if args.appendix_all else has[has['度_L3'] >= args.min_deg]
    app = sorted(cards.index, key=lambda p: (key_py(p), p)) if args.min_deg > 0 or args.appendix_all else []
    famous_app = [p for p in famous_people(M, PA, fam) if p not in people]
    app = famous_app + [p for p in app if p not in famous_app]
    note = {p: f"Well-known printer · {int(M.loc[p, '度_L3'])} ties in L3" if p in famous_app else f"{int(M.loc[p, '度_L3'])} ties in L3" for p in app}
    print(f'  附录人物卡: {len(app)} 人(' + ('L3 有边者全部' if args.appendix_all else f'L3 关系数 ≥ {args.min_deg}') + f'), 按拼音排序, {math.ceil(len(app) / APP_PER_PAGE)} 页')
    page_of = {p: i // APP_PER_PAGE + 1 for i, p in enumerate(app)}
    T = M[(M['S_L3'] > 0) | (M['S_L1'] > 0)].copy()
    T.insert(0, '拼音', [disp(p)[1] for p in T.index])
    T.insert(1, '主要地点', [pl[p][2] if p in pl else '' for p in T.index])
    for v in VERS:
        T['S_' + v] = S[v].reindex(T.index).fillna(0).round(3) if v in S else np.nan
        if v in SA:
            T['S_' + v + '_只作籍贯'] = SA[v].reindex(T.index).fillna(0).round(3)
    T['附录页'] = [page_of.get(p, '') for p in T.index]
    keep = ['拼音', '主要地点', '度_L1', '度_L3', '强边_L1', '强边_L3'] + [c for c in T.columns if c.startswith('S_L')] + ['名次_L1', '名次_L3', '名次百分位_L1', '名次百分位_L3', 'ΔS', '读法敏感度', '一跳换手率', '附录页']
    T = T[[c for c in dict.fromkeys(keep) if c in T.columns]]
    T = T.loc[sorted(T.index, key=lambda p: (key_py(p), p))]
    T.index.name = '刻者'
    if SET == 'R':
        T = T.iloc[0:0]
    else:
        T.to_csv(os.path.join(od, '附表_刻者网络指标.csv'), encoding='utf-8-sig')
    try:
        if SET == 'F':
            T.to_excel(os.path.join(od, '附表_刻者网络指标.xlsx'))
    except Exception as e:
        print(f'  [提示] 没写 xlsx({e}); csv 已写')
    print(f'  附表_刻者网络指标: {len(T)} 人(L1 或 L3 有边), 按拼音排序')
    prefs = load_prefs()
    plans = {p: dict(plan_person(p, E['L1'], E[L3V], EA, PA), vkey=L3V) for p in dict.fromkeys(list(people) + app)}
    multi = [p for p, pl in plans.items() if len(pl['panels']) > 1]
    print(f'  地图拆成多块的人 {len(multi)} 个' + (': ' + '、'.join(multi[:8]) if multi else ''))
    keys = set().union(*[pl['keys'] for pl in plans.values()]) if plans else set()
    routes = ensure_routes(D, keys) if not args.no_route_compute else P.load_routes() if os.path.exists(os.path.join(D, P.ROUTE_FILE)) else {}
    noloc = [dict(人物=p, 无坐标关系人=a['q'], 综合强度=round(a['s3'], 3), L3新增=int(a['new'])) for p, pl in plans.items() for a in pl['noloc']]
    if SET == 'F':
        pd.DataFrame(noloc).to_csv(os.path.join(od, '图9_无坐标关系人.csv'), index=False, encoding='utf-8-sig')
    if SET == 'F':
        make_triptych(D, people, why, M, Z, prefs, routes, PA, EAv, os.path.join(od, '图9_人物卡'), pmain=pl)
    else:
        make_figure(D, people, why, M, Z, prefs, routes, plans, os.path.join(od, '附图_图9_R版本'))
    if app and SET == 'F':
        print(f'  附录: {len(app)} 人, 每页 {APP_PER_PAGE} 人(三联图), 共 {math.ceil(len(app) / APP_PER_PAGE)} 页')
        rows_ = []
        for pg in range(0, len(app), APP_PER_PAGE):
            grp = app[pg:pg + APP_PER_PAGE]
            w = {p: (str(pg + j + 1), note[p], p in famous_app) for j, p in enumerate(grp)}
            make_triptych(D, grp, w, M, Z, prefs, routes, PA, EAv, os.path.join(od, f'附图_人物卡_{pg // APP_PER_PAGE + 1:02d}'), pmain=pl)
            rows_ += [dict(页=pg // APP_PER_PAGE + 1, 序号=pg + j + 1, 人物=p, 备注=note[p], **M.loc[p, ['度_L1', '度_L3', '名次_L1', '名次_L3', 'ΔS', '读法敏感度', '一跳换手率']].to_dict()) for j, p in enumerate(grp)]
        pd.DataFrame(rows_).to_csv(os.path.join(od, '附图_人物卡_清单.csv'), index=False, encoding='utf-8-sig')
if __name__ == '__main__':
    main()


# ===== 11b_person_19versions.py =====
import os
import sys
import math
import argparse
import importlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
M = importlib.import_module('11_person_cards')
P = M.P
GRID = [['L1', 'L2a_F', 'L2b_F', 'L2c_F', 'L3_F'], [None, 'L2a_R', 'L2b_R', 'L2c_R', 'L3_R'], ['L1_CBDB_F', 'L2a_F_CBDB', 'L2b_F_CBDB', 'L2c_F_CBDB', 'L3_F_CBDB'], ['L1_CBDB_R', 'L2a_R_CBDB', 'L2b_R_CBDB', 'L2c_R_CBDB', 'L3_R_CBDB']]
DEFAULT = ['王世貞|王世贞']
MAIN = {'L1', 'L2a_F', 'L2b_F', 'L2c_F', 'L3_F'}

def label(v):
    if v == 'L1_CBDB_F':
        return 'L1+CBDB(F)'
    if v == 'L1_CBDB_R':
        return 'L1+CBDB(R)'
    if v.endswith('_CBDB'):
        return v[:-5].replace('_', ' ') + '+CBDB(F)'
    return v.replace('_', ' ')

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--people', help='逗号分隔; 同一人几种写法用 | 隔开')
    ap.add_argument('--auto', type=int, default=3, help='不指定 --people 时, 取候选排名前几人')
    ap.add_argument('--no-route-compute', action='store_true', help='缺的路线不补算')
    ap.add_argument('--straight-fallback', action='store_true', help=argparse.SUPPRESS)
    a = ap.parse_args()
    D = a.data_dir or P.DATA_DIR
    P.DATA_DIR = D
    M.STRAIGHT_FALLBACK = a.straight_fallback
    B = importlib.import_module('04_build_edges')
    B.DATA_DIR = D
    vers = [v for row in GRID for v in row if v]
    E = {v: M.load_edges(D, '基准', v) for v in vers}
    EA = {v: M.load_edges(D, '补地只作籍贯', v) for v in vers if v != 'L1'}
    if E.get('L1') is None or E.get('L3_F') is None:
        print('  [停止] 缺 L1 或 L3_F 的基准边表(先跑 04)')
        return
    have = [v for v in vers if E.get(v) is not None]
    print(f'  有边表的版本 {len(have)} / 19' + ('' if len(have) == 19 else f"(缺: {'、'.join((v for v in vers if v not in have))})"))
    PAv = {v: M.places_all(D, v) for v in have}
    PFv = {v: M.places_by_field(D, v) for v in have}
    pmain = M.places(D, 'L3_F')
    names = set(E['L3_F']['人物A']) | set(E['L3_F']['人物B'])
    people = []
    req = [x.strip() for x in a.people.split(',')] if a.people else None
    if req is None:
        rk = os.path.join(D, '实验结果', '诊断', '单人19版本_候选排名.csv')
        if os.path.exists(rk):
            req = list(pd.read_csv(rk, encoding='utf-8-sig')['人物'].head(a.auto))
            print(f'  默认人选: 单人19版本_候选排名.csv 前 {a.auto} 人')
        else:
            req = DEFAULT
    for c in req:
        alias = c.split('|')
        for d in DEFAULT + [x for x in M.FAMOUS]:
            if c in d.split('|'):
                alias += d.split('|')
        hit = [x for x in alias if x in names]
        if hit:
            people.append(hit[0])
        else:
            print(f'  [跳过] {c}: L3 F 中没有可画关系')
    E5 = {v: E[v] for v in M.VERS if E.get(v) is not None}
    EA5 = {v: EA[v] for v in M.VERS if EA.get(v) is not None}
    Mx, S, SA, RK, RP = M.matrix(D, E5, EA5, None)
    Z = dict(S=S, SA=SA, RK=RK, RP=RP, E=E5)
    a._card = (Mx, Z)
    prefs = M.load_prefs()
    od = os.path.join(D, '图')
    os.makedirs(od, exist_ok=True)
    print(f"  要画: {'、'.join(people)}; 输出到 {od}", flush=True)
    import traceback
    if not people:
        print('  [提示] 一个人也没画: 指定的人在 L3 F 中都没有可画关系')
    for p in people:
        try:
            draw_one(D, p, have, E, EA, PAv, PFv, pmain, prefs, od, a)
        except Exception:
            print(f'  [出错] {p}:')
            traceback.print_exc()

def draw_one(D, p, have, E, EA, PAv, PFv, pmain, prefs, od, a):
    if True:
        only = set()
        for v in have:
            only |= {q for q in M.ego(E[v], p).index if q in PAv[v]}
        plans = {}
        for v in have:
            if p not in PAv[v]:
                plans[v] = None
                continue
            M.PF = PFv[v]
            plans[v] = M.plan_person(p, E['L1'], E[v], EA.get(v), PAv[v], single=True, vlabel=label(v), only=only)
        keys = set().union(*[pl['keys'] for pl in plans.values() if pl]) if plans else set()
        routes = M.ensure_routes(D, keys) if not (a.no_route_compute or a.straight_fallback) else P.load_routes() if os.path.exists(os.path.join(D, P.ROUTE_FILE)) else {}
        smax = max([sum((x['s3'] for x in pn['alters'] if (round(x['to'][0], 6), round(x['to'][1], 6)) == key)) for pl in plans.values() if pl for pn in pl['panels'] for key in {(round(x['to'][0], 6), round(x['to'][1], 6)) for x in pn['alters']}] + [1.0])
        W, Hrow = (12.0, 2.05)
        H = 4 * Hrow + 0.32
        fig = plt.figure(figsize=(W, H))
        bot = 0.3 / H
        gs = fig.add_gridspec(4, 5, left=0.0, right=1.0, top=1.0, bottom=bot, wspace=0.0, hspace=0.0)
        ctr = (pmain[p][0], pmain[p][1]) if p in pmain else None
        stat = {}
        for i, row in enumerate(GRID):
            for j, v in enumerate(row):
                if v is None:
                    continue
                ax = fig.add_subplot(gs[i, j])
                X = E.get(v)
                e = M.ego(X, p) if X is not None else None
                stat[v] = (0 if e is None else len(e), 0 if e is None else int((e['综合强度'] >= M.STRONG).sum()))
                pl = plans.get(v)
                if pl is None or X is None:
                    ax.set_xticks([])
                    ax.set_yticks([])
                    for sp in ax.spines.values():
                        sp.set_color('#d9d9d9')
                        sp.set_linewidth(0.5)
                    vcol = M.G.COL.get(M.G.group_of(v), '#333333') if M.G.group_of(v) else '#333333'
                    t0 = ax.text(0.02, 0.975, '0 ties in ', transform=ax.transAxes, fontsize=5.0, ha='left', va='top', color='#333333')
                    fig.canvas.draw()
                    x1 = ax.transAxes.inverted().transform(t0.get_window_extent().corners()[-1])[0]
                    ax.text(x1, 0.975, label(v), transform=ax.transAxes, fontsize=5.0, ha='left', va='top', color=vcol, fontweight='bold')
                    ax.text(0.5, 0.5, 'no located ties' if X is not None else 'not built', ha='center', va='center', fontsize=5, color='#999999', transform=ax.transAxes)
                    continue
                if not pl['panels']:
                    pl['panels'] = [dict(froms=[(PAv[v][p][0][0], PAv[v][p][0][1])], alters=[])]
                pl['panels'][0]['ext'] = None
                pl['panels'][0]['center'] = ctr
                M.PF = PFv[v]
                M.draw_panel(ax, dict(pl, vlabel=label(v), vkey=v), pl['panels'][0], routes, prefs, smax, first=True)
        Mx, Z = a._card
        allsets = {frozenset(M.ego(E[v], p).index) for v in have}
        why = ('', f'{len(allsets)} different sets of ties across {len(have)} versions')
        n1, n3 = (stat.get('L1', (0, 0)), stat.get('L3_F', (0, 0)))
        pts3 = {(round(x[0], 4), round(x[1], 4)) for q in M.ego(E['L3_F'], p).index for x in PAv['L3_F'].get(q, [])[:1]}
        if p in Mx.index:
            M.card(fig, gs[1, 0], p, why, Mx, Z, idx=0, left_share=0.985)
        else:
            ax = fig.add_subplot(gs[1, 0])
            ax.axis('off')
            zh, py = M.disp(p)
            ax.text(0.05, 0.95, f'{zh}  {py}\n{why[1]}', transform=ax.transAxes, va='top', fontsize=6, fontproperties=M.cjk())
        hw = [Line2D([], [], color=c, lw=w, solid_capstyle='butt', label=f'{lo:g}' if hi < 100000000.0 else f'≥ {lo:g}') for lo, hi, w, c in M.FLOW_CLS]
        hk = [Line2D([], [], ls='', label='Summed tie strength along route:')] + hw + [Line2D([], [], color='#555', lw=0.8, label='in L1'), Line2D([], [], color='#555', lw=0.8, ls='--', label='added'), Line2D([], [], marker=M.BUST, ls='', ms=math.sqrt(M.BUST_S) * 1.1, color='black', alpha=M.BUST_ALPHA, label='Printer'), Line2D([], [], ls='', label='   Rows: F · R · + CBDB (F) · + CBDB (R); printer at the centre of every map, each at its own scale')]
        fig.legend(handles=hk, loc='center', bbox_to_anchor=(0.5, bot * 0.55), ncol=len(hk), fontsize=4.8, frameon=False, handlelength=1.5, handletextpad=0.4, columnspacing=0.9, borderpad=0.1)
        stem = os.path.join(od, f'图9b_单人19版本_{p}')
        fig.savefig(stem + '.png', dpi=M.FIG_DPI)
        fig.savefig(stem + '.pdf')
        plt.close(fig)
        ok_ = os.path.exists(stem + '.png')
        print(f"  {('已写出' if ok_ else '【没写成】')}: {os.path.abspath(stem)}.png({(os.path.getsize(stem + '.png') // 1024 if ok_ else 0)} KB) / .pdf  (L1 {n1[0]} → L3 F {n3[0]} 个关系; L3 F 关系人分布 {len(pts3)} 处)")
if __name__ == '__main__':
    main()


# ===== 名家_19版本概览.py =====
import os
import re
import sys
import math
import argparse
import importlib
from collections import defaultdict
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
VERSIONS = ['L1', 'L2a_F', 'L2a_R', 'L2b_F', 'L2b_R', 'L2c_F', 'L2c_R', 'L3_F', 'L3_R', 'L1_CBDB_F', 'L1_CBDB_R', 'L2a_F_CBDB', 'L2a_R_CBDB', 'L2b_F_CBDB', 'L2b_R_CBDB', 'L2c_F_CBDB', 'L2c_R_CBDB', 'L3_F_CBDB', 'L3_R_CBDB']
FORKS = ['基准', '补地只作籍贯']
FAMOUS = ['余象斗|余象鬥', '吳勉學', '陳仁錫', '閔齊伋', '凌濛初', '胡文煥', '汪廷訥|汪延訥', '熊體齋|熊体斋', '毛晉']
FACT = ['同刻一书', '同书坊']
SURN = ['同姓籍贯', '同姓刊刻地']
WEAK = ['同伴之伴', '同时代著者', '同书异版', '共用刊工']

def only_surname(p):
    return isinstance(p, str) and len(p) <= 3 and p.endswith('氏')

def km(a, b):
    return 6371 * 2 * math.asin(math.sqrt(math.sin(math.radians(b[1] - a[1]) / 2) ** 2 + math.cos(math.radians(a[1])) * math.cos(math.radians(b[1])) * math.sin(math.radians(b[0] - a[0]) / 2) ** 2))

def load(D, fork, v):
    f = os.path.join(D, '边表', fork, v, '边表.csv')
    if not os.path.exists(f):
        return None
    X = pd.read_csv(f, encoding='utf-8-sig', low_memory=False)
    X = X[X['可画'].fillna('') == '是'] if '可画' in X else X[X['综合强度'] >= 0.05]
    return X

def main_place(D, fork, v):
    f = os.path.join(D, '边表', fork, v, '人地表_同地异姓层.csv')
    if not os.path.exists(f):
        f = os.path.join(D, '边表', '基准', v, '人地表_同地异姓层.csv')
    if not os.path.exists(f):
        return {}
    T = pd.read_csv(f, encoding='utf-8-sig')
    T['序'] = T['字段'].map({'刊刻地': 0, '籍贯': 1}).fillna(2)
    T = T.sort_values(['人物', '序', '题名数'], ascending=[True, True, False]).drop_duplicates('人物')
    return {p: (lo, la, n) for p, lo, la, n in zip(T['人物'], T['经度'], T['纬度'], T['地名'])}

def ego(X, p):
    a = X[X['人物A'] == p].copy()
    a['对方'] = a['人物B']
    b = X[X['人物B'] == p].copy()
    b['对方'] = b['人物A']
    return pd.concat([a, b])

def surname_of(p):
    return p[:2] if p[:2] in ('歐陽', '司馬', '諸葛', '上官', '皇甫', '東方', '公孫', '令狐', '夏侯', '長孫', '慕容') else p[:1]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='E:\\MINGDATA')
    ap.add_argument('--people', default='')
    ap.add_argument('--top', type=int, default=0)
    ap.add_argument('--scan-min-l1', type=int, default=1)
    ap.add_argument('--scan-min-places', type=int, default=0)
    ap.add_argument('--w-count', type=float, default=2.0, help='综合分里 变化数量 的权重(变化幅度权重为 1)')
    a = ap.parse_args()
    D = a.data_dir
    cands = [x.strip() for x in a.people.split(',') if x.strip()] or FAMOUS
    E = {(fk, v): load(D, fk, v) for fk in FORKS for v in VERSIONS}
    E = {k: x for k, x in E.items() if x is not None}
    if ('基准', 'L3_F') not in E:
        print('[停止] 没有 基准 L3_F 边表, 先跑 04')
        return
    names = set(E['基准', 'L3_F']['人物A']) | set(E['基准', 'L3_F']['人物B'])
    people = []
    for c in cands:
        hit = [x for x in c.split('|') if x in names]
        people.append(hit[0] if hit else c.split('|')[0])
    if a.top:
        X = E['基准', 'L3_F']
        S = pd.concat([X.groupby('人物A')['综合强度'].sum(), X.groupby('人物B')['综合强度'].sum()]).groupby(level=0).sum()
        S = S[[not only_surname(p) for p in S.index]].sort_values(ascending=False)
        people += [p for p in S.index[:a.top] if p not in people]
    MP = {(fk, v): main_place(D, fk, v) for fk, v in E}
    rows = []
    L1w = {}
    for (fk, v), X in E.items():
        S = pd.concat([X.groupby('人物A')['综合强度'].sum(), X.groupby('人物B')['综合强度'].sum()]).groupby(level=0).sum()
        S = S[S > 0]
        R = S.rank(ascending=False, method='min')
        n = len(S)
        mp = MP[fk, v]
        for p in people:
            e = ego(X, p)
            r = {'人物': p, '版本': v, '读法': fk}
            if e.empty:
                r.update({'关系数': 0, '强关系数': 0, '强度': 0.0})
                rows.append(r)
                continue
            w = e.groupby('对方')['综合强度'].max()
            r['关系数'] = len(w)
            r['强关系数'] = int((w >= 0.5).sum())
            r['强度'] = round(w.sum(), 3)
            r['名次百分位'] = round(100 * (1 - (R.get(p, n) - 1) / n), 1) if n else None
            sp = surname_of(p)
            r['异姓关系人占比'] = round(sum((1 for q in w.index if surname_of(q) != sp)) / len(w), 3)
            tot = e[[c for c in FACT + SURN + WEAK if c in e]].fillna(0)
            agg = lambda cols: float(tot[[c for c in cols if c in tot]].sum().sum())
            s_all = agg(FACT + SURN + WEAK) or 1
            r['事实层份额'] = round(agg(FACT) / s_all, 3)
            r['同姓层份额'] = round(agg(SURN) / s_all, 3)
            r['较弱层份额'] = round(agg(WEAK) / s_all, 3)
            me = mp.get(p)
            pts = [mp[q] for q in w.index if q in mp]
            r['关系人地点数'] = len({(x[0], x[1]) for x in pts})
            if me and pts:
                r['异地关系人占比'] = round(sum((1 for x in pts if (x[0], x[1]) != (me[0], me[1]))) / len(pts), 3)
                r['平均距离km'] = round(sum((km(me[:2], x[:2]) for x in pts)) / len(pts), 1)
                r['本人主地点'] = me[2]
            r['关系人地点'] = '、'.join(sorted({x[2] for x in pts}))[:120]
            if v == 'L1':
                L1w[fk, p] = w
            rows.append(r)
    T = pd.DataFrame(rows)

    def jac(row):
        w1 = L1w.get((row['读法'], row['人物']))
        X = E[row['读法'], row['版本']]
        e = ego(X, row['人物'])
        if e.empty or w1 is None:
            return None
        w = e.groupby('对方')['综合强度'].max()
        ks = set(w.index) | set(w1.index)
        num = sum((min(w.get(k, 0), w1.get(k, 0)) for k in ks))
        den = sum((max(w.get(k, 0), w1.get(k, 0)) for k in ks))
        return round(num / den, 3) if den else None
    T['对L1加权Jaccard'] = T.apply(jac, axis=1)
    od = os.path.join(D, '实验结果', '诊断')
    os.makedirs(od, exist_ok=True)
    T.to_csv(os.path.join(od, '名家_19版本概览.csv'), index=False, encoding='utf-8-sig')
    B = T[T['读法'] == '基准']
    H = B.groupby('人物').agg(关系数_最小=('关系数', 'min'), 关系数_最大=('关系数', 'max'), 强关系_最大=('强关系数', 'max'), 地点数_最大=('关系人地点数', 'max'), 异地占比_最大=('异地关系人占比', 'max'), 异姓占比_最大=('异姓关系人占比', 'max'), 平均距离_最大=('平均距离km', 'max'))
    l3 = B[B['版本'] == 'L3_F'].set_index('人物')
    H['L3F_对L1_Jaccard'] = l3['对L1加权Jaccard']
    H['L3F_本人主地点'] = l3.get('本人主地点')
    H['关系数_变化'] = H['关系数_最大'] - H['关系数_最小']
    H = H.sort_values(['地点数_最大', '关系数_变化'], ascending=False)
    H.to_csv(os.path.join(od, '名家_19版本概览_汇总.csv'), encoding='utf-8-sig')
    scan(D, E, MP, od, a)
    pd.set_option('display.width', 250)
    pd.set_option('display.max_columns', 30)
    print(H.to_string())
    print(f"\n逐版本明细: {os.path.join(od, '名家_19版本概览.csv')}")

def scan(D, E, MP, od, a):
    vec = {}
    for v in VERSIONS:
        X = E.get(('基准', v))
        if X is None:
            continue
        X = X[~X['人物A'].map(only_surname) & ~X['人物B'].map(only_surname)]
        A = pd.concat([X[['人物A', '人物B', '综合强度']].rename(columns={'人物A': 'p', '人物B': 'q'}), X[['人物B', '人物A', '综合强度']].rename(columns={'人物B': 'p', '人物A': 'q'})])
        A = A.groupby(['p', 'q'])['综合强度'].max().reset_index()
        vec[v] = {p: dict(zip(g['q'], g['综合强度'])) for p, g in A.groupby('p')}
    if 'L1' not in vec or 'L3_F' not in vec:
        return
    vs = [v for v in VERSIONS if v in vec]
    mp = MP.get(('基准', 'L3_F'), {})

    def dist(x, y):
        if not x and (not y):
            return 0.0
        ks = set(x) | set(y)
        mx = sum((max(x.get(k, 0), y.get(k, 0)) for k in ks))
        return 1 - sum((min(x.get(k, 0), y.get(k, 0)) for k in ks)) / mx if mx else 0.0
    rows = []
    for p, w1 in vec['L1'].items():
        if len(w1) < a.scan_min_l1:
            continue
        ws = [vec[v].get(p, {}) for v in vs]
        s3 = vec['L3_F'].get(p, {})
        pts = {(mp[q][0], mp[q][1]) for q in s3 if q in mp}
        if len(pts) < a.scan_min_places:
            continue
        ds = [dist(ws[i], ws[j]) for i in range(len(ws)) for j in range(i + 1, len(ws))]
        nd = len({tuple(sorted(((q, round(x, 3)) for q, x in w.items()))) for w in ws})
        me = mp.get(p)
        rows.append({'人物': p, '名家': '是' if any((p in f.split('|') for f in FAMOUS)) else '', '主地点_L3F': me[2] if me else '', '关系数_L1': len(w1), '关系数_L3F': len(s3), '平均两两距离': round(sum(ds) / len(ds), 4), '最大两两距离': round(max(ds), 4), '对L1距离_L3F': round(dist(w1, s3), 4), '不同网络数': nd, '不同关系人集合数': len({frozenset(x) for x in ws}), '无关系版本数': sum((1 for x in ws if not x)), '综合分': round((a.w_count * (nd - 1) / max(1, len(ws) - 1) + sum(ds) / len(ds)) / (a.w_count + 1), 4), '关系人地点数_L3F': len(pts), '关系数_各版本': ' '.join((str(len(x)) for x in ws))})
    R = pd.DataFrame(rows)
    if R.empty:
        print('  [扫描] 没有满足条件的刻者')
        return
    R = R.sort_values(['综合分', '不同网络数', '平均两两距离', '关系数_L3F'], ascending=False)
    R.head(50).to_csv(os.path.join(od, '单人19版本_候选排名.csv'), index=False, encoding='utf-8-sig')
    print(f'\n[扫描] 19 个版本变化最多、也较大的刻者(综合分 = ({a.w_count:g} × 变化数量 + 1 × 变化幅度) / {a.w_count + 1:g}; L1 关系 ≥ {a.scan_min_l1}; 共 {len(R)} 人; 前 15):')
    print(R.head(15).to_string(index=False))
    fam = R[R['名家'] == '是']
    if len(fam):
        print('\n名家在排名中的位置: ' + '; '.join((f'{p} 第 {int(k) + 1} 名(综合分 {d})' for k, (p, d) in enumerate(zip(R['人物'], R['综合分'])) if p in set(fam['人物']))))
    print(f"(版本顺序: {' '.join(vs)})")
if __name__ == '__main__':
    main()
