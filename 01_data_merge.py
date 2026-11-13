# ===== 01_合并与审计.py =====
import argparse
import glob
import os
import sys
import pandas as pd
SHEET = '明代刊刻'
TANGHAO_TAIL = set('堂閣齋樓軒房館院舍亭莊局林坊寺庵社報觀祠塾')
VERSION_VERB = set('刻刊梓印抄鈔钞寫写校輯辑繪绘撰編编訂订補补修藏行末初')
OFFICE_FRAG = ['都轉運', '轉運', '使司', '兵部', '户部', '戶部', '禮部', '刑部', '工部', '吏部', '按察', '布政', '儒學', '郡守', '知府', '知縣', '知州', '巡按', '巡撫', '提學', '總督', '同知', '通判', '教諭', '武庫', '監使', '國子監', '都察院', '太醫院', '經廠', '司禮監', '欽天監', '武英殿', '内閣', '內閣']
NAME_LEN_EXCEPT = ['先生', '居士', '山人', '老人', '翁', '叟', '甫', '道人', '處士']
BOOL_COLS = ['人名超长', '人名含纪年', '疑含年号', '著者缺名', '刻者存疑', '姓氏存疑', '需人工复核', '多刻者拆行', '書林标记', '自刻', '募刻', '后印', '又一部', '残本', '年号可疑', '跨朝代著录', '藩号存疑', '明刻后代印', '人工修订']
EXISTING_FLAGS = ['人名超长', '姓氏存疑', '刻者存疑', '需人工复核', '堂号存疑', '地名存疑']

def is_true(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().isin(['True', 'TRUE', 'true', '1', '1.0', '是'])

def load_all(src: str):
    files = sorted(glob.glob(os.path.join(src, '总目解析_*.xlsx')))
    if not files:
        sys.exit(f'未找到任何 总目解析_*.xlsx,请检查 --src={src}')
    frames, colmap = ([], {})
    for f in files:
        name = os.path.basename(f).replace('总目解析_', '').replace('.xlsx', '')
        df = pd.read_excel(f, sheet_name=SHEET, dtype=str)
        colmap[name] = list(df.columns)
        df.insert(0, '来源册', name)
        frames.append(df)
        print(f'  {name:12s} {df.shape[0]:6d} 行 × {df.shape[1] - 1} 列')
    return (pd.concat(frames, ignore_index=True), colmap)

def report_columns(colmap: dict) -> pd.DataFrame:
    ref_name = list(colmap)[0]
    ref = colmap[ref_name]
    rows = []
    for name, cols in colmap.items():
        extra, missing = (set(cols) - set(ref), set(ref) - set(cols))
        if extra or missing:
            status = '列名集合不同'
        elif cols != ref:
            status = f'仅顺序不同(首个错位于第 {next((i for i in range(len(ref)) if ref[i] != cols[i]))} 列)'
        else:
            status = '完全一致'
        rows.append(dict(册=name, 列数=len(cols), 状态=status, 多出的列=','.join(sorted(extra)), 缺少的列=','.join(sorted(missing))))
    return pd.DataFrame(rows)

def audit_bools(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for c in BOOL_COLS:
        if c not in df.columns:
            continue
        vc = df[c].value_counts(dropna=False)
        t, one = (int(vc.get('True', 0)), int(vc.get('1', 0)))
        f, zero = (int(vc.get('False', 0)), int(vc.get('0', 0)))
        rows.append(dict(列名=c, 值_True=t, 值_1=one, 值_False=f, 值_0=zero, 空=int(df[c].isna().sum()), 真值合计=t + one, 取值混用='是' if t and one or (f and zero) else '否', 按等于True过滤会漏掉=f'{one} 行 ({one / (t + one) * 100:.0f}%)' if t + one else '—'))
    return pd.DataFrame(rows)

def counts(df: pd.DataFrame):
    df = df.copy()
    df['_vkey'] = df['编号'].astype(str) + '|' + df['版本序号'].astype(str)
    out = []
    for col in ['是否明代刊刻', '明代新刻', '明代出版行为']:
        d = df[is_true(df[col])]
        out.append(dict(口径=col, 条目=d['编号'].nunique(), 版本=d['_vkey'].nunique(), 行=len(d)))
    tri = pd.DataFrame(out)
    v = df.drop_duplicates('_vkey')
    vc = v['刻者总数'].astype(float).fillna(1).astype(int).value_counts().sort_index()
    tot = int(vc.sum())
    coop = pd.DataFrame([dict(刻者人数=int(k), 版本数=int(n), 占比=f'{n / tot * 100:.2f}%') for k, n in vc.items()])
    pairs = int(sum((n * k * (k - 1) // 2 for k, n in vc.items() if k > 1)))
    n = len(df)
    has_agent = df['刻者结构'].notna()
    has_name = df['刻者_人名'].notna()
    has_geo = df['刻者_地名'].notna()
    funnel = pd.DataFrame([dict(层='明代行', 数量=n, 占上一层='—'), dict(层='有刻者著录', 数量=int(has_agent.sum()), 占上一层=f'{has_agent.sum() / n * 100:.1f}%'), dict(层='其中有人名', 数量=int(has_name.sum()), 占上一层=f'{has_name.sum() / has_agent.sum() * 100:.1f}%'), dict(层='其中有地名文字', 数量=int(has_geo.sum()), 占上一层=f'{has_geo.sum() / has_agent.sum() * 100:.1f}%'), dict(层='刻者人名去重(归一前)', 数量=int(df['刻者_人名'].nunique()), 占上一层='—'), dict(层='刻者堂号去重', 数量=int(df['刻者_堂号'].nunique()), 占上一层='—'), dict(层='地名写法去重', 数量=int(df['刻者_地名'].nunique()), 占上一层='—')])
    return (tri, coop, pairs, funnel)

def scan_names(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df['刻者_人名'].notna()].copy()
    flagged = pd.Series(False, index=d.index)
    for c in EXISTING_FLAGS:
        if c in d.columns:
            flagged |= is_true(d[c])
    rows = []
    for idx, r in d.iterrows():
        name = str(r['刻者_人名'])
        tang = r.get('刻者_堂号')
        geo = r.get('刻者_地名')
        hits = []
        if len(name) <= 2 and any((ch in VERSION_VERB for ch in name)):
            hits.append(('A 版本动词或残字被当作人名', '高'))
        if any((k in name for k in OFFICE_FRAG)):
            hits.append(('B 官署或职衔进入人名', '高'))
        if len(name) >= 2 and name[-1] in TANGHAO_TAIL:
            hits.append(('C 人名末字为堂号通名(切分越界)', '高'))
        if '街' in name or '巷' in name:
            hits.append(('D 街巷级地名进入人名', '高'))
        if pd.notna(geo) and str(geo)[-1] in TANGHAO_TAIL:
            hits.append(('E 地名列实为堂号', '高'))
        if pd.notna(tang) and '氏' in str(tang)[:2]:
            hits.append(('F 堂号以姓氏+氏开头(违反 §2.4 硬约束①)', '高'))
        if len(name) >= 4 and (not name.endswith('氏')) and (not any((k in name for k in NAME_LEN_EXCEPT))):
            hits.append(('G 人名≥4字且不属已知例外', '中'))
        if not hits:
            continue
        rows.append(dict(来源册=r['来源册'], 编号=r['编号'], 版本序号=r['版本序号'], 版本原文=str(r.get('版本原文'))[:80], 刻者_原文=str(r.get('刻者_原文')), 刻者_人名=name, 刻者_地名=geo, 刻者_堂号=tang, 刻者结构=r.get('刻者结构'), 疑点类型='；'.join((h[0] for h in hits)), 置信='高' if any((h[1] == '高' for h in hits)) else '中', 已被现有标记捕获='是' if flagged.loc[idx] else '否', 建议修正='', 依据规则='', 人工确认=''))
    return pd.DataFrame(rows).sort_values(['置信', '疑点类型', '来源册'])
TANGHAO_SUF2 = ['山房', '山館', '山堂', '書院', '書舍', '書塾', '精舍', '書屋', '草堂', '書莊', '書坊', '書林', '書局', '書堂']
TANGHAO_SUF1 = list('堂閣齋樓軒館舍亭房院屋')

def scan_tanghao_length(df: pd.DataFrame) -> pd.DataFrame:
    d = df[df['刻者_堂号'].notna()].copy()
    rows = []
    for _, r in d.iterrows():
        t = str(r['刻者_堂号'])
        note = None
        for s in TANGHAO_SUF2:
            if t.endswith(s):
                note = None if len(t) == 4 else f'2字通名「{s}」应配4字堂号,实为{len(t)}字'
                break
        else:
            for s in TANGHAO_SUF1:
                if t.endswith(s):
                    note = None if len(t) == 3 else f'1字通名「{s}」应配3字堂号,实为{len(t)}字'
                    break
            else:
                note = '末字不属已知通名表(可能是通名表缺口)'
        if note:
            rows.append(dict(来源册=r['来源册'], 编号=r['编号'], 刻者_原文=str(r.get('刻者_原文')), 刻者_地名=r.get('刻者_地名'), 刻者_人名=r.get('刻者_人名'), 刻者_堂号=t, 长度异常=note, 判定归属='', 人工确认=''))
    return pd.DataFrame(rows)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/user-data/uploads')
    ap.add_argument('--out', default='/mnt/user-data/outputs')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    print('【1】读取并合并各册『明代刊刻』工作表')
    df, colmap = load_all(a.src)
    print(f'  合并后 {len(df)} 行\n')
    print('【2】列结构一致性')
    colrep = report_columns(colmap)
    print(colrep.to_string(index=False), '\n')
    print('【3】布尔列取值混用审计')
    brep = audit_bools(df)
    print(brep.to_string(index=False), '\n')
    print('【4】三级计数 / 合作刻书 / 可用性漏斗')
    tri, coop, pairs, funnel = counts(df)
    print(tri.to_string(index=False))
    print(coop.to_string(index=False))
    print(f'  共同刊刻边上限(未去重复人对): {pairs} 条')
    print(funnel.to_string(index=False), '\n')
    print('【5】人名切分疑点扫描')
    susp = scan_names(df)
    uncaught = (susp['已被现有标记捕获'] == '否').sum()
    print(f'  候选 {len(susp)} 条,其中未被现有标记捕获 {uncaught} 条')
    print(susp['疑点类型'].value_counts().to_string(), '\n')
    print('【6】堂号长度探针(通名表缺口)')
    tlen = scan_tanghao_length(df)
    print(f"  堂号非空 {df['刻者_堂号'].notna().sum()} 条,长度不合 §2.4 规律 {len(tlen)} 条")
    print(tlen['长度异常'].value_counts().head(8).to_string(), '\n')
    print('【7】写出')
    df.to_csv(os.path.join(a.out, '01_合并.csv'), index=False, encoding='utf-8-sig')
    with pd.ExcelWriter(os.path.join(a.out, '01_审计汇总.xlsx'), engine='xlsxwriter') as w:
        colrep.to_excel(w, sheet_name='列结构一致性', index=False)
        brep.to_excel(w, sheet_name='布尔列取值混用', index=False)
        tri.to_excel(w, sheet_name='三级计数', index=False)
        coop.to_excel(w, sheet_name='合作刻书', index=False)
        funnel.to_excel(w, sheet_name='可用性漏斗', index=False)
    with pd.ExcelWriter(os.path.join(a.out, '01_人名疑点候选.xlsx'), engine='xlsxwriter') as w:
        susp.to_excel(w, sheet_name='全部疑点', index=False)
        susp[susp['已被现有标记捕获'] == '否'].to_excel(w, sheet_name='未被捕获_优先', index=False)
        tlen.to_excel(w, sheet_name='堂号长度异常', index=False)
    print('  完成')
if __name__ == '__main__':
    main()


# ===== 02_文字归一.py =====
import argparse
import os
import pandas as pd
from opencc import OpenCC
DICT_DIR = '/usr/local/lib/python3.12/dist-packages/opencc/dictionary'
SOURCE_TABLES = ['JPVariants.txt', 'TWVariants.txt', 'HKVariants.txt']
DEFAULT_FIELDS = ['题名', '著者', '刻者_人名', '刻者_堂号', '刻者_書坊名', '刻者_地名', '書林原文', '版本原文']
_T2S = OpenCC('t2s')

def build_variant_table():
    variant2canon, conflicts = ({}, [])
    for fname in SOURCE_TABLES:
        path = os.path.join(DICT_DIR, fname)
        if not os.path.exists(path):
            continue
        with open(path, encoding='utf-8') as fh:
            for line in fh:
                parts = line.rstrip('\n').split('\t')
                if len(parts) < 2:
                    continue
                canon, variants = (parts[0], parts[1].split(' '))
                for v in variants:
                    if v == canon:
                        continue
                    if v in variant2canon and variant2canon[v] != canon:
                        conflicts.append((v, variant2canon[v], canon, fname))
                    else:
                        variant2canon[v] = canon
    ambiguous = {c[0] for c in conflicts}
    clean_table = {v: c for v, c in variant2canon.items() if v not in ambiguous}
    return (clean_table, sorted(ambiguous))

def to_canonical(text, table):
    if pd.isna(text):
        return (text, False)
    out = ''.join((table.get(ch, ch) for ch in str(text)))
    return (out, out != text)

def to_simplified(text):
    if pd.isna(text):
        return (text, False)
    out = _T2S.convert(str(text))
    return (out, out != text)

def run_pipeline(df: pd.DataFrame, fields: list, table: dict):
    stats = []
    for field in fields:
        if field not in df.columns:
            print(f'  跳过「{field}」(不在数据列中)')
            continue
        step1 = df[field].map(lambda t: to_canonical(t, table))
        canon_col, canon_flag = (f'{field}_正字', f'{field}_正字_有改动')
        df[canon_col] = step1.map(lambda r: r[0])
        df[canon_flag] = step1.map(lambda r: r[1])
        step2 = df[canon_col].map(to_simplified)
        simp_col, simp_flag = (f'{field}_简体', f'{field}_简体_有改动')
        df[simp_col] = step2.map(lambda r: r[0])
        df[simp_flag] = step2.map(lambda r: r[1])
        n1, n2 = (int(df[canon_flag].sum()), int(df[simp_flag].sum()))
        stats.append(dict(字段=field, 正字化命中=n1, 正字化占比=f'{n1 / len(df) * 100:.2f}%', 简体转换命中=n2, 简体转换占比=f'{n2 / len(df) * 100:.2f}%'))
    return pd.DataFrame(stats)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/01_合并.csv')
    ap.add_argument('--out', default='/mnt/user-data/outputs')
    ap.add_argument('--fields', default='', help='逗号分隔的字段名,不填则用默认明代刊刻字段清单')
    ap.add_argument('--label', default='', help='输出文件名前缀,不填则从 --src 文件名推断')
    a = ap.parse_args()
    fields = [f.strip() for f in a.fields.split(',') if f.strip()] or DEFAULT_FIELDS
    label = a.label or os.path.splitext(os.path.basename(a.src))[0]
    table, ambiguous = build_variant_table()
    print(f'权威正字表:{len(table)} 条无歧义映射,{len(ambiguous)} 个歧义字已排除:{ambiguous}\n')
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    print(f'读入 {len(df)} 行,处理字段:{fields}\n')
    stat_df = run_pipeline(df, fields, table)
    print('各字段命中统计:')
    print(stat_df.to_string(index=False))
    out_csv = os.path.join(a.out, '02_归一.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    out_xlsx = os.path.join(a.out, '02_归一统计.xlsx')
    with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as w:
        stat_df.to_excel(w, sheet_name='统计', index=False)
        pd.DataFrame(sorted(table.items()), columns=['变体', '正体']).to_excel(w, sheet_name='使用的映射表', index=False)
        pd.DataFrame(ambiguous, columns=['歧义字(未处理,需人工)']).to_excel(w, sheet_name='歧义字', index=False)
    print(f'\n写出:\n  {out_csv}\n  {out_xlsx}')
if __name__ == '__main__':
    main()


# ===== 03_刻者修正候选.py =====
import argparse
import os
import re
import pandas as pd
LEAD_VERB = '刻刊梓印抄鈔钞寫写校輯辑編编撰補补修遞递增續续'
PRINT_WORD = '木活字|銅活字|铜活字|泥活字|活字|藍印|蓝印|朱印|墨印|套印|銅版|铜版|影印|石印|鉛印|铅印|藍色|鈐'
SURNAME_SET = set('趙錢孫李周吳鄭王馮陳褚衛蔣沈韓楊朱秦尤許何呂施張孔曹嚴華金魏陶姜戚謝鄒喻柏水竇章雲蘇潘葛奚范彭郎魯韋昌馬苗鳳花方俞任袁柳酆鮑史唐費廉岑薛雷賀倪湯滕殷羅畢郝鄔安常樂于時傅皮卞齊康伍余元卜顧孟平黄和穆蕭尹姚邵湛汪祁毛禹狄米貝明臧計伏成戴談宋茅龐熊紀舒屈項祝董梁杜阮藍閔席季麻強賈路婁危江童顏郭梅盛林刁鍾徐邱駱高夏蔡田樊胡凌霍虞萬支柯管盧莫經房裘繆解應宗丁宣鄧郁單杭洪包諸左石崔吉鈕龔程嵇邢滑裴陸榮翁荀羊惠甄曲家封芮儲靳松段富焦巴弓侯全郗班仰仲宮寧欒甘厲戎祖武符劉景詹束龍葉幸司黎薄印白蒲邰鄂索咸籍賴卓藺屠蒙池喬陰胥聞莘黨翟譚貢勞姬申堵冉宰雍桑桂濮牛壽邊扈燕冀浦尚農溫別莊晏柴瞿閻連茹習宦艾魚容向古易慎戈廖庾暨居衡步都耿滿弘匡國文寇廣祿闕東歐利越夔隆師聶冷辛那簡饒空曾沙鞠須豐巢關相查后荊游竺權蓋益桓公佘涂丘')
SHOP_SUF = '書舖|書鋪|书铺|書坊|書林|書肆|書業'
OFFICE_SUF = '藩署|布政司|按察司|都司|公署|察院|提舉司|運司|督糧道|儒學|衙門'
STREET_SUF = '街|巷|衙|坊巷|鋪街'
TANG_SUF = ['山房', '山館', '山堂', '書院', '書堂', '書舍', '書塾', '精舍', '書屋', '草堂'] + list('堂閣齋樓軒館舍亭')
DYNASTY = '清初|清代|至清|清康熙|清乾隆|清順治|民國|宋|元代'
SUPPLEMENT = '遞|递|續|续|增'

def tang_expected_len(t: str):
    for s in TANG_SUF:
        if t.endswith(s):
            return (len(s) + 2, s)
    return (None, None)

def build(df: pd.DataFrame) -> pd.DataFrame:
    out = []

    def add(r, ptype, basis, name=None, tang=None, office=None, note='', flag=''):
        out.append(dict(来源册=r['来源册'], 编号=r['编号'], 版本序号=r['版本序号'], 版本原文=str(r.get('版本原文'))[:80], 刻者_原文=str(r.get('刻者_原文')), 原_地名=r.get('刻者_地名'), 原_人名=r.get('刻者_人名'), 原_堂号=r.get('刻者_堂号'), 疑点类型=ptype, 依据规则=basis, 建议_人名=name, 建议_堂号=tang, 建议_官署=office, 建议_附加标记=flag, 说明=note, 人工确认=''))
    for _, r in df.iterrows():
        n = r.get('刻者_人名')
        t = r.get('刻者_堂号')
        if pd.notna(t):
            t = str(t)
            exp, suf = tang_expected_len(t)
            if exp and len(t) > exp:
                extra = t[:len(t) - exp]
                core = t[len(t) - exp:]
                if extra == '等':
                    add(r, 'P9 堂号左边界超长', '§2.4 堂号长度=通名长度+2', tang=core, flag='等人=True', note=f'多出的「{extra}」是等人标记,不属堂号')
                elif extra in ('明', '清', '宋', '元'):
                    newname = str(n) + extra if pd.notna(n) and len(str(n)) <= 2 else n
                    add(r, 'P9 堂号左边界超长', '§2.4 堂号长度=通名长度+2', name=newname, tang=core, note=f'多出的「{extra}」应退还人名(如朱潤+明=朱潤明),不是朝代字')
                else:
                    add(r, 'P9 堂号左边界超长(需人工)', '§2.4 堂号长度=通名长度+2', note=f'多出前缀「{extra}」;可能是真实长堂号(白鹿洞書院)、X氏前缀、或真的切错,机械截断不安全,不给建议')
        if pd.isna(n):
            continue
        n = str(n)
        ver_raw = str(r.get('版本原文') or '')
        if len(n) <= 2 and re.search('刻' + re.escape(n) + '印本', ver_raw):
            add(r, 'P11 印本残字被当人名', '§2.2 版本形式用字非责任者', name='', note=f'「刻{n}印本」中的「{n}」是版本形式用字(彙印/集印/巢印),非人名')
            continue
        raw0 = str(r.get('刻者_原文') or '')
        ver0 = str(r.get('版本原文') or '')
        if raw0 and raw0[0] in LEAD_VERB and (not re.search('[氏]$', n)):
            if re.search(re.escape(n) + '印本', ver0) and len(n) >= 2:
                add(r, 'P1a 实为印者非刻者', '§2.2 刻/印区分', name='', flag=f'印者={n}', note=f'「刻…{n}印本」结构:{n} 是印者不是刻者,刻者信息缺失;人名应移入印者列')
            elif re.search('[書经經史集傳記錄志譜稗郛]', n):
                add(r, 'P1b 动词起首,后接书名', '§2.2 动词不是责任者', name='', note='责任者段以版本动词开头、其后为书名,本条应无刻者,建议留空')
            else:
                add(r, 'P1c 动词起首,性质待定', '§2.2 动词不是责任者', note='原文以版本动词起首但余部性质不明,需人工判断是印者、书名还是残段')
            continue
        m = re.search(PRINT_WORD, n)
        if m:
            rest = re.sub(PRINT_WORD, '', n).strip()
            exp, _ = tang_expected_len(rest)
            add(r, 'P2 排印方式/印法词进入人名', '§2.2 印法材质词剥离(漏收活字系)', name='' if exp else rest if 0 < len(rest) <= 3 else '', tang=rest if exp else None, note=f'剥离「{m.group()}」后余「{rest}」;余部为堂号则归堂号,否则为人名,均不足则留空')
            continue
        m = re.search(SHOP_SUF, n)
        if m:
            tail = n[m.end():]
            add(r, 'P3 坊号后缀进入人名', '§2.4 書林/書坊须先於堂號剥離', name=tail if 0 < len(tail) <= 3 else None, flag='書林标记=True', note=f'剥离坊号「{m.group()}」;坊号本身应进 書坊名/書林原文,不进人名')
            continue
        m = re.search(OFFICE_SUF, n)
        if m:
            idx = n.find(m.group())
            head = n[:idx]
            safe = m.end() == len(n)
            add(r, 'P4 官署通名进入人名', '§2.3 官署须先于人名判定', name=(head if 0 < len(head) <= 3 else '') if safe else None, office=n[idx:] if safe else None, note=f'「{m.group()}」是官署通名;如「王國植福建藩署」应拆为 人名=王國植 + 官署=福建藩署')
            continue
        m = re.search(STREET_SUF, n)
        if m:
            add(r, 'P4b 街巷级地名进入人名', '§2.3 地名须先于人名剥离(L4 街巷层)', note=f'「{m.group()}」是街巷通名;此类地名 §11 尚未决定是否单独处理,先只标记')
            continue
        g0 = r.get('刻者_地名')
        if len(n) == 1 and pd.notna(g0):
            merged = n + str(g0)
            o = str(r.get('刻者_原文') or '')
            if merged not in o:
                merged = None
            if merged and re.search('(府|州|縣|县|衛|卫)$', merged) and (len(merged) <= 5):
                add(r, 'P10 地名被拦腰切断', '地名完整性:单字人名+地名可拼回完整政区', name='', note=f'「{n}」+「{g0}」可拼为「{merged}」,疑为地名被切断,人名应留空')
                continue
        OFFICE_FULL = '(按察使司|按察司|布政使司|布政司|都指揮使司|都司|提舉司|運司|府儒學|縣儒學|州儒學|儒學|府學|州學|縣學|縣署|公署|郡齋)'
        tang0 = str(r.get('刻者_堂号') or '')
        m_off = re.search(OFFICE_FULL, ver_raw)
        if m_off and (re.search('按察|布政|都司|儒學|府學|縣署|公署|運司|提舉司', tang0) or (len(n) <= 1 and re.search(OFFICE_FULL, tang0 + n))):
            head = ver_raw[:m_off.start()]
            head = re.sub('.*?[年間间]', '', head)
            head = re.sub('^[明清宋元]', '', head)
            place = re.search('([\\u4e00-\\u9fff]{2,3})$', head)
            cand = place.group(1) if place else ''
            keep_name = ''
            KNOWN_PROV = {'江西', '廣東', '湖廣', '陕西', '陝西', '山東', '山西', '浙江', '淛江', '福建', '四川', '河南', '雲南', '貴州', '廣西', '南直', '北直', '遼東'}
            if cand and len(cand) >= 2 and (cand[0] in SURNAME_SET) and (cand not in KNOWN_PROV):
                keep_name, cand = (cand, '')
            full = cand + m_off.group(0)
            add(r, 'P12 官署被切或误入堂号', '§2.3 官署独立成列,不入人名/堂号', name=keep_name, tang='', office=full, note=f'官署全称「{full}」应入官署列;人名与堂号均留空(官刻无个人刻者)')
            continue
        if len(n) >= 5:
            m_era = re.match('^(萬至|萬曆至|嘉靖至|天啟至|崇禎至|正德至|弘治至)', n)
            if m_era:
                add(r, 'P13a 年号残段粘在人名前', '§2.1 跨年号纪年须先剥离', name=n[m_era.end():] or '', note=f'「{m_era.group()}」是跨年号纪年残段,应剥离后归年号列')
            else:
                sur_pos = [i for i, ch in enumerate(n) if ch in SURNAME_SET]
                has_verb = re.search('[刻刊梓印抄寫校輯編撰補修及等重續]', n)
                if len(sur_pos) >= 2 and (not has_verb):
                    add(r, 'P13b 多人名未拆', '§2.5 多刻者应拆行', note=f'「{n}」含 {len(sur_pos)} 个姓氏起始位,疑为多人名连写,应拆行')
                else:
                    continue
            continue
        exp, suf = tang_expected_len(n)
        if suf and n.endswith(suf):
            core = n[-exp:] if len(n) >= exp else n
            head = n[:len(n) - len(core)]
            add(r, 'P5 堂号通名进入人名', '§2.4 通名表须长者在前、最长匹配', name=head if 0 < len(head) <= 3 else '', tang=core, note=f'「{suf}」是堂号通名,人名列不应含它')
            continue
        m = re.search(DYNASTY, n)
        if m:
            add(r, 'P6 朝代字进入人名', '§2.5 纯朝代字串不是人名,移入補刻逻辑', name='', flag='跨朝代著录=True', note=f'含朝代字「{m.group()}」,属跨朝代纪年或后代印补残留')
            continue
        m = re.search(SUPPLEMENT, n)
        if m:
            rest = re.sub(SUPPLEMENT, '', n)
            add(r, 'P7 補刻动作词进入人名', '§2.5 遞增/增刻/續刻须剥入補刻逻辑', name=rest if 0 < len(rest) <= 3 else '', note=f'「{m.group()}」是補刻动作;补刻者应进 補刻者 列,不进主刻者')
            continue
        if '等' in n:
            rest = n[:n.index('等')]
            add(r, 'P8 「等」进入人名', '等人应作标记,不进人名', name=rest if 0 < len(rest) <= 3 else None, flag='等人=True', note='「等」表示尚有其他刻者,应置 等人 标记')
    c = pd.DataFrame(out)
    return c.sort_values(['疑点类型', '来源册']) if len(c) else c

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/02_归一.csv')
    ap.add_argument('--out', default='/mnt/user-data/outputs')
    a = ap.parse_args()
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    c = build(df)
    print(f"共生成修正候选 {len(c)} 条,涉及 {c['编号'].nunique()} 个条目\n")
    print(c['疑点类型'].value_counts().sort_index().to_string())
    path = os.path.join(a.out, '03_刻者修正候选表.xlsx')
    with pd.ExcelWriter(path, engine='xlsxwriter') as w:
        c.to_excel(w, sheet_name='修正候选', index=False)
        for p in sorted(c['疑点类型'].unique()):
            c[c['疑点类型'] == p].to_excel(w, sheet_name=p.split()[0], index=False)
    print('\n写出', path)
if __name__ == '__main__':
    main()


# ===== 04_生成去重判断表.py =====
import argparse
import os
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--candidates', default='work/03_刻者修正候选表.xlsx')
    ap.add_argument('--full', default='work/02_归一.csv')
    ap.add_argument('--out', default='/mnt/user-data/outputs')
    a = ap.parse_args()
    c = pd.read_excel(a.candidates, sheet_name='修正候选')
    full = pd.read_csv(a.full, dtype=str, low_memory=False)
    full_counts = full['刻者_原文'].value_counts()
    rows = []
    for s, g in c.groupby('刻者_原文', dropna=True):
        r0 = g.iloc[0]
        sample = full.loc[full['刻者_原文'] == s, '版本原文']
        sample_text = sample.iloc[0] if len(sample) else r0.get('版本原文', '')
        rows.append(dict(刻者_原文=s, 出现频次_候选表内=len(g), 出现频次_全库=int(full_counts.get(s, 0)), 疑点类型='；'.join(sorted(set(g['疑点类型'].dropna()))), 依据规则='；'.join(sorted(set(g['依据规则'].dropna()))), 建议_人名=r0.get('建议_人名'), 建议_堂号=r0.get('建议_堂号'), 建议_官署=r0.get('建议_官署'), 建议_附加标记=r0.get('建议_附加标记'), 样例版本原文=str(sample_text)[:80], 人工_人名='', 人工_堂号='', 人工_地名='', 人工_官署='', 人工_附加标记='', 人工确认状态=''))
    out = pd.DataFrame(rows).sort_values('出现频次_全库', ascending=False)
    path = os.path.join(a.out, '04_去重判断表.xlsx')
    with pd.ExcelWriter(path, engine='xlsxwriter') as w:
        out.to_excel(w, sheet_name='待判断', index=False)
        wb, ws = (w.book, w.sheets['待判断'])
        status_col = out.columns.get_loc('人工确认状态')
        ws.data_validation(1, status_col, len(out), status_col, {'validate': 'list', 'source': ['采纳建议', '人工修正', '保留原文,非错误', '无法判断']})
    print(f'候选表 {len(c)} 行 → 去重后 {len(out)} 个不重复字符串')
    print(f"其中在全库里出现>1次的:{(out['出现频次_全库'] > 1).sum()} 个,合计覆盖 {out['出现频次_全库'].sum()} 行(candidate表本身只覆盖{len(c)}行)")
    print(f'写出:{path}')
if __name__ == '__main__':
    main()


# ===== 05_应用刻者修正.py =====
import argparse
import os
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judged', default='work/04_去重判断表_已填.xlsx')
    ap.add_argument('--full', default='work/02_归一.csv')
    ap.add_argument('--out', default='/mnt/user-data/outputs')
    a = ap.parse_args()
    j = pd.read_excel(a.judged, sheet_name='待判断')
    df = pd.read_csv(a.full, dtype=str, low_memory=False)
    missing_status = j['人工确认状态'].isna() | (j['人工确认状态'] == '')
    if missing_status.any():
        print(f'注意:{missing_status.sum()} 行还没填「人工确认状态」,这些行本次不会被处理:')
        print(j.loc[missing_status, '刻者_原文'].tolist())
        print()

    def resolve(row):
        st = row['人工确认状态']
        if st == '采纳建议':
            return (row['建议_人名'], row['建议_堂号'], row.get('建议_地名'), row['建议_官署'], row['建议_附加标记'], '已复核·采纳建议')
        if st == '人工修正':
            return (row['人工_人名'], row['人工_堂号'], row.get('人工_地名'), row['人工_官署'], row['人工_附加标记'], '已复核·人工修正')
        if st == '保留原文,非错误':
            return (None, None, None, None, None, '已复核·保留原文')
        return (None, None, None, None, None, None)
    resolved = j.apply(resolve, axis=1, result_type='expand')
    resolved.columns = ['人名', '堂号', '地名', '官署', '附加标记', '复核状态']
    lookup = pd.concat([j[['刻者_原文']], resolved], axis=1).set_index('刻者_原文')
    OUT_COLS = ['刻者_人名_复核', '刻者_堂号_复核', '刻者_地名_复核', '刻者_官署_复核', '刻者_附加标记_复核', '复核状态']

    def apply_row(orig):
        if pd.isna(orig) or orig not in lookup.index:
            return pd.Series([None] * 6, index=OUT_COLS)
        vals = lookup.loc[orig]
        return pd.Series(vals.values, index=OUT_COLS)
    applied = df['刻者_原文'].apply(apply_row)
    df = pd.concat([df, applied], axis=1)
    n_touched = df['复核状态'].notna().sum()
    n_corrected = df['复核状态'].isin(['已复核·采纳建议', '已复核·人工修正']).sum()
    print(f'本次广播覆盖 {n_touched} 行(其中产生实际修正结果 {n_corrected} 行,标记为「保留原文」{n_touched - n_corrected} 行)')
    print(f'全库总行数 {len(df)},未被本次处理触及的行 {len(df) - n_touched} 行,原样保留')
    out_csv = os.path.join(a.out, '05_刻者已复核.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'\n写出:{out_csv}')
if __name__ == '__main__':
    main()


# ===== 06_堂号归一与节点拆分.py =====
import argparse
import os
import re
import pandas as pd
REIGNS = [('洪武', 1368, 1398), ('建文', 1399, 1402), ('永樂', 1403, 1424), ('洪熙', 1425, 1425), ('宣德', 1426, 1435), ('正統', 1436, 1449), ('景泰', 1450, 1456), ('天順', 1457, 1464), ('成化', 1465, 1487), ('弘治', 1488, 1505), ('正德', 1506, 1521), ('嘉靖', 1522, 1566), ('隆慶', 1567, 1572), ('萬曆', 1573, 1620), ('泰昌', 1620, 1620), ('天啟', 1621, 1627), ('崇禎', 1628, 1644)]
REIGN_ORDER = {n: i for i, (n, _, _) in enumerate(REIGNS)}

def reign_of(year):
    if pd.isna(year):
        return None
    for n, a, b in REIGNS:
        if a <= year <= b:
            return n
    return '其他'

def build_tang_map(series: pd.Series):
    existing = set(series.dropna().astype(str))
    mapping = {}
    for x in existing:
        if x.endswith('書堂') and len(x) > 2:
            y = x[:-2] + '堂'
            if y in existing:
                mapping[x] = y
    return mapping

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/05_刻者已复核.csv')
    ap.add_argument('--out', default='/mnt/user-data/outputs')
    a = ap.parse_args()
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    tcol = '刻者_堂号_生效' if '刻者_堂号_生效' in df.columns else '刻者_堂号'
    ncol = '刻者_人名_生效' if '刻者_人名_生效' in df.columns else '刻者_人名'
    tang_map = build_tang_map(df[tcol])
    df['刻者_堂号_归一'] = df[tcol].map(lambda t: tang_map.get(t, t) if pd.notna(t) else t)
    n_rows_changed = df[tcol].notna() & (df[tcol] != df['刻者_堂号_归一'])
    print(f'【1】堂号归一:{len(tang_map)} 对映射,影响 {n_rows_changed.sum()} 行')
    for k, v in sorted(tang_map.items()):
        print(f'      {k} → {v}')
    df['_year'] = pd.to_numeric(df['年代_上界'], errors='coerce')
    df['_reign'] = df['_year'].map(reign_of)
    is_generic = df[ncol].astype(str).str.match('^.氏$', na=False)
    notang_seq = {}

    def node_id(r):
        if pd.isna(r[ncol]):
            return None
        if not is_generic.loc[r.name]:
            return r[ncol]
        reign = r['_reign'] if pd.notna(r['_reign']) else '年代不详'
        if pd.isna(r['刻者_堂号_归一']):
            key = r['刻者_人名']
            notang_seq[key] = notang_seq.get(key, 0) + 1
            return f'{r[ncol]}·无堂号·{reign}·{notang_seq[key]:03d}'
        return f"{r[ncol]}·{r['刻者_堂号_归一']}·{reign}"
    df['刻者_节点ID'] = df.apply(node_id, axis=1)
    gen = df[is_generic]
    print(f'\n【2】X氏节点拆分:{len(gen)} 行泛称记录')
    print(f'      拆分前(仅按姓氏):{gen[ncol].nunique()} 个节点')
    print(f"      拆分后(姓氏·堂号·年号):{gen['刻者_节点ID'].nunique()} 个节点")
    parts = gen['刻者_节点ID'].dropna().unique()
    rows = []
    parsed = []
    for p in parts:
        seg = p.split('·')
        if len(seg) == 3:
            parsed.append((seg[0], seg[1], seg[2], p))
    for i in range(len(parsed)):
        for j in range(i + 1, len(parsed)):
            s1, t1, r1, p1 = parsed[i]
            s2, t2, r2, p2 = parsed[j]
            if s1 == s2 and t1 == t2 and (r1 in REIGN_ORDER) and (r2 in REIGN_ORDER):
                if abs(REIGN_ORDER[r1] - REIGN_ORDER[r2]) == 1:
                    rows.append(dict(节点A=p1, 节点B=p2, 姓氏=s1, 堂号=t1, 年号A=r1, 年号B=r2, 说明='同姓氏+同堂号+相邻年号,疑为同一实体被改元线切开'))
    merge_cand = pd.DataFrame(rows)
    print(f'      疑似同一实体(相邻年号)合并候选:{len(merge_cand)} 对')
    out_csv = os.path.join(a.out, '06_节点化.csv')
    df.drop(columns=['_year']).to_csv(out_csv, index=False, encoding='utf-8-sig')
    out_xlsx = os.path.join(a.out, '06_节点报告.xlsx')
    with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as w:
        pd.DataFrame(sorted(tang_map.items()), columns=['原写法', '归一为']).to_excel(w, sheet_name='堂号归一映射', index=False)
        node_stat = gen.groupby('刻者_节点ID').size().reset_index(name='记录数').sort_values('记录数', ascending=False)
        node_stat.to_excel(w, sheet_name='X氏节点清单', index=False)
        if len(merge_cand):
            merge_cand.to_excel(w, sheet_name='疑似同一实体_待合并', index=False)
    print(f'\n写出:\n  {out_csv}\n  {out_xlsx}')
if __name__ == '__main__':
    main()


# ===== 07_错字候选_全局近邻.py =====
import argparse
import os
from collections import defaultdict
from itertools import combinations
import pandas as pd
import numpy as np
from hanzi_chaizi import HanziChaizi
from strokes.strokes import strokes as _stroke_count
_HC = HanziChaizi()
_COMP_CACHE: dict = {}
_STROKE_CACHE: dict = {}
SIM_THRESHOLD = 0.65
from PIL import Image, ImageDraw, ImageFont
_FONT_PATH = '/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc'
_FONT = None
try:
    _FONT = ImageFont.truetype(_FONT_PATH, 80, index=3)
except Exception:
    pass
_GLYPH_CACHE: dict = {}
PIXEL_IOU_THRESHOLD = 0.3

def _render(ch: str, canvas: int=100):
    if ch not in _GLYPH_CACHE:
        img = Image.new('L', (canvas, canvas), color=255)
        d = ImageDraw.Draw(img)
        bbox = d.textbbox((0, 0), ch, font=_FONT)
        w, h = (bbox[2] - bbox[0], bbox[3] - bbox[1])
        d.text(((canvas - w) / 2 - bbox[0], (canvas - h) / 2 - bbox[1]), ch, font=_FONT, fill=0)
        _GLYPH_CACHE[ch] = np.array(img) < 128
    return _GLYPH_CACHE[ch]

def pixel_iou(a: str, b: str) -> float:
    if _FONT is None:
        return 0.0
    A, B = (_render(a), _render(b))
    union = (A | B).sum()
    return (A & B).sum() / union if union else 0.0
SIM_WEIGHT_COMPONENT = 0.5
SIM_WEIGHT_STROKE = 0.5
_STROKE_GROUPS = []
_CONFUSABLE_CACHE: dict = {}
try:
    with open(os.path.join(os.path.dirname(__file__), 'ocr_data', 'same_stroke.txt'), encoding='utf-8') as _sf:
        for _line in _sf:
            _chars = _line.strip().split('\t')
            if len(_chars) > 1:
                _STROKE_GROUPS.append(set(_chars))
except FileNotFoundError:
    pass

def is_curated_confusable(a: str, b: str) -> bool:
    key = (a, b)
    if key not in _CONFUSABLE_CACHE:
        sa, sb = (_CC.convert(a), _CC.convert(b))
        _CONFUSABLE_CACHE[key] = any((sa in g and sb in g for g in _STROKE_GROUPS))
    return _CONFUSABLE_CACHE[key]
import jieba
from opencc import OpenCC
_CC = OpenCC('t2s')
_WORD_FREQ: dict = {}
_JIEBA_DICT_PATH = jieba.get_dict_file().name
with open(_JIEBA_DICT_PATH, encoding='utf-8') as _f:
    for _line in _f:
        _parts = _line.split()
        if len(_parts) >= 2:
            _WORD_FREQ[_parts[0]] = _WORD_FREQ.get(_parts[0], 0) + int(_parts[1])

def word_freq(s: str) -> int:
    return _WORD_FREQ.get(_CC.convert(s), 0)

def is_rare_char(ch: str) -> bool:
    return ord(ch) > 65535
GENRE_WORDS = set('集詩文詞賦記傳志錄書全選抄類編考纂述略注說经經解義訓疏前後外別續正附上中下續補遺三四五六七八九十初二')
TANGHAO_TAIL = set('堂閣齋樓軒房館院舍亭莊局林坊寺庵社報觀祠塾')
TRIVIAL_STROKES = set('一丨丿丶乛乙丷')

def _components(ch: str) -> set:
    if ch not in _COMP_CACHE:
        try:
            c = _HC.query(ch)
            comps = set(c) if c else {ch}
            meaningful = comps - TRIVIAL_STROKES
            _COMP_CACHE[ch] = meaningful if meaningful else comps
        except Exception:
            _COMP_CACHE[ch] = {ch}
    return _COMP_CACHE[ch]

def _stroke(ch: str):
    if ch not in _STROKE_CACHE:
        try:
            _STROKE_CACHE[ch] = _stroke_count(ch)
        except Exception:
            _STROKE_CACHE[ch] = None
    return _STROKE_CACHE[ch]

def char_similarity(a: str, b: str):
    if is_curated_confusable(a, b):
        return (1.0, '权威表', True)
    A, B = (_components(a), _components(b))
    comp_sim = len(A & B) / len(A | B) if A | B else 0.0
    heuristic = 0.0
    if comp_sim > 0:
        sa, sb = (_stroke(a), _stroke(b))
        stroke_sim = 1 - abs(sa - sb) / max(sa, sb, 1) if sa and sb else 0.5
        heuristic = SIM_WEIGHT_COMPONENT * comp_sim + SIM_WEIGHT_STROKE * stroke_sim
    if heuristic >= SIM_THRESHOLD:
        return (heuristic, '启发式', True)
    iou = pixel_iou(a, b)
    if iou >= PIXEL_IOU_THRESHOLD:
        return (iou, f'像素重叠{iou * 100:.0f}%', True)
    return (max(heuristic, iou), '均未达标', False)

def find_substitution_pairs(values: set) -> set:
    buckets = defaultdict(list)
    for v in values:
        for i in range(len(v)):
            key = (len(v), i, v[:i] + '\x00' + v[i + 1:])
            buckets[key].append(v)
    pairs = set()
    for vs in buckets.values():
        vs = list(set(vs))
        if len(vs) < 2:
            continue
        for a, b in combinations(vs, 2):
            pairs.add(tuple(sorted((a, b))))
    return pairs

def find_indel_pairs(values: set) -> set:
    by_len = defaultdict(set)
    for v in values:
        by_len[len(v)].add(v)
    pairs = set()
    for L, vs in by_len.items():
        shorter = by_len.get(L - 1)
        if not shorter:
            continue
        for v in vs:
            for i in range(len(v)):
                cand = v[:i] + v[i + 1:]
                if cand in shorter and cand != v:
                    pairs.add((cand, v))
    return pairs

def is_surname_swap(a: str, b: str) -> bool:
    return len(a) == 2 and len(b) == 2 and (a[1] == b[1] == '氏') and (a[0] != b[0])

def diff_detail(x: str, y: str):
    if len(x) == len(y):
        diff = [i for i in range(len(x)) if x[i] != y[i]]
        return ('substitution', (x[diff[0]], y[diff[0]]), diff[0]) if len(diff) == 1 else (None, None, None)
    short, long_ = (x, y) if len(x) < len(y) else (y, x)
    if len(long_) - len(short) != 1:
        return (None, None, None)
    i = j = 0
    inserted = pos = None
    while j < len(long_):
        if i < len(short) and short[i] == long_[j]:
            i += 1
            j += 1
        elif inserted is None:
            inserted = long_[j]
            pos = j
            j += 1
        else:
            return (None, None, None)
    return ('indel', inserted, pos) if inserted is not None else (None, None, None)

def scan_field(df: pd.DataFrame, field: str, id_field: str='编号', context_fields=()) -> pd.DataFrame:
    s = df[field].dropna().astype(str)
    s = s[s.str.len() >= 2]
    freq = s.value_counts()
    values = set(freq.index)
    sub_pairs = find_substitution_pairs(values)
    ind_pairs = find_indel_pairs(values)
    print(f'  [{field}] 唯一值 {len(values)}  替换类候选 {len(sub_pairs)}  插删类候选 {len(ind_pairs)}')
    ctx_lookup = {}
    if context_fields:
        for v, g in df[df[field].notna()].groupby(field):
            ctx_lookup[v] = {c: set(g[c].dropna().unique()[:5]) for c in context_fields}
    rows = []

    def add(a, b, dtype, extra_or_chars, pos=None):
        fa, fb = (int(freq.get(a, 0)), int(freq.get(b, 0)))
        major, minor = (a, b) if fa >= fb else (b, a)
        fmaj, fmin = (max(fa, fb), min(fa, fb))
        ids_a = df.loc[df[field] == a, id_field].head(3).tolist()
        ids_b = df.loc[df[field] == b, id_field].head(3).tolist()
        evid = ''
        if context_fields:
            ca, cb = (ctx_lookup.get(a, {}), ctx_lookup.get(b, {}))
            shared = [c for c in context_fields if ca.get(c) and cb.get(c) and ca[c] & cb[c]]
            if shared:
                evid = '、'.join(shared) + ' 相同'
        if is_surname_swap(a, b):
            verdict = '存疑(姓氏不同,非形近错字——部件重合算法对姓氏字不可靠,已硬性排除)'
            simtxt = '—(姓氏,不适用)'
        elif dtype == 'substitution' and (is_rare_char(extra_or_chars[0]) or is_rare_char(extra_or_chars[1])):
            rare = extra_or_chars[0] if is_rare_char(extra_or_chars[0]) else extra_or_chars[1]
            verdict = f'高置信(「{rare}」为生僻扩展字,几乎必为异常输入,不需形近佐证)'
            simtxt = '—(生僻字,直接判定)'
        elif dtype == 'substitution':
            sim, sim_src, passed = char_similarity(*extra_or_chars)
            if not passed:
                verdict = f'排除(「{extra_or_chars[0]}/{extra_or_chars[1]}」形近仅{sim * 100:.0f}%,{sim_src})'
            else:
                fA, fB = (word_freq(a), word_freq(b))
                if fA > 0 and fB > 0:
                    verdict = f'存疑(双方均为已知常用词——「{a}」词频{fA}、「{b}」词频{fB},大概率是两个真实不同的词,非错字)'
                else:
                    dict_note = ''
                    if fA == 0 and fB > 0:
                        dict_note = f',且「{a}」未见于常用词典,佐证「{b}」更可能正确'
                    elif fB == 0 and fA > 0:
                        dict_note = f',且「{b}」未见于常用词典,佐证「{a}」更可能正确'
                    is_pixel_only = sim_src.startswith('像素重叠')
                    if is_pixel_only and (not evid):
                        verdict = f'中置信(形近{sim * 100:.0f}%[{sim_src}]但无外部佐证,人名/藩府类专名开放度高,需人工核实是否为不同的真实个体{dict_note})'
                    else:
                        verdict = f'高置信(形近{sim * 100:.0f}%[{sim_src}],频次悬殊≥3倍{dict_note})' if fmin and fmaj / fmin >= 3 else f'中置信(形近{sim * 100:.0f}%[{sim_src}],频次接近或未共现,需人工{dict_note})'
            simtxt = f'{sim * 100:.0f}%[{sim_src}]'
        else:
            extra_char = extra_or_chars
            is_prefix = pos == 0
            if is_rare_char(extra_char):
                verdict = f'高置信(插入字「{extra_char}」为生僻扩展字,几乎必为异常输入)'
            elif extra_char in GENRE_WORDS:
                verdict = f'低置信(插入字「{extra_char}」属体裁/结构词,大概率是不同的书/卷,非错字)'
            elif is_prefix:
                verdict = f'存疑(「{extra_char}」是前缀插入,大概率是地名/朝代/姓氏修饰词,非错字)'
            elif field == '题名' and (not evid):
                verdict = '中置信(插删类,无著者佐证支撑,书名后缀词几乎开放,需人工核实是否为独立版本)'
            else:
                verdict = '高置信(插删类,非前缀,插入字非结构词,频次悬殊≥3倍)' if fmin and fmaj / fmin >= 3 else '中置信(插删类,非前缀,插入字非结构词,需人工)'
            simtxt = '—(插入/删除)'
        rows.append(dict(字段=field, 写法A=a, 频次A=fa, 写法B=b, 频次B=fb, 差异类型=dtype, 形近度=simtxt, 写法A_词典词频=word_freq(a), 写法B_词典词频=word_freq(b), 疑似正确写法=major if verdict.startswith(('高置信', '中置信')) else '', 疑似讹字=minor if verdict.startswith(('高置信', '中置信')) else '', 判定=verdict, 外部佐证=evid, 样例编号A=','.join(map(str, ids_a)), 样例编号B=','.join(map(str, ids_b)), 建议采用='', 人工确认=''))
    for a, b in sub_pairs:
        dtype, chars, pos = diff_detail(a, b)
        if dtype == 'substitution':
            add(a, b, 'substitution', chars, pos)
    for a, b in ind_pairs:
        dtype, ch, pos = diff_detail(a, b)
        if dtype == 'indel':
            add(a, b, 'indel', ch, pos)
    out = pd.DataFrame(rows)
    if len(out) == 0:
        return out
    out['_minor'] = out.apply(lambda r: r['写法B'] if r['频次A'] >= r['频次B'] else r['写法A'], axis=1)
    amb_keys = set(out.loc[out['判定'].str.startswith('高置信'), '_minor'].pipe(lambda s: out.loc[s.index].groupby('_minor').filter(lambda g: len(g) > 1))['_minor'])
    is_amb = out['_minor'].isin(amb_keys) & out['判定'].str.startswith('高置信')
    out.loc[is_amb, '判定'] = '存疑(一对多歧义:低频写法同时接近≥2个不同高频写法,不可径行归一)'
    if field == '刻者_人名':
        fam = (out['差异类型'] == 'indel') & out['写法B'].astype(str).str.endswith('家') & out['判定'].str.startswith('高置信')
        if fam.sum() >= 3:
            out.loc[fam, '判定'] = '存疑(「+家」后缀横跨多个姓氏系统性出现,疑为「家塾/家刻」被截断,非错字)'
    out = out.drop(columns=['_minor'])
    return out.sort_values(['判定', '字段'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/06_节点化.csv')
    ap.add_argument('--out', default='/mnt/user-data/outputs')
    a = ap.parse_args()
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    print('全局近邻扫描(不依赖分组键,形近门槛 >{:.0%})'.format(SIM_THRESHOLD))
    r_title = scan_field(df, '题名', context_fields=('著者',))
    r_tang = scan_field(df, '刻者_堂号', context_fields=('刻者_人名', '刻者_書坊名'))
    r_name = scan_field(df, '刻者_人名', context_fields=('刻者_堂号', '刻者_書坊名'))
    r_shop = scan_field(df, '刻者_書坊名', context_fields=('刻者_人名',))
    allc = pd.concat([r_title, r_tang, r_name, r_shop], ignore_index=True)
    allc['判定简'] = allc['判定'].str.extract('^([^(（]+)')
    print('\n汇总:')
    print(allc['判定简'].value_counts().to_string())
    high = allc[allc['判定'].str.startswith('高置信')]
    path = os.path.join(a.out, '07_错字候选.xlsx')
    with pd.ExcelWriter(path, engine='xlsxwriter') as w:
        allc.to_excel(w, sheet_name='全部候选', index=False)
        high.to_excel(w, sheet_name='高置信_优先', index=False)
        for f, part in [('题名', r_title), ('堂号', r_tang), ('人名', r_name), ('書坊', r_shop)]:
            part.to_excel(w, sheet_name=f, index=False)
    print(f'\n高置信 {len(high)} 条,写出 {path}')
if __name__ == '__main__':
    main()


# ===== 08_刻书考结构化.py =====
import argparse
import glob
import os
import re
import pandas as pd
from opencc import OpenCC
_T2S = OpenCC('t2s')
FILES = {'北京内府': '明代北京内府刊本目录.xlsx', '其他省': '书名-作者-刊刻时间.xlsx', '金陵': '金陵刊本文献目录.xlsx'}
VER_TYPES = ['刊本', '刻本', '印本', '重刊本', '递修本', '活字本', '套印本', '抄本', '写本']
PROVINCES = ['北京市', '上海市', '天津市', '重庆市', '河北省', '山西省', '辽宁省', '吉林省', '黑龙江省', '江苏省', '浙江省', '安徽省', '福建省', '江西省', '山东省', '河南省', '湖北省', '湖南省', '广东省', '广西', '海南省', '四川省', '贵州省', '云南省', '陕西省', '甘肃省', '青海省', '宁夏', '新疆', '西藏', '内蒙古']

def to_simp(x):
    return _T2S.convert(str(x)) if pd.notna(x) else x

def split_title(s):
    if pd.isna(s):
        return pd.Series([None] * 4)
    text = str(s).strip()
    ver = next((v for v in VER_TYPES if text.endswith(v)), None)
    m_era = re.search('(明[^\\s]{0,3}(?:洪武|建文|永乐|永樂|洪熙|宣德|正统|正統|景泰|天顺|天順|成化|弘治|正德|嘉靖|隆庆|隆慶|万历|萬曆|泰昌|天启|天啟|崇祯|崇禎)(?:[元一二三四五六七八九十百]+年)?)', text)
    era = m_era.group(1) if m_era else None
    m_juan = re.search('([元一二三四五六七八九十百千]+卷)', text)
    juan = m_juan.group(1) if m_juan else None
    seg = text[:m_era.start()].strip() if m_era else text
    m_au = re.search('(明|元|宋|唐|清|北魏|南朝)?([^\\s]{2,4})(撰|编|輯|辑|注|校)$', seg)
    if m_au:
        seg = seg[:m_au.start()].strip()
    parts = re.findall('([^\\s]+?)([元一二三四五六七八九十百千]+卷)', seg)
    if parts:
        pure = '；'.join((p[0] for p in parts if p[0]))
        juan = '；'.join((p[1] for p in parts))
    else:
        pure = seg.split(' ')[0].strip()
    return pd.Series([pure or None, juan, era, ver])

def split_place(s):
    if pd.isna(s):
        return pd.Series([None] * 3)
    text = str(s).strip()
    prov = next((p for p in PROVINCES if text.startswith(p)), None)
    rest = text[len(prov):] if prov else text
    fine = None
    m = re.match('(.{2,3}[府州縣县])(.+)', rest)
    if m:
        rest, fine = (m.group(1), m.group(2))
    elif len(rest) > 3:
        m2 = re.match('(.{2})(.{2,})', rest)
        if m2:
            rest, fine = (m2.group(1), m2.group(2))
    return pd.Series([prov, rest or None, fine])

def split_bio(s):
    if pd.isna(s):
        return pd.Series([None] * 6)
    text = re.sub('\\s+', '', str(s))
    name = re.split('[，,。]', text)[0] or None
    m_zi = re.search('字([^\\s，,。]{1,4})', text)
    m_hao = re.search('号([^\\s，,。]{1,5})', text)
    m_ji = re.search('[，,]([^，,。]{2,15}?)人(?:[。，,]|$)', text)
    m_gm = re.search('((?:洪武|建文|永乐|洪熙|宣德|正统|景泰|天顺|成化|弘治|正德|嘉靖|隆庆|万历|泰昌|天启|崇祯)[元一二三四五六七八九十百]*年?(?:进士|举人|贡生|诸生))', text)
    office = None
    if m_gm:
        tail = text[m_gm.end():].lstrip('，,。')
        office = re.split('[。]', tail)[0] or None
        if office and len(office) > 30:
            office = office[:30]
    return pd.Series([name, m_zi.group(1) if m_zi else None, m_hao.group(1) if m_hao else None, m_ji.group(1) if m_ji else None, m_gm.group(1) if m_gm else None, office])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/user-data/uploads')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frames = []
    for label, fname in FILES.items():
        path = os.path.join(a.src, fname)
        if not os.path.exists(path):
            print(f'  跳过(未找到):{fname}')
            continue
        d = pd.read_excel(path, dtype=str)
        d = d[[c for c in d.columns if not str(c).startswith('Unnamed')]]
        d.rename(columns={'书坊主（书坊）': '书坊'}, inplace=True)
        d['来源汇编'] = label
        frames.append(d)
        print(f'  {label:8s} {len(d):5d} 行')
    k = pd.concat(frames, ignore_index=True)
    print(f'\n合并 {len(k)} 行')
    CORE = [c for c in ['书名', '作者', '书坊', '书坊所在地', '刊刻时间', '书坊主姓名与信息'] if c in k.columns]
    blank = k[CORE].isna().all(axis=1)
    if blank.any():
        print(f'剔除分省录入用的空白分隔行:{int(blank.sum())} 行')
        k = k[~blank].reset_index(drop=True)
        print(f'实际记录 {len(k)} 行')
    for c in ['书名', '作者', '书坊', '书坊所在地', '刊刻时间', '书坊主姓名与信息']:
        if c in k.columns:
            k[c + '_简'] = k[c].map(to_simp)
    print('繁简归一完成(新增 _简 列,原列不动)')
    k[['书名_纯', '书名_卷数', '书名_纪年', '书名_版本类型']] = k['书名_简'].apply(split_title)
    print(f"A 书名拆解: 纯书名 {k['书名_纯'].notna().sum()}, 卷数 {k['书名_卷数'].notna().sum()}, 纪年 {k['书名_纪年'].notna().sum()}, 版本类型 {k['书名_版本类型'].notna().sum()}")
    k[['地点_省', '地点_府县', '地点_细']] = k['书坊所在地_简'].apply(split_place)
    print(f"B 地点拆解: 有省级 {k['地点_省'].notna().sum()}, 府县 {k['地点_府县'].notna().sum()}, 更细 {k['地点_细'].notna().sum()}")
    k[['坊主_姓名', '坊主_字', '坊主_号', '坊主_籍贯', '坊主_功名', '坊主_官职']] = k['书坊主姓名与信息_简'].apply(split_bio)
    print(f"C 传记拆解: 姓名 {k['坊主_姓名'].notna().sum()}, 字 {k['坊主_字'].notna().sum()}, 号 {k['坊主_号'].notna().sum()}, 籍贯 {k['坊主_籍贯'].notna().sum()}, 功名 {k['坊主_功名'].notna().sum()}")
    out_csv = os.path.join(a.out, '08_刻书考_结构化.csv')
    k.to_csv(out_csv, index=False, encoding='utf-8-sig')
    out_xlsx = os.path.join(a.out, '08_刻书考_结构化报告.xlsx')
    with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as w:
        k.head(300).to_excel(w, sheet_name='样例300行', index=False)
        k['地点_省'].value_counts(dropna=False).reset_index().rename(columns={'index': '省', '地点_省': '记录数'}).to_excel(w, sheet_name='省级分布', index=False)
        k['地点_府县'].value_counts().head(100).reset_index().to_excel(w, sheet_name='府县分布Top100', index=False)
    print(f'\n写出:\n  {out_csv}\n  {out_xlsx}')
if __name__ == '__main__':
    main()


# ===== 09_书名匹配.py =====
import argparse
import os
import re
import pandas as pd
from rapidfuzz import fuzz, process
MODERN_MARKERS = ['省', '市', '区', '自治区', '特别行政区']
MING_MARKERS = ['府', '州', '县', '縣', '衛', '所', '布政司']

def flag_modern(place):
    if pd.isna(place):
        return None
    s = str(place)
    return any((m in s for m in MODERN_MARKERS))

def norm_title(t):
    if pd.isna(t):
        return None
    s = re.sub('[\\s\\u3000,，。、;；:：()（）\\[\\]【】\\u2018\\u2019\\u201c\\u201d\'\\"]', '', str(t))
    s = re.sub('^(新刊|新編|新编|重刊|重編|重编|重刻|校正|新鍥|新锲|鼎鍥|鼎锲|精選|精选)', '', s)
    return s or None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zongmu', default='/mnt/user-data/outputs/明代刊刻_21册合并_归一.csv')
    ap.add_argument('--kaoshu', default='work/08_刻书考_结构化.csv')
    ap.add_argument('--out', default='work')
    ap.add_argument('--fuzzy-threshold', type=int, default=82, help='模糊匹配阈值(0-100),默认82,较常规90放宽')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z = pd.read_csv(a.zongmu, dtype=str, low_memory=False)
    k = pd.read_csv(a.kaoshu, dtype=str, low_memory=False)
    k['地名_现代整理'] = k['书坊所在地_简'].map(flag_modern)
    n_mod = (k['地名_现代整理'] == True).sum()
    n_has = k['书坊所在地_简'].notna().sum()
    print(f'【一】现代整理污染标记')
    print(f'    有地名记录 {n_has},其中含现代政区通名(省/市/区)的 {n_mod} 条 ({n_mod / n_has * 100:.1f}%) → 已标 `地名_现代整理=True`')
    print(f'    仅含明代通名或纯雅称的 {n_has - n_mod} 条,可作原始著录使用')
    ex = k[k['地名_现代整理'] == True]['书坊所在地_简'].value_counts().head(6)
    print(f'    污染样例:{dict(ex)}')
    zt_col = '题名_简' if '题名_简' in z.columns else '题名'
    z['_t'] = z[zt_col].map(norm_title)
    k['_titles'] = k['书名_纯'].map(lambda s: [norm_title(x) for x in str(s).split('；')] if pd.notna(s) else [])
    k_exp = k.explode('_titles').rename(columns={'_titles': '_t'})
    k_exp = k_exp[k_exp['_t'].notna() & (k_exp['_t'] != '')]
    z_titles = sorted(set(z['_t'].dropna()))
    k_titles = sorted(set(k_exp['_t'].dropna()))
    print(f'\n【二】书名匹配')
    print(f'    总目不重复书名 {len(z_titles)},刻书考不重复书名 {len(k_titles)}')
    zset, kset = (set(z_titles), set(k_titles))
    exact = zset & kset
    print(f'    L1 精确匹配:{len(exact)} 个书名')
    MIN_LEN, MIN_RATIO = (4, 0.5)
    remain_k = [t for t in k_titles if t not in exact]
    contain = {}
    z_sorted = sorted([t for t in zset if len(t) >= MIN_LEN], key=len, reverse=True)
    for kt in remain_k:
        if len(kt) < MIN_LEN:
            continue
        best = None
        for zt in z_sorted:
            if kt in zt or zt in kt:
                ratio = min(len(kt), len(zt)) / max(len(kt), len(zt))
                if ratio >= MIN_RATIO:
                    best = zt
                    break
        if best:
            contain[kt] = best
    print(f'    L2 包含匹配:{len(contain)} 个(两侧均≥{MIN_LEN}字、长度比≥{MIN_RATIO})')
    remain_k2 = [t for t in remain_k if t not in contain and len(t) >= 3]
    fuzzy = {}
    if remain_k2:
        res = process.cdist(remain_k2, z_titles, scorer=fuzz.ratio, score_cutoff=a.fuzzy_threshold, workers=-1)
        for i, row in enumerate(res):
            j = row.argmax()
            if row[j] >= a.fuzzy_threshold:
                fuzzy[remain_k2[i]] = (z_titles[j], int(row[j]))
    print(f'    L3 模糊匹配(阈值{a.fuzzy_threshold}):{len(fuzzy)} 个')
    total = len(exact) + len(contain) + len(fuzzy)
    print(f'    合计命中 {total}/{len(k_titles)} = {total / len(k_titles) * 100:.1f}% 的刻书考书名')
    rows = []
    for kt in k_titles:
        if kt in exact:
            lvl, zt, score = ('L1精确', kt, 100)
        elif kt in contain:
            lvl, zt, score = ('L2包含', contain[kt], None)
        elif kt in fuzzy:
            lvl, zt, score = ('L3模糊', fuzzy[kt][0], fuzzy[kt][1])
        else:
            lvl, zt, score = ('未匹配', None, None)
        sub = k_exp[k_exp['_t'] == kt].iloc[0]
        rows.append(dict(刻书考书名=kt, 匹配层级=lvl, 总目题名=zt, 相似度=score, 刻书考_书坊=sub.get('书坊_简'), 刻书考_所在地=sub.get('书坊所在地_简'), 地名_现代整理=sub.get('地名_现代整理'), 刻书考_坊主姓名=sub.get('坊主_姓名'), 刻书考_坊主籍贯=sub.get('坊主_籍贯'), 刻书考_纪年=sub.get('书名_纪年'), 来源汇编=sub.get('来源汇编')))
    m = pd.DataFrame(rows)
    out_csv = os.path.join(a.out, '09_书名匹配结果.csv')
    m.to_csv(out_csv, index=False, encoding='utf-8-sig')
    out_xlsx = os.path.join(a.out, '09_书名匹配报告.xlsx')
    with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as w:
        m['匹配层级'].value_counts().reset_index().to_excel(w, sheet_name='匹配层级统计', index=False)
        m[m['匹配层级'] != '未匹配'].to_excel(w, sheet_name='已匹配', index=False)
        m[m['匹配层级'] == '未匹配'].to_excel(w, sheet_name='未匹配', index=False)
        k[k['地名_现代整理'] == True]['书坊所在地_简'].value_counts().reset_index().to_excel(w, sheet_name='现代整理地名清单', index=False)
    print(f'\n写出:\n  {out_csv}\n  {out_xlsx}')
if __name__ == '__main__':
    main()


# ===== 10_联合匹配.py =====
import argparse
import os
import re
import pandas as pd
from opencc import OpenCC
from rapidfuzz import fuzz
_T2S = OpenCC('t2s')
NON_TITLE = ['不分卷', '附录', '附錄', '卷首', '卷末', '补遗', '補遺']

def simp(x):
    return _T2S.convert(str(x)) if pd.notna(x) else None

def norm_title(t):
    if pd.isna(t):
        return None
    s = re.sub('[\\s\\u3000,，。、;；:：()（）\\[\\]【】]', '', str(t))
    for w in NON_TITLE:
        s = s.replace(w, '')
    s = re.sub('^(新刊|新編|新编|重刊|重編|重编|重刻|校正|新鍥|新锲|鼎鍥|鼎锲|精選|精选)', '', s)
    return s or None

def norm_person(p):
    if pd.isna(p):
        return None
    s = simp(p)
    s = re.sub('[\\s\u3000]', '', s)
    return s or None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--zongmu', default='/mnt/user-data/outputs/明代刊刻_21册合并_归一.csv')
    ap.add_argument('--kaoshu', default='work/08_刻书考_结构化.csv')
    ap.add_argument('--titlematch', default='work/09_书名匹配结果.csv')
    ap.add_argument('--out', default='work')
    ap.add_argument('--person-fuzzy', type=int, default=80)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    z = pd.read_csv(a.zongmu, dtype=str, low_memory=False)
    k = pd.read_csv(a.kaoshu, dtype=str, low_memory=False)
    tm = pd.read_csv(a.titlematch, dtype=str, low_memory=False)
    zt_col = '题名_简' if '题名_简' in z.columns else '题名'
    z['_t'] = z[zt_col].map(norm_title)
    z['_person'] = z.get('刻者_人名_简', z.get('刻者_人名')).map(norm_person)
    z['_tang'] = z.get('刻者_堂号_简', z.get('刻者_堂号')).map(norm_person)
    z_idx = z[z['_t'].notna()].groupby('_t')
    k['_titles'] = k['书名_纯'].map(lambda s: [norm_title(x) for x in str(s).split('；')] if pd.notna(s) else [])
    ke = k.explode('_titles').rename(columns={'_titles': '_t'})
    ke = ke[ke['_t'].notna() & (ke['_t'] != '')]
    ke['_person'] = ke['坊主_姓名'].map(norm_person)
    ke['_shop'] = ke['书坊_简'].map(norm_person)
    matched_titles = set(tm[tm['匹配层级'] != '未匹配']['刻书考书名'].dropna())
    title_map = dict(zip(tm['刻书考书名'], tm['总目题名']))
    rows = []
    n_title_only = 0
    for _, r in ke.iterrows():
        kt = r['_t']
        if kt not in matched_titles:
            continue
        zt = title_map.get(kt)
        if pd.isna(zt) or zt not in z_idx.groups:
            continue
        cands = z_idx.get_group(zt)
        kp, ks = (r['_person'], r['_shop'])
        best = None
        for _, c in cands.iterrows():
            zp, ztg = (c['_person'], c['_tang'])
            lvl = score = None
            if kp and zp and (kp == zp):
                lvl, score = ('A 书名+人名精确', 100)
            elif ks and (ztg and ks == ztg or (zp and ks == zp)):
                lvl, score = ('B 书名+堂号书坊精确', 100)
            elif kp and zp:
                s = fuzz.ratio(kp, zp)
                if s >= a.person_fuzzy:
                    lvl, score = ('C 书名+人名形近', int(s))
            if lvl and (best is None or score > best[1]):
                best = (lvl, score, c)
        if best is None:
            n_title_only += 1
            continue
        lvl, score, c = best
        rows.append(dict(匹配等级=lvl, 相似度=score, 书名=kt, 总目_编号=c.get('编号'), 总目_题名=c.get(zt_col), 总目_刻者人名=c.get('刻者_人名'), 总目_堂号=c.get('刻者_堂号'), 总目_地名=c.get('刻者_地名'), 总目_年代=c.get('年代_上界'), 刻书考_坊主=r.get('坊主_姓名'), 刻书考_书坊=r.get('书坊_简'), 刻书考_籍贯=r.get('坊主_籍贯'), 刻书考_坊址=r.get('书坊所在地_简'), 刻书考_省=r.get('地点_省'), 刻书考_府县=r.get('地点_府县'), 地名_现代整理=r.get('地名_现代整理'), 刻书考_纪年=r.get('书名_纪年'), 来源汇编=r.get('来源汇编')))
    m = pd.DataFrame(rows)
    print('【联合匹配结果】')
    print(f'  09步书名命中的刻书考记录中:')
    print(f'    通过刻者验证:{len(m)} 条')
    print(f'    仅书名命中、刻者对不上(判为假阳性剔除):{n_title_only} 条')
    if len(m):
        print(f'\n  按等级:')
        print('   ', dict(m['匹配等级'].value_counts()))
        rate = len(m) / (len(m) + n_title_only) * 100
        print(f'\n  书名匹配的真实通过率:{rate:.1f}%')
        print(f'  → 说明仅用书名做键时,约 {100 - rate:.0f}% 是同名不同书的假阳性')
    if len(m):
        can_supp = m[m['总目_地名'].notna() & m['刻书考_府县'].notna()]
        print(f'\n【地理补充候选】{len(can_supp)} 条')
        print('  规则:仅在总目已有地名、刻书考给出更细府县级时做补充,并标来源;')
        print('       总目无地名者不用刻书考凭空填充(刻书考89.7%地名为现代转写,属二手数据)')
    out_csv = os.path.join(a.out, '10_联合匹配结果.csv')
    m.to_csv(out_csv, index=False, encoding='utf-8-sig')
    out_xlsx = os.path.join(a.out, '10_联合匹配报告.xlsx')
    with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as w:
        if len(m):
            m['匹配等级'].value_counts().reset_index().to_excel(w, sheet_name='等级统计', index=False)
            m.to_excel(w, sheet_name='全部匹配', index=False)
            for lv in m['匹配等级'].unique():
                m[m['匹配等级'] == lv].to_excel(w, sheet_name=lv.split()[0], index=False)
    print(f'\n写出:\n  {out_csv}\n  {out_xlsx}')
if __name__ == '__main__':
    main()


# ===== 11_版刻辞典解析.py =====
import argparse
import os
import re
import pandas as pd
from docx import Document
HEAD = re.compile('^\\[\\s*([^\\]]{1,14}?)\\s*\\]\\s*(.*)$')
DYNASTY = ['南宋', '北宋', '南朝', '北朝', '五代', '明', '清', '元', '宋', '唐', '金', '辽', '民国']
ROLE_RULES = [('刻工', ['刻字工人', '刻工', '刻字匠']), ('抄书家', ['抄本有', '抄书家', '手抄']), ('堂号室名', ['的室名', '室名', '堂名', '斋名']), ('刻书家', ['刻印过', '刊印过', '刻过', '梓行', '刊行'])]
ERA_NAMES = '洪武|建文|永乐|永樂|洪熙|宣德|正统|正統|景泰|天顺|天順|成化|弘治|正德|嘉靖|隆庆|隆慶|万历|萬曆|泰昌|天启|天啟|崇祯|崇禎|顺治|康熙|雍正|乾隆|嘉庆|道光|咸丰|同治|光绪|宣统|绍兴|淳熙|嘉定|宝祐|咸淳|至正|大德|延祐'

def parse_entry(term, body):
    r = {'词目': term, '释文': body}
    m = re.search('见\\s*[""「]?([^""」]{2,12})[""」]?\\s*条', body)
    r['互见'] = m.group(1) if m else None
    m = re.search('[(（](\\d{3,4})\\s*[—\\-～~]\\s*(\\d{3,4})[)）]', body)
    if m:
        r['生年'], r['卒年'] = (m.group(1), m.group(2))
    for d in DYNASTY:
        if re.search(f'^[(（\\d—\\-～~)）\\s]*{d}', body):
            r['朝代'] = d
            break
    m = re.search('(?:' + '|'.join(DYNASTY) + ')([^\\s，,。;；]{2,16}?)人[，,。]', body)
    if m:
        ji = re.sub('[(（][^)）]*[)）]', '', m.group(1))
        ji = re.sub(f'^(?:{ERA_NAMES})(?:间|間)?', '', ji)
        ji = re.sub('^(?:初|末|前期|后期|中期)', '', ji)
        m2 = re.match('(.+?)(?:地区)?刻字工$', ji)
        if m2:
            ji = m2.group(1)
        if re.search('(刻字工|刻工|工人|书坊|书肆)$', ji) or not ji:
            ji = None
        if ji and (not re.search('(间|間)$', ji)):
            r['籍贯'] = ji
    m = re.search('[，,]\\s*字([^\\s，,。;；]{1,4})', body)
    if m and m.group(1) not in ('工人', '行', '数'):
        r['字'] = m.group(1)
    m = re.search('[，,]\\s*(?:一)?号([^\\s，,。;；]{1,5})', body)
    if m:
        r['号'] = m.group(1)
    m = re.search(f'((?:{ERA_NAMES})[元一二三四五六七八九十百\\d]*年?(?:进士|進士|举人|舉人|贡生|貢生|诸生|状元|解元))', body)
    if m:
        r['功名'] = m.group(1)
    m = re.search('(?:仕至|曾任|官至|任)([^\\s，,。;；]{2,14})', body)
    if m:
        r['官职'] = m.group(1)
    m = re.search(f'((?:{ERA_NAMES})(?:间|間))', body)
    if m:
        r['活动年号'] = m.group(1)
    for role, kws in ROLE_RULES:
        if any((k in body for k in kws)):
            r['身份类型'] = role
            break
    books = re.findall('《([^》]{1,40})》\\s*([元一二三四五六七八九十百\\d]+卷)?', body)
    if books:
        r['所刻书目'] = '；'.join((b[0] for b in books))
        r['书目数'] = len(books)
    m = re.search('半[页頁](\\d+)行[，,]\\s*行(\\d+)字', body)
    if m:
        r['行款'] = f'半页{m.group(1)}行/行{m.group(2)}字'
    return r

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/user-data/uploads/中国古籍版刻辞典_增订版.docx')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    doc = Document(a.src)
    ps = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    print(f'读入 {len(ps)} 个非空段落')
    entries, cur_term, cur_body = ([], None, [])
    for t in ps:
        m = HEAD.match(t)
        if m:
            if cur_term:
                entries.append((cur_term, ' '.join(cur_body)))
            cur_term, cur_body = (m.group(1).replace(' ', ''), [m.group(2)])
        elif cur_term:
            cur_body.append(t)
    if cur_term:
        entries.append((cur_term, ' '.join(cur_body)))
    print(f'识别词条 {len(entries)} 条')
    rows = [parse_entry(term, body) for term, body in entries]
    df = pd.DataFrame(rows)
    df['来源'] = '版刻辞典'
    print('\n各字段解析率:')
    for c in ['朝代', '籍贯', '字', '号', '生年', '功名', '官职', '活动年号', '身份类型', '所刻书目', '行款', '互见']:
        if c in df.columns:
            n = df[c].notna().sum()
            print(f'  {c:8s} {n:6d}  ({n / len(df) * 100:5.1f}%)')
    if '身份类型' in df.columns:
        print('\n身份类型分布:', dict(df['身份类型'].value_counts()))
    if '朝代' in df.columns:
        print('朝代分布 Top8:', dict(df['朝代'].value_counts().head(8)))
    ming = df[df['朝代'] == '明'] if '朝代' in df.columns else df.iloc[0:0]
    print(f'\n明代词条:{len(ming)} 条')
    out_csv = os.path.join(a.out, '11_版刻辞典_结构化.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    ming_csv = os.path.join(a.out, '11_版刻辞典_明代.csv')
    ming.to_csv(ming_csv, index=False, encoding='utf-8-sig')
    out_xlsx = os.path.join(a.out, '11_版刻辞典_报告.xlsx')
    with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as w:
        df.head(500).to_excel(w, sheet_name='样例500', index=False)
        if '互见' in df.columns:
            df[df['互见'].notna()][['词目', '互见', '释文']].to_excel(w, sheet_name='互见_人名堂号对应', index=False)
        if '身份类型' in df.columns:
            df['身份类型'].value_counts().reset_index().to_excel(w, sheet_name='身份类型分布', index=False)
        if '籍贯' in df.columns:
            df['籍贯'].value_counts().head(200).reset_index().to_excel(w, sheet_name='籍贯Top200', index=False)
    print(f'\n写出:\n  {out_csv}\n  {ming_csv}\n  {out_xlsx}')
if __name__ == '__main__':
    main()


# ===== 12_生僻字内部自校.py =====
import argparse
import os
import re
from collections import Counter
import pandas as pd
TARGET_FIELDS = ['题名', '刻者_堂号', '刻者_書坊名', '刻者_地名']
REPORT_ONLY_FIELDS = ['刻者_人名']
RARE_THRESHOLD = 3
FREQ_RATIO = 3
MIN_MAJORITY_COUNT = 5
SIM_THRESHOLD = 0.45
FIELD_RULES = {'题名': dict(min_len=4, max_diff_ratio=0.25, use_gazetteer=False), '刻者_堂号': dict(min_len=2, max_diff_ratio=1.0, use_gazetteer=False), '刻者_書坊名': dict(min_len=2, max_diff_ratio=1.0, use_gazetteer=False), '刻者_地名': dict(min_len=2, max_diff_ratio=1.0, use_gazetteer=True), '刻者_人名': dict(min_len=2, max_diff_ratio=1.0, use_gazetteer=False)}
from hanzi_chaizi import HanziChaizi
from strokes.strokes import strokes as _stroke_count
_HC = HanziChaizi()
_CACHE = {}
TRIVIAL = set('一丨丿丶乛乙丷')

def _comp(ch):
    if ch not in _CACHE:
        try:
            c = _HC.query(ch)
            s = set(c) if c else {ch}
            _CACHE[ch] = s - TRIVIAL or s
        except Exception:
            _CACHE[ch] = {ch}
    return _CACHE[ch]

def char_sim(a, b):
    A, B = (_comp(a), _comp(b))
    cs = len(A & B) / len(A | B) if A | B else 0
    if cs == 0:
        return 0.0
    try:
        sa, sb = (_stroke_count(a), _stroke_count(b))
        ss = 1 - abs(sa - sb) / max(sa, sb, 1)
    except Exception:
        ss = 0.5
    return 0.5 * cs + 0.5 * ss

def load_gazetteer(path):
    names = set()
    if not path or not os.path.exists(path):
        return names
    k = pd.read_csv(path, dtype=str, low_memory=False)
    for col in ['书坊所在地_简', '地点_府县', '坊主_籍贯']:
        if col in k.columns:
            for v in k[col].dropna().astype(str):
                names.add(v)
                for m in re.findall('[\\u4e00-\\u9fff]{2,4}', v):
                    names.add(m)
    return names

def build_char_freq(df, fields):
    c = Counter()
    for f in fields:
        if f not in df.columns:
            continue
        for v in df[f].dropna().astype(str):
            c.update((ch for ch in v if '一' <= ch <= '鿿' or ord(ch) > 65535))
    return c

def find_corrections(values_freq, char_freq, rule, gazetteer=None):
    by_len = {}
    for v in values_freq:
        by_len.setdefault(len(v), []).append(v)
    out = []
    for v, n in values_freq.items():
        if len(v) < rule['min_len']:
            continue
        if rule['use_gazetteer'] and gazetteer and (v in gazetteer):
            continue
        for i, ch in enumerate(v):
            cf = char_freq.get(ch, 0)
            if cf > RARE_THRESHOLD:
                continue
            if 1 / len(v) > rule['max_diff_ratio']:
                continue
            for w in by_len.get(len(v), []):
                if w == v:
                    continue
                if v[:i] == w[:i] and v[i + 1:] == w[i + 1:]:
                    m = values_freq[w]
                    if m < MIN_MAJORITY_COUNT or m < n * FREQ_RATIO:
                        break
                    sim = char_sim(ch, w[i])
                    if sim < SIM_THRESHOLD:
                        break
                    out.append(dict(可疑写法=v, 出现次数=n, 可疑字=ch, 该字全库频次=cf, 建议写法=w, 建议写法次数=m, 建议字=w[i], 建议字全库频次=char_freq.get(w[i], 0), 形近度=f'{sim * 100:.0f}%', 位置=i + 1))
                    break
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/user-data/outputs/明代刊刻_21册合并_归一.csv')
    ap.add_argument('--out', default='work')
    ap.add_argument('--gazetteer', default='work/08_刻书考_结构化.csv', help='真实地名白名单来源(刻书考,人工整理数据)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    all_fields = TARGET_FIELDS + REPORT_ONLY_FIELDS
    gaz = load_gazetteer(a.gazetteer)
    print(f'地名白名单(来自刻书考):{len(gaz)} 个')
    char_freq = build_char_freq(df, all_fields)
    print(f'全库汉字 {len(char_freq)} 种,总字次 {sum(char_freq.values())}')
    rare_chars = {c: n for c, n in char_freq.items() if n <= RARE_THRESHOLD}
    print(f'出现≤{RARE_THRESHOLD}次的可疑字:{len(rare_chars)} 种\n')
    frames = []
    for f in all_fields:
        if f not in df.columns:
            continue
        vf = df[f].dropna().astype(str).value_counts().to_dict()
        res = find_corrections(vf, char_freq, FIELD_RULES[f], gaz)
        for r in res:
            r['字段'] = f
            r['处理'] = '仅报告(人名含宗室生僻字,不自动修正)' if f in REPORT_ONLY_FIELDS else '可修正'
        print(f'  {f:12s} 不同写法 {len(vf):6d} → 检出 {len(res):3d} 条')
        frames.extend(res)
    out = pd.DataFrame(frames)
    if len(out):
        out = out.sort_values(['处理', '字段', '建议写法次数'], ascending=[True, True, False])
        cols = ['字段', '可疑写法', '出现次数', '可疑字', '该字全库频次', '建议写法', '建议写法次数', '建议字', '建议字全库频次', '形近度', '位置', '处理']
        out = out[cols]
        out['人工确认'] = ''
    path = os.path.join(a.out, '12_生僻字自校候选.xlsx')
    with pd.ExcelWriter(path, engine='xlsxwriter') as w:
        if len(out):
            out.to_excel(w, sheet_name='全部候选', index=False)
            out[out['处理'] == '可修正'].to_excel(w, sheet_name='可修正', index=False)
            out[out['处理'] != '可修正'].to_excel(w, sheet_name='仅报告_人名', index=False)
        pd.DataFrame(sorted(rare_chars.items(), key=lambda x: x[1])[:500], columns=['字', '全库频次']).to_excel(w, sheet_name='低频字表', index=False)
    print(f"\n合计检出 {len(out)} 条,其中可修正 {((out['处理'] == '可修正').sum() if len(out) else 0)} 条")
    print(f'写出:{path}')
if __name__ == '__main__':
    main()


# ===== 13_L1讹字检测.py =====
import argparse
import os
from collections import Counter
import pandas as pd
from hanzi_chaizi import HanziChaizi
from strokes.strokes import strokes as _stroke_count
FREQ_RATIO = 2
SIM_THRESHOLD = 0.45
PLACE_WHITELIST = set('\n茶陵 南充 浦江 相州 滎陽 涇陽 洎陽 鉛山 藍田 鄒縣 葉州 江右 弋陽 沔陽 蘄陽\n涿郡 郴州 綏安 朗陵 中山 含山 京山 錢塘 柳塘 槐塘 丹徒 鎮江 太倉 崇陽 澶州\n臨桂 井研 臨川 嘉善 宜興 高安 內江 威遠 西充 長清 聊城 桂林 新會 平遠 江浦\n'.split())
TITLE_WHITELIST = set('\n本草綱目 資治通鑑 史記 漢書 文選 說文解字 齊民要術 農政全書 天工開物\n金瓶梅 水滸傳 西遊記 牡丹亭 淮南鴻烈解 韓詩外傳\n'.split())
NEVER_MERGE_PAIRS = {frozenset('續總'), frozenset('書畫'), frozenset('續正'), frozenset('續初'), frozenset('前後'), frozenset('內外'), frozenset('上下'), frozenset('經傳'), frozenset('詩文')}
_HC = HanziChaizi()
_COMP, _STROKE = ({}, {})
TRIVIAL = set('一丨丿丶乛乙丷')

def _comp(ch):
    if ch not in _COMP:
        try:
            c = _HC.query(ch)
            s = set(c) if c else {ch}
            _COMP[ch] = s - TRIVIAL or s
        except Exception:
            _COMP[ch] = {ch}
    return _COMP[ch]

def _stroke(ch):
    if ch not in _STROKE:
        try:
            _STROKE[ch] = _stroke_count(ch)
        except Exception:
            _STROKE[ch] = None
    return _STROKE[ch]

def char_sim(a, b):
    A, B = (_comp(a), _comp(b))
    cs = len(A & B) / len(A | B) if A | B else 0.0
    if cs == 0:
        return 0.0
    sa, sb = (_stroke(a), _stroke(b))
    ss = 1 - abs(sa - sb) / max(sa, sb, 1) if sa and sb else 0.5
    return 0.5 * cs + 0.5 * ss

def load_curated(path):
    g = []
    if path and os.path.exists(path):
        with open(path, encoding='utf-8') as f:
            for line in f:
                cs = line.strip().split('\t')
                if len(cs) > 1:
                    g.append(set(cs))
    return g

def diff_one(a, b):
    if len(a) != len(b):
        return None
    d = [i for i in range(len(a)) if a[i] != b[i]]
    return (d[0], a[d[0]], b[d[0]]) if len(d) == 1 else None

def detect_in_groups(df, group_cols, target_col, char_freq, curated, whitelist=None, label=''):
    need = group_cols + [target_col]
    if any((c not in df.columns for c in need)):
        return []
    sub = df.dropna(subset=need)
    out = []
    for key, g in sub.groupby(group_cols):
        vals = g[target_col].astype(str).value_counts()
        if len(vals) < 2:
            continue
        major, mcount = (vals.index[0], int(vals.iloc[0]))
        for minor, ncount in vals.items():
            if minor == major:
                continue
            if whitelist and minor in whitelist:
                continue
            if mcount < ncount * FREQ_RATIO:
                continue
            d = diff_one(minor, major)
            if not d:
                continue
            pos, ca, cb = d
            if frozenset((ca, cb)) in NEVER_MERGE_PAIRS:
                continue
            in_cur = any((ca in s and cb in s for s in curated))
            sim = 1.0 if in_cur else char_sim(ca, cb)
            if sim < SIM_THRESHOLD:
                continue
            ent = key if isinstance(key, tuple) else (key,)
            out.append(dict(检测类型=label, 实体=' | '.join((str(k) for k in ent)), 少数写法=minor, 少数次数=int(ncount), 多数写法=major, 多数次数=mcount, 差异=f'{ca}→{cb}', 该字全库频次=char_freq.get(ca, 0), 形近度='权威表' if in_cur else f'{sim * 100:.0f}%'))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/user-data/outputs/明代刊刻_21册合并_归一.csv')
    ap.add_argument('--out', default='work')
    ap.add_argument('--curated', default='ocr_data/same_stroke.txt')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    curated = load_curated(a.curated)
    texts = []
    for f in ['题名', '刻者_人名', '刻者_堂号', '刻者_地名', '版本原文', '著者']:
        if f in df.columns:
            texts += [str(v) for v in df[f].dropna()]
    char_freq = Counter((ch for t in texts for ch in t if '一' <= ch <= '鿿' or ord(ch) > 65535))
    print(f'语料 {len(texts)} 条文本,{len(char_freq)} 种汉字')
    print(f'权威形近表 {len(curated)} 组;地名白名单 {len(PLACE_WHITELIST)} 个\n')
    print('检测覆盖率(锚定实体只出现1次者无法检测):')
    for anc, tgt in [('刻者_人名', '刻者_地名'), ('刻者_人名', '刻者_堂号'), ('刻者_堂号', '刻者_人名'), ('著者', '题名')]:
        if anc in df.columns and tgt in df.columns:
            sub = df.dropna(subset=[anc, tgt])
            cnt = sub.groupby(anc).size()
            blind = int(cnt[cnt == 1].sum())
            print(f'  {anc}→{tgt}: 有效 {len(sub)} 条,其中 {blind} 条({blind / len(sub) * 100:.0f}%)落在孤例实体,无法检测')
    print()
    rows = []
    rows += detect_in_groups(df, ['刻者_人名', '刻者_堂号'], '刻者_地名', char_freq, curated, PLACE_WHITELIST, '地名(锚定人名+堂号)')
    rows += detect_in_groups(df, ['刻者_人名'], '刻者_地名', char_freq, curated, PLACE_WHITELIST, '地名(锚定人名)')
    rows += detect_in_groups(df, ['刻者_人名'], '刻者_堂号', char_freq, curated, None, '堂号(锚定人名)')
    rows += detect_in_groups(df, ['刻者_堂号'], '刻者_人名', char_freq, curated, None, '人名(锚定堂号)')
    rows += detect_in_groups(df, ['著者'], '题名', char_freq, curated, TITLE_WHITELIST, '题名(锚定著者)')
    out = pd.DataFrame(rows)
    if len(out):
        out = out.drop_duplicates(subset=['检测类型', '实体', '少数写法', '多数写法'])
        out['人工确认'] = ''
        print('各类型检出:')
        for t, n in out['检测类型'].value_counts().items():
            print(f'  {t:22s} {n:4d}')
    print(f'\n合计 {len(out)} 条')
    path = os.path.join(a.out, '13_L1讹字候选_实体锚定.xlsx')
    with pd.ExcelWriter(path, engine='xlsxwriter') as w:
        if len(out):
            out.to_excel(w, sheet_name='全部候选', index=False)
            for t in out['检测类型'].unique():
                out[out['检测类型'] == t].to_excel(w, sheet_name=t.split('(')[0][:20], index=False)
    print(f'写出:{path}')
if __name__ == '__main__':
    main()


# ===== 14_地理角色标注.py =====
import argparse
import os
import re
import pandas as pd
OFFICE_MARKS = ['公署', '衙門', '衙门', '府署', '縣署', '县署', '郡齋', '郡斋', '儒學', '儒学', '按察', '布政', '都司', '提舉司', '運司', '藩署', '察院', '府學', '州學', '縣學']
ACADEMY_MARKS = ['書院', '书院']
COMMERCE_MARKS = ['書林', '书林', '書坊', '书坊', '書肆', '书肆', '書舖', '書鋪', '书铺', '書業', '梓行']
OFFICIAL_TITLES = ['通判', '知府', '知縣', '知州', '同知', '推官', '教諭', '訓導', '巡按', '巡撫', '提學', '按察使', '布政使', '縣丞', '主簿', '御史', '郡守', '太守', '刺史']
TANGHAO_TAIL = set('堂閣齋樓軒房館舍亭莊林坊寺庵')
KNOWN_PLACES = ['山西平陽', '金陵三山', '芝城', '趙府', '莆田', '雲南', '平湖', '平陽', '海鹽', '錢塘', '吳門', '南都', '四明', '新都', '吳中', '鉛山', '太原', '仁和', '臨海', '建陽', '諸暨', '常熟', '北京', '揚州', '崑山', '嶺南', '山東', '婺源', '吴興', '潭陽', '南陽', '三山', '温陵', '姑蘇', '洪洞', '建寧', '上元', '晋府', '鎮江', '姚江', '語溪', '紹興', '袁州', '金壇', '嘉善', '西陵', '建昌', '南昌', '侯官', '吴中', '無錫', '古吳', '晉陵', '延陵', '廬陵', '順天', '宜興', '洛陽', '歸安', '江都', '秀水', '長興', '福建', '南城', '漳州', '崇德', '金臺', '三河', '金陵', '常州', '武昌', '南豐', '長洲', '季野', '吴郡', '高郵', '錫山', '潭邑', '雲間', '永明', '溫陵', '金聞', '海虞', '開封', '金闇', '福州', '太倉', '虞山', '建安', '江陰', '休寜', '大名', '歙縣', '嘉興', '南充', '海昌', '州府', '東吴', '婁東', '寒山', '三衢', '四川', '何城', '泰和', '豐城', '新安', '北海', '景陵', '括蒼', '杭州', '吉水', '吳興', '潭城', '西安', '會稽', '閩中', '繡谷', '蘇州', '關中', '紫陽', '豫章', '高邑', '大梁', '鄞縣', '祁門', '永州', '鄢陵', '古吴', '山陰', '毘陵', '靖江', '秣陵', '閩建', '烏程', '歙邑', '陝西', '休寧', '海陽', '晋陵', '泰州', '吳郡', '弘光', '建邑', '合肥', '東吳', '廣東', '浙江', '南京', '京山', '嘉定', '江西', '吴門', '梁溪', '蜀中', '撫州', '淮陰']
ROLE_COLS = ['地理_籍贯', '地理_活动地', '地理_刊刻地', '地理_机构所在地']

def classify(row):
    geo = row.get('刻者_地名_生效', row.get('刻者_地名'))
    raw = str(row.get('刻者_原文') or '')
    fine = row.get('地名细')
    if pd.isna(geo) or not str(geo).strip():
        return pd.Series([None, None, None, None, '无地名'])
    geo = str(geo).strip()
    hit_office = next((m for m in OFFICE_MARKS if m in raw), None)
    if hit_office:
        OFFICE_FULL_RE = '([\\u4e00-\\u9fff]{2,4})?(按察使司|按察司|布政使司|布政司|都指揮使司|都司|提舉司|運司|府儒學|州儒學|縣儒學|儒學|府學|州學|縣學|縣署|府署|公署|郡齋|衙門)'
        m_full = re.search(OFFICE_FULL_RE, raw)
        office_full = m_full.group(0) if m_full else None
        geo_clean = re.sub('(按察使司|按察司|布政使司|布政司|都指揮使司|都司|提舉司|運司|府儒學|州儒學|縣儒學|儒學|府學|州學|縣學|縣署|府署|公署|郡齋|衙門)$', '', geo) or geo
        return pd.Series([None, geo_clean, geo_clean, office_full, f'官署词「{hit_office}」→仕宦地,籍贯未著录;机构所在地记全称'])
    hit_acad = next((m for m in ACADEMY_MARKS if m in raw), None)
    if hit_acad:
        return pd.Series([None, geo, geo, geo, '待判定_書院性质(官办→官刻/私人讲学→私刻,需个案裁决)'])
    hit_com = next((m for m in COMMERCE_MARKS if m in raw), None)
    if hit_com:
        return pd.Series([None, geo, geo, geo, f'商业标记「{hit_com}」→活动地/坊址,非籍贯'])
    hit_title = next((t for t in OFFICIAL_TITLES if t in raw), None)
    if hit_title:
        return pd.Series([None, geo, geo, None, f'官职「{hit_title}」→活动地为任所'])
    second = None
    for pl in KNOWN_PLACES:
        if pl == geo or pl not in raw:
            continue
        if pl in geo or geo in pl:
            continue
        gi, pi = (raw.find(geo), raw.find(pl))
        if gi < 0 or pi < 0:
            continue
        if not (pi + len(pl) <= gi or gi + len(geo) <= pi):
            continue
        second = pl
        break
    if second:
        return pd.Series([second, geo, geo, geo, f'双地名(扫原文):{second}=籍贯,{geo}=坊址'])
    if pd.notna(fine) and str(fine).strip() and (str(fine).strip() != geo):
        f2 = str(fine).strip()
        same_place = geo in f2 or f2 in geo or re.sub('[府州縣县衛卫所]$', '', geo) == re.sub('[府州縣县衛卫所]$', '', f2)
        if not same_place and (not any((c in TANGHAO_TAIL for c in f2))):
            return pd.Series([geo, f2, f2, f2, f'双地名:{geo}=籍贯,{f2}=坊址'])
        if same_place:
            detailed = f2 if len(f2) > len(geo) else geo
            return pd.Series([detailed] * 4 + ['同地不同粒度,取较详者'])
    return pd.Series([geo, geo, geo, geo, '单一地名:四角色同值'])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/06_节点化.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    print(f'读入 {len(df)} 行')
    df[ROLE_COLS + ['地理_判定依据']] = df.apply(classify, axis=1)
    for c in ROLE_COLS:
        df[c + '_来源'] = df[c].map(lambda v: '总目原文' if pd.notna(v) else None)
        df[c + '_变更类型'] = None
    df['地理_冲突标记'] = None
    print('\n各角色非空数:')
    for c in ROLE_COLS:
        print(f'  {c:16s} {df[c].notna().sum():5d}')
    print('\n判定依据分布:')
    for k, v in df['地理_判定依据'].value_counts().items():
        print(f'  {str(k)[:52]:54s} {v:5d}')
    out_csv = os.path.join(a.out, '14_地理角色标注.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    out_xlsx = os.path.join(a.out, '14_地理角色_报告.xlsx')
    sample = df[df['刻者_地名'].notna()][['编号', '刻者_原文', '刻者_地名', '地名细'] + ROLE_COLS + ['地理_判定依据']]
    with pd.ExcelWriter(out_xlsx, engine='xlsxwriter') as w:
        df['地理_判定依据'].value_counts().reset_index().to_excel(w, sheet_name='判定依据分布', index=False)
        for dep in df['地理_判定依据'].dropna().unique():
            if dep == '无地名':
                continue
            s = sample[sample['地理_判定依据'] == dep]
            name = re.sub('[^\\w]', '', str(dep))[:20] or '其他'
            s.head(500).to_excel(w, sheet_name=name, index=False)
    print(f'\n写出:\n  {out_csv}\n  {out_xlsx}')
if __name__ == '__main__':
    main()


# ===== 15_应用地名修正.py =====
import argparse
import os
import pandas as pd
OVERRIDES = {'陸楫儼山書院雲山書院': dict(地名='', 人名='陸楫', 堂号='儼山書院，雲山書院'), '陸楫儼山書院雪山書院': dict(地名='', 人名='陸楫', 堂号='儼山書院，雲山書院')}
NON_PLACE = {'书林', '書林', '书坊', '書坊', '书肆', '書肆'}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judged', default='/mnt/user-data/uploads/地名列污染_待判断_v2.xlsx')
    ap.add_argument('--full', default='work/05_刻者已复核.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    j = pd.read_excel(a.judged, sheet_name=0, dtype=str)
    df = pd.read_csv(a.full, dtype=str, low_memory=False)
    lookup, n_override, n_nonplace = ({}, 0, 0)
    for _, r in j.iterrows():
        key = str(r['刻者_原文'])
        st = str(r.get('人工确认状态') or '').strip()
        if st not in ('人工修正', '采纳建议'):
            continue
        if st == '采纳建议':
            geo, name, tang = (r.get('建议_地名'), r.get('建议_人名'), r.get('建议_堂号'))
        else:
            geo, name, tang = (r.get('人工_地名'), r.get('人工_人名'), r.get('人工_堂号'))
        geo = '' if pd.isna(geo) else str(geo).strip()
        name = '' if pd.isna(name) else str(name).strip()
        tang = '' if pd.isna(tang) else str(tang).strip()
        if key in OVERRIDES:
            o = OVERRIDES[key]
            geo, name, tang = (o['地名'], o['人名'], o['堂号'])
            n_override += 1
        elif geo in NON_PLACE:
            geo = ''
            n_nonplace += 1
        lookup[key] = (geo or None, name or None, tang or None)
    print(f'采纳判断 {len(lookup)} 条')
    print(f'  其中复核后修订(陸楫案) {n_override} 条,「書林」不入地名列 {n_nonplace} 条')
    OUT = ['刻者_地名_修正', '刻者_人名_修正', '刻者_堂号_修正', '地名修正_状态']

    def apply_row(orig):
        v = lookup.get(str(orig))
        if v is None:
            return pd.Series([None] * 4, index=OUT)
        return pd.Series(list(v) + ['已应用'], index=OUT)
    df = pd.concat([df, df['刻者_原文'].apply(apply_row)], axis=1)
    reviewed = df['复核状态'].notna() if '复核状态' in df.columns else pd.Series(False, index=df.index)
    applied = df['地名修正_状态'].notna()
    for src, rev, fix, final in [('刻者_地名', '刻者_地名_复核', '刻者_地名_修正', '刻者_地名_生效'), ('刻者_人名', '刻者_人名_复核', '刻者_人名_修正', '刻者_人名_生效'), ('刻者_堂号', '刻者_堂号_复核', '刻者_堂号_修正', '刻者_堂号_生效')]:
        df[final] = df[src]
        df[final + '_来源'] = df[src].map(lambda v: '总目原文' if pd.notna(v) else None)
        if rev in df.columns:
            df.loc[reviewed, final] = df.loc[reviewed, rev]
            df.loc[reviewed, final + '_来源'] = '人工复核(刻者修正)'
        df.loc[applied, final] = df.loc[applied, fix]
        df.loc[applied, final + '_来源'] = '人工复核(地名修正)'
        df[final] = df[final].replace({'无': None, '無': None, '': None})
    n = df['地名修正_状态'].notna().sum()
    print(f'\n广播覆盖 {n} 行,未触及 {len(df) - n} 行原样保留')
    for c in ['刻者_地名', '刻者_人名', '刻者_堂号']:
        before, after = (df[c].notna().sum(), df[c + '_生效'].notna().sum())
        print(f'  {c:10s} 非空 {before:5d} → 生效后 {after:5d}  ({after - before:+d})')
    out_csv = os.path.join(a.out, '15_地名已修正.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'\n写出:{out_csv}')
if __name__ == '__main__':
    main()


# ===== 16_多值堂号展开.py =====
import argparse
import os
import re
import pandas as pd
SPLITTERS = '[，,；;、/／]'
PERSONAL_TAIL = ('書軒', '书轩', '書齋', '书斋', '書屋', '书屋', '山房', '精舍', '草堂')

def tanghao_nature(tang, name, raw):
    if not tang or not raw:
        return None
    if not name or pd.isna(name):
        return '未知(无人名参照)'
    ti, ni = (str(raw).find(str(tang)), str(raw).find(str(name)))
    if ti < 0:
        ti = str(raw).find(str(tang)[0])
    if ti < 0 or ni < 0:
        return '未知(原文中未定位)'
    if ti < ni:
        return '家族堂(位于人名之前)'
    if str(tang).endswith(PERSONAL_TAIL):
        return '个人斋号(位于人名之后,且为斋轩类通名)'
    return '个人斋号(位于人名之后)'

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/15_地名已修正.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    tcol = '刻者_堂号_生效' if '刻者_堂号_生效' in df.columns else '刻者_堂号'
    ncol = '刻者_人名_生效' if '刻者_人名_生效' in df.columns else '刻者_人名'
    multi = df[df[tcol].astype(str).str.contains(SPLITTERS, na=False)]
    print(f'含多值堂号的行:{len(multi)}')
    new_rows, drop_idx = ([], [])
    for idx, r in multi.iterrows():
        parts = [p.strip() for p in re.split(SPLITTERS, str(r[tcol])) if p.strip()]
        if len(parts) < 2:
            continue
        drop_idx.append(idx)
        total = len(parts)
        for i, t in enumerate(parts, start=1):
            nr = r.copy()
            nr[tcol] = t
            if i > 1:
                nr[ncol] = None
                nr['刻者_人名_修正'] = None
                nr['多值堂号_备注'] = '同版共刻,主名见同版首行'
            else:
                nr['多值堂号_备注'] = f'同版共刻,共 {total} 个刊刻主体'
            nr['刻者序号'] = str(i)
            nr['刻者总数'] = str(total)
            nr['多刻者拆行'] = 'True'
            new_rows.append(nr)
        print(f"  编号 {r['编号']}:{str(r[tcol])} → 拆为 {total} 行")
    if new_rows:
        df = pd.concat([df.drop(index=drop_idx), pd.DataFrame(new_rows)], ignore_index=True)
    rawcol = '刻者_原文'
    df['堂号_性质'] = df.apply(lambda r: tanghao_nature(r.get(tcol), r.get(ncol), r.get(rawcol)), axis=1)
    print(f'\n展开后总行数:{len(df)}')
    print('\n堂号性质分布:')
    for k, v in df['堂号_性质'].value_counts(dropna=True).items():
        print(f'  {str(k):34s} {v:5d}')
    out_csv = os.path.join(a.out, '16_堂号已展开.csv')
    df.to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'\n写出:{out_csv}')
if __name__ == '__main__':
    main()


# ===== 17_生成简洁版.py =====
import argparse
import os
import re
import pandas as pd
DYNASTY = ['南宋', '北宋', '南朝', '北朝', '五代', '明', '清', '元', '宋', '唐', '金', '遼', '辽', '隋', '漢', '汉', '魏', '晉', '晋', '民國', '民国']

def split_author(s):
    if pd.isna(s):
        return pd.Series([None, None])
    t = re.sub('\\s+', '', str(s))
    dyn = next((d for d in DYNASTY if t.startswith(d)), None)
    rest = t[len(dyn):] if dyn else t
    rest = re.split('[编編撰輯辑注校訂订譯译述纂集刊]', rest)[0]
    rest = re.sub('[□？?]+', '', rest)
    return pd.Series([dyn, rest or None])

def strip_holdings(ver, holdings):
    if pd.isna(ver):
        return None
    t = str(ver)
    if pd.notna(holdings):
        h = str(holdings).split()
        if h:
            i = t.find(h[0])
            if i > 0:
                t = t[:i]
    m = re.search('(刻本|刊本|印本|抄本|鈔本|寫本|活字本|套印本|遞修本|補刻本|重刻本)', t)
    if m:
        t = t[:m.end()]
    return t.strip() or None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/14_地理角色标注.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = pd.read_csv(a.src, dtype=str, low_memory=False)
    print(f'读入 {len(d)} 行 × {len(d.columns)} 列')

    def col(*names):
        for n in names:
            if n in d.columns:
                return d[n]
        return pd.Series([None] * len(d))
    out = pd.DataFrame({'ID': [f'L1-{i:06d}' for i in range(1, len(d) + 1)], '题名': col('题名'), '刊刻著录': [strip_holdings(v, h) for v, h in zip(col('版本原文'), col('藏馆'))], '刊刻者': col('刻者_人名_生效', '刻者_人名'), '书坊堂号': col('刻者_堂号_归一', '刻者_堂号_生效', '刻者_堂号'), '刊刻者籍贯': col('地理_籍贯'), '书坊所在地': col('地理_机构所在地'), '刊刻地': col('地理_刊刻地'), '籍贯_对应键': col('地理_籍贯_对应键'), '书坊所在地_对应键': col('地理_机构所在地_对应键'), '刊刻地_对应键': col('地理_刊刻地_对应键'), '刊刻地_府级': col('地理_刊刻地_府级键'), '年号纪年': col('年号纪年'), '年代': col('年代_上界'), '刻者节点ID': col('刻者_节点ID'), '堂号性质': col('堂号_性质'), '地理判定依据': col('地理_判定依据'), '来源册': col('来源册'), '原编号': col('编号')})
    out[['著者朝代', '著者']] = col('著者').apply(split_author)
    out = out[['ID', '题名', '著者', '著者朝代', '刊刻者', '刊刻者籍贯', '书坊堂号', '书坊所在地', '刊刻地', '籍贯_对应键', '书坊所在地_对应键', '刊刻地_对应键', '刊刻地_府级', '年号纪年', '年代', '刻者节点ID', '堂号性质', '地理判定依据', '刊刻著录', '来源册', '原编号']]
    print(f'\n简洁版 {len(out)} 行 × {len(out.columns)} 列')
    print('\n各字段非空:')
    for c in out.columns:
        print(f'  {c:12s} {out[c].notna().sum():6d}')
    both = out['刊刻地'].notna() & out['书坊所在地'].notna()
    diff = both & (out['刊刻地'] != out['书坊所在地'])
    only_pub = out['刊刻地'].notna() & out['书坊所在地'].isna()
    print(f'\n刊刻地 vs 书坊所在地:两者皆有 {both.sum()},其中不同 {diff.sum()};仅有刊刻地 {only_pub.sum()}(官刻,无书坊实体)')
    csv = os.path.join(a.out, 'L1_简洁版.csv')
    out.to_csv(csv, index=False, encoding='utf-8-sig')
    xlsx = os.path.join(a.out, 'L1_简洁版.xlsx')
    with pd.ExcelWriter(xlsx, engine='xlsxwriter') as w:
        out.to_excel(w, sheet_name='全部', index=False)
        out[out['刊刻者'].notna() | out['书坊堂号'].notna()].to_excel(w, sheet_name='有刻者', index=False)
        ws = w.sheets['全部']
        ws.set_column(1, 1, 30)
        ws.set_column(14, 14, 46)
    print(f'\n写出:\n  {csv}\n  {xlsx}')
if __name__ == '__main__':
    main()


# ===== 18_领域知识修正.py =====
import argparse
import os
import pandas as pd
OFFICE_MOVE = {'内府': '官刻·内府', '內府': '官刻·内府', '欽天監': '官刻·中央', '司禮監': '官刻·中央', '南京國子監': '官刻·中央', '北京國子監': '官刻·中央', '國子監': '官刻·中央', '蜀府': '藩府刻', '楚府': '藩府刻', '趙府': '藩府刻', '周府': '藩府刻', '平陽府': '官刻·府衙', '應天府': '官刻·府衙', '建寧府': '官刻·府衙', '赣州府': '官刻·府衙', '贛州府': '官刻·府衙'}
ACADEMY_SUFFIX = '書院'
VARIANT_MAP = {'吴': '吳', '黄': '黃', '冲': '沖'}
VALUE_FIX = {'刊刻者': {'周曰': '周曰校'}, '刊刻地': {'金闇': '金閶', '潭陽': '建陽', '三山': '金陵'}}
SURNAME_ONLY = {'秦', '張', '陳', '李', '王', '劉'}
TRUNCATED = {'珩': '吳中珩', '臣': '王藩臣'}
OFFICE_TAIL = {'府'}
DROP_CHARS = {'鈴', '問', '初', '末', '萬', '跋', '寫', '遞', '修', '彙', '集', '棠', '巢'}

def norm_variant(v):
    if pd.isna(v):
        return v
    return ''.join((VARIANT_MAP.get(c, c) for c in str(v)))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/16_堂号已展开.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    tcol = '刻者_堂号_生效' if '刻者_堂号_生效' in df.columns else '刻者_堂号'
    ncol = '刻者_人名_生效' if '刻者_人名_生效' in df.columns else '刻者_人名'
    gcol = '刻者_地名_生效' if '刻者_地名_生效' in df.columns else '刻者_地名'
    if '官署' not in df.columns:
        df['官署'] = None
    df['领域修正_说明'] = None
    n_a = 0
    for k, kind in OFFICE_MOVE.items():
        m = df[tcol].astype(str) == k
        if m.sum():
            df.loc[m, '官署'] = k
            df.loc[m, tcol] = None
            df.loc[m, '刊刻性质_领域'] = kind
            df.loc[m, '领域修正_说明'] = f'「{k}」为{kind}机构,非民间书坊,已移入官署列'
            n_a += int(m.sum())
    import re as _re
    PAT_OFFICE = _re.compile('(布政使?司|按察使?司|都指揮使?司|都司|提舉司|運司|欽天監|司禮監|國子監|經廠|太醫院|都察院|翰林院|禮部|吏部|兵部|戶部|户部|刑部|工部|武英殿)$')
    PAT_PRINCE = _re.compile('^[\\u4e00-\\u9fff]府$')
    PAT_PREFECT = _re.compile('[\\u4e00-\\u9fff]{2,3}府$')
    for pat, kind, label in [(PAT_OFFICE, '官刻·中央或省级', '官署通名'), (PAT_PRINCE, '藩府刻', '藩府'), (PAT_PREFECT, '官刻·府衙', '府衙')]:
        m = df[tcol].astype(str).str.match(pat) if pat is PAT_PRINCE else df[tcol].astype(str).str.contains(pat, na=False)
        m = m & df[tcol].notna()
        if m.sum():
            df.loc[m, '官署'] = df.loc[m, tcol]
            df.loc[m, '刊刻性质_领域'] = kind
            df.loc[m, '领域修正_说明'] = f'{label}模式匹配,移入官署列'
            df.loc[m, tcol] = None
            print(f'    {label}兜底:{int(m.sum())} 行')
    m_acad = df[tcol].astype(str).str.endswith(ACADEMY_SUFFIX, na=False)
    df.loc[m_acad, '官署'] = df.loc[m_acad, tcol]
    df.loc[m_acad, '刊刻性质_领域'] = '待判定·書院(官办→官刻/私人讲学→私刻)'
    df.loc[m_acad, '领域修正_说明'] = '書院移入官署列,性质需个案裁决'
    df.loc[m_acad, tcol] = None
    print(f'A 官署类移列:{n_a} 行;書院 {int(m_acad.sum())} 行')
    before = {c: df[c].nunique() for c in [ncol, tcol, gcol]}
    for c in [ncol, tcol, gcol]:
        df[c] = df[c].map(norm_variant)
    print('B 异体归一(吳/吴、黃/黄、沖/冲):')
    for c in [ncol, tcol, gcol]:
        print(f'    {c:16s} 不同写法 {before[c]} → {df[c].nunique()}')
    for col, mapping in VALUE_FIX.items():
        real = {'刊刻者': ncol, '刊刻地': gcol}[col]
        for k, v in mapping.items():
            m = df[real].astype(str) == k
            if m.sum():
                df.loc[m, real] = v
                df.loc[m, '领域修正_说明'] = f'「{k}」→「{v}」'
                print(f'C/D/E {k} → {v}:{int(m.sum())} 行')
    m = (df[ncol] == '周曰校') & df[tcol].isna() & df['版本原文'].astype(str).str.contains('萬卷樓', na=False)
    df.loc[m, tcol] = '萬卷樓'
    print(f'      周曰校补堂号萬卷樓:{int(m.sum())} 行')
    df['名缺'] = None
    for ch in SURNAME_ONLY:
        m = df[ncol].astype(str) == ch
        if m.sum():
            df.loc[m, '名缺'] = 'True'
            df.loc[m, '领域修正_说明'] = f'「{ch}」为姓氏,原书著录即缺名,保留姓氏并标名缺'
            print(f'F 保留姓氏+标名缺 {ch}:{int(m.sum())} 行')
    for ch, full in TRUNCATED.items():
        m = df[ncol].astype(str) == ch
        if m.sum():
            df.loc[m, ncol] = full
            df.loc[m, '领域修正_说明'] = f'姓名被切断,「{ch}」还原为「{full}」'
            print(f'F 还原全名 {ch} → {full}:{int(m.sum())} 行')
    for ch in OFFICE_TAIL:
        m = df[ncol].astype(str) == ch
        if m.sum():
            df.loc[m, ncol] = None
            df.loc[m, '刊刻性质_领域'] = '官刻·府衙'
            df.loc[m, '领域修正_说明'] = '「府」为官刻尾字,人名清空'
            print(f'F 官刻尾字 {ch}:{int(m.sum())} 行')
    n_drop = 0
    for ch in DROP_CHARS:
        m = df[ncol].astype(str) == ch
        if m.sum():
            df.loc[m, ncol] = None
            df.loc[m, '领域修正_说明'] = f'「{ch}」为讹字或版本形式用字,非人名,已清空'
            n_drop += int(m.sum())
    print(f'F 清空讹字/版本用字:{n_drop} 行')
    out = os.path.join(a.out, '18_领域知识已修正.csv')
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f"\n受影响合计 {df['领域修正_说明'].notna().sum()} 行")
    print(f'写出:{out}')
if __name__ == '__main__':
    main()


# ===== 19_雅称对照表.py =====
ALIAS = [('金陵', '應天府', '江苏南京', '古称', '南京战国金陵邑,明人通用'), ('秣陵', '應天府', '江苏南京', '古称', '秦置秣陵县'), ('建業', '應天府', '江苏南京', '古称', '孙吴都建业'), ('南都', '應天府', '江苏南京', '别称', '明南京为南都'), ('上元', '應天府', '江苏南京', '属县', '上元县为应天府附郭'), ('石城', '應天府', '江苏南京', '别称', '石头城'), ('句容', '應天府', '江苏句容', '属县', '应天府属县'), ('吳郡', '蘇州府', '江苏苏州', '古称', '秦置吴郡'), ('姑蘇', '蘇州府', '江苏苏州', '别称', '姑苏台得名'), ('古吳', '蘇州府', '江苏苏州', '别称', ''), ('東吳', '蘇州府', '江苏苏州', '别称', ''), ('吳門', '蘇州府', '江苏苏州', '别称', ''), ('吳中', '蘇州府', '江苏苏州', '别称', ''), ('吳會', '蘇州府', '江苏苏州', '别称', ''), ('句吳', '蘇州府', '江苏苏州', '古称', ''), ('金閶', '蘇州府', '江苏苏州', '坊区', '阊门一带,明代刻书中心'), ('金聞', '蘇州府', '江苏苏州', '讹字', '金閶之讹'), ('金間', '蘇州府', '江苏苏州', '讹字', '金閶之讹'), ('長洲', '蘇州府', '江苏苏州', '属县', '苏州府附郭县'), ('崑山', '蘇州府', '江苏昆山', '属县', ''), ('常熟', '蘇州府', '江苏常熟', '属县', ''), ('海虞', '蘇州府', '江苏常熟', '别称', '常熟古称,毛晋汲古阁所在'), ('虞山', '蘇州府', '江苏常熟', '别称', '常熟虞山'), ('古虞', '蘇州府', '江苏常熟', '别称', ''), ('琴川', '蘇州府', '江苏常熟', '别称', ''), ('太倉', '蘇州府', '江苏太仓', '属州', ''), ('婁東', '蘇州府', '江苏太仓', '别称', '娄江以东'), ('吳江', '蘇州府', '江苏吴江', '属县', ''), ('震澤', '蘇州府', '江苏吴江', '别称', '太湖古称'), ('嘉定', '蘇州府', '上海嘉定', '属县', '明属苏州府'), ('武林', '杭州府', '浙江杭州', '别称', '武林山得名,明代刻书中心'), ('虎林', '杭州府', '浙江杭州', '别称', '武林之避讳/异写'), ('錢塘', '杭州府', '浙江杭州', '属县', '杭州府附郭县'), ('仁和', '杭州府', '浙江杭州', '属县', '杭州府附郭县'), ('杭郡', '杭州府', '浙江杭州', '别称', ''), ('杭城', '杭州府', '浙江杭州', '别称', ''), ('海寧', '杭州府', '浙江海宁', '属县', ''), ('海寜', '杭州府', '浙江海宁', '属县', '寧的异写'), ('海昌', '杭州府', '浙江海宁', '别称', ''), ('新安', '徽州府', '安徽歙县', '古称', '晋置新安郡,徽州刻书通称'), ('新都', '徽州府', '安徽歙县', '古称', ''), ('古歙', '徽州府', '安徽歙县', '别称', ''), ('歙縣', '徽州府', '安徽歙县', '属县', ''), ('歙邑', '徽州府', '安徽歙县', '属县', ''), ('紫陽', '徽州府', '安徽歙县', '别称', '紫阳山,朱熹故里'), ('休寧', '徽州府', '安徽休宁', '属县', ''), ('休寜', '徽州府', '安徽休宁', '属县', '寧的异写'), ('休陽', '徽州府', '安徽休宁', '别称', ''), ('婺源', '徽州府', '江西婺源', '属县', '明属徽州府'), ('祁門', '徽州府', '安徽祁门', '属县', ''), ('璫溪', '徽州府', '安徽歙县', '村落', '歙县璫溪,黄氏刻工聚居'), ('建陽', '建寧府', '福建建阳', '属县', '明代坊刻中心'), ('建邑', '建寧府', '福建建阳', '别称', ''), ('建安', '建寧府', '福建建瓯', '属县', '建宁府附郭'), ('潭陽', '建寧府', '福建建阳', '古称', '建阳古称潭阳'), ('潭邑', '建寧府', '福建建阳', '古称', ''), ('潭城', '建寧府', '福建建阳', '古称', ''), ('閩建', '建寧府', '福建建阳', '简称', '闽之建阳'), ('建州', '建寧府', '福建建瓯', '古称', ''), ('芝城', '建寧府', '福建建瓯', '别称', '建宁府别称'), ('雲間', '松江府', '上海松江', '别称', '松江古称'), ('華亭', '松江府', '上海松江', '属县', '松江府附郭'), ('吳興', '湖州府', '浙江湖州', '古称', '三国置吴兴郡'), ('烏程', '湖州府', '浙江湖州', '属县', '湖州府附郭'), ('歸安', '湖州府', '浙江湖州', '属县', '湖州府附郭'), ('西吳', '湖州府', '浙江湖州', '别称', ''), ('長興', '湖州府', '浙江长兴', '属县', ''), ('嘉禾', '嘉興府', '浙江嘉兴', '别称', ''), ('秀水', '嘉興府', '浙江嘉兴', '属县', '嘉兴府附郭'), ('語溪', '嘉興府', '浙江桐乡', '别称', ''), ('崇德', '嘉興府', '浙江桐乡', '属县', ''), ('平湖', '嘉興府', '浙江平湖', '属县', ''), ('海鹽', '嘉興府', '浙江海盐', '属县', ''), ('山陰', '紹興府', '浙江绍兴', '属县', '绍兴府附郭'), ('會稽', '紹興府', '浙江绍兴', '属县', '绍兴府附郭'), ('越郡', '紹興府', '浙江绍兴', '古称', ''), ('餘姚', '紹興府', '浙江余姚', '属县', ''), ('姚江', '紹興府', '浙江余姚', '别称', ''), ('諸暨', '紹興府', '浙江诸暨', '属县', ''), ('四明', '寧波府', '浙江宁波', '别称', '四明山得名'), ('鄞縣', '寧波府', '浙江宁波', '属县', '宁波府附郭'), ('古鄞', '寧波府', '浙江宁波', '别称', ''), ('臨海', '台州府', '浙江临海', '属县', '台州府附郭'), ('括蒼', '台州府', '浙江临海', '古称', ''), ('金華', '金華府', '浙江金华', '属县', ''), ('三衢', '衢州府', '浙江衢州', '别称', '三衢山'), ('毘陵', '常州府', '江苏常州', '古称', ''), ('晉陵', '常州府', '江苏常州', '古称', ''), ('晋陵', '常州府', '江苏常州', '古称', '晉的异写'), ('延陵', '常州府', '江苏常州', '古称', ''), ('梁溪', '常州府', '江苏无锡', '别称', '无锡梁溪'), ('無錫', '常州府', '江苏无锡', '属县', ''), ('錫山', '常州府', '江苏无锡', '别称', ''), ('江陰', '常州府', '江苏江阴', '属县', ''), ('宜興', '常州府', '江苏宜兴', '属县', ''), ('鎮江', '鎮江府', '江苏镇江', '属县', ''), ('維揚', '揚州府', '江苏扬州', '别称', ''), ('廣陵', '揚州府', '江苏扬州', '古称', ''), ('江都', '揚州府', '江苏扬州', '属县', '扬州府附郭'), ('高郵', '揚州府', '江苏高邮', '属州', ''), ('泰州', '揚州府', '江苏泰州', '属州', ''), ('金臺', '順天府', '北京', '别称', '燕京黄金台'), ('順天', '順天府', '北京', '简称', ''), ('昌平', '順天府', '北京昌平', '属州', ''), ('大梁', '開封府', '河南开封', '古称', '战国魏都大梁'), ('開封', '開封府', '河南开封', '属县', ''), ('洛陽', '河南府', '河南洛阳', '属县', '河南府附郭'), ('南陽', '南陽府', '河南南阳', '属县', ''), ('聊城', '東昌府', '山东聊城', '属县', '东昌府附郭'), ('濟南', '濟南府', '山东济南', '属县', ''), ('曹縣', '兖州府', '山东曹县', '属县', ''), ('太原', '太原府', '山西太原', '属县', ''), ('洪洞', '平陽府', '山西洪洞', '属县', ''), ('河東', '平陽府', '山西', '别称', '黄河以东'), ('河津', '平陽府', '山西河津', '属县', ''), ('關中', '西安府', '陕西西安', '别称', ''), ('關西', '西安府', '陕西', '别称', ''), ('長安', '西安府', '陕西西安', '古称', ''), ('三原', '西安府', '陕西三原', '属县', ''), ('豫章', '南昌府', '江西南昌', '古称', '汉置豫章郡'), ('南昌', '南昌府', '江西南昌', '属县', ''), ('豐城', '南昌府', '江西丰城', '属县', ''), ('廬陵', '吉安府', '江西吉安', '古称', ''), ('吉水', '吉安府', '江西吉水', '属县', ''), ('泰和', '吉安府', '江西泰和', '属县', ''), ('永豐', '吉安府', '江西永丰', '属县', ''), ('安福', '吉安府', '江西安福', '属县', ''), ('永新', '吉安府', '江西永新', '属县', ''), ('臨川', '撫州府', '江西抚州', '属县', '抚州府附郭'), ('崇仁', '撫州府', '江西崇仁', '属县', ''), ('盱江', '建昌府', '江西南城', '别称', ''), ('南城', '建昌府', '江西南城', '属县', '建昌府附郭'), ('南豐', '建昌府', '江西南丰', '属县', ''), ('鉛山', '廣信府', '江西铅山', '属县', ''), ('武昌', '武昌府', '湖北武昌', '属县', ''), ('襄陽', '襄陽府', '湖北襄阳', '属县', ''), ('黃岡', '黃州府', '湖北黄冈', '属县', '黄州府附郭'), ('黃安', '黃州府', '湖北红安', '属县', ''), ('沔陽', '沔陽州', '湖北仙桃', '属州', ''), ('崇陽', '武昌府', '湖北崇阳', '属县', ''), ('蜀中', '成都府', '四川', '别称', ''), ('西蜀', '成都府', '四川', '别称', ''), ('成都', '成都府', '四川成都', '属县', ''), ('南充', '順慶府', '四川南充', '属县', ''), ('銅梁', '重慶府', '重庆铜梁', '属县', ''), ('嶺南', '廣州府', '广东广州', '别称', ''), ('羊城', '廣州府', '广东广州', '别称', ''), ('南海', '廣州府', '广东南海', '属县', '广州府附郭'), ('新會', '廣州府', '广东新会', '属县', ''), ('惠州', '惠州府', '广东惠州', '属县', ''), ('閩中', '福州府', '福建福州', '别称', ''), ('侯官', '福州府', '福建福州', '属县', '福州府附郭'), ('晉安', '福州府', '福建福州', '古称', ''), ('溫陵', '泉州府', '福建泉州', '别称', ''), ('晉江', '泉州府', '福建泉州', '属县', '泉州府附郭'), ('同安', '泉州府', '福建厦门', '属县', ''), ('莆田', '興化府', '福建莆田', '属县', '兴化府附郭'), ('漳州', '漳州府', '福建漳州', '属县', ''), ('閩漳', '漳州府', '福建漳州', '别称', ''), ('宛陵', '寧國府', '安徽宣城', '古称', ''), ('宣城', '寧國府', '安徽宣城', '属县', '宁国府附郭'), ('合肥', '廬州府', '安徽合肥', '属县', '庐州府附郭'), ('廬州', '廬州府', '安徽合肥', '属县', ''), ('繡谷', '應天府', '江苏南京', '坊区', '金陵绣谷,书坊聚集地'), ('繡水', '嘉興府', '浙江嘉兴', '别称', '秀水之异写'), ('海陽', '徽州府', '安徽休宁', '古称', '休宁古称海阳'), ('西陵', '杭州府', '浙江杭州', '别称', '西泠'), ('淮陰', '淮安府', '江苏淮安', '属县', ''), ('金壇', '鎮江府', '江苏金坛', '属县', ''), ('金壇縣', '鎮江府', '江苏金坛', '属县', ''), ('嘉善', '嘉興府', '浙江嘉善', '属县', ''), ('鄢陵', '開封府', '河南鄢陵', '属县', ''), ('景陵', '承天府', '湖北天门', '属县', ''), ('永州', '永州府', '湖南永州', '属县', ''), ('高邑', '真定府', '河北高邑', '属县', ''), ('三河', '順天府', '河北三河', '属县', ''), ('北海', '青州府', '山东潍坊', '古称', ''), ('天台', '台州府', '浙江天台', '属县', ''), ('梅溪', '衢州府', '浙江', '别称', ''), ('金谿', '撫州府', '江西金溪', '属县', ''), ('玉溪', '撫州府', '江西', '别称', ''), ('濂溪', '南康府', '江西九江', '别称', '周敦颐濂溪'), ('龍山', '紹興府', '浙江绍兴', '别称', ''), ('華陽', '成都府', '四川成都', '属县', '成都府附郭'), ('大名', '大名府', '河北大名', '属县', ''), ('新野', '南陽府', '河南新野', '属县', ''), ('東海', '淮安府', '江苏连云港', '古称', ''), ('昭陽', '揚州府', '江苏兴化', '别称', ''), ('高陽', '保定府', '河北高阳', '属县', ''), ('平陵', '濟南府', '山东章丘', '古称', ''), ('袁州', '袁州府', '江西宜春', '属县', ''), ('寒山', '蘇州府', '江苏苏州', '别称', '寒山寺一带'), ('查溪', '徽州府', '安徽', '村落', ''), ('安成', '吉安府', '江西安福', '古称', ''), ('伍城', '平陽府', '山西', '古称', ''), ('濬縣', '大名府', '河南浚县', '属县', ''), ('延平', '延平府', '福建南平', '属县', ''), ('建昌', '建昌府', '江西南城', '属县', ''), ('撫州', '撫州府', '江西抚州', '属县', ''), ('宛陵', '寧國府', '安徽宣城', '古称', ''), ('吳橋', '河間府', '河北吴桥', '属县', ''), ('嚴陵', '嚴州府', '浙江建德', '别称', '严子陵'), ('南郡', '荊州府', '湖北荆州', '古称', ''), ('古郇', '平陽府', '山西临猗', '古称', ''), ('京山', '承天府', '湖北京山', '属县', ''), ('永明', '永州府', '湖南江永', '属县', '')]
ALIAS_COUNTY = {'海虞': '常熟县', '虞山': '常熟县', '古虞': '常熟县', '琴川': '常熟县', '常熟': '常熟县', '長洲': '长洲县', '崑山': '昆山县', '吳江': '吴江县', '震澤': '吴江县', '太倉': '太仓州', '婁東': '太仓州', '嘉定': '嘉定县', '金閶': '苏州金阊', '金聞': '苏州金阊', '金間': '苏州金阊', '吳郡': '吴县', '姑蘇': '吴县', '古吳': '吴县', '東吳': '吴县', '吳門': '吴县', '吳中': '吴县', '吳會': '吴县', '句吳': '吴县', '寒山': '吴县', '武林': '杭州', '虎林': '杭州', '杭郡': '杭州', '杭城': '杭州', '西陵': '杭州', '錢塘': '钱塘县', '仁和': '仁和县', '海寧': '海宁县', '海寜': '海宁县', '海昌': '海宁县', '歙縣': '歙县', '歙邑': '歙县', '古歙': '歙县', '紫陽': '歙县', '璫溪': '歙县', '休寧': '休宁县', '休寜': '休宁县', '休陽': '休宁县', '海陽': '休宁县', '婺源': '婺源县', '祁門': '祁门县', '建陽': '建阳', '建邑': '建阳', '潭陽': '建阳', '潭邑': '建阳', '潭城': '建阳', '閩建': '建阳', '建安': '建安县', '建州': '建安县', '芝城': '建安县', '雲間': '华亭县', '華亭': '华亭县', '吳興': '吴兴县', '烏程': '乌程县', '歸安': '归安县', '西吳': '吴兴县', '長興': '长兴县', '嘉禾': '嘉兴县', '秀水': '秀水县', '語溪': '崇德县', '崇德': '崇德县', '平湖': '平湖县', '海鹽': '海盐县', '嘉善': '嘉善县', '繡水': '秀水县', '山陰': '山阴县', '會稽': '会稽县', '越郡': '山阴县', '龍山': '山阴县', '餘姚': '余姚县', '姚江': '余姚县', '諸暨': '诸暨县', '四明': '鄞县', '鄞縣': '鄞县', '古鄞': '鄞县', '毘陵': '武进县', '晉陵': '武进县', '晋陵': '武进县', '延陵': '武进县', '梁溪': '无锡县', '無錫': '无锡县', '錫山': '无锡县', '江陰': '江阴县', '宜興': '宜兴县', '陽羨': '宜兴县', '金陵': '金陵', '秣陵': '金陵', '建業': '金陵', '南都': '金陵', '石城': '金陵', '繡谷': '金陵', '上元': '上元县', '句容': '句容县', '金臺': '宛平县', '順天': '宛平县', '昌平': '昌平州', '三河': '三河县', '豫章': '南昌县', '南昌': '南昌县', '豐城': '丰城县', '廬陵': '庐陵县', '吉水': '吉水县', '泰和': '泰和县', '永豐': '永丰县', '安福': '安福县', '永新': '永新县', '安成': '安福县', '臨川': '临川县', '崇仁': '崇仁县', '盱江': '南城县', '南城': '南城县', '南豐': '南丰县', '溫陵': '晋江', '晉江': '晋江', '同安': '同安县', '閩中': '闽县', '侯官': '侯官县', '晉安': '闽县', '莆田': '莆田', '漳州': '漳州', '閩漳': '漳州', '洛陽': '洛阳县', '大梁': '开封', '開封': '开封', '關中': '西安', '長安': '西安', '三原': '三原县', '太原': '太原', '洪洞': '洪洞县', '嶺南': '南海县', '羊城': '南海县', '南海': '南海县', '新會': '新会县', '宛陵': '宣城县', '宣城': '宣城县', '合肥': '合肥县', '三衢': '衢州', '臨海': '临海县', '括蒼': '临海县', '金華': '金华县', '維揚': '江都县', '廣陵': '江都县', '江都': '江都县', '高郵': '高邮州', '泰州': '泰州', '鎮江': '丹徒县', '金壇': '金坛县', '金壇縣': '金坛县', '武昌': '江夏县', '襄陽': '襄阳县', '黃岡': '黄冈县', '崇陽': '崇阳县', '成都': '成都县', '華陽': '华阳县', '南充': '南充县', '銅梁': '铜梁县', '聊城': '聊城县', '濟南': '历城县', '曹縣': '曹县', '淮陰': '山阳县', '袁州': '宜春县', '鉛山': '铅山县'}
STANDARD_NAMES = set('\n南京 蘇州 杭州 揚州 紹興 嘉興 湖州 寧波 常州 鎮江 徽州 建寧 福州 泉州 漳州\n南昌 吉安 撫州 南陽 開封 洛陽 太原 西安 成都 廣州 武昌 襄陽 濟南 聊城\n應天府 蘇州府 建寧府 平陽府 太原府 廣信府 徽州府 常州府 濟南府 福州府 邵武府 建寧\n'.split())
PROVINCE_NAMES = set('\n福建 浙江 江西 山東 山西 廣東 廣西 四川 雲南 貴州 湖廣 河南 陕西 陝西 北京\n閩 閩中 江南 南直 北直 遼東\n'.split())
NOT_PLACE = set('\n趙府 晋府 晉府 楚府 王府 内府 書林 金陵書林 蜀建書林 蜀建書 季野 何城\n李水普善庵沙門 醫指掌藥性賦藥性 樊維城 劉瑞 宋鑑 戚賢 李可衛 暴孟奇 趙鶴\n安正書堂 廣報寺 茭門別墅 池郡秋浦邑象山 蘇州葉昆池 饒錦溪 天益山 童子山 梅墅\n'.split())
if __name__ == '__main__':
    import pandas as pd
    import sys
    df = pd.DataFrame(ALIAS, columns=['雅称', '标准名', '今属', '类型', '依据'])
    df['人工确认'] = ''
    out = sys.argv[1] if len(sys.argv) > 1 else '/mnt/user-data/outputs/19_雅称对照表.xlsx'
    df.to_excel(out, index=False)
    print(f"{len(df)} 条,归并到 {df['标准名'].nunique()} 个明代府州")
    print(df.groupby('标准名').size().sort_values(ascending=False).head(12).to_string())
    print(f'\n写出:{out}')


# ===== 20_地名对应键.py =====
import argparse
import os
import sys
from importlib import util
import pandas as pd
from opencc import OpenCC
_T2S = OpenCC('t2s')
ROLE_COLS = ['地理_籍贯', '地理_活动地', '地理_刊刻地', '地理_机构所在地']
PROVINCES = ['北京市', '上海市', '天津市', '重庆市', '河北省', '山西省', '辽宁省', '吉林省', '黑龙江省', '江苏省', '浙江省', '安徽省', '福建省', '江西省', '山东省', '河南省', '湖北省', '湖南省', '广东省', '广西', '海南省', '四川省', '贵州省', '云南省', '陕西省', '甘肃省', '青海省', '宁夏', '新疆', '西藏', '内蒙古']

def load_alias(path):
    spec = util.spec_from_file_location('alias_mod', path)
    m = util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return ({a[0]: a[1] for a in m.ALIAS}, m.STANDARD_NAMES, m.PROVINCE_NAMES, m.NOT_PLACE, m.ALIAS_COUNTY)

def strip_province(s):
    if pd.isna(s):
        return None
    t = str(s).strip()
    for p in PROVINCES:
        if t.startswith(p):
            return t[len(p):] or None
    return t

def build_key(v, alias, alias_county, not_place, province_names):
    if pd.isna(v) or not str(v).strip():
        return (None, None, None)
    s = str(v).strip()
    if s in not_place:
        return (None, None, '非地名(解析残留)')
    if s in province_names:
        return (None, None, '省级名(粒度不同,刻书考按县编排)')
    pref = _T2S.convert(alias[s]) if s in alias else _T2S.convert(s)
    if s in alias_county:
        cty = _T2S.convert(alias_county[s])
    elif s in alias:
        cty = pref
    else:
        cty = _T2S.convert(s)
    kind = '雅称归并' if s in alias else '原名直用'
    return (pref, cty, kind)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/14_地理角色标注.csv')
    ap.add_argument('--alias', default='19_雅称对照表.py')
    ap.add_argument('--kaoshu', default='work/08_刻书考_结构化.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    alias, standard, province, not_place, alias_county = load_alias(a.alias)
    print(f'雅称表 {len(alias)} 条;非地名清单 {len(not_place)} 条')
    df = pd.read_csv(a.src, dtype=str, low_memory=False)
    kset = set()
    if os.path.exists(a.kaoshu):
        k = pd.read_csv(a.kaoshu, dtype=str, low_memory=False)
        for col in ['书坊所在地_简', '坊主_籍贯']:
            if col in k.columns:
                for v in k[col].map(strip_province).dropna():
                    kset.add(v)
                    kset.add(str(v).rstrip('县州府'))
    print(f'刻书考地名词汇 {len(kset)} 个\n')
    for col in ROLE_COLS:
        if col not in df.columns:
            continue
        res = df[col].map(lambda v: build_key(v, alias, alias_county, not_place, province))
        df[col + '_府级键'] = res.map(lambda x: x[0])
        df[col + '_对应键'] = res.map(lambda x: x[1])
        df[col + '_键类型'] = res.map(lambda x: x[2])
        df[col + '_可匹配'] = df[col + '_对应键'].map(lambda v: None if pd.isna(v) else '是' if v in kset or str(v).rstrip('县州府') in kset else '否')
        n = df[col].notna().sum()
        key = df[col + '_对应键'].notna().sum()
        ok = (df[col + '_可匹配'] == '是').sum()
        print(f'{col}')
        print(f'    非空 {n:5d} → 生成对应键 {key:5d} → 刻书考可匹配 {ok:5d} ({ok / n * 100:.0f}%)' if n else '    非空 0')
        for t, c in df[col + '_键类型'].value_counts().items():
            print(f'      {t:32s} {c:5d}')
    out = os.path.join(a.out, '20_地名对应键.csv')
    df.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'\n写出:{out}')
if __name__ == '__main__':
    main()


# ===== 21_L2合并简洁版.py =====
import argparse
import os
import re
import sys
from importlib import util
import pandas as pd
from opencc import OpenCC
_T2S = OpenCC('t2s')
PROVINCES = ['北京市', '上海市', '天津市', '重庆市', '河北省', '山西省', '辽宁省', '吉林省', '黑龙江省', '江苏省', '浙江省', '安徽省', '福建省', '江西省', '山东省', '河南省', '湖北省', '湖南省', '广东省', '广西', '海南省', '四川省', '贵州省', '云南省', '陕西省', '甘肃省', '青海省', '宁夏', '新疆', '西藏', '内蒙古']

def load_alias(path):
    spec = util.spec_from_file_location('alias_mod', path)
    m = util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return ({a[0]: a[1] for a in m.ALIAS}, m.ALIAS_COUNTY, m.NOT_PLACE, m.PROVINCE_NAMES)

def strip_province(s):
    if pd.isna(s):
        return None
    t = str(s).strip()
    for p in PROVINCES:
        if t.startswith(p):
            return t[len(p):] or None
    return t

def make_key(v, alias, alias_county, not_place, province_names):
    if pd.isna(v) or not str(v).strip():
        return None
    s = strip_province(str(v).strip())
    if not s or s in not_place or s in province_names:
        return None
    if s in alias_county:
        return _T2S.convert(alias_county[s])
    if s in alias:
        return _T2S.convert(alias[s])
    return _T2S.convert(s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--kaoshu', default='work/08_刻书考_结构化.csv')
    ap.add_argument('--cidian', default='work/11_版刻辞典_结构化.csv')
    ap.add_argument('--alias', default='19_雅称对照表.py')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    alias, alias_county, not_place, province_names = load_alias(a.alias)
    key = lambda v: make_key(v, alias, alias_county, not_place, province_names)
    frames = []
    if os.path.exists(a.kaoshu):
        k = pd.read_csv(a.kaoshu, dtype=str, low_memory=False)
        if '地名_现代整理' not in k.columns or k['地名_现代整理'].notna().sum() == 0:
            k['地名_现代整理'] = k['书坊所在地_简'].map(lambda v: None if pd.isna(v) else any((m in str(v) for m in ['省', '市', '区'])))
        kb = pd.DataFrame({'ID': [f'L2b-{i:06d}' for i in range(1, len(k) + 1)], '来源': 'L2b 刻书考', '题名': k.get('书名_纯'), '著者': k.get('作者'), '刊刻者': k.get('坊主_姓名'), '刊刻者籍贯': k.get('坊主_籍贯'), '书坊堂号': k.get('书坊_简'), '书坊所在地': k.get('书坊所在地_简'), '刊刻地': k.get('书坊所在地_简'), '年号纪年': k.get('书名_纪年'), '坊主字': None, '坊主号': None, '身份类型': None, '地名_现代整理': k.get('地名_现代整理'), '原始出处': k.get('来源汇编')})
        frames.append(kb)
        print(f'L2b 刻书考:{len(kb)} 条')
    if os.path.exists(a.cidian):
        c = pd.read_csv(a.cidian, dtype=str, low_memory=False)
        c = c[c.get('朝代') == '明'] if '朝代' in c.columns else c
        ca = pd.DataFrame({'ID': [f'L2a-{i:06d}' for i in range(1, len(c) + 1)], '来源': 'L2a 版刻辞典', '题名': c.get('所刻书目'), '著者': None, '刊刻者': c.get('词目'), '刊刻者籍贯': c.get('籍贯'), '书坊堂号': c.get('互见'), '书坊所在地': c.get('籍贯'), '刊刻地': c.get('籍贯'), '年号纪年': c.get('活动年号'), '坊主字': c.get('字'), '坊主号': c.get('号'), '身份类型': c.get('身份类型'), '地名_现代整理': None, '原始出处': '瞿冕良《中国古籍版刻辞典》增订本'})
        frames.append(ca)
        print(f'L2a 版刻辞典(明代):{len(ca)} 条')
    df = pd.concat(frames, ignore_index=True)
    for src, dst in [('刊刻者籍贯', '籍贯_对应键'), ('书坊所在地', '书坊所在地_对应键'), ('刊刻地', '刊刻地_对应键')]:
        df[dst] = df[src].map(key)
    df = df[['ID', '来源', '题名', '著者', '刊刻者', '刊刻者籍贯', '书坊堂号', '书坊所在地', '刊刻地', '籍贯_对应键', '书坊所在地_对应键', '刊刻地_对应键', '年号纪年', '坊主字', '坊主号', '身份类型', '地名_现代整理', '原始出处']]
    print(f'\nL2 合计 {len(df)} 条')
    print('\n各字段非空:')
    for c_ in df.columns:
        print(f'  {c_:16s} {df[c_].notna().sum():6d}')
    print('\n按来源:')
    print(df.groupby('来源').size().to_string())
    csv = os.path.join(a.out, 'L2_简洁版.csv')
    df.to_csv(csv, index=False, encoding='utf-8-sig')
    xlsx = os.path.join(a.out, 'L2_简洁版.xlsx')
    with pd.ExcelWriter(xlsx, engine='xlsxwriter') as w:
        df.to_excel(w, sheet_name='全部', index=False)
        for s_ in df['来源'].unique():
            df[df['来源'] == s_].to_excel(w, sheet_name=s_.split()[0], index=False)
    print(f'\n写出:\n  {csv}\n  {xlsx}')
if __name__ == '__main__':
    main()


# ===== 22_L1_L2b匹配.py =====
import argparse
import os
import re
import pandas as pd
from opencc import OpenCC
from rapidfuzz import fuzz, process
_T2S = OpenCC('t2s')
TITLE_FUZZ = 85
PERSON_FUZZ = 70
NEVER = {frozenset('续总'), frozenset('书画'), frozenset('续正'), frozenset('前后'), frozenset('内外'), frozenset('续初'), frozenset('正副'), frozenset('上下')}
SPLIT_WORDS = {'续', '正', '前', '后', '内', '外', '初', '总', '别', '附'}

def norm_title(t):
    if not isinstance(t, str):
        return None
    s = re.sub('[\\s\\u3000,，。、;；:：()（）\\[\\]【】]', '', _T2S.convert(t))
    s = re.sub('^(新刊|新编|重刊|重编|重刻|校正|新锲|鼎锲|精选|鼎镌)', '', s)
    return s or None

def norm_person(p):
    return _T2S.convert(re.sub('\\s', '', p)) if isinstance(p, str) else None

def semantic_ok(a, b):
    if len(a) == len(b):
        d = [i for i in range(len(a)) if a[i] != b[i]]
        if len(d) == 1 and frozenset((a[d[0]], b[d[0]])) in NEVER:
            return False
    s, l = (a, b) if len(a) < len(b) else (b, a)
    if s in l and l.replace(s, '', 1) in SPLIT_WORDS:
        return False
    return True
ERA_RANGE = [('洪武', 1368, 1398), ('建文', 1399, 1402), ('永乐', 1403, 1424), ('洪熙', 1425, 1425), ('宣德', 1426, 1435), ('正统', 1436, 1449), ('景泰', 1450, 1456), ('天顺', 1457, 1464), ('成化', 1465, 1487), ('弘治', 1488, 1505), ('正德', 1506, 1521), ('嘉靖', 1522, 1566), ('隆庆', 1567, 1572), ('万历', 1573, 1620), ('泰昌', 1620, 1620), ('天启', 1621, 1627), ('崇祯', 1628, 1644)]

def era_match(year, era_text):
    if pd.isna(year) or not isinstance(era_text, str):
        return False
    try:
        y = int(float(year))
    except Exception:
        return False
    e = _T2S.convert(era_text)
    for n, lo, hi in ERA_RANGE:
        if n in e:
            return lo <= y <= hi
    return False

def person_match(a, b):
    if not isinstance(a, str) or not isinstance(b, str) or (not a) or (not b):
        return False
    if a == b:
        return 'exact'
    if a[0] != b[0]:
        return False
    if a.endswith('氏') or b.endswith('氏'):
        return 'surname'
    return 'fuzzy' if fuzz.ratio(a, b) >= PERSON_FUZZ else False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--l1', default='work/L1_简洁版.csv')
    ap.add_argument('--kaoshu', default='work/08_刻书考_结构化.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    l1 = pd.read_csv(a.l1, dtype=str, low_memory=False)
    k = pd.read_csv(a.kaoshu, dtype=str, low_memory=False)
    l1['_t'] = l1['题名'].map(norm_title)
    l1['_p'] = l1['刊刻者'].map(norm_person)
    k['_t'] = k['书名_纯'].map(lambda s: norm_title(str(s).split('；')[0]) if isinstance(s, str) else None)
    k['_p'] = k['坊主_姓名'].map(norm_person)
    l1_titles = sorted({t for t in l1['_t'].tolist() if isinstance(t, str)})
    l1_set = set(l1_titles)
    l1_idx = l1.dropna(subset=['_t']).groupby('_t')
    kt = [t for t in k['_t'].dropna().unique() if isinstance(t, str)]
    cand = [t for t in kt if t not in l1_set]
    fmap = {}
    if cand:
        res = process.cdist(cand, l1_titles, scorer=fuzz.ratio, score_cutoff=TITLE_FUZZ, workers=-1)
        for i, row in enumerate(res):
            j = row.argmax()
            if row[j] >= TITLE_FUZZ and semantic_ok(cand[i], l1_titles[j]):
                fmap[cand[i]] = (l1_titles[j], int(row[j]))
    print(f'书名:精确可对 {len(kt) - len(cand)} 个;模糊可对 {len(fmap)} 个(已排除语义对立)')
    rows = []
    for _, r in k[k['_t'].notna()].iterrows():
        t = r['_t']
        if t in l1_idx.groups:
            tgt, tkind, tscore = (t, '精确', 100)
        elif t in fmap and fmap[t][0] in l1_idx.groups:
            tgt, tkind, tscore = (fmap[t][0], '模糊', fmap[t][1])
        else:
            continue
        for _, c in l1_idx.get_group(tgt).iterrows():
            pk = person_match(r['_p'], c['_p'])
            if not pk:
                if pd.notna(c['_p']) or pd.isna(r['_p']):
                    continue
                if not era_match(c.get('年代'), r.get('书名_纪年')):
                    continue
                pk = 'L1无刻者'
            lvl = 'M5' if pk == 'L1无刻者' else 'M1' if tkind == '精确' and pk == 'exact' else 'M2' if tkind == '精确' else 'M3' if pk == 'exact' else 'M4'
            rows.append(dict(匹配级别=lvl, 级别说明={'M1': '书名精确+人名相同', 'M2': '书名精确+姓氏相容', 'M3': '书名模糊+人名相同', 'M4': '书名模糊+姓氏相容', 'M5': 'L1无刻者,书名+年代吻合(纯补空)'}[lvl], 书名相似=tscore, 人名关系=pk, L1_ID=c['ID'], L1_题名=c['题名'], L1_刊刻者=c['刊刻者'], L1_堂号=c['书坊堂号'], L1_籍贯=c.get('刊刻者籍贯'), L1_书坊所在地=c.get('书坊所在地'), L1_刊刻地=c['刊刻地'], L1_年代=c['年代'], L2b_书名=r['书名_纯'], L2b_坊主=r['坊主_姓名'], L2b_书坊=r.get('书坊_简'), L2b_籍贯=r.get('坊主_籍贯'), L2b_坊址=r.get('书坊所在地_简'), L2b_字=r.get('坊主_字'), L2b_地名现代整理=r.get('地名_现代整理'), L2b_号=r.get('坊主_号'), L2b_功名=r.get('坊主_功名'), L2b_官职=r.get('坊主_官职'), L2b_纪年=r.get('书名_纪年'), 人工确认=''))
            break
    m = pd.DataFrame(rows)
    import re as _re
    _PROV = _re.compile('^(北京市|上海市|天津市|重庆市|河北省|山西省|辽宁省|吉林省|黑龙江省|江苏省|浙江省|安徽省|福建省|江西省|山东省|河南省|湖北省|湖南省|广东省|广西|海南省|四川省|贵州省|云南省|陕西省|甘肃省|青海省|宁夏|新疆|西藏|内蒙古)')

    def _same(a, b):
        if not isinstance(a, str) or not isinstance(b, str):
            return None
        A = _T2S.convert(a)
        B = _PROV.sub('', _T2S.convert(b))
        if not A or not B:
            return None
        return A in B or B in A or A.rstrip('府县州') == B.rstrip('府县州')
    m['籍贯一致'] = [_same(r['L1_籍贯'], r['L2b_籍贯']) for _, r in m.iterrows()]
    m['刊刻地_对_坊址'] = [_same(r['L1_刊刻地'], r['L2b_坊址']) for _, r in m.iterrows()]
    m['刊刻地_对_籍贯'] = [_same(r['L1_刊刻地'], r['L2b_籍贯']) for _, r in m.iterrows()]
    print(f'\n匹配 {len(m)} 条')
    for lvl in ['M1', 'M2', 'M3', 'M4', 'M5']:
        sub = m[m['匹配级别'] == lvl]
        print(f"  {lvl} {(sub['级别说明'].iloc[0] if len(sub) else ''):26s} {len(sub):5d}")
    print(f'\n可传递的身份信息:')
    for c_, label in [('L2b_籍贯', '籍贯'), ('L2b_功名', '功名'), ('L2b_官职', '官职'), ('L2b_字', '字号')]:
        print(f'  {label:6s} {m[c_].notna().sum():5d} 条')
    n_l1 = l1['刊刻者'].notna().sum()
    cov = m['L1_ID'].nunique()
    print(f'\n覆盖率:L1 有刊刻者 {n_l1} 行,其中 {cov} 行获得匹配 ({cov / n_l1 * 100:.1f}%)')
    gen = m[m['人名关系'] == 'surname']
    print(f"\nX氏泛称→实名补全:{len(gen)} 条,涉及 {gen['L1_刊刻者'].nunique()} 个泛称")
    csv = os.path.join(a.out, '22_L1_L2b匹配.csv')
    m.to_csv(csv, index=False, encoding='utf-8-sig')
    xlsx = os.path.join(a.out, '22_L1_L2b匹配.xlsx')
    with pd.ExcelWriter(xlsx, engine='xlsxwriter') as w:
        m.to_excel(w, sheet_name='全部匹配', index=False)
        for lvl in ['M1', 'M2', 'M3', 'M4', 'M5']:
            sub = m[m['匹配级别'] == lvl]
            if len(sub):
                sub.to_excel(w, sheet_name=lvl, index=False)
        if len(gen):
            gen.to_excel(w, sheet_name='泛称补全', index=False)
    print(f'\n写出:\n  {csv}\n  {xlsx}')
if __name__ == '__main__':
    main()


# ===== 23_SM合并.py =====
import argparse
import os
import re
import pandas as pd
from opencc import OpenCC
from rapidfuzz import fuzz
_T2S = OpenCC('t2s')
_PROV = re.compile('^(北京市|上海市|天津市|重庆市|河北省|山西省|辽宁省|吉林省|黑龙江省|江苏省|浙江省|安徽省|福建省|江西省|山东省|河南省|湖北省|湖南省|广东省|广西|海南省|四川省|贵州省|云南省|陕西省|甘肃省|青海省|宁夏|新疆|西藏|内蒙古)')
FIELDS = {'刊刻者': 'L2b_坊主', '刊刻者籍贯': 'L2b_籍贯', '刊刻地': 'L2b_坊址', '书坊所在地': 'L2b_坊址', '书坊堂号': 'L2b_书坊'}
EXTRA = {'坊主字': 'L2b_字', '坊主号': 'L2b_号', '功名': 'L2b_功名', '官职': 'L2b_官职'}

def clean(v):
    if pd.isna(v) or not str(v).strip():
        return None
    s = _PROV.sub('', _T2S.convert(str(v).strip()))
    return s or None

def relation(l1v, l2v):
    a, b = (clean(l1v), clean(l2v))
    if b is None:
        return (False, None)
    if a is None:
        return (True, '补空')
    if a == b:
        return (False, '一致')
    if a in b or b in a or a.rstrip('府县州') == b.rstrip('府县州'):
        return (True, '精度提升')
    return (True, '值替换')

def match_strength(r):
    score, detail = (0, [])
    if r.get('匹配级别') in ('M1', 'M2'):
        score += 2
        detail.append('书名精确')
    else:
        score += 1
        detail.append('书名模糊')
    if r.get('人名关系') == 'exact':
        score += 2
        detail.append('人名全等')
    elif r.get('人名关系') == 'surname':
        score += 1
        detail.append('姓氏相容')
    a, b = (clean(r.get('L1_堂号')), clean(r.get('L2b_书坊')))
    if a and b and (a == b or a in b or b in a):
        score += 2
        detail.append('堂号吻合')
    y, era = (r.get('L1_年代'), str(r.get('L2b_纪年') or ''))
    if pd.notna(y) and era:
        try:
            yi = int(float(y))
            for name, lo, hi in [('洪武', 1368, 1398), ('永乐', 1403, 1424), ('宣德', 1426, 1435), ('正统', 1436, 1449), ('成化', 1465, 1487), ('弘治', 1488, 1505), ('正德', 1506, 1521), ('嘉靖', 1522, 1566), ('隆庆', 1567, 1572), ('万历', 1573, 1620), ('天启', 1621, 1627), ('崇祯', 1628, 1644)]:
                if name in _T2S.convert(era) and lo <= yi <= hi:
                    score += 2
                    detail.append('年代吻合')
                    break
        except Exception:
            pass
    return (score, '+'.join(detail))
M_THRESHOLD = 5

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--l1', default='work/L1_简洁版.csv')
    ap.add_argument('--match', default='work/22_L1_L2b匹配.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    l1 = pd.read_csv(a.l1, dtype=str, low_memory=False)
    m = pd.read_csv(a.match, dtype=str, low_memory=False)
    m[['_强度', '_强度明细']] = m.apply(lambda r: pd.Series(match_strength(r)), axis=1)
    print('匹配强度分布:')
    print(m['_强度'].value_counts().sort_index().to_string())
    print(f"\n达到 M 版替换门槛(≥{M_THRESHOLD}):{(m['_强度'] >= M_THRESHOLD).sum()} 条")
    m = m.sort_values('_强度', ascending=False).drop_duplicates('L1_ID')
    lut = m.set_index('L1_ID')
    print(f'去重后可用于合并的 L1 记录:{len(lut)} 条')
    for ver in ['S', 'M']:
        d = l1.copy()
        stats = {'补空': 0, '精度提升': 0, '值替换': 0, '冲突未改': 0}
        for col, l2col in FIELDS.items():
            if col not in d.columns:
                continue
            d[col + '_L1原值'] = d[col]
            d[col + '_来源'] = d[col].map(lambda v: '总目' if pd.notna(v) else None)
            d[col + '_冲突'] = None
            for i, row in d.iterrows():
                rid = row['ID']
                if rid not in lut.index:
                    continue
                r = lut.loc[rid]
                need, kind = relation(row[col], r.get(l2col))
                if not need:
                    continue
                if kind == '补空':
                    d.at[i, col] = r[l2col]
                    d.at[i, col + '_来源'] = 'L2b补空'
                    stats['补空'] += 1
                elif ver == 'M' and int(r['_强度']) >= M_THRESHOLD:
                    d.at[i, col] = r[l2col]
                    d.at[i, col + '_来源'] = f'L2b覆盖·{kind}'
                    stats[kind] += 1
                else:
                    d.at[i, col + '_冲突'] = r[l2col]
                    stats['冲突未改'] += 1
        for col, l2col in EXTRA.items():
            d[col] = d['ID'].map(lambda x: lut.loc[x, l2col] if x in lut.index else None)
            d[col + '_来源'] = d[col].map(lambda v: 'L2b' if pd.notna(v) else None)
        print(f'\n=== L1+L2b_{ver} ===')
        for k, v in stats.items():
            print(f'  {k:8s} {v:5d}')
        for col in ['刊刻者', '刊刻者籍贯', '刊刻地']:
            print(f'  {col:8s} 非空 {l1[col].notna().sum():5d} → {d[col].notna().sum():5d}')
        path = os.path.join(a.out, f'L1_L2b_{ver}.csv')
        d.to_csv(path, index=False, encoding='utf-8-sig')
        print(f'  写出 {path}')
if __name__ == '__main__':
    main()


# ===== 24_L2b字段清洗.py =====
import argparse
import os
import re
import pandas as pd
TANGHAO_TAIL = ('堂', '斋', '齋', '轩', '軒', '阁', '閣', '楼', '樓', '馆', '館', '居', '舍', '书院', '書院', '山房', '精舍', '书舍', '書舍')
SHOP_MARK = ('书林', '書林', '书坊', '書坊', '书铺', '書鋪', '书肆', '書肆')
PRINCE = ('藩', '府')
HAO_PAT = re.compile('^(别号|別號|自号|自號|又号|又號|亦号|亦號|晚号|晚號|号|號)(.+)$')

def classify_paren(content):
    c = str(content).strip()
    if re.search('(省|市)?[\\u4e00-\\u9fff]{2,4}(县|縣|州|府|市)?人$', c):
        return ('籍贯', re.sub('人$', '', c))
    if re.match('^字(.+)$', c):
        return ('字', re.match('^字(.+)$', c).group(1))
    if re.match('^(号|號)(.+)$', c):
        return ('号', re.match('^(号|號)(.+)$', c).group(2))
    if any((c.endswith(t) for t in TANGHAO_TAIL)):
        return ('堂号', c)
    if any((m in c for m in SHOP_MARK)):
        return ('书林标记', c)
    if re.match('^[\\u4e00-\\u9fff]{2,4}$', c) and (not any((p in c for p in PRINCE))):
        return ('别名', c)
    return ('待定', c)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='work/08_刻书考_结构化.csv')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    k = pd.read_csv(a.src, dtype=str, low_memory=False)
    n0 = len(k)
    for c in ['坊主_堂号', '坊主_别名', '坊主_書林标记', '清洗说明']:
        k[c] = None
    stats = {'括号→堂号': 0, '括号→书林': 0, '括号→别名': 0, '括号→待定': 0, '籍贯→号': 0, '多人拆行': 0, '姓名去字号': 0}
    for i, r in k.iterrows():
        nm = r.get('坊主_姓名')
        if pd.isna(nm):
            continue
        m = re.search('[（(]([^）)]+)[）)]?', str(nm))
        if not m:
            continue
        kind, content = classify_paren(m.group(1))
        base = re.sub('[（(][^）)]*[）)]?', '', str(nm)).strip()
        k.at[i, '坊主_姓名'] = base or None
        if kind == '籍贯':
            if pd.isna(k.at[i, '坊主_籍贯']):
                k.at[i, '坊主_籍贯'] = content
            stats['括号→籍贯'] = stats.get('括号→籍贯', 0) + 1
        elif kind == '字':
            if pd.isna(k.at[i, '坊主_字']):
                k.at[i, '坊主_字'] = content
            stats['括号→字'] = stats.get('括号→字', 0) + 1
        elif kind == '号':
            if pd.isna(k.at[i, '坊主_号']):
                k.at[i, '坊主_号'] = content
            stats['括号→号'] = stats.get('括号→号', 0) + 1
        elif kind == '堂号':
            k.at[i, '坊主_堂号'] = content
            stats['括号→堂号'] += 1
        elif kind == '书林标记':
            k.at[i, '坊主_書林标记'] = content
            stats['括号→书林'] += 1
        elif kind == '别名':
            k.at[i, '坊主_别名'] = content
            stats['括号→别名'] += 1
        else:
            k.at[i, '坊主_别名'] = content
            stats['括号→待定'] += 1
        k.at[i, '清洗说明'] = f'姓名括号「{content}」→{kind}'
    for i, r in k.iterrows():
        nm = r.get('坊主_姓名')
        if pd.isna(nm):
            continue
        m = re.match('^(.+?)[：:]\\s*字(.+)$', str(nm))
        if m:
            k.at[i, '坊主_姓名'] = m.group(1).strip()
            if pd.isna(k.at[i, '坊主_字']):
                k.at[i, '坊主_字'] = m.group(2).strip()
            k.at[i, '清洗说明'] = '姓名粘连字号,已分离'
            stats['姓名去字号'] += 1
    for i, r in k.iterrows():
        g = r.get('坊主_籍贯')
        if pd.isna(g):
            continue
        m = HAO_PAT.match(str(g).strip())
        if m:
            if pd.isna(k.at[i, '坊主_号']):
                k.at[i, '坊主_号'] = m.group(2)
            k.at[i, '坊主_籍贯'] = None
            k.at[i, '清洗说明'] = f'籍贯实为别号「{m.group(2)}」,已移入号列'
            stats['籍贯→号'] += 1
    SPLIT = re.compile('[、；;]')
    new_rows, drop_idx = ([], [])
    for i, r in k.iterrows():
        nm = r.get('坊主_姓名')
        if pd.isna(nm) or not SPLIT.search(str(nm)):
            continue
        parts = [p.strip() for p in SPLIT.split(str(nm)) if p.strip()]
        if len(parts) < 2:
            continue
        drop_idx.append(i)
        for j, p in enumerate(parts, 1):
            nr = r.copy()
            nr['坊主_姓名'] = p
            nr['刻者序号'] = j
            nr['刻者总数'] = len(parts)
            nr['清洗说明'] = f'多人并列已拆行({j}/{len(parts)})'
            new_rows.append(nr)
        stats['多人拆行'] += 1
    if new_rows:
        k = pd.concat([k.drop(index=drop_idx), pd.DataFrame(new_rows)], ignore_index=True)
    print(f'清洗前 {n0} 行 → 清洗后 {len(k)} 行')
    for kk, v in stats.items():
        print(f'  {kk:12s} {v:5d}')
    print('\n清洗后残留检查:')
    nm = k['坊主_姓名'].dropna()
    print(f"  姓名仍含括号 {int(nm.str.contains('[（(]', na=False).sum())},仍含分隔符 {int(nm.str.contains('、|；|;', na=False).sum())}")
    g = k['坊主_籍贯'].dropna()
    print(f"  籍贯仍含「号」 {int(g.str.contains('号|號', na=False).sum())}")
    out = os.path.join(a.out, '24_L2b已清洗.csv')
    k.to_csv(out, index=False, encoding='utf-8-sig')
    print(f'\n写出:{out}')
if __name__ == '__main__':
    main()


# ===== 25_L2C刊工全录解析.py =====
import argparse
import glob
import os
import re
import pandas as pd
from docx import Document
VER_VERB = '(?:校刊|校刻|重刊|重刻|補刊|遞修|刊|刻|印|活字印|寫|鈔|抄)本'
TANG = re.compile('(堂|閣|齋|樓|軒|館|書院|山房|精舍|書舍|書坊|書林|書屋|草堂)')
OFFICE = re.compile('(尚書|侍郎|巡撫|巡按|布政|按察|知府|知縣|知州|通判|推官|御史|提學|同知|縣丞|教諭|内府|國子監|經廠|司禮監|府學|縣學|儒學)')
PRINCE = re.compile('(藩|[\\u4e00-\\u9fff]府)$')
KNOWN_PLACES = sorted({'金陵', '南京', '建陽', '建邑', '建安', '潭陽', '蘇州', '吳郡', '姑蘇', '金閶', '長洲', '常熟', '海虞', '杭州', '武林', '錢塘', '仁和', '徽州', '新安', '歙縣', '休寧', '婺源', '松江', '華亭', '雲間', '湖州', '吳興', '烏程', '歸安', '嘉興', '秀水', '紹興', '山陰', '會稽', '餘姚', '寧波', '四明', '鄞縣', '常州', '無錫', '毘陵', '江陰', '宜興', '鎮江', '丹徒', '揚州', '維揚', '江都', '太倉', '崑山', '吳江', '福州', '閩中', '泉州', '溫陵', '漳州', '莆田', '南昌', '豫章', '吉安', '廬陵', '臨川', '撫州', '建昌', '北京', '順天', '金臺', '開封', '大梁', '洛陽', '太原', '平陽', '西安', '關中', '濟南', '聊城', '東昌', '武昌', '襄陽', '黃岡', '成都', '蜀中', '廣州', '嶺南', '南海', '宣城', '寧國', '徽郡', '古歙', '三衢', '南充', '晉江', '晋江', '虞山', '毘陵', '丹陽', '句容', '上元', '江寧', '歙邑', '婺源', '祁門', '長興', '德清', '桐鄉', '崇德', '平湖', '海鹽', '嘉善', '諸暨', '上虞', '慈溪', '奉化', '臨海', '天台', '金華', '蘭溪', '東陽', '義烏', '衢州', '嚴州', '建德', '溫州', '永嘉', '處州', '麗水', '台州', '泰和', '吉水', '廬陵', '安福', '永新', '南城', '南豐', '鉛山', '弋陽', '浮梁', '饒州', '廣信', '南陽', '洛陽', '汝州', '歸德', '彰德', '衛輝', '懷慶', '開封', '陳州', '許州', '曲阜', '濟寧', '兖州', '青州', '登州', '萊州', '東昌', '德州', '臨清', '保定', '真定', '河間', '順德', '廣平', '大名', '宣府', '永平', '蒲州', '絳州', '解州', '澤州', '潞安', '汾州', '洪洞', '臨汾', '鳳翔', '漢中', '延安', '慶陽', '平涼', '鞏昌', '臨洮', '重慶', '敘州', '順慶', '保寧', '夔州', '瀘州', '眉州', '嘉定州', '岳州', '常德', '衡州', '寶慶', '辰州', '永州', '郴州', '長沙', '潮州', '惠州', '肇慶', '韶州', '雷州', '瓊州', '桂林', '梧州', '柳州', '安慶', '池州', '太平', '廬州', '鳳陽', '滁州', '和州', '廣德', '徽郡'}, key=len, reverse=True)

def read_paragraphs(patterns, src):
    ps = []
    for pat in patterns:
        for f in sorted(glob.glob(os.path.join(src, pat))):
            ps += [p.text.strip() for p in Document(f).paragraphs if p.text.strip()]
    return ps

def merge_wrapped(lines, end_pat, max_lookahead=3):
    out = []
    i, n = (0, len(lines))
    while i < n:
        t = lines[i]
        if not re.match('^\\d{3,4}[、,．.]', t):
            i += 1
            continue
        buf = t
        j = i + 1
        while not re.search(end_pat, buf) and j < n and (j - i <= max_lookahead) and (not re.match('^\\d{3,4}[、,．.]', lines[j])):
            buf += lines[j]
            j += 1
        out.append(buf)
        i = j if j > i + 1 else i + 1
    return out

def entity_type(name):
    n = str(name)
    if TANG.search(n):
        return '堂号/书坊'
    if OFFICE.search(n):
        return '官署/官职'
    if PRINCE.search(n):
        return '藩府'
    return '人名'
ERA_NAMES = '洪武|建文|永樂|永乐|洪熙|宣德|正統|正统|景泰|天順|天顺|成化|弘治|正德|嘉靖|隆慶|隆庆|萬曆|萬歷|萬唇|萬僭|萬磨|万曆|万历|萬厯|泰昌|天啟|天启|崇禎|崇祯|崇楨|順治|顺治|康熙|乾隆|隆萬|隆万|靖|禎|啓|曆|歷'
CN_NUM = '[元一二三四五六七八九十百千\\d]'
JUNK = re.compile('^(初年?|末|中葉|中叶|間|间|原|前|後|后|年|明|清|元|[元一二三四五六七八九十百千\\d]+|(?:' + ERA_NAMES + ')[元一二三四五六七八九十百千\\d]*年?[間间]?原?)$')
OFFICE_TITLE = '知府|知縣|知州|通判|推官|同知|縣丞|巡撫|巡按|布政使?|按察使?|提學|御史|都御史|教諭|訓導|尚書|侍郎|郎中|主事|參政|參議|僉事'

def split_prefix(seg):
    if not seg:
        return (None, None, None)
    t = str(seg).strip()
    place = None
    for pl in KNOWN_PLACES:
        if t.startswith(pl):
            place, t = (pl, t[len(pl):])
            break
    office = None
    mo = re.match('^(' + OFFICE_TITLE + ')', t)
    if mo:
        office, t = (mo.group(1), t[mo.end():])
    elif place is None:
        mo2 = re.search('^([\\u4e00-\\u9fff]{2,4})(' + OFFICE_TITLE + ')', t)
        if mo2:
            place, office, t = (mo2.group(1), mo2.group(2), t[mo2.end():])
    return (place, office, t.strip() or None)

def split_responsible(ver_text):
    if not ver_text:
        return ([], False)
    t = str(ver_text)
    has_deng = bool(re.search('等\\s*(?:校)?(?:刊|刻)', t))
    t = re.sub('[（(]?\\d{3,4}[）)]?', '', t)
    t = re.sub('[（(][^）)]*[）)]?', '', t)
    t = re.sub('^.*?' + CN_NUM + '+[卷册冊]', '', t)
    t = re.sub('^(?:明|清|元|宋)?', '', t)
    t = re.sub('(?:' + ERA_NAMES + ')' + CN_NUM + '*年?[間间]?', '', t)
    t = re.sub('^(?:初年?|末年?|中葉|中叶|前期|後期|后期|間|间|原)+', '', t)
    t = re.sub('(?:等|重|原|新|初)?' + VER_VERB + '.*$', '', t)
    t = re.sub('^(?:初年?|末|間|间|原|前|後|后)+', '', t)
    parts = [p.strip() for p in re.split('[、,，和]', t) if p.strip()]
    out = []
    GANZHI = '甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥'
    PLACE_PREFIX = '金陵|建陽|建邑|蘇州|杭州|武林|新安|徽郡|徽州|歙縣|休寧|吳郡|姑蘇|常熟|海虞|華亭|雲間|무錫|無錫|丹陽|京口|山東|山西|江西|福建|浙江|南京|北京|古鄞|錢塘|仁和|長洲|太倉|嘉興|湖州|寧波|紹興|建安|潭陽'
    for p in parts:
        p = re.sub('^(?:' + ERA_NAMES + ')' + CN_NUM + '*年?[間间]?', '', p)
        p = re.sub('^[' + GANZHI + ']{1,2}(?=[\\u4e00-\\u9fff])', '', p)
        p = re.sub('^[' + GANZHI + ']{1,2}$', '', p)
        p = re.sub('^(?:' + PLACE_PREFIX + ')', '', p)
        p = re.sub('^' + CN_NUM + '*年', '', p)
        p = re.sub('^(?:' + ERA_NAMES + ')', '', p)
        p = re.sub('(?:撰|寫|写|刻|刊|校|編|编|輯|辑|補|补|增|修|梓|鐫|镌)+$', '', p)
        p = p.strip('\u3000 ·。;；)')
        if not p or JUNK.match(p) or len(p) > 12 or (len(p) < 2):
            continue
        out.append(p)
    return (out, has_deng)
SURNAME = set('趙錢孫李周吳鄭王馮陳褚衛蔣沈韓楊朱秦尤許何呂施張孔曹嚴華金魏陶姜戚謝鄒喻柏水竇章雲蘇潘葛奚范彭郎魯韋昌馬苗鳳花方俞任袁柳酆鮑史唐費廉岑薛雷賀倪湯滕殷羅畢郝鄔安常樂于時傅皮卞齊康伍余元卜顧孟平黄和穆蕭尹姚邵湛汪祁毛禹狄米貝明臧計伏成戴談宋茅龐熊紀舒屈項祝董梁杜阮藍閔席季麻強賈路婁危江童顏郭梅盛林刁鍾徐邱駱高夏蔡田樊胡凌霍虞萬支柯管盧莫經房裘繆解應宗丁宣鄧郁單杭洪包諸左石崔吉鈕龔程嵇邢滑裴陸榮翁荀羊惠甄曲家封芮儲靳松段富焦巴弓侯全郗班仰仲宮寧欒甘厲戎祖武符劉景詹束龍葉幸司黎薄印白蒲邰鄂索咸籍賴卓藺屠蒙池喬陰胥聞莘黨翟譚貢勞姬申堵冉宰雍桑桂濮牛壽邊扈燕冀浦尚農溫別莊晏柴瞿閻連茹習宦艾魚容向古易慎戈廖庾暨居衡步都耿滿弘匡國文寇廣祿闕東歐利越夔隆師聶冷辛那簡饒空曾沙鞠須豐巢關相查后荊游竺權蓋益桓公佘涂丘')
HOLDING = re.compile('(藏$|藏[^書书]|影印|圖書館|图书馆|博物|館藏|馆藏|自藏)')
BIBLIO_JUNK = re.compile('([一二三四五六七八九十百\\d]+[卷册冊]|[\\[\\]］［]|無卷數|无卷数|\\d)')

def looks_like_name(v, etype):
    v = str(v)
    if HOLDING.search(v) or BIBLIO_JUNK.search(v):
        return False
    if etype != '人名':
        return True
    if re.search('(刻|刊|印|寫|写|撰|校|補|补|修|梓|年|間|间|初|末|藏)', v):
        return False
    return bool(v) and v[0] in SURNAME

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/user-data/uploads')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    up = read_paragraphs(['*刊工姓名全录*.docx'], a.src)
    print(f'上册段落 {len(up)}')
    BOOKISH = re.compile('卷|刻本|刊本|印本|抄本|[（(]\\d{1,4}[）)]|年|明|清')
    rows_kg, cur = ([], None)
    for t in up:
        clean = t.replace(' ', '')
        if 2 <= len(clean) <= 4 and (not BOOKISH.search(clean)):
            cur = clean
            continue
        for bid in re.findall('[（(](\\d{1,4})[）)]', t):
            if cur:
                rows_kg.append(dict(刊工=cur, 书目编号=bid, 上册行=t))
    kg = pd.DataFrame(rows_kg)
    print(f"  刊工×书 配对 {len(kg)},不同刊工 {kg['刊工'].nunique()},不同书目 {kg['书目编号'].nunique()}")
    dn = read_paragraphs(['*刊工姓名全錄*.docx'], a.src)
    print(f'下册段落 {len(dn)}')
    ent_lines = merge_wrapped(dn, VER_VERB)
    books, respon = ([], [])
    for t in ent_lines:
        m = re.match('^(\\d{3,4})[、,．.]\\s*(.+)$', t)
        if not m:
            continue
        bid, body = (m.group(1), m.group(2))
        mv = re.search('((?:明|清|元)?[^\\s]{0,40}?' + VER_VERB + ')', body)
        ver = mv.group(1) if mv else None
        title = body[:mv.start()].strip() if mv else body.strip()
        juan = re.search('([一二三四五六七八九十百千\\d]+卷)', title)
        year = re.search('[（(](\\d{4})[）)]', body)
        place = None
        if ver:
            mp = re.search('([\\u4e00-\\u9fff]{2,4})(?=' + VER_VERB + ')', ver)
            if mp and mp.group(1) in KNOWN_PLACES:
                place = mp.group(1)
            else:
                for pl in KNOWN_PLACES:
                    if pl in ver:
                        place = pl
                        break
        books.append(dict(书目编号=bid, 刊刻地=place, 书名=re.sub('[一二三四五六七八九十百千\\d]+[卷册冊].*$', '', title).strip(), 题名全=title, 卷数=juan.group(1) if juan else None, 版本项=ver, 公元年=year.group(1) if year else None))
        names, deng = split_responsible(ver)
        for i, nm in enumerate(names, 1):
            et = entity_type(nm)
            ok = looks_like_name(nm, et)
            pl, off, core = split_prefix(nm)
            rec = dict(书目编号=bid, 责任人序号=i, 原始值=nm, 实体类型=et, 地名=pl, 官职=off, 姓名=core, 等人未著录=deng, 质量='可用' if ok else '疑为纪年/版本残段,需人工')
            if not ok:
                rec['存疑值'] = nm
            elif et == '人名':
                rec['责任人'] = nm
            elif et == '堂号/书坊':
                rec['书坊堂号'] = nm
            elif et == '官署/官职':
                rec['官署'] = nm
            elif et == '藩府':
                rec['藩府'] = nm
            respon.append(rec)
    bk = pd.DataFrame(books).drop_duplicates('书目编号')
    rp = pd.DataFrame(respon).drop_duplicates(['书目编号', '责任人'])
    print(f"  书目 {len(bk)},责任人记录 {len(rp)}(不同责任人 {rp['责任人'].nunique()})")
    if len(rp):
        print('  实体类型:', dict(rp['实体类型'].value_counts()))
        print('  质量:', dict(rp['质量'].value_counts()))
        for c in ['责任人', '书坊堂号', '官署', '藩府', '存疑值', '地名', '官职', '姓名']:
            if c in rp.columns:
                print(f'    {c:6s} 非空 {rp[c].notna().sum()}')
    kl = []
    for t in dn:
        m = re.match('^刻工[有名]?[:：]?\\s*(.+)$', t)
        if not m:
            continue
        body = re.sub('[（(]《[^》]*》[^）)]*[）)]', '', m.group(1))
        for nm in re.split('[、,，]', body):
            nm = nm.strip().rstrip('。等')
            alias = re.search('[（(]或作([^）)]+)[）)]', nm)
            base = re.sub('[（(][^）)]*[）)]', '', nm).strip()
            if base and 1 <= len(base) <= 6:
                kl.append(dict(刻工=base, 异名=alias.group(1) if alias else None))
    kls = pd.DataFrame(kl).drop_duplicates()
    print(f"  下册刻工名单 {len(kls)} 条,含异名 {kls['异名'].notna().sum()}")
    for name, df in [('25_L2C_书目表', bk), ('25_L2C_责任人表', rp), ('25_L2C_刊工参与表', kg), ('25_L2C_刻工异名表', kls)]:
        p = os.path.join(a.out, name + '.csv')
        df.to_csv(p, index=False, encoding='utf-8-sig')
        print(f'写出 {p}  ({len(df)} 行)')
if __name__ == '__main__':
    main()


# ===== 26_全层字形归一.py =====
import argparse
import os
import pandas as pd
from opencc import OpenCC
_S2T = OpenCC('s2t')
_T2S = OpenCC('t2s')
AMBIGUOUS_CHARS = {'于': '於', '余': '餘', '后': '後', '干': '乾', '发': '發', '松': '鬆', '台': '臺', '范': '範', '丑': '醜', '卜': '蔔', '种': '種', '谷': '穀', '朴': '樸', '姜': '薑', '曲': '麯', '党': '黨', '沈': '瀋', '叶': '葉', '里': '裏', '游': '遊', '杰': '傑', '岩': '巖', '咸': '鹹', '苧': '薴'}

def to_trad(v):
    if pd.isna(v) or not str(v).strip():
        return None
    cur = str(v).strip()
    for _ in range(5):
        nxt = _S2T.convert(cur)
        if nxt == cur:
            break
        cur = nxt
    return cur
TARGETS = {'L2a': ('work/11_版刻辞典_结构化.csv', 'work/26_L2a_已归一.csv', ['词目', '籍贯', '字', '号', '所刻书目', '互见', '官职', '功名']), 'L2b': ('work/24_L2b已清洗.csv', 'work/26_L2b_已归一.csv', ['坊主_姓名', '坊主_籍贯', '坊主_字', '坊主_号', '坊主_堂号', '坊主_别名', '书名_纯', '书坊_简', '书坊所在地_简', '坊主_官职', '坊主_功名']), 'L2c_责任人': ('work/27_L2c_责任人_已人工.csv', 'work/26_L2c_责任人_已归一.csv', ['姓名', '地名', '官职', '书坊堂号', '刊刻地_后缀', '藩府', '存疑值', '原始值']), 'L2c_书刻工': ('work/27_L2c_书目刻工关联.csv', 'work/26_L2c_书刻工_已归一.csv', ['刻工', '异名']), 'L2c_刊工': ('work/25_L2C_刊工参与表.csv', 'work/26_L2c_刊工_已归一.csv', ['刊工']), 'L2c_书目': ('work/25_L2C_书目表.csv', 'work/26_L2c_书目_已归一.csv', ['书名', '题名全', '版本项']), 'L2c_异名': ('work/25_L2C_刻工异名表.csv', 'work/26_L2c_异名_已归一.csv', ['刻工', '异名']), 'L1': ('work/L1_简洁版.csv', 'work/26_L1_已归一.csv', ['题名', '著者', '刊刻者', '刊刻者籍贯', '书坊堂号', '书坊所在地', '刊刻地'])}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    summary = []
    for layer, (src, dst, cols) in TARGETS.items():
        if not os.path.exists(src):
            print(f'{layer}: 源文件不存在 {src}')
            continue
        d = pd.read_csv(src, dtype=str, low_memory=False)
        n_changed = 0
        for c in cols:
            if c not in d.columns:
                continue
            new = d[c].map(to_trad)
            n_changed += int((new.fillna('') != d[c].fillna('')).sum())
            d[c + '_繁'] = new
        d.to_csv(dst, index=False, encoding='utf-8-sig')
        resid = 0
        for c in cols:
            if c + '_繁' not in d.columns:
                continue
            for x in d[c + '_繁'].dropna().astype(str).unique():
                if _S2T.convert(x) != x:
                    resid += 1
        summary.append(dict(层=layer, 行数=len(d), 归一字段=len([c for c in cols if c in d.columns]), 改动值数=n_changed, 归一后简体残留=resid))
        print(f'{layer:12s} {len(d):6d}行  改动 {n_changed:6d} 值  残留简体 {resid}')
    print()
    print(pd.DataFrame(summary).to_string(index=False))
    print('\n=== 跨层人名交集(归一后)===')
    try:
        l1 = pd.read_csv('work/26_L1_已归一.csv', dtype=str, low_memory=False)
        l2a = pd.read_csv('work/26_L2a_已归一.csv', dtype=str, low_memory=False)
        l2b = pd.read_csv('work/26_L2b_已归一.csv', dtype=str, low_memory=False)
        l2c = pd.read_csv('work/26_L2c_责任人_已归一.csv', dtype=str, low_memory=False)
        A = set(l1['刊刻者_繁'].dropna())
        B = set(l2a['词目_繁'].dropna())
        C = set(l2b['坊主_姓名_繁'].dropna())
        D = set(l2c['姓名_繁'].dropna())
        print(f'  L1 {len(A)} / L2a {len(B)} / L2b {len(C)} / L2c {len(D)}')
        print(f'  L1∩L2a {len(A & B)}   L1∩L2b {len(A & C)}   L1∩L2c {len(A & D)}')
        print(f'  三层共有 {len(A & B & C)}')
    except Exception as e:
        print('  跳过:', e)
if __name__ == '__main__':
    main()


# ===== 27_L2c应用人工.py =====
import argparse
import json
import os
import re
import pandas as pd
import importlib.util

def load_places(path='25_L2C刊工全录解析.py'):
    spec = importlib.util.spec_from_file_location('p25', path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return (m.KNOWN_PLACES, m.split_prefix)

def split_suffix(name, places):
    if not name:
        return (None, None)
    t = str(name).strip()
    for pl in places:
        if t.endswith(pl) and len(t) > len(pl):
            return (t[:-len(pl)].strip() or None, pl)
    return (t, None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--judged', default='/mnt/user-data/uploads/L2c_责任人存疑_带原文_人工.xlsx')
    ap.add_argument('--respon', default='work/25_L2C_责任人表.csv')
    ap.add_argument('--raw', default='work/l2c_raw_by_id.json')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    places, _ = load_places()
    rp = pd.read_csv(a.respon, dtype=str, low_memory=False)
    for c in ['人工备注', '刊刻地_后缀']:
        if c not in rp.columns:
            rp[c] = pd.NA
        rp[c] = rp[c].astype('object')
    j = pd.read_excel(a.judged, sheet_name='需人工', dtype=str)
    applied = {}
    for _, r in j.iterrows():
        st = str(r.get('人工确认状态') or '').strip()
        if st not in ('人工修正', '确认无责任人'):
            continue
        applied[str(r['书目编号'])] = dict(地名=r.get('人工_地名'), 官职=r.get('人工_官职'), 姓名=None if st == '确认无责任人' else r.get('人工_姓名'), 堂号=r.get('人工_堂号'), 备注=r.get('备注'), 状态=st)
    print(f'【1】人工判定:应用 {len(applied)} 条')
    print('   ', dict(j['人工确认状态'].value_counts()))
    n_fix = 0
    for i, r in rp.iterrows():
        v = applied.get(str(r['书目编号']))
        if not v:
            continue
        rp.at[i, '地名'] = v['地名']
        rp.at[i, '官职'] = v['官职']
        rp.at[i, '姓名'] = v['姓名']
        if pd.notna(v['堂号']):
            rp.at[i, '书坊堂号'] = v['堂号']
        rp.at[i, '质量'] = '人工确认' if v['状态'] == '人工修正' else '人工确认无责任人'
        rp.at[i, '人工备注'] = v['备注']
        n_fix += 1
    print(f'    responsible 表更新 {n_fix} 行')
    n_suf = 0
    for i, r in rp.iterrows():
        nm = r.get('姓名')
        if pd.isna(nm):
            continue
        core, place = split_suffix(nm, places)
        if place:
            rp.at[i, '姓名'] = core
            rp.at[i, '刊刻地_后缀'] = place
            n_suf += 1
    print(f'\n【2】后缀地名→刊刻地:{n_suf} 条')
    print('    (前缀地名仍归籍贯,与复核者所定规则一致)')
    rp.to_csv(os.path.join(a.out, '27_L2c_责任人_已人工.csv'), index=False, encoding='utf-8-sig')
    raw = json.load(open(a.raw))
    rows = []
    for bid, text in raw.items():
        for m in re.finditer('刻工[有名]?[:：]?\\s*([^。]+)', text):
            body = re.sub('[（(]《[^》]*》[^）)]*[）)]', '', m.group(1))
            for nm in re.split('[、,，]', body):
                nm = nm.strip().rstrip('。等 ')
                alias = re.search('[（(]或作([^）)]*)[）)]?', nm)
                base = re.sub('[（(][^）)]*[）)]?', '', nm).strip()
                if base and 1 <= len(base) <= 6:
                    rows.append(dict(书目编号=bid, 刻工=base, 异名=alias.group(1) if alias else None))
    kg = pd.DataFrame(rows).drop_duplicates()
    print(f"\n【3】书目↔刻工关联:{len(kg)} 条,涉及书目 {kg['书目编号'].nunique()},刻工 {kg['刻工'].nunique()}")
    kg.to_csv(os.path.join(a.out, '27_L2c_书目刻工关联.csv'), index=False, encoding='utf-8-sig')
    self_rows = []
    for bid, text in raw.items():
        if re.search('自刻|自刊|自[家]?刻本|手自校刻|著者[寫写]?刊', text):
            self_rows.append(dict(书目编号=bid, 自刻标记=True, 原文片段=text[:120]))
    sp = pd.DataFrame(self_rows)
    print(f'\n【4】自刻本:{len(sp)} 条')
    sp.to_csv(os.path.join(a.out, '27_L2c_自刻本.csv'), index=False, encoding='utf-8-sig')
    ok = rp[rp['质量'].astype(str).str.startswith(('可用', '人工确认')) & rp['姓名'].notna()]
    print(f'\n最终可用责任人:{len(ok)} 条(人工前 771)')
    print(f"  有地名(籍贯) {rp['地名'].notna().sum()},有刊刻地 {rp['刊刻地_后缀'].notna().sum()},有官职 {rp['官职'].notna().sum()},有堂号 {rp['书坊堂号'].notna().sum()}")
if __name__ == '__main__':
    main()


# ===== 28_L2ac的SM.py =====
import argparse
import os
import re
import pandas as pd
from opencc import OpenCC
from rapidfuzz import fuzz
_T2S = OpenCC('t2s')
_PROV = re.compile('^(北京市|上海市|天津市|重庆市|河北省|山西省|辽宁省|吉林省|黑龙江省|江苏省|浙江省|安徽省|福建省|江西省|山东省|河南省|湖北省|湖南省|广东省|广西|海南省|四川省|贵州省|云南省|陕西省|甘肃省|青海省|宁夏|新疆|西藏|内蒙古)')
M_THRESHOLD = 4

def clean(v):
    if pd.isna(v) or not str(v).strip():
        return None
    s = _PROV.sub('', _T2S.convert(str(v).strip()))
    return s or None

def relation(l1v, l2v):
    a, b = (clean(l1v), clean(l2v))
    if b is None:
        return (False, None)
    if a is None:
        return (True, '补空')
    if a == b:
        return (False, '一致')
    if a in b or b in a or a.rstrip('府县州') == b.rstrip('府县州'):
        return (True, '精度提升')
    return (True, '值替换')

def derive_place_from_origin(orig):
    if pd.isna(orig):
        return (None, False)
    s = str(orig).strip()
    m = re.match('^(.+?)(?:地區|地区)', s)
    if m:
        return (m.group(1), True)
    return (s, True)

def build_lookup_a(l2a, l1):
    a = l2a[l2a.get('朝代') == '明'].copy() if '朝代' in l2a.columns else l2a.copy()
    a['_k'] = a['词目_繁'] if '词目_繁' in a.columns else a['词目']
    a = a[a['_k'].notna()].drop_duplicates('_k').set_index('_k')
    return a

def build_lookup_c(rp, bk, l1):
    r = rp.copy()
    r['_k'] = r['姓名_繁'] if '姓名_繁' in r.columns else r['姓名']
    r = r[r['_k'].notna()]
    r = r[r['质量'].astype(str).str.startswith(('可用', '人工确认'))]
    return r.drop_duplicates('_k').set_index('_k')

def merge(l1, lut, field_map, ver, layer, extra_map=None):
    d = l1.copy()
    stats = {'补空': 0, '精度提升': 0, '值替换': 0, '冲突未改': 0, '一致': 0}
    key_col = '_ent'
    import re as _re
    GENERIC = _re.compile('^.氏$')

    def _key(row):
        p = row['刊刻者']
        t = row['书坊堂号']
        if pd.notna(p) and (not GENERIC.match(str(p))):
            return _T2S.convert(str(p))
        if pd.notna(t):
            return _T2S.convert(str(t))
        return None
    d[key_col] = d.apply(_key, axis=1)
    lut_idx = {_T2S.convert(str(k)): k for k in lut.index}
    for col, l2col in field_map.items():
        if col not in d.columns or l2col not in lut.columns:
            continue
        d[col + '_L1原值'] = d[col]
        d[col + '_来源'] = d[col].map(lambda v: '总目' if pd.notna(v) else None)
        d[col + '_冲突'] = None
        for i, row in d.iterrows():
            k = row[key_col]
            if k is None or k not in lut_idx:
                continue
            r = lut.loc[lut_idx[k]]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[0]
            need, kind = relation(row[col], r.get(l2col))
            if not need:
                if kind == '一致':
                    stats['一致'] += 1
                continue
            if kind == '补空':
                d.at[i, col] = r[l2col]
                d.at[i, col + '_来源'] = f'{layer}补空'
                stats['补空'] += 1
            elif ver == 'M':
                d.at[i, col] = r[l2col]
                d.at[i, col + '_来源'] = f'{layer}覆盖·{kind}'
                stats[kind] += 1
            else:
                d.at[i, col + '_冲突'] = r[l2col]
                stats['冲突未改'] += 1
    if extra_map:
        for col, l2col in extra_map.items():
            if l2col not in lut.columns:
                continue
            d[col] = d[key_col].map(lambda k: lut.loc[lut_idx[k], l2col] if k in lut_idx and (not isinstance(lut.loc[lut_idx[k]], pd.DataFrame)) else None)
            d[col + '_来源'] = d[col].map(lambda v: layer if pd.notna(v) else None)
    return (d.drop(columns=[key_col]), stats)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    l1 = pd.read_csv('work/L1_简洁版.csv', dtype=str, low_memory=False)
    l2a = pd.read_csv('work/26_L2a_已归一.csv', dtype=str, low_memory=False)
    rp = pd.read_csv('work/26_L2c_责任人_已归一.csv', dtype=str, low_memory=False)
    bk = pd.read_csv('work/25_L2C_书目表.csv', dtype=str, low_memory=False)
    la = build_lookup_a(l2a, l1)
    la = la.copy()
    la[['_推定刊刻地', '_是推定']] = la['籍贯_繁'].apply(lambda v: pd.Series(derive_place_from_origin(v)))
    print(f"L2a 可用条目 {len(la)},由籍贯推定刊刻地 {la['_推定刊刻地'].notna().sum()}")
    FMAP_A = {'刊刻者籍贯': '籍贯_繁', '刊刻地': '_推定刊刻地', '书坊堂号': '互见_繁'}
    EMAP_A = {'坊主字': '字_繁', '坊主号': '号_繁', '身份类型': '身份类型', '活动年号': '活动年号_繁'}
    lc = build_lookup_c(rp, bk, l1)
    print(f'L2c 可用责任人 {len(lc)}')
    FMAP_C = {'刊刻者籍贯': '地名_繁', '刊刻地': '刊刻地_后缀_繁', '书坊堂号': '书坊堂号_繁'}
    EMAP_C = {'L2c官职': '官职_繁'}
    results = {}
    for layer, lut, fmap, emap in [('L2a', la, FMAP_A, EMAP_A), ('L2c', lc, FMAP_C, EMAP_C)]:
        for ver in ['S', 'M']:
            d, st = merge(l1, lut, fmap, ver, layer, emap)
            path = os.path.join(a.out, f'L1_{layer}_{ver}.csv')
            d.to_csv(path, index=False, encoding='utf-8-sig')
            results[f'{layer}_{ver}'] = (d, st)
            print(f'\n=== L1+{layer}_{ver} ===')
            for k, v in st.items():
                if v:
                    print(f'    {k:8s} {v:5d}')
            for c in ['刊刻者籍贯', '刊刻地', '书坊堂号']:
                print(f'    {c:8s} {l1[c].notna().sum():5d} → {d[c].notna().sum():5d}')
            print(f'    写出 {path}')
if __name__ == '__main__':
    main()


# ===== 29_七版本统计.py =====
import argparse
import os
import pandas as pd
from opencc import OpenCC
_T2S = OpenCC('t2s')
VERSIONS = [('L1', 'work/L1_简洁版.csv'), ('L1+L2a_S', 'work/L1_L2a_S.csv'), ('L1+L2a_M', 'work/L1_L2a_M.csv'), ('L1+L2b_S', 'work/L1_L2b_S.csv'), ('L1+L2b_M', 'work/L1_L2b_M.csv'), ('L1+L2c_S', 'work/L1_L2c_S.csv'), ('L1+L2c_M', 'work/L1_L2c_M.csv')]
CORE_FIELDS = ['刊刻者', '刊刻者籍贯', '书坊堂号', '书坊所在地', '刊刻地', '著者']

def norm(v):
    return _T2S.convert(str(v)) if pd.notna(v) else None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    dfs = {}
    for name, path in VERSIONS:
        if os.path.exists(path):
            dfs[name] = pd.read_csv(path, dtype=str, low_memory=False)
    l1 = dfs['L1']
    l1_ent = set(l1['刊刻者'].map(norm).dropna()) | set(l1['书坊堂号'].map(norm).dropna())
    rows = []
    rows.append(dict(层='L1 总目', 记录数=len(l1), 刻者=l1['刊刻者'].nunique(), 堂号=l1['书坊堂号'].nunique(), 书目=l1['题名'].nunique(), 实体全集=len(l1_ent), 与L1实体交集='—', 占该层='—'))
    srcs = [('L2a 版刻辞典', 'work/26_L2a_已归一.csv', '词目_繁', '互见_繁', '所刻书目_繁', '明'), ('L2b 刻书考', 'work/26_L2b_已归一.csv', '坊主_姓名_繁', '坊主_堂号_繁', '书名_纯_繁', None), ('L2c 刊工全录', 'work/26_L2c_责任人_已归一.csv', '姓名_繁', '书坊堂号_繁', None, None)]
    for label, path, pcol, tcol, bcol, dyn in srcs:
        if not os.path.exists(path):
            continue
        d = pd.read_csv(path, dtype=str, low_memory=False)
        if dyn and '朝代' in d.columns:
            d = d[d['朝代'] == dyn]
        ent = set(d[pcol].dropna()) if pcol in d.columns else set()
        if tcol in d.columns:
            ent |= set(d[tcol].dropna())
        inter = l1_ent & ent
        rows.append(dict(层=label, 记录数=len(d), 刻者=d[pcol].nunique() if pcol in d.columns else 0, 堂号=d[tcol].nunique() if tcol in d.columns else 0, 书目=d[bcol].nunique() if bcol and bcol in d.columns else '—', 实体全集=len(ent), 与L1实体交集=len(inter), 占该层=f'{len(inter) / max(len(ent), 1) * 100:.0f}%'))
    t1 = pd.DataFrame(rows)
    t2 = pd.DataFrame([{'版本': n, **{c: d[c].notna().sum() for c in CORE_FIELDS if c in d.columns}} for n, d in dfs.items()])
    rows = []
    for name, d in dfs.items():
        if name == 'L1':
            continue
        for c in CORE_FIELDS:
            orig, src = (c + '_L1原值', c + '_来源')
            if orig not in d.columns:
                continue
            fill = (d[orig].isna() & d[c].notna()).sum()
            over = (d[orig].notna() & (d[c].fillna('') != d[orig].fillna(''))).sum()
            conf = d[c + '_冲突'].notna().sum() if c + '_冲突' in d.columns else 0
            if fill or over or conf:
                rows.append(dict(版本=name, 字段=c, 补空=fill, 覆盖已有值=over, 冲突未改=conf))
    t3 = pd.DataFrame(rows)
    rows = []
    for name, d in dfs.items():
        for c in ['坊主字', '坊主号', '功名', '官职', '身份类型', '活动年号', 'L2c官职']:
            if c in d.columns and d[c].notna().sum():
                rows.append(dict(版本=name, 新字段=c, 非空数=d[c].notna().sum(), 说明='L1 无此维度'))
    t4 = pd.DataFrame(rows)
    rows = []
    for name, d in dfs.items():
        g = d['刊刻地'].dropna()
        modern = g.astype(str).str.contains('省|市|区').sum()
        rows.append(dict(版本=name, 刊刻地条数=len(g), 不同写法=g.nunique(), 含现代政区名=modern, 现代政区占比=f'{modern / max(len(g), 1) * 100:.1f}%'))
    t5 = pd.DataFrame(rows)
    for label, t in [('表1 实体规模', t1), ('表2 字段覆盖', t2), ('表3 SM动作', t3), ('表4 新引入字段', t4), ('表5 地名可配准性', t5)]:
        print(f'\n=== {label} ===')
        print(t.to_string(index=False))
    path = os.path.join(a.out, '29_七版本统计.xlsx')
    with pd.ExcelWriter(path, engine='xlsxwriter') as w:
        t1.to_excel(w, sheet_name='表1_实体规模', index=False)
        t2.to_excel(w, sheet_name='表2_字段覆盖', index=False)
        t3.to_excel(w, sheet_name='表3_SM动作', index=False)
        t4.to_excel(w, sheet_name='表4_新引入字段', index=False)
        t5.to_excel(w, sheet_name='表5_地名可配准性', index=False)
    print(f'\n写出:{path}')
if __name__ == '__main__':
    main()


# ===== 31_地名词典抽取.py =====
import argparse
import glob
import os
import re
import pandas as pd
from docx import Document
HEAD = re.compile('^([\\u4e00-\\u9fff](?:[\\u4e00-\\u9fff\\s]{0,10}?[\\u4e00-\\u9fff])?)\\s*(\\S.*)$')
PROVINCES = '北京|上海|天津|重庆|河北|山西|辽宁|吉林|黑龙江|江苏|浙江|安徽|福建|江西|山东|河南|湖北|湖南|广东|广西|海南|四川|贵州|云南|陕西|甘肃|青海|宁夏|新疆|西藏|内蒙古|台湾|香港|澳门'
ALIAS_PAT = re.compile('(?:又称|又作|亦称|俗称|一名|古称|旧称)([^。，,；;]{1,20})')
XREF_PAT = re.compile('^即\\s*[“"]([^”"]{1,12})[”"]')
NOW_PAT = re.compile('(?:即今|在今|今属|今为|今)\\s*((?:' + PROVINCES + ')省?市?[^。，,；;]{0,12}?[县市区州旗盟])')
MING_PAT = re.compile('(明[^。]{0,40}。)')

def clean_head(h):
    return re.sub('\\s+', '', h)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default='/mnt/user-data/uploads')
    ap.add_argument('--out', default='work')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.src, '中国古今地名大词典*.docx')))
    print(f'{len(files)} 份文件')
    paras = []
    for f in files:
        paras += [p.text.strip() for p in Document(f).paragraphs if p.text.strip()]
    print(f'合计段落 {len(paras)}')
    rows = []
    for t in paras:
        m = HEAD.match(t)
        if not m:
            continue
        head = clean_head(m.group(1))
        body = m.group(2)
        if not 1 <= len(head) <= 6:
            continue
        if len(head) < 2 or re.match('^[〔〕（）()0-9]', head):
            continue
        if head in ('画', '部首', '笔画'):
            continue
        xref = XREF_PAT.search(body)
        aliases = ALIAS_PAT.findall(body)
        now = NOW_PAT.search(body)
        ming = MING_PAT.search(body)
        if not (xref or aliases or now or ming):
            continue
        rows.append(dict(词目=head, 互见=xref.group(1) if xref else None, 异名='；'.join((x.strip() for x in aliases)) if aliases else None, 今地=now.group(1) if now else None, 明代沿革=ming.group(1)[:60] if ming else None))
    df = pd.DataFrame(rows).drop_duplicates(subset=['词目', '今地'])
    print(f'\n抽出词条 {len(df)}')
    for c in ['互见', '异名', '今地', '明代沿革']:
        print(f'  有{c:6s} {df[c].notna().sum():6d}')
    pairs = []
    for _, r in df.iterrows():
        if pd.notna(r['互见']) and r['互见']:
            pairs.append(dict(异名=r['词目'], 正名=r['互见'], 类型='互见', 今地=None, 明代沿革=None))
        if pd.notna(r['异名']) and r['异名']:
            for al in str(r['异名']).split('；'):
                al = re.sub('[^\\u4e00-\\u9fff]', '', al)
                if 2 <= len(al) <= 8:
                    pairs.append(dict(异名=al, 正名=r['词目'], 类型='又称', 今地=r['今地'], 明代沿革=r['明代沿革']))
        if pd.notna(r['今地']) and r['今地']:
            pairs.append(dict(异名=r['词目'], 正名=r['词目'], 类型='今地对照', 今地=r['今地'], 明代沿革=r['明代沿革']))
    pt = pd.DataFrame(pairs).drop_duplicates(subset=['异名', '正名', '类型'])
    print(f"\n异名映射 {len(pt)} 条(不同异名 {pt['异名'].nunique()})")
    print(pt['类型'].value_counts().to_string())
    df.to_csv(os.path.join(a.out, '31_地名词典_词条.csv'), index=False, encoding='utf-8-sig')
    pt.to_csv(os.path.join(a.out, '31_地名词典_异名映射.csv'), index=False, encoding='utf-8-sig')
    print('\n=== 样例 ===')
    print(pt[pt['今地'].notna()].head(10).to_string(index=False))
if __name__ == '__main__':
    main()


# ===== build_l3.py =====
import pandas as pd
WD = '/home/claude/work/run/work_final3'

def contributed(df, field, source_tag):
    col = f'{field}_来源'
    if col not in df.columns:
        return pd.Series(False, index=df.index)
    return df[col].notna() & (df[col] != '总目')

def pick_by_priority(l1, sources_in_order, field):
    if field in l1.columns:
        final_val = l1[field].copy()
    else:
        final_val = pd.Series([None] * len(l1), index=l1.index)
    final_src = pd.Series('总目(L1)', index=l1.index)
    for tag, df in sources_in_order:
        c = contributed(df, field, tag)
        final_val = final_val.where(~c, df[field])
        final_src = final_src.where(~c, tag)
    return (final_val, final_src)

def main():
    l1 = pd.read_csv(f'{WD}/L1_三字段配准.csv', dtype=str, low_memory=False)
    l2a = pd.read_csv(f'{WD}/L1_L2a_S_三字段配准.csv', dtype=str, low_memory=False)
    l2b = pd.read_csv(f'{WD}/L1_L2b_S_三字段配准.csv', dtype=str, low_memory=False)
    l2c = pd.read_csv(f'{WD}/L1_L2c_S_三字段配准.csv', dtype=str, low_memory=False)
    n0 = len(l1)
    for df, name in [(l2a, 'L2a'), (l2b, 'L2b'), (l2c, 'L2c')]:
        assert len(df) == n0, f'{name} 行数与 L1 不一致!'
        assert (df['ID'] == l1['ID']).all(), f'{name} 行顺序/ID 与 L1 不一致!'
    l3 = l1.copy()
    for field, order in [('刊刻地', [('L2c', l2c), ('L2b', l2b), ('L2a', l2a)]), ('刊刻者籍贯', [('L2c', l2c), ('L2a', l2a), ('L2b', l2b)]), ('书坊堂号', [('L2c', l2c), ('L2b', l2b), ('L2a', l2a)])]:
        val, src = pick_by_priority(l1, order, field)
        l3[field] = val
        l3[f'{field}_L3来源'] = src
    for field in ['书坊所在地', '刊刻者']:
        val, src = pick_by_priority(l1, [('L2b', l2b)], field)
        l3[field] = val
        l3[f'{field}_L3来源'] = src
    for field in ['坊主号', '坊主字']:
        val, src = pick_by_priority(l1, [('L2b', l2b), ('L2a', l2a)], field)
        l3[field] = val
        l3[f'{field}_L3来源'] = src
    val, src = pick_by_priority(l1, [('L2a', l2a)], '身份类型')
    l3['身份类型'] = val
    l3['身份类型_L3来源'] = src
    val, src = pick_by_priority(l1, [('L2b', l2b)], '功名')
    l3['功名'] = val
    l3['功名_L3来源'] = src
    l3['官职_L2b'] = l2b['官职']
    l3['官职_L2c来源版'] = l2c['L2c官职']
    assert len(l3) == n0, 'L3 最终行数与 L1 不一致!'
    l3.to_csv(f'{WD}/L3_F.csv', index=False, encoding='utf-8-sig')
    print(f'L3 已生成,{len(l3)} 行(与 L1 一致)')
    for field in ['刊刻地', '刊刻者籍贯', '书坊堂号', '书坊所在地', '刊刻者', '坊主号', '坊主字', '身份类型', '功名']:
        print(f'{field}_L3来源:', l3[f'{field}_L3来源'].value_counts().to_dict())
if __name__ == '__main__':
    main()


# ===== 00_fix_l3_merge.py =====
import os
import sys
import time
import shutil
import argparse
import pandas as pd
DATA_DIR = 'E:\\MINGDATA'
MARK = 'L3合并顺序修正_已完成.txt'
REPORT = 'L3合并顺序修正_报告.csv'
BASE = '{}_三字段配准_拆行版_坐标v3.csv'
CBDB = '{}_CBDB_拆行版_坐标v3.csv'
GROUPS = {'刊刻地': ['刊刻地', '刊刻地_对应键', '刊刻地_府级', '刊刻地_配准_经度', '刊刻地_配准_纬度', '刊刻地_有坐标', '刊刻地_配准_CHGIS名', '刊刻地_配准_状态', '刊刻地_配准_依据'], '刊刻者籍贯': ['刊刻者籍贯', '籍贯_对应键', '刊刻者籍贯_配准_经度', '刊刻者籍贯_配准_纬度', '刊刻者籍贯_有坐标', '刊刻者籍贯_配准_CHGIS名', '刊刻者籍贯_配准_状态', '刊刻者籍贯_配准_依据'], '书坊堂号': ['书坊堂号'], '坊主号': ['坊主号'], '坊主字': ['坊主字']}
ORDER = {'刊刻地': ['L2a', 'L2b', 'L2c'], '刊刻者籍贯': ['L2b', 'L2a', 'L2c'], '书坊堂号': ['L2a', 'L2b', 'L2c'], '坊主号': ['L2a', 'L2b'], '坊主字': ['L2a', 'L2b']}
ORDER_TAG = '; '.join((f"{k} {' > '.join(v)}" for k, v in ORDER.items()))
NO_SOURCE = '总目(L1)'
CB_COLS = ['刊刻者籍贯_含CBDB', '刊刻者籍贯_含CBDB_配准_经度', '刊刻者籍贯_含CBDB_配准_纬度', '刊刻者籍贯_含CBDB_有坐标', '刊刻者籍贯_含CBDB_配准_CHGIS名', '刊刻者籍贯_含CBDB_配准_状态', '刊刻者籍贯_含CBDB_配准_依据']
BASE_JG = ['刊刻者籍贯', '刊刻者籍贯_配准_经度', '刊刻者籍贯_配准_纬度', '刊刻者籍贯_有坐标', '刊刻者籍贯_配准_CHGIS名', '刊刻者籍贯_配准_状态', '刊刻者籍贯_配准_依据']

def rd(D, name):
    return pd.read_csv(os.path.join(D, name), dtype=str, low_memory=False, encoding='utf-8-sig')

def wr(df, D, name):
    tmp = os.path.join(D, name + '.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    os.replace(tmp, os.path.join(D, name))

def contributed(df, field):
    sc = f'{field}_来源'
    if sc not in df.columns:
        return pd.Series(False, index=df.index)
    return df[sc].notna() & (df[sc] != '总目')

def fix_l3(D, mode, rep):
    L3 = rd(D, BASE.format(f'L3_{mode}'))
    L1 = rd(D, BASE.format('L1'))
    S = {t: rd(D, BASE.format(f'{t}_{mode}')) for t in ('L2a', 'L2b', 'L2c')}
    for X in [L1] + list(S.values()):
        assert len(X) == len(L3) and (X['ID'].values == L3['ID'].values).all(), '行数或 ID 顺序与 L3 不一致, 停止'
    new = L3.copy()
    for fld, cols in GROUPS.items():
        win = pd.Series(NO_SOURCE, index=L3.index)
        for t in reversed(ORDER[fld]):
            win[contributed(S[t], fld)] = t
        old_src = L3[f'{fld}_L3来源'].fillna(NO_SOURCE) if f'{fld}_L3来源' in L3 else pd.Series(NO_SOURCE, index=L3.index)
        for t in [NO_SOURCE] + ORDER[fld]:
            m = win == t
            src = L1 if t == NO_SOURCE else S[t]
            for c in cols:
                if c in new.columns and c in src.columns:
                    new.loc[m, c] = src.loc[m, c]
        if f'{fld}_L3来源' in new.columns:
            new[f'{fld}_L3来源'] = win
        ch = (win != old_src) | (new[fld].fillna('') != L3[fld].fillna(''))
        for i in L3.index[ch]:
            rep.append(dict(版本=f'L3_{mode}', ID=L3.at[i, 'ID'], 字段=fld, 旧来源=old_src[i], 新来源=win[i], 旧值=L3.at[i, fld], 新值=new.at[i, fld]))
    wr(new, D, BASE.format(f'L3_{mode}'))
    return new

def rebuild_cbdb(D, ver, base, rep):
    C = rd(D, CBDB.format(ver))
    assert len(C) == len(base) and (C['ID'].values == base['ID'].values).all(), f'{ver}_CBDB 行与底表不一致, 停止'
    new = C.copy()
    for c in base.columns:
        if c in new.columns:
            new[c] = base[c].values
    src = C['刊刻者籍贯_含CBDB_来源']
    cb = src.fillna('').str.startswith('CBDB')
    bad = cb & base['刊刻者籍贯'].notna()
    keep = cb & ~bad
    for cc, bc in zip(CB_COLS, BASE_JG):
        if cc in new.columns:
            new.loc[~keep, cc] = base.loc[~keep, bc].values
    new.loc[~keep, '刊刻者籍贯_含CBDB_来源'] = base['刊刻者籍贯'].where(base['刊刻者籍贯'].isna(), '总目/L2')[~keep]
    for fld in ('刊刻地', '刊刻者籍贯', '书坊堂号', '刊刻者籍贯_含CBDB'):
        if fld in C.columns:
            ch = C[fld].fillna('') != new[fld].fillna('')
            for i in C.index[ch]:
                rep.append(dict(版本=f'{ver}_CBDB', ID=C.at[i, 'ID'], 字段=fld, 旧来源='', 新来源='', 旧值=C.at[i, fld], 新值=new.at[i, fld]))
    wr(new, D, CBDB.format(ver))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--force', action='store_true')
    args = ap.parse_args()
    D = args.data_dir or DATA_DIR
    mark = os.path.join(D, MARK)
    if os.path.exists(mark) and (not args.force):
        txt = open(mark, encoding='utf-8').read()
        if ORDER_TAG in txt:
            print(f'L3 合并顺序已按当前规则修正过({txt.strip()}), 跳过')
            return 0
        print('L3 合并顺序的规则改过了(标记文件里的顺序与脚本不同), 从最早的备份恢复后按新规则重做')
        args.force = True
    files = [BASE.format(f'L3_{m}') for m in 'FR'] + [CBDB.format(f'{l}_{m}') for l in ('L2a', 'L2b', 'L2c', 'L3') for m in 'FR']
    miss = [f for f in files if not os.path.exists(os.path.join(D, f))]
    if miss:
        print('[停止] 缺文件: ' + '、'.join(miss))
        return 1
    if os.path.exists(mark) and args.force:
        baks = sorted((d for d in os.listdir(D) if d.startswith('备份_L3合并顺序修正前_')))
        if baks:
            for f in files:
                shutil.copy2(os.path.join(D, baks[0], f), os.path.join(D, f))
            print(f'已从 {baks[0]} 恢复原文件, 重新修正')
    bak = os.path.join(D, '备份_L3合并顺序修正前_' + time.strftime('%Y%m%d_%H%M'))
    os.makedirs(bak, exist_ok=True)
    for f in files:
        shutil.copy2(os.path.join(D, f), os.path.join(bak, f))
    print(f'原文件已备份到 {bak}')
    rep = []
    bases = {}
    for m in 'FR':
        bases[f'L3_{m}'] = fix_l3(D, m, rep)
        print(f'  L3_{m}: 已按 {ORDER_TAG} 重新合并')
    for l in ('L2a', 'L2b', 'L2c'):
        for m in 'FR':
            bases[f'{l}_{m}'] = rd(D, BASE.format(f'{l}_{m}'))
    for v in [f'{l}_{m}' for l in ('L2a', 'L2b', 'L2c', 'L3') for m in 'FR']:
        rebuild_cbdb(D, v, bases[v], rep)
        print(f'  {v}_CBDB: 已按修正后的底表重建')
    R = pd.DataFrame(rep)
    R.to_csv(os.path.join(D, REPORT), index=False, encoding='utf-8-sig')
    if len(R):
        print('\n改动条数(版本 × 字段):')
        print(R.groupby(['版本', '字段']).size().to_string())
    with open(mark, 'w', encoding='utf-8') as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M')}; 顺序 {ORDER_TAG}; 备份 {os.path.basename(bak)}; 改动 {len(R)} 处(见 {REPORT})")
    print(f'\n已完成; 明细: {os.path.join(D, REPORT)}')
    return 0
if __name__ == '__main__':
    sys.exit(main() or 0)


# ===== match_cbdb.py =====
import sqlite3
import pandas as pd
YEAR_WINDOW = 50

def load_cbdb_candidates(db_path):
    conn = sqlite3.connect(db_path)
    df = pd.read_sql('SELECT c_personid, c_name_chn, c_index_year FROM BIOG_MAIN WHERE c_name_chn IS NOT NULL', conn)
    by_name = {}
    for _, r in df.iterrows():
        by_name.setdefault(r['c_name_chn'], []).append((r['c_personid'], r['c_index_year']))
    return by_name

def match_one(name, year, by_name):
    cands = by_name.get(name)
    if not cands:
        return (None, '姓名未收录CBDB', 0)
    if year is None or (isinstance(year, float) and pd.isna(year)) or str(year).strip().lower() == 'nan':
        year = None
    if year is not None:
        try:
            y = int(float(year))
            filtered = [c for c in cands if pd.notna(c[1]) and abs(int(c[1]) - y) <= YEAR_WINDOW]
            has_dated = [c for c in cands if pd.notna(c[1])]
            if has_dated:
                cands_for_decision = filtered
            else:
                cands_for_decision = cands
        except (ValueError, TypeError):
            cands_for_decision = cands
    else:
        cands_for_decision = cands
    if len(cands_for_decision) == 1:
        pid = cands_for_decision[0][0]
        idx_year = cands_for_decision[0][1]
        if pd.notna(idx_year) and year is not None:
            return (pid, '高置信度(年代过滤后唯一)', len(cands))
        return (pid, '未验证(缺年代信息核实)', len(cands))
    elif len(cands_for_decision) == 0:
        return (None, '姓名相同但年代对不上,判定非同人', len(cands))
    else:
        return (None, f'姓名歧义,候选人数{len(cands_for_decision)},未合并', len(cands_for_decision))

def match_version(df, by_name, id_col='ID', name_col='刊刻者', year_col='年代'):
    rows = []
    for _, r in df.iterrows():
        name = r.get(name_col)
        if pd.isna(name):
            continue
        pid, conf, n_cand = match_one(name, r.get(year_col), by_name)
        rows.append({id_col: r[id_col], '刊刻者': name, '年代': r.get(year_col), 'CBDB_personid': pid, '置信度': conf, '候选人数': n_cand})
    return pd.DataFrame(rows)
if __name__ == '__main__':
    by_name = load_cbdb_candidates('/home/claude/cbdb/cbdb_ming.sqlite3')
    print(f'CBDB 姓名索引建好,{len(by_name)} 个不同姓名')
    for v in ['L1', 'L2a_F', 'L2a_R', 'L2b_F', 'L2b_R', 'L2c_F', 'L2c_R', 'L3_F', 'L3_R']:
        df = pd.read_csv(f'/home/claude/work/run/work_final3/{v}_三字段配准.csv', dtype=str, low_memory=False)
        m = match_version(df, by_name)
        m.to_csv(f'/home/claude/work/run/work_final3/{v}_CBDB匹配.csv', index=False, encoding='utf-8-sig')
        conf_summary = m['置信度'].apply(lambda x: x.split('(')[0].split(',')[0]).value_counts()
        matched = m['CBDB_personid'].notna().sum()
        print(f'{v}: {len(m)} 条尝试匹配, 成功匹配 {matched} 条')
        print(f'   {conf_summary.to_dict()}')


# ===== merge_cbdb.py =====
import sqlite3
import pandas as pd
WD = '/home/claude/work/run/work_final3'
CBDB_DB = '/home/claude/cbdb/cbdb_ming.sqlite3'

def load_cbdb_attrs():
    conn = sqlite3.connect(CBDB_DB)
    addr = pd.read_sql('\n        SELECT bad.c_personid, ac.c_name_chn AS 籍贯\n        FROM BIOG_ADDR_DATA bad\n        JOIN ADDR_CODES ac ON ac.c_addr_id = bad.c_addr_id\n        WHERE bad.c_addr_type = 1\n    ', conn)
    addr = addr.drop_duplicates(subset='c_personid', keep='first')
    addr_map = addr.set_index('c_personid')['籍贯'].to_dict()
    alt = pd.read_sql('\n        SELECT c_personid, c_alt_name_chn FROM ALTNAME_DATA\n        WHERE c_alt_name_chn IS NOT NULL\n    ', conn)
    altname_map = {}
    for _, r in alt.iterrows():
        altname_map.setdefault(r['c_personid'], []).append(r['c_alt_name_chn'])
    altname_map = {k: '；'.join(v) for k, v in altname_map.items()}
    return (addr_map, altname_map)

def merge_cbdb(base_df, match_df, addr_map, altname_map, mode):
    df = base_df.copy()
    hi = match_df[match_df['置信度'].str.contains('高置信度', na=False)]
    id_to_pid = {}
    for _, r in hi.iterrows():
        try:
            id_to_pid[r['ID']] = int(float(r['CBDB_personid']))
        except (ValueError, TypeError):
            pass
    cbdb_zj_col, cbdb_zh_col = ([], [])
    final_zj_col, final_zj_src = ([], [])
    for _, r in df.iterrows():
        pid = id_to_pid.get(r['ID'])
        cbdb_zj = addr_map.get(pid) if pid is not None else None
        cbdb_zh = altname_map.get(pid) if pid is not None else None
        cbdb_zj_col.append(cbdb_zj)
        cbdb_zh_col.append(cbdb_zh)
        base_val = r.get('刊刻者籍贯')
        if mode == 'F':
            if pd.isna(base_val) and cbdb_zj:
                final_zj_col.append(cbdb_zj)
                final_zj_src.append('CBDB补空')
            else:
                final_zj_col.append(base_val)
                final_zj_src.append('总目/L2' if pd.notna(base_val) else None)
        elif cbdb_zj:
            final_zj_col.append(cbdb_zj)
            final_zj_src.append('CBDB替换' if pd.notna(base_val) and base_val != cbdb_zj else 'CBDB补空' if pd.isna(base_val) else '总目/L2(与CBDB一致)')
        else:
            final_zj_col.append(base_val)
            final_zj_src.append('总目/L2' if pd.notna(base_val) else None)
    df['CBDB_personid'] = [id_to_pid.get(i) for i in df['ID']]
    df['CBDB_籍贯原始值'] = cbdb_zj_col
    df['CBDB_字号'] = cbdb_zh_col
    df['刊刻者籍贯_含CBDB'] = final_zj_col
    df['刊刻者籍贯_含CBDB_来源'] = final_zj_src
    return df

def main():
    addr_map, altname_map = load_cbdb_attrs()
    print(f'CBDB 籍贯记录 {len(addr_map)} 人,字号记录 {len(altname_map)} 人')
    jobs = [('L2a_F', 'F', 'L2a_F_CBDB'), ('L2a_R', 'F', 'L2a_R_CBDB'), ('L2b_F', 'F', 'L2b_F_CBDB'), ('L2b_R', 'F', 'L2b_R_CBDB'), ('L2c_F', 'F', 'L2c_F_CBDB'), ('L2c_R', 'F', 'L2c_R_CBDB'), ('L1', 'F', 'L1_CBDB_F'), ('L1', 'R', 'L1_CBDB_R'), ('L3_F', 'F', 'L3_F_CBDB'), ('L3_R', 'F', 'L3_R_CBDB')]
    for base_name, mode, out_name in jobs:
        base = pd.read_csv(f'{WD}/{base_name}_三字段配准.csv', dtype=str, low_memory=False)
        match = pd.read_csv(f'{WD}/{base_name}_CBDB匹配.csv', dtype=str, low_memory=False)
        n0 = len(base)
        merged = merge_cbdb(base, match, addr_map, altname_map, mode)
        assert len(merged) == n0, f'{out_name} 行数发生变化!'
        merged.to_csv(f'{WD}/{out_name}.csv', index=False, encoding='utf-8-sig')
        n_hi = match['置信度'].str.contains('高置信度', na=False).sum()
        n_added = (merged['刊刻者籍贯_含CBDB_来源'] == 'CBDB补空').sum()
        print(f'{out_name}: {len(merged)}行(不变), 高置信度匹配{n_hi}条, CBDB新补上的籍贯{n_added}条')
if __name__ == '__main__':
    main()


# ===== geocode_cbdb.py =====
import sqlite3
import sys
import pandas as pd
import importlib.util
sys.path.insert(0, '/home/claude/work/run')
spec = importlib.util.spec_from_file_location('m', '/home/claude/work/run/30_坐标配准_v2.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
DB = 'cbdb_ming.sqlite3'
CHGIS_CNTY = '/home/claude/work/run/ming_cnty.csv'
CHGIS_PREF = '/home/claude/work/run/ming_pref.csv'

def main():
    conn = sqlite3.connect(DB)
    addrs = pd.read_sql('\n        SELECT DISTINCT ac.c_addr_id, ac.c_name_chn, ac.CHGIS_PT_ID,\n               ac.x_coord, ac.y_coord\n        FROM BIOG_ADDR_DATA bad\n        JOIN ADDR_CODES ac ON ac.c_addr_id = bad.c_addr_id\n    ', conn)
    print(f'待配准地址(去重): {len(addrs)}')
    cnty = pd.read_csv(CHGIS_CNTY, dtype=str, low_memory=False)
    pref = pd.read_csv(CHGIS_PREF, dtype=str, low_memory=False)
    chgis_all = pd.concat([cnty, pref], ignore_index=True)
    sys_id_map = chgis_all.set_index('SYS_ID')[['NAME_CH', 'X_COOR', 'Y_COOR', 'PRES_LOC']].to_dict('index')
    idx = m.build_index(chgis_all)
    alias, alias_cnty, not_place, province = m.load_alias()
    results = []
    for _, r in addrs.iterrows():
        pt_id = str(int(r['CHGIS_PT_ID'])) if pd.notna(r['CHGIS_PT_ID']) else None
        if pt_id and pt_id in sys_id_map:
            rec = sys_id_map[pt_id]
            results.append({'c_addr_id': r['c_addr_id'], 'name': r['c_name_chn'], '级别': 'R1_SYS_ID对接本项目CHGIS', 'CHGIS名': rec['NAME_CH'], '经度': rec['X_COOR'], '纬度': rec['Y_COOR'], '来源': '本项目CHGIS文件(与L1/L2abc同源)'})
        elif pd.notna(r['x_coord']):
            results.append({'c_addr_id': r['c_addr_id'], 'name': r['c_name_chn'], '级别': 'R2_CBDB自带坐标', 'CHGIS名': r['c_name_chn'], '经度': r['x_coord'], '纬度': r['y_coord'], '来源': 'CBDB自带(超出本项目CHGIS范围,如边疆卫所/非明代);分析时应可筛除,与L1/L2abc不同源'})
        else:
            g = m.geocode(r['c_name_chn'], None, alias, alias_cnty, not_place, province, idx)
            rec, level, note = g
            if rec is not None:
                results.append({'c_addr_id': r['c_addr_id'], 'name': r['c_name_chn'], '级别': f'R3_{level}', 'CHGIS名': rec['NAME_CH'], '经度': rec['X_COOR'], '纬度': rec['Y_COOR'], '来源': f'字符串匹配({note})'})
            else:
                results.append({'c_addr_id': r['c_addr_id'], 'name': r['c_name_chn'], '级别': '未配准', 'CHGIS名': None, '经度': None, '纬度': None, '来源': note})
    out = pd.DataFrame(results)
    out.to_csv('cbdb_地址配准结果.csv', index=False, encoding='utf-8-sig')
    print()
    print('级别分布:')
    print(out['级别'].value_counts())
    matched = out['经度'].notna().sum()
    print(f'\n总配准率: {matched}/{len(out)} = {matched / len(out) * 100:.1f}%')
if __name__ == '__main__':
    main()


# ===== 00b_fix_cbdb_printers.py =====
import os
import re
import sys
import math
import time
import shutil
import sqlite3
import argparse
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = 'E:\\MINGDATA'
YEAR_WINDOW = 50
MING_END = 1644
VERS = {'L1_CBDB_F': ('L1_CBDB_F_拆行版_坐标v3.csv', 'F'), 'L1_CBDB_R': ('L1_CBDB_R_拆行版_坐标v3.csv', 'R'), **{f'{l}_{m}_CBDB': (f'{l}_{m}_CBDB_拆行版_坐标v3.csv', 'F') for l in ('L2a', 'L2b', 'L2c', 'L3') for m in 'FR'}}
CB = '刊刻者籍贯_含CBDB'
SURNAME_ONLY = re.compile('^.{1,2}氏$')
REPORT = 'CBDB刻者匹配修正_报告.csv'

def find_db(D, given):
    sys.path.insert(0, HERE)
    import glob
    import author_cbdb as AC
    full = sorted(glob.glob(os.path.join(D, 'cbdb_2*.sqlite3')) + glob.glob(os.path.join(D, 'cbdb', 'cbdb_2*.sqlite3')))
    return given or (full[-1] if full else None) or AC.find_cbdb(D, None)

def _yr(v):
    try:
        v = float(v)
        if v != v:
            return None
        v = int(v)
        return v if 1000 < v < 1900 else None
    except (TypeError, ValueError):
        return None

def load_cbdb(db):
    con = sqlite3.connect(db)
    cols = {r[1] for r in con.execute('PRAGMA table_info(BIOG_MAIN)')}
    fem = ', c_female' if 'c_female' in cols else ''
    B = pd.read_sql(f'SELECT c_personid, c_name_chn, c_dy, c_birthyear, c_index_year, c_index_addr_id{fem} FROM BIOG_MAIN WHERE c_dy IN (19, 20) AND c_name_chn IS NOT NULL', con)
    n0 = len(B)
    if not (B['c_dy'] == 20).any():
        print('【注意】这份 CBDB 里没有清代(c_dy = 20)的人, 生于明而记为清者(毛晉 等)补不上; 请把完整的 CBDB(如 cbdb_20260914.sqlite3)用 --cbdb 指定')
    if 'c_female' in B:
        B = B[B['c_female'].fillna(0).astype(int) != 1]
    by, iy = (B['c_birthyear'].map(_yr), B['c_index_year'].map(_yr))
    B = B[(B['c_dy'] == 19) | (B['c_dy'] == 20) & by.lt(MING_END)]
    by_name = {}
    for pid, nm, iyr, byr in zip(B['c_personid'], B['c_name_chn'], B['c_index_year'], B['c_birthyear']):
        by_name.setdefault(nm, []).append((int(pid), _yr(iyr), _yr(byr)))
    addr = pd.read_sql('SELECT c_personid, c_addr_id FROM BIOG_ADDR_DATA WHERE c_addr_type = 1', con)
    addr = addr.drop_duplicates('c_personid').set_index('c_personid')['c_addr_id'].to_dict()
    idx_addr = dict(zip(B['c_personid'].astype(int), B['c_index_addr_id']))
    A = pd.read_sql('SELECT c_addr_id, c_name_chn, x_coord, y_coord FROM ADDR_CODES', con).set_index('c_addr_id')
    try:
        alt = pd.read_sql('SELECT c_personid, c_alt_name_chn FROM ALTNAME_DATA WHERE c_alt_name_chn IS NOT NULL', con)
        alt = alt.groupby('c_personid')['c_alt_name_chn'].agg(lambda s: '；'.join(s)).to_dict()
    except Exception:
        alt = {}
    print(f'CBDB 候选: 明 + 生于明的清人, 去掉女性; {len(B)} 人(c_dy 19/20 共 {n0})')
    return (by_name, addr, idx_addr, A, alt)

def match(name, year, by_name):
    if not isinstance(name, str) or len(name) < 2 or SURNAME_ONLY.match(name):
        return None
    c = by_name.get(name)
    y = _yr(year)
    if not c or y is None:
        return None
    f = [p for p, iy, by in c if iy is not None and abs(iy - y) <= YEAR_WINDOW and (by is None or by + 10 <= y)]
    return f[0] if len(f) == 1 else None

def make_geo(D, A):
    P = pd.read_csv(os.path.join(D, '全项目_地名对照表.csv'), encoding='utf-8-sig')
    if '坐标序号' in P:
        P = P[P['坐标序号'].notna()]
    try:
        from opencc import OpenCC
        t2s = OpenCC('t2s').convert
    except Exception:
        t2s = lambda s: s
    P['key'] = P['地名'].astype(str).map(t2s)
    place = {k: list(zip(g['经度'], g['纬度'])) for k, g in P.groupby('key')}

    def geo(addr_id):
        if addr_id is None or addr_id != addr_id or int(addr_id) not in A.index:
            return (None, None, None)
        r = A.loc[int(addr_id)]
        nm = r['c_name_chn']
        k = t2s(str(nm))
        cands = place.get(k) or place.get(k.rstrip('县州府')) or place.get(k + '县')
        if not cands:
            return (nm, None, None)
        if len(cands) > 1 and r['x_coord'] == r['x_coord'] and r['x_coord']:
            cands = sorted(cands, key=lambda c: math.hypot(c[0] - r['x_coord'], c[1] - r['y_coord']))
        return (nm, float(cands[0][0]), float(cands[0][1]))
    return geo

def fix_one(df, mode, by_name, addr, idx_addr, geo, alt, ver, rep):
    new = df.copy()
    old_pid = pd.to_numeric(df['CBDB_personid'], errors='coerce')
    new_pid = pd.Series([match(n, y, by_name) for n, y in zip(df['刊刻者'], df['年代'])], index=df.index, dtype='float')
    diff = ~((old_pid == new_pid) | old_pid.isna() & new_pid.isna())
    base = ['刊刻者籍贯', '刊刻者籍贯_配准_经度', '刊刻者籍贯_配准_纬度', '刊刻者籍贯_有坐标']
    cbc = [CB, CB + '_配准_经度', CB + '_配准_纬度', CB + '_有坐标']
    for i in df.index[diff]:
        op, np_ = (old_pid[i], new_pid[i])
        bv = df.at[i, '刊刻者籍贯']
        has_base = isinstance(bv, str) and bv.strip() != ''
        old_val = df.at[i, CB]
        new.at[i, 'CBDB_personid'] = '' if np_ != np_ else str(int(np_))
        cb_place = None
        if np_ == np_:
            aid = addr.get(int(np_), idx_addr.get(int(np_)))
            cb_place, x, y = geo(aid)
            new.at[i, 'CBDB_籍贯原始值'] = None if cb_place is None else str(cb_place)
            if 'CBDB_字号' in new:
                new.at[i, 'CBDB_字号'] = alt.get(int(np_))
        else:
            for c in ('CBDB_籍贯原始值', 'CBDB_字号'):
                if c in new:
                    new.at[i, c] = None
        use_cb = cb_place is not None and (mode == 'R' or not has_base)
        if use_cb:
            new.at[i, CB] = str(cb_place)
            new.at[i, CB + '_配准_经度'] = None if x is None else f'{x:.6f}'
            new.at[i, CB + '_配准_纬度'] = None if y is None else f'{y:.6f}'
            new.at[i, CB + '_有坐标'] = 'True' if x is not None else 'False'
            new.at[i, CB + '_来源'] = 'CBDB替换' if has_base and bv != cb_place else 'CBDB补空' if not has_base else '总目/L2(与CBDB一致)'
        else:
            for bc, cc in zip(base, cbc):
                if cc in new and bc in new:
                    new.at[i, cc] = df.at[i, bc]
            new.at[i, CB + '_来源'] = '总目/L2' if has_base else None
        rep.append(dict(版本=ver, ID=df.at[i, 'ID'], 刊刻者=df.at[i, '刊刻者'], 年代=df.at[i, '年代'], 旧personid='' if op != op else int(op), 新personid='' if np_ != np_ else int(np_), 原因='只有姓 / 女性 / 同名清人致歧义, 取消' if np_ != np_ else '新配上(多为生于明而 CBDB 记为清者)' if op != op else '改配另一人', 旧籍贯=old_val, 新籍贯=new.at[i, CB], 新籍贯有坐标=new.at[i, CB + '_有坐标'] if use_cb else ''))
    return (new, int(diff.sum()))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir')
    ap.add_argument('--cbdb')
    ap.add_argument('--dry-run', action='store_true')
    a = ap.parse_args()
    D = a.data_dir or DATA_DIR
    db = find_db(D, a.cbdb)
    if not db:
        print('【停止】找不到 CBDB 库: 把 cbdb_20260914.sqlite3 放到数据目录(或其下 cbdb\\), 或用 --cbdb 指定; 刻者匹配没有修正')
        return 1
    miss = [f for f, _m in VERS.values() if not os.path.exists(os.path.join(D, f))]
    if miss:
        print('[停止] 缺文件: ' + '、'.join(miss))
        return 1
    by_name, addr, idx_addr, A, alt = load_cbdb(db)
    geo = make_geo(D, A)
    rep, out, n_all = ([], {}, 0)
    for ver, (f, mode) in VERS.items():
        df = pd.read_csv(os.path.join(D, f), dtype=str, low_memory=False, encoding='utf-8-sig')
        new, n = fix_one(df, mode, by_name, addr, idx_addr, geo, alt, ver, rep)
        print(f'  {ver}: 改动 {n} 行')
        if n:
            out[f] = new
        n_all += n
    R = pd.DataFrame(rep)
    if len(R):
        R.to_csv(os.path.join(D, REPORT), index=False, encoding='utf-8-sig')
        print('\n改动(版本 × 原因):\n' + R.groupby(['版本', '原因']).size().to_string())
        top = R[R['版本'] == 'L1_CBDB_F'].groupby(['刊刻者', '原因']).size().sort_values(ascending=False).head(25)
        print('\nL1_CBDB_F 涉及的刻者(前 25):\n' + top.to_string())
        nc = R[(R['新personid'] != '') & (R['新籍贯有坐标'] == 'False')]
        if len(nc):
            print(f'\n新配上但籍贯找不到坐标点 {len(nc)} 行(地名照写, 不参与距离): ' + '、'.join(nc['新籍贯'].astype(str).unique()[:20]))
    if not n_all:
        print('CBDB 刻者匹配已与当前规则一致, 不用修改')
        return 0
    if a.dry_run:
        print(f'\n--dry-run: 没有改文件; 明细见 {os.path.join(D, REPORT)}')
        return 0
    bak = os.path.join(D, '备份_CBDB刻者匹配修正前_' + time.strftime('%Y%m%d_%H%M'))
    os.makedirs(bak, exist_ok=True)
    for f, new in out.items():
        shutil.copy2(os.path.join(D, f), os.path.join(bak, f))
        tmp = os.path.join(D, f + '.tmp')
        new.to_csv(tmp, index=False, encoding='utf-8-sig')
        os.replace(tmp, os.path.join(D, f))
    print(f'\n已改写 {len(out)} 个文件(原文件备份在 {bak}); 明细 {os.path.join(D, REPORT)}')
    n_st = 0
    for rdg in ('基准', '补地只作籍贯'):
        root = os.path.join(D, '边表', rdg)
        if os.path.isdir(root):
            for v in os.listdir(root):
                st = os.path.join(root, v, '模型版本.txt')
                if os.path.exists(st):
                    os.remove(st)
                    n_st += 1
    print(f'已标记 {n_st} 个边表为过期(run_all_pics / 完整输出 会重建它们与同乡人数)')
    return 0
if __name__ == '__main__':
    sys.exit(main() or 0)


# ===== author_names.py =====
import re
DYNASTIES = ['戰國', '战国', '春秋', '後秦', '前秦', '後燕', '北涼', '劉宋', '蕭齊', '南齊', '三國蜀', '三國魏', '三國吳', '南朝宋', '南朝齊', '南朝梁', '南朝陳', '北魏', '北齊', '北周', '東晉', '西晉', '後漢', '後周', '後唐', '後晉', '後梁', '南唐', '前蜀', '後蜀', '五代', '東漢', '西漢', '先秦', '三国蜀', '三国魏', '三国吴', '明', '清', '宋', '元', '唐', '漢', '汉', '晉', '晋', '隋', '金', '遼', '辽', '周', '秦', '梁', '陳', '齊', '魏', '吳']
_DYN_RE = '|'.join(sorted(map(re.escape, DYNASTIES), key=len, reverse=True))
ROLE = '撰|輯|辑|編|编|纂|校|注|註|評|评|選|选|訂|订|修|著|述|譯|译|集|錄|録|点|點|閱|阅|批|考|正|補|补|增|刪|删|定|等|講|讲|疏|解|參|参|彙|汇|續|续|重|同|題|题|書|书|繪|绘|撰集|輯錄|彙選|參評|評選|同撰|同輯|重修|重訂|增訂|校正|校刊|批點|評點|音釋|集註|集注|作|述作|口授|譯述|筆受|記|记|傳|传|錄|輯注|補注|箋|笺|釋|释'
STRONG = '撰集|輯錄|辑录|彙選|汇选|參評|参评|評選|评选|同撰|同輯|重修|重訂|增訂|校正|校刊|批點|批点|評點|评点|音釋|集註|集注|輯注|補注|口授|譯述|筆受|撰|輯|辑|編|编|纂|校|注|註|評|评|選|选|訂|订|等|述|參|参|彙|汇|批|點|点|閱|阅|譯|译|箋|笺'
_ROLE_TAIL = re.compile('(?:' + STRONG + ')$')
_SPLIT_AT_DYN = re.compile('(?:' + ROLE + ')(?=(?:' + _DYN_RE + '))')
_BRACKETS = re.compile('[(（〔\\[【][^)）〕\\]】]*[)）〕\\]】]?')
_LEAD = re.compile('^(?:舊題|旧题|原題|原题|題|题|署|撰者|著者|太祖|太宗|成祖|仁宗|宣宗|英宗|憲宗|宪宗|孝宗|武宗|世宗|穆宗|神宗|光宗|熹宗|思宗|高祖|高宗|武帝|文帝|明帝|後主|后主|仁孝皇后|皇后)+')
_BAD = re.compile('[卷稿藁譜谱序跋篇齣回種种圖图草閣阁○〇□0-9]|唱和')
_HAO = re.compile('(散人|寓客|老人|逸叟|居士|山人|主人|道人|外史|野史|樵者|漁父|渔父|先生|氏|子|公|浪叟|臥樵|卧樵|逸史|野人|老農|老农|真子|叟|客)$')
_WEAK_TAIL = re.compile('(篆刻|章句|本義|旁訓|批釋|論贊|品評|修|删|刪|增|補|补|裁|精|詳|详|繪|绘|遺|遗|原|自|音|類|类|改|定|正|重|書|书|考|閱|阅|校|藏|述|輯|辑|品|贊|赞|解|訓|训|著|授|受|敕|並|并|詩|诗)$')
COMPOUND = {'歐陽', '司馬', '諸葛', '上官', '皇甫', '東方', '夏侯', '尉遲', '公孫', '長孫', '慕容', '令狐', '宇文', '聞人', '澹臺', '南宮', '西門', '万俟', '司徒', '司空', '端木', '鍾離', '呼延', '赫連', '軒轅', '太史', '申屠', '濮陽', '淳于', '單于', '欧阳', '司马', '诸葛', '公孙', '长孙', '闻人', '钟离', '赫连', '轩辕', '濮阳', '单于', '左丘', '東郭', '百里', '第五'}
SURNAMES = set('丘來来覃練练臺台楼樓竺扈冼招區区冒官歸归淩鄺邝麥麦庹甯鹿' + '趙赵錢钱孫孙李周吳吴鄭郑王馮冯陳陈褚衛卫蔣蒋沈韓韩楊杨朱秦尤許许何呂吕施張张孔曹嚴严華华金魏陶姜戚謝谢鄒邹喻柏水竇窦章雲云蘇苏潘葛奚范彭郎魯鲁韋韦昌馬马苗鳳凤花方俞任袁柳酆鮑鲍史唐費费廉岑薛雷賀贺倪湯汤滕殷羅罗畢毕郝鄔邬安常樂乐于時时傅皮卞齊齐康伍余元卜顧顾孟平黃黄和穆蕭萧尹姚邵湛汪祁毛禹狄米貝贝明臧計计伏成戴談谈宋茅龐庞熊紀纪舒屈項项祝董梁杜阮藍蓝閔闵席季麻強强賈贾路婁娄危江童顏颜郭梅盛林刁鍾钟徐邱駱骆高夏蔡田樊胡凌霍虞萬万支柯昝管盧卢莫經经房裘繆缪干解應应宗丁宣賁贲鄧邓郁單单杭洪包諸诸左石崔吉鈕钮龔龚程嵇邢滑裴陸陆榮荣翁荀羊於惠甄麴曲家封芮羿儲储靳汲邴糜松井段富巫烏乌焦巴弓牧隗山谷車车侯宓蓬全郗班仰秋仲伊宮宫甯宁仇欒栾暴甘鈄钭厲厉戎祖武符劉刘景詹束龍龙葉叶幸司韶郜黎薊蓟薄印宿白懷怀蒲邰從从鄂索咸籍賴赖卓藺蔺屠蒙池喬乔陰阴鬱胥能蒼苍雙双聞闻莘党翟譚谭貢贡勞劳逄姬申扶堵冉宰酈郦雍卻却璩桑桂濮牛壽寿通邊边扈燕冀郟郏浦尚農农溫温別别莊庄晏柴瞿閻阎充慕連连茹習习宦艾魚鱼容向古易慎戈廖庾終终暨居衡步都耿滿满弘匡國国文寇廣广祿禄闕阙東东歐欧殳沃利蔚越夔隆師师鞏巩厙厍聶聂晁勾敖融冷訾辛闞阚那簡简饒饶空曾毋沙乜養养鞠須须豐丰巢關关蒯相查後后荊荆紅红游竺權权逯蓋盖益桓公萬晉晋楚閆闫法汝鄢涂欽钦岳帥帅緱缑亢況况郈有琴商牟佘佴伯賞赏墨哈譙谯笪年愛爱陽阳佟言福鐘')

def _dyn_prefix(t):
    m = re.match('^(' + _DYN_RE + ')(.+)$', t)
    return (m.group(1), m.group(2)) if m and len(m.group(2)) >= 2 else (None, t)

def is_person(t):
    if not t or _BAD.search(t) or (not re.fullmatch('[一-鿿]+', t)):
        return False
    if t[0] in '釋释僧':
        return 3 <= len(t) <= 5
    if _HAO.search(t) and len(t) >= 3:
        return False
    if t[:2] in COMPOUND:
        return 3 <= len(t) <= 5
    return 2 <= len(t) <= 4 and t[0] in SURNAMES

def _clean(t):
    while True:
        t0 = t
        if len(t) >= 4 and t[:2] not in COMPOUND and (t[0] not in '釋释僧'):
            t = _WEAK_TAIL.sub('', t)
        if len(t) > 2:
            t2 = _ROLE_TAIL.sub('', t)
            if len(t2) >= 2 and (not (t2[:2] in COMPOUND and len(t2) < 3)):
                t = t2
        if t == t0:
            return t

def parse(author, dynasty=None):
    if not isinstance(author, str) or not author.strip():
        return []
    s = _BRACKETS.sub('、', author)
    spill = bool(re.search('[卷回齣種种折]', s))
    if spill:
        s = re.split('[卷回齣種种折]', s)[-1]
    s = s.strip(' 、,，;；.．·')
    d0 = dynasty.strip() if isinstance(dynasty, str) and dynasty.strip() else None
    out, cur = ([], d0)
    toks = [t for x in re.split('[、，,;；\\s]+', s) for t in _SPLIT_AT_DYN.split(x)]
    for i, t in enumerate(toks):
        t = _LEAD.sub('', re.sub('^[.．·。\\W]+', '', t))
        d, rest = _dyn_prefix(t)
        a_, b_ = (_clean(t), _clean(rest) if d else None)
        use_b = False
        if d and len(d) >= 2:
            use_b = True
        elif d:
            use_b = is_person(b_) and (len(a_) >= 4 or not (i == 0 and d0 and (d != d0) and is_person(a_)))
            if d == d0 and (not is_person(b_)):
                continue
        if use_b:
            cur, t = (d, b_)
        elif spill and cur is None:
            continue
        elif d and len(a_) >= 4:
            continue
        else:
            t = a_
        if is_person(t):
            out.append((t, cur))
    seen, res = (set(), [])
    for x in out:
        if x[0] not in seen:
            seen.add(x[0])
            res.append(x)
    return res

def ming_only(author, dynasty=None):
    return [n for n, d in parse(author, dynasty) if d == '明']


# ===== author_cbdb.py =====
import os
import sys
import math
import sqlite3
import argparse
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import author_names as AN
try:
    from opencc import OpenCC
    _T2S = OpenCC('t2s').convert
except Exception:
    _T2S = lambda s: s
OUT_NAME = '著者_CBDB.csv'
L1_FILE = 'L1_三字段配准_拆行版_坐标v3.csv'

def _yr(v):
    try:
        v = int(float(v))
        return v if 1000 < v < 1800 else None
    except (TypeError, ValueError):
        return None

def window(b, d, idx):
    if b and d:
        return (b + 15, d + 30)
    if d:
        return (d - 50, d + 30)
    if b:
        return (b + 15, b + 90)
    if idx:
        return (idx + 15, idx + 90)
    return None

def find_cbdb(data_dir, given):
    for p in [given, os.path.join(data_dir, 'cbdb_ming.sqlite3'), os.path.join(data_dir, 'cbdb', 'cbdb_ming.sqlite3'), os.path.join(HERE, 'cbdb_ming.sqlite3')]:
        if p and os.path.exists(p):
            return p
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='E:\\MINGDATA')
    ap.add_argument('--cbdb')
    a = ap.parse_args()
    D = a.data_dir
    db = find_cbdb(D, a.cbdb)
    if not db:
        print(f'【跳过】找不到 cbdb_ming.sqlite3(放到 {D} 下, 或用 --cbdb 指定)。04 将照旧用著作最早刊年近似著者年代。')
        return
    L = pd.read_csv(os.path.join(D, L1_FILE), dtype=str, low_memory=False, usecols=['著者', '著者朝代', '年代'])
    first = {}
    for au, dy, y in zip(L['著者'], L['著者朝代'], L['年代']):
        y = _yr(y)
        for n in AN.ming_only(au, dy):
            if n not in first:
                first[n] = None
            if y and (first[n] is None or y < first[n]):
                first[n] = y
    con = sqlite3.connect(db)
    B = pd.read_sql('SELECT c_personid, c_name_chn, c_birthyear, c_deathyear, c_index_year, c_index_addr_id FROM BIOG_MAIN WHERE c_dy IN (19, 20) AND c_name_chn IS NOT NULL', con)
    A = pd.read_sql('SELECT c_addr_id, c_name_chn, x_coord, y_coord FROM ADDR_CODES', con).set_index('c_addr_id')
    B['key'] = B['c_name_chn'].map(_T2S)
    byk = {k: g for k, g in B.groupby('key')}
    P = pd.read_csv(os.path.join(D, '全项目_地名对照表.csv'), encoding='utf-8-sig')
    P['key'] = P['地名'].astype(str).map(_T2S)
    place = {k: list(zip(g['经度'], g['纬度'])) for k, g in P.groupby('key')}

    def geo(addr_id):
        if addr_id is None or addr_id != addr_id or int(addr_id) not in A.index:
            return (None, None, None)
        r = A.loc[int(addr_id)]
        nm = r['c_name_chn']
        k = _T2S(str(nm))
        cands = place.get(k) or place.get(k.rstrip('县州府')) or place.get(k + '县')
        if not cands:
            return (nm, None, None)
        if len(cands) > 1 and r['x_coord'] == r['x_coord'] and r['x_coord']:
            cands = sorted(cands, key=lambda c: math.hypot(c[0] - r['x_coord'], c[1] - r['y_coord']))
        return (nm, cands[0][0], cands[0][1])
    rows = []
    for n, y0 in sorted(first.items()):
        g = byk.get(_T2S(n))
        rec = {'著者': n, '最早刊年': y0, '同名人数': 0 if g is None else len(g)}
        if g is None:
            rows.append({**rec, '匹配': '无此人'})
            continue
        keep, nodate = ([], [])
        for r in g.itertuples():
            w = window(_yr(r.c_birthyear), _yr(r.c_deathyear), _yr(r.c_index_year))
            if w is None or y0 is None:
                nodate.append((r, w))
            elif w[0] - 10 <= y0 <= w[1] + 10:
                keep.append((r, w))
        if len(keep) == 1 and (not nodate):
            (r, w), lvl = (keep[0], '高')
        elif len(g) == 1 and nodate:
            (r, w), lvl = (nodate[0], '中(未核年代)')
        else:
            rows.append({**rec, '匹配': '同名多人分不开' if len(g) > 1 else '年代对不上'})
            continue
        nm, x, yv = geo(r.c_index_addr_id)
        rows.append({**rec, '匹配': lvl, 'cbdb_id': int(r.c_personid), '生年': _yr(r.c_birthyear), '卒年': _yr(r.c_deathyear), '指数年': _yr(r.c_index_year), '活动起': w[0] if w else None, '活动止': w[1] if w else None, '籍贯(CBDB)': nm, '籍贯经度': x, '籍贯纬度': yv})
    T = pd.DataFrame(rows)
    for c in ('最早刊年', '生年', '卒年', '指数年', '活动起', '活动止', 'cbdb_id'):
        if c in T:
            T[c] = T[c].astype('Int64')
    T.to_csv(os.path.join(D, OUT_NAME), index=False, encoding='utf-8-sig')
    ok = T['匹配'].isin(['高', '中(未核年代)'])
    print(f"明代著者 {len(T)} 人; 配上 CBDB {int(ok.sum())}(高 {int((T['匹配'] == '高').sum())}, 中 {int((T['匹配'] == '中(未核年代)').sum())}); 有活动期 {(int(T['活动起'].notna().sum()) if '活动起' in T else 0)}; 籍贯落到本项目坐标点 {(int(T['籍贯经度'].notna().sum()) if '籍贯经度' in T else 0)}")
    print('未配: ' + ', '.join((f'{k} {v}' for k, v in T.loc[~ok, '匹配'].value_counts().items())))
    print(f'已写出: {os.path.join(D, OUT_NAME)}')
if __name__ == '__main__':
    main()


# ===== qu_cutters.py =====
import os
import re
import sys
import argparse
import collections
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import li_match as LM
K = LM.K
IN_NAME = '瞿书_刻工词条.csv'
OUT_NAME = '瞿书刊工_最终.csv'
SENSE = re.compile('[①②③④⑤⑥⑦⑧⑨⑩]')
ITEM = re.compile('(又同书|《[^》]{1,60}》)(?:[(（]([^)）]{0,40})[)）])?')
HANGKUAN = re.compile('^(半页|每半页|每页)?\\d+行|^\\d+行|行\\d+字')
REPAIR = re.compile('补版|补刻|重修|修补|递修|补刊')
ERA_HEAD = re.compile('^(?:明)?(' + '|'.join(LM.ERA) + ')')

def find_input(D):
    for p in (os.path.join(D, '刊工', IN_NAME), os.path.join(D, IN_NAME), os.path.join(HERE, IN_NAME), os.path.join(D, '交接包', '基础数据', '26_L2a_已归一.csv'), os.path.join(D, '26_L2a_已归一.csv')):
        if os.path.exists(p):
            return p
    return None

def senses(text):
    t = re.sub('\\s+', '', str(text or ''))
    parts = [p for p in SENSE.split(t) if p]
    return parts if parts else [t]

def is_ming(s):
    s2 = re.sub('^或署“[^”]*”。?', '', s)
    return s2.startswith('明')

def region_of(s):
    m = re.search('间([一-鿿]{2,6}?)地区刻字工人', s) or re.search('([一-鿿]{2,8}?)人，?刻字工人', s)
    if not m:
        return ''
    r = re.sub('^(明|' + '|'.join(LM.ERA) + ')+间?', '', m.group(1))
    return r if len(r) >= 2 else ''

def clean_qual(q):
    q = (q or '').strip()
    if not q:
        return ''
    q = re.split('[，,;；]', q)[0]
    if HANGKUAN.search(q):
        return ''
    q = re.sub('^均', '', q)
    q = re.sub('(重刻|翻刻|刊|刻)?本$', '', q)
    return q

def books_of(sense):
    out, last_title, last_q = ([], None, '')
    default_era = None
    m0 = re.search('明(' + '|'.join(LM.ERA) + ')', sense[:12])
    if m0:
        default_era = m0.group(1)
    for sent in sense.split('。'):
        m = ERA_HEAD.search(sent)
        era = m.group(1) if m else default_era
        pend = []
        for mm in ITEM.finditer(sent):
            tok, q = (mm.group(1), mm.group(2))
            title = last_title if tok == '又同书' else tok[1:-1]
            if REPAIR.search(q or '') or REPAIR.search(sent[max(0, mm.start() - 6):mm.start()]):
                last_title = title
                continue
            if not title:
                continue
            last_title = title
            if q is None:
                pend.append(title)
                continue
            if '版本同上' in q:
                qq = last_q
            else:
                qq = clean_qual(q)
            if q.startswith('均'):
                for t in pend:
                    out.append((era, t, qq))
            else:
                for t in pend:
                    out.append((era, t, ''))
            pend = []
            out.append((era, title, qq))
            last_q = qq
        for t in pend:
            out.append((era, t, ''))
    return out

def build_l1(path):
    L = pd.read_csv(path, dtype=str, low_memory=False)
    L['版本ID'] = [re.sub('-\\d+$', '', i) if m == 'True' else i for i, m in zip(L['ID'], L['多刻者拆行'])]
    G = L.groupby('版本ID').agg(原编号=('原编号', 'first'), 题名=('题名', 'first'), 年代=('年代', 'first'), 刊刻著录=('刊刻著录', 'first'), 书坊堂号=('书坊堂号', 'first'), 刊刻者=('刊刻者', lambda s: '|'.join(sorted(set((x for x in s.dropna())))))).reset_index()
    G['nt'] = G['题名'].map(LM.nt)
    by = collections.defaultdict(list)
    for i, t in enumerate(G['nt']):
        if t:
            by[t].append(i)
    fc = collections.Counter((K(p)[0] for p in L['刊刻者'].dropna() if 2 <= len(p) <= 3 and '氏' not in p))
    common = {c for c, v in fc.items() if v >= 3} - set('一二三四五六七八九十子文世大小永')
    return (G, by, common)

def candidates(t, by, long_keys):
    c = [(i, 1) for i in by.get(t, [])]
    if not c and len(t) >= 4:
        for k in long_keys:
            if (k in t or t in k) and abs(len(k) - len(t)) <= 6:
                c += [(i, 0) for i in by[k]]
    return c

def score(G, i, exact, era, q):
    r = G.iloc[i]
    s, why = (exact, ['题名同' if exact else '题名含'])
    try:
        ly = int(float(r['年代']))
    except (TypeError, ValueError):
        ly = None
    rec = K(str(r['刊刻著录'] or ''))
    if era:
        sp = LM.ERA_SPAN[era]
        if ly:
            if sp[0] - 3 <= ly <= sp[1] + 3:
                s += 1
                why.append('年号相合')
            else:
                s -= 1
                why.append('年号不合')
        else:
            eras = [e for e in LM.ERA if e in rec]
            if eras and era not in eras:
                return None
            if era in eras:
                s += 1
                why.append('著录年号相合')
    if q and len(q) >= 2:
        qk = K(q)
        names = [K(x) for x in str(r['刊刻者']).split('|') if x and x != 'nan']
        hall = K(str(r['书坊堂号'] or '')) if str(r['书坊堂号']) != 'nan' else ''
        jian = '南监' in qk and '国子监' in rec and ('南' in rec) or ('北监' in qk and '国子监' in rec and ('北' in rec))
        if any((len(n) >= 2 and (n in qk or qk in n) for n in names)) or qk in rec or (hall and (hall in qk or qk in hall)) or jian:
            s += 3
            why.append(f'版本注“{q}”相合')
        elif LM.shops(q) & LM.shops(r['刊刻著录']):
            s += 3
            why.append('堂号相同')
        elif LM.shops(r['刊刻著录']) or (names and any((len(n) >= 2 for n in names))):
            s -= 2
            why.append(f'版本注“{q}”对不上')
    return (s, why)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', default='E:\\MINGDATA')
    ap.add_argument('--input', default=None)
    ap.add_argument('--l1', default=None)
    a = ap.parse_args()
    D = a.data_dir
    fin = a.input or find_input(D)
    if not fin:
        print(f'【停止】找不到瞿书词条 {IN_NAME}(随代码包; 放到脚本文件夹或 {D}\\刊工\\)')
        sys.exit(2)
    l1 = a.l1 or next((p for p in (os.path.join(D, 'L1_三字段配准_拆行版_坐标v3.csv'), os.path.join(D, 'L1_三字段配准_拆行版.csv')) if os.path.exists(p)), None)
    E = pd.read_csv(fin, encoding='utf-8-sig', low_memory=False)
    if '身份类型' in E.columns:
        E = E[E['身份类型'] == '刻工']
    G, by, common = build_l1(l1)
    long_keys = [k for k in sorted(by, key=len) if len(k) >= 4]
    nick = re.compile('^[一二三四五六七八九十廿百千]+(郎|哥|官)?$|(郎|哥|官|仔)$')
    rows, n_sense, n_book, skipped_ref = ([], 0, 0, 0)
    for _, e in E.iterrows():
        name = re.sub('[^一-鿿□]', '', str(e['词目']))
        ss = [s for s in senses(e['释文']) if is_ming(s)]
        ss_real = [s for s in ss if '刻过' in s]
        skipped_ref += len(ss) - len(ss_real)
        for j, s in enumerate(ss_real, 1):
            n_sense += 1
            key = K(name) + (f'#{j}' if len(ss_real) > 1 else '')
            full = 2 <= len(name) <= 3 and K(name)[0] in common and ('□' not in name) and (not nick.search(K(name)[1:]))
            reg = region_of(s)
            for era, title, q in books_of(s):
                n_book += 1
                t = LM.nt(title)
                if not t:
                    continue
                sc = []
                for i, exact in candidates(t, by, long_keys):
                    r = score(G, i, exact, era, q)
                    if r:
                        sc.append((r[0], i, '; '.join(r[1])))
                base = {'刻工': name, 'key': key, '籍贯注记': reg, '时段': '明', '身份': '刻工', '全名': full, '来源': '瞿书', '书名': title, '版本注': q, '年号': era or ''}
                if not sc:
                    rows.append({**base, '版本ID': None, '原编号': None, '匹配等级': '无候选', '依据': ''})
                    continue
                sc.sort(key=lambda x: -x[0])
                top, second = (sc[0], sc[1][0] if len(sc) > 1 else -9)
                core = lambda i: (K(str(G.iloc[i]['刊刻著录'] or '')).replace(' ', ''), G.iloc[i]['年代'])
                dup = [x for x in sc[1:] if x[0] == top[0] and core(x[1]) == core(top[1])]
                if top[0] >= 3 and top[0] - second >= 2:
                    lvl, use = ('高', [top])
                elif dup and top[0] >= 3 and (len(sc) == 1 + len(dup) or top[0] - sc[1 + len(dup)][0] >= 2):
                    lvl, use = ('高(同版)', [top] + dup)
                elif len(sc) == 1 and top[0] >= 2:
                    lvl, use = ('中', [top])
                else:
                    lvl, use = ('不配', [])
                if not use:
                    rows.append({**base, '版本ID': None, '原编号': None, '匹配等级': lvl, '依据': top[2]})
                for s_, i, w in use:
                    rows.append({**base, '版本ID': G.iloc[i]['版本ID'], '原编号': G.iloc[i]['原编号'], '匹配等级': lvl, '依据': w})
    F = pd.DataFrame(rows)
    od = os.path.join(D, '刊工')
    os.makedirs(od, exist_ok=True)
    F.to_csv(os.path.join(od, OUT_NAME), index=False, encoding='utf-8-sig')
    ok = F[F['版本ID'].notna()]
    use = ok[ok['全名'].astype(bool)]
    lines = [f"瞿书刻工词条 {len(E)}; 明代义项(有'刻过') {n_sense}(参见条 {skipped_ref} 个不计); 书目提及 {n_book}", f"对接等级: {F['匹配等级'].value_counts().to_dict()}", f"配上 L1 版本的 (刻工, 版本) {ok[['key', '版本ID']].drop_duplicates().shape[0]} 对; 其中全名 {use[['key', '版本ID']].drop_duplicates().shape[0]} 对, 刻工 {use['key'].nunique()} 人, L1 版本 {use['版本ID'].nunique()} 个", f"有籍贯注记的义项: {F.drop_duplicates('key')['籍贯注记'].astype(bool).sum()}"]
    lf = os.path.join(D, '刊工', '刊工_最终.csv')
    if os.path.exists(lf):
        Li = pd.read_csv(lf, dtype=str, low_memory=False)
        Li = Li[(Li['时段'] == '明') & (Li['全名'] == 'True') & (Li['身份'] == '刻工') & Li['版本ID'].notna()]
        lp = set(zip(Li['key'], Li['版本ID']))
        qp = set(zip(use['key'].str.replace('#\\d+$', '', regex=True), use['版本ID']))
        lines.append(f"与李书对照: (刻工, 版本) 李书 {len(lp)} 对, 瞿书 {len(qp)} 对, 两书都有 {len(lp & qp)} 对, 瞿书独有 {len(qp - lp)} 对; 瞿书刻工名李书也有 {len(set((k for k, _ in qp)) & set(Li['key']))} / {len(set((k for k, _ in qp)))}")
    txt = '\n'.join(lines)
    open(os.path.join(od, '瞿书刊工_摘要.txt'), 'w', encoding='utf-8').write(txt + '\n')
    print(txt)
    print(f'已写出: {os.path.join(od, OUT_NAME)}')
if __name__ == '__main__':
    main()


# ===== docx_text.py =====
import sys
import zipfile
from lxml import etree
W = 'http://schemas.openxmlformats.org/wordprocessingml/2006/main'
NS = {'w': W}

def docx_text(path):
    with zipfile.ZipFile(path) as z:
        root = etree.fromstring(z.read('word/document.xml'))
    P = '{%s}p' % W
    T = '{%s}t' % W
    lines = []
    for p in root.iter(P):
        buf = []
        for t in p.iter(T):
            a = t.getparent()
            while a is not None and a.tag != P:
                a = a.getparent()
            if a is p and t.text:
                buf.append(t.text)
        lines.append(''.join(buf))
    return '\n'.join(lines)
if __name__ == '__main__':
    open(sys.argv[2], 'w', encoding='utf-8').write(docx_text(sys.argv[1]))


# ===== li_parse.py =====
import os
import re
import sys
import argparse
import collections
import pandas as pd
try:
    from opencc import OpenCC
    S2T = OpenCC('s2t').convert
except ImportError:
    S2T = lambda s: s
ERA = ['洪武', '建文', '永樂', '洪熙', '宣德', '正統', '景泰', '天順', '成化', '弘治', '正德', '嘉靖', '隆慶', '萬曆', '泰昌', '天啓', '崇禎', '弘光', '隆武', '永曆']
ERA_START = dict(zip(ERA, [1368, 1399, 1403, 1425, 1426, 1436, 1450, 1457, 1465, 1488, 1506, 1522, 1567, 1573, 1620, 1621, 1628, 1645, 1645, 1647]))
ERA_FIX = {'萬歷': '萬曆', '万曆': '萬曆', '万历': '萬曆', '萬厯': '萬曆', '萬唇': '萬曆', '崇祯': '崇禎', '天啟': '天啓', '隆庆': '隆慶', '永乐': '永樂', '正统': '正統', '天顺': '天順', '萬': '萬'}
CN = {'元': 1, '一': 1, '二': 2, '三': 3, '四': 4, '五': 5, '六': 6, '七': 7, '八': 8, '九': 9, '十': 10, '廿': 20, '卅': 30}
NOISE_LINE = re.compile('^\\s*(明代刊本及其刊工[題题]名[録录]|[A-Z]|\\d{1,4}|明代刊工姓名索引.*)\\s*$')
JUAN = re.compile('([一二三四五六七八九十百千零〇两兩廿卅]+卷|不分卷)')

def cn_num(s):
    s = s.strip()
    if not s:
        return None
    if s.isdigit():
        return int(s)
    n, cur = (0, 0)
    for ch in s:
        if ch == '十':
            n += (cur or 1) * 10
            cur = 0
        elif ch in CN:
            cur = CN[ch]
        else:
            return None
    return n + cur

def year_of(text):
    m = re.search('[(（,，]\\s*(1[3-6]\\d\\d)\\s*[)）—\\-–]', text)
    if m:
        return int(m.group(1))
    for bad, good in ERA_FIX.items():
        text = text.replace(bad, good)
    m = re.search('(' + '|'.join(ERA) + ')([元一二三四五六七八九十廿卅]{1,4})年', text)
    if m:
        k = cn_num(m.group(2))
        if k:
            return ERA_START[m.group(1)] + k - 1
    return None

def clean(text):
    lines = [ln for ln in text.split('\n') if not NOISE_LINE.match(ln)]
    t = '\n'.join(lines)
    t = t.replace('：', ':').replace('，', ',').replace('；', ';').replace('（', '(').replace('）', ')')
    return t

def split_entries(t):
    cands = [m for m in re.finditer('(?m)^[ \\t]*(\\d{1,4})[ \\t]*[、,.][ \\t]*(?=\\S)', t) if re.search('卷|刻|刊|本|册', t[m.end():m.end() + 80])]
    nums = [int(m.group(1)) for m in cands]
    import bisect
    tails, tail_idx, prev = ([], [], [-1] * len(nums))
    for i, n in enumerate(nums):
        j = bisect.bisect_left(tails, n)
        if j > 0 and n - tails[j - 1] > 40:
            continue
        if j == len(tails):
            tails.append(n)
            tail_idx.append(i)
        else:
            tails[j], tail_idx[j] = (n, i)
        prev[i] = tail_idx[j - 1] if j > 0 else -1
    seq, k = ([], tail_idx[-1] if tail_idx else -1)
    while k >= 0:
        seq.append(k)
        k = prev[k]
    seq = [cands[i] for i in reversed(seq)]
    ents = []
    for i, m in enumerate(seq):
        end = seq[i + 1].start() if i + 1 < len(seq) else len(t)
        ents.append((int(m.group(1)), t[m.end():end]))
    return ents

def header_of(body):
    head = body.split('[', 1)[0]
    head = ' '.join((x.strip() for x in head.split('\n')[:4] if x.strip()))
    return re.sub('\\s+', ' ', head).strip()

def split_title(head):
    first = head.split(' ')[0] if ' ' in head else head
    h = head.replace(' ', '')
    m = JUAN.search(first)
    if m:
        title, juan = (first[:m.start()], m.group(0))
    else:
        mm = re.search('(明|' + '|'.join(ERA) + '|宋|元刊|元刻|清)', first)
        title, juan = (first[:mm.start()], '') if mm and mm.start() >= 2 else (first, '')
    title = re.sub('[一二三四五六七八九十]+[册冊]$', '', title)
    rest = h[len(first.replace(' ', '')):] if ' ' in head else h[len(title) + len(juan):]
    rest = re.sub('^[^明宋元清洪建永宣正景天成弘嘉隆萬泰崇民]*?(?=[明宋元清]|' + '|'.join(ERA) + ')', '', rest)
    return (title, juan, rest)

def dynasty_of(ed):
    e = ed[:20]
    if re.match('(明|' + '|'.join(ERA) + ')', e) or ('明' in e and (not re.search('[宋元]刊|[宋元]刻', e))):
        return '明'
    if re.search('^[宋元]|[宋元](刊|刻|本)', e):
        return '宋元(明修)' if '明' in ed else '宋元'
    if re.match('(清|民國)', e):
        return '清以后'
    return '不明'
LIST_RE = re.compile('(?P<label>(?:原刻|原版|宋刻|宋刊|元修|元補|明修|明補|補刻|補版|修版|後印|嘉靖補刊)?(?:刻工|刊工|書工|寫工|書寫人|鈔寫人|寫刻人|寫工及刻工)(?:名|題名|题名|姓名)?(?:多出前部者)?(?:有|為|如下)?)\\s*:\\s*')
NAMES_AHEAD = re.compile('^(?:[\\u4e00-\\u9fff□]{1,4}(?:\\([^)]{0,30}\\))?[、,]){3,}')

def split_names(s):
    out, buf, depth = ([], '', 0)
    for ch in s:
        if ch in '(（':
            depth += 1
        elif ch in ')）':
            depth = max(depth - 1, 0)
        if ch in '、,' and depth == 0:
            out.append(buf)
            buf = ''
        else:
            buf += ch
    out.append(buf)
    return [x.strip() for x in out if x.strip()]
SIG = re.compile('^(?P<place>[一-鿿]{1,3}?)(?P<name>[一-鿿]{2,3})(?:刻|刊|鐫|鋟|梓|镌|刻字|刊字)$')

def parse_name(tok):
    tok = tok.replace('等', '').strip(' .。')
    m = re.match('^([^()]*)\\((.*)\\)\\s*$', tok)
    name, note = (m.group(1).strip(), m.group(2).strip()) if m else (tok, '')
    name = re.sub('[^一-鿿□]', '', name)
    place, alias = ('', '')
    if note:
        for part in re.split('[、,;]', note):
            part = re.sub('[^一-鿿□]', '', part.replace('或作', '').replace('又作', ''))
            mm = re.search('([一-鿿]{0,3}?)' + re.escape(name) + '(?:刻|刊|鐫|鋟|梓|镌|刻字|刊字|重刊)?$', part) if name else None
            if mm and name:
                place = place or mm.group(1)
            elif part and len(part) <= 4 and (part != name):
                alias = (alias + '|' + part).strip('|')
    return (name, alias, place)

def list_segment(body, start):
    seg, pos = ('', start)
    for _ in range(6):
        tail = body[pos:pos + 2500]
        stop = re.search('。|;|(?:原刻|元修|明修|明補)(?:刻工|刊工)|書工|寫工|書中鈐|卷[一首]首行|首卷首行|\\(《', tail)
        piece = tail[:stop.start()] if stop else tail[:600]
        seg += piece
        if not stop:
            break
        nxt = re.sub('\\s+', '', body[pos + stop.end():pos + stop.end() + 300])
        if stop.group(0) in '。;' and NAMES_AHEAD.match(nxt):
            seg += '、'
            pos = pos + stop.end()
            continue
        break
    return re.sub('\\s+', '', seg)

def cutters_of(body, dyn):
    rows = []
    for m in LIST_RE.finditer(body):
        seg = list_segment(body, m.end())
        label = m.group('label')
        role = '书工' if re.search('書|寫|鈔', label) and (not label.startswith('寫工及刻工')) else '刻工'
        if re.search('原刻|原版|宋刻|宋刊', label):
            period = '非明' if dyn.startswith('宋元') else '明'
        elif re.search('元修|元補', label):
            period = '非明'
        elif re.search('明修|明補|嘉靖補刊', label):
            period = '明'
        else:
            period = {'明': '明', '宋元': '非明', '宋元(明修)': '不明', '清以后': '非明'}.get(dyn, '不明')
        for tok in split_names(seg):
            name, alias, place = parse_name(tok)
            if not name or len(name) > 4:
                continue
            rows.append({'刻工': name, '别名': alias, '籍贯注记': place, '时段': period, '身份': role, '单字名': len(name) == 1, '含缺字': '□' in name, '名单标签': label, '来源': '下册', '原文': tok[:30]})
    return rows

def parse_index(t):
    pairs, cur = ([], None)
    for ln in t.split('\n'):
        s = ln.strip()
        if not s:
            continue
        if re.fullmatch('[一-鿿□]{1,4}', s):
            cur = S2T(s)
            continue
        if cur:
            for n in re.findall('\\((\\d{1,4})\\)', s):
                pairs.append((cur, int(n)))
    return pd.DataFrame(pairs, columns=['刻工', '条目号']).drop_duplicates()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--main', nargs='+', required=True, help='下册文字(按页序)')
    ap.add_argument('--index', nargs='*', default=[], help='上册文字(按页序)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t = clean('\n'.join((open(f, encoding='utf-8').read() for f in a.main)))
    ents = split_entries(t)
    E, X = ([], [])
    for n, body in ents:
        head = header_of(body)
        title, juan, ed = split_title(head)
        dyn = dynasty_of(ed)
        rows = cutters_of(body, dyn)
        cites = sorted({re.split('[·・]', c)[0] for c in re.findall('\\(《([^》]{1,20})》', re.sub('\\s+', '', body))})
        E.append({'出处': '、'.join(cites), '条目号': n, '题名': S2T(title), '卷数': juan, '版本说明': S2T(ed), '年代': year_of(ed), '版本朝代': dyn, '刻工数': len(rows), '条目头': S2T(head)[:120]})
        for r in rows:
            r['条目号'] = n
            X.append(r)
    E, X = (pd.DataFrame(E), pd.DataFrame(X))
    E.to_csv(os.path.join(a.out, '刊工_条目.csv'), index=False, encoding='utf-8-sig')
    X.to_csv(os.path.join(a.out, '刊工_条目x刻工.csv'), index=False, encoding='utf-8-sig')
    nums = set(E['条目号'])
    missing = [i for i in range(1, max(nums) + 1) if i not in nums]
    rep = [f'下册: 解析出条目 {len(E)} 个(编号最大 {max(nums)}; 缺号 {len(missing)} 个, 例 {missing[:30]})', f"  有刻工名单的条目 {int((E['刻工数'] > 0).sum())}; 刻工出现 {len(X)} 次, 不同写法 {X['刻工'].nunique()}", f"  时段: {X['时段'].value_counts().to_dict()}; 单字名 {int(X['单字名'].sum())}; 含缺字 {int(X['含缺字'].sum())}; 有籍贯注记 {int((X['籍贯注记'] != '').sum())}", f"  版本朝代: {E['版本朝代'].value_counts().to_dict()}; 有年代 {int(E['年代'].notna().sum())}"]
    if a.index:
        ti = '\n'.join((open(f, encoding='utf-8').read() for f in a.index))
        I = parse_index(clean(ti))
        I.to_csv(os.path.join(a.out, '刊工_索引.csv'), index=False, encoding='utf-8-sig')
        heads = set(I['刻工'])
        P = set(zip(X['刻工'], X['条目号']))
        Ia = set(zip(I['刻工'], I['条目号']))
        Ia_in = {p for p in Ia if p[1] in nums}
        P_in = {p for p in P if p[0] in heads}
        rec = len(Ia_in & P) / max(len(Ia_in), 1)
        pre = len(P_in & Ia) / max(len(P_in), 1)
        rep += [f'上册索引: 刻工 {len(heads)} 人, (刻工, 条目) {len(I)} 对', f'  召回(索引里的对, 下册解析也有) {rec:.1%}  [{len(Ia_in & P)}/{len(Ia_in)}]', f'  准确(下册解析的对, 索引里也有; 只看索引收录的刻工) {pre:.1%}  [{len(P_in & Ia)}/{len(P_in)}]']
        miss = sorted(Ia_in - P)[:40]
        extra = sorted(P_in - Ia)[:40]
        rep += ['  索引有、解析无(前 40): ' + ' '.join((f'{c}@{n}' for c, n in miss)), '  解析有、索引无(前 40): ' + ' '.join((f'{c}@{n}' for c, n in extra))]
        pd.DataFrame(sorted(Ia_in - P), columns=['刻工', '条目号']).to_csv(os.path.join(a.out, '核对_索引有解析无.csv'), index=False, encoding='utf-8-sig')
        pd.DataFrame(sorted(P_in - Ia), columns=['刻工', '条目号']).to_csv(os.path.join(a.out, '核对_解析有索引无.csv'), index=False, encoding='utf-8-sig')
    src = collections.Counter((c for x in E['出处'] for c in str(x).split('、') if c))
    pd.DataFrame(src.most_common(), columns=['出处(简称)', '条目数']).to_csv(os.path.join(a.out, '刊工_资料来源构成.csv'), index=False, encoding='utf-8-sig')
    rep.append('  资料来源(按条目出处简称): ' + ', '.join((f'{k} {v}' for k, v in src.most_common(8))))
    txt = '\n'.join(rep)
    open(os.path.join(a.out, '刊工_解析核对.txt'), 'w', encoding='utf-8').write(txt)
    print(txt)
if __name__ == '__main__':
    main()


# ===== li_match.py =====
import re
import sys
import argparse
import collections
import pandas as pd
from opencc import OpenCC
K = OpenCC('t2s').convert
DROP = re.compile('[\\s\\[\\]()（）〔〕【】《》“”"\\\'·,，、。:：;；]')
EDNOISE = re.compile('(明|刻本|刊本|刻|刊|本|年|间|间|初|末|叶|修补|递修|印|重)')

def nt(s):
    s = K(DROP.sub('', str(s or '')))
    s = re.split('[一二三四五六七八九十百千零〇两廿卅]+卷|不分卷|无卷数', s)[0]
    s = re.sub('[一二三四五六七八九十]+册$', '', s)
    return s
ERA = ['洪武', '建文', '永乐', '洪熙', '宣德', '正统', '景泰', '天顺', '成化', '弘治', '正德', '嘉靖', '隆庆', '万历', '泰昌', '天启', '崇祯']
ERA_SPAN = dict(zip(ERA, [(1368, 1398), (1399, 1402), (1403, 1424), (1425, 1425), (1426, 1435), (1436, 1449), (1450, 1456), (1457, 1464), (1465, 1487), (1488, 1505), (1506, 1521), (1522, 1566), (1567, 1572), (1573, 1620), (1620, 1620), (1621, 1627), (1628, 1644)]))

def era_span(s):
    k = K(str(s or '')).replace('万唇', '万历').replace('万僭', '万历').replace('万餍', '万历').replace('万歷', '万历')
    k = re.sub('万(?=[间初中末年])', '万历', k)
    for e in ERA:
        if e in k:
            return ERA_SPAN[e]
    return None
SHOP = re.compile('([\\u4e00-\\u9fff]{1,3}?(?:堂|斋|阁|馆|轩|楼|居|房|社|庵|寺|院|山房|书屋|精舍|草堂))')

def shops(s):
    k = K(DROP.sub('', str(s or '')))
    return {m[-3:] for m in SHOP.findall(k) if len(m) >= 2}

def ed_chars(s):
    return set(EDNOISE.sub('', K(DROP.sub('', str(s or '')))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--entries', required=True)
    ap.add_argument('--l1', required=True)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    E = pd.read_csv(a.entries)
    L = pd.read_csv(a.l1, dtype=str, low_memory=False)
    L['版本ID'] = [re.sub('-\\d+$', '', i) if m == 'True' else i for i, m in zip(L['ID'], L['多刻者拆行'])]
    L = L.groupby('版本ID').agg(原编号=('原编号', 'first'), 题名=('题名', 'first'), 年代=('年代', 'first'), 刊刻著录=('刊刻著录', 'first'), 刊刻者=('刊刻者', lambda s: '|'.join(sorted(set((x for x in s.dropna())))))).reset_index()
    L['nt'] = L['题名'].map(nt)
    by = collections.defaultdict(list)
    for i, t in enumerate(L['nt']):
        if t:
            by[t].append(i)
    keys = sorted(by, key=len)
    long_keys = [k for k in keys if len(k) >= 4]
    by2 = collections.defaultdict(list)
    for k in keys:
        if len(k) >= 2:
            by2[k[:2]].append(k)
    rows, pend = ([], [])
    for _, e in E.iterrows():
        if str(e.get('版本朝代')) in ('宋元', '清以后'):
            continue
        if re.search('日本|朝鮮|朝鲜|和刻|高麗|高丽|安南', str(e['版本说明'] or '')[:40]):
            continue
        t = nt(e['题名'])
        if not t:
            continue
        cands = [(i, 1) for i in by.get(t, [])]
        if not cands and len(t) >= 4:
            for k in long_keys:
                if (k in t or t in k) and abs(len(k) - len(t)) <= 6:
                    cands += [(i, 0) for i in by[k]]
        if not cands and len(t) >= 3:
            for k in by2.get(t[:2], []):
                if abs(len(k) - len(t)) <= 2 and len(set(k) & set(t)) / len(set(k) | set(t)) >= 0.8:
                    cands += [(i, 0) for i in by[k]]
        if not cands:
            continue
        ed = str(e['版本说明'] or '') + str(e['条目头'] or '')
        edk, edc = (K(ed), ed_chars(e['版本说明']))
        y = e['年代']
        sc = []
        for i, exact in cands:
            r = L.iloc[i]
            s, why = (exact, ['题名同' if exact else '题名含'])
            try:
                ly = int(float(r['年代']))
            except (TypeError, ValueError):
                ly = None
            if pd.notna(y) and ly:
                d = abs(int(y) - ly)
                if d > 10:
                    continue
                s += 3 if d == 0 else 2 if d <= 2 else 0
                why.append(f'年差{d}')
            if (pd.isna(y) or not ly) and ly:
                sp = era_span(e['版本说明'])
                if sp:
                    if sp[0] - 3 <= ly <= sp[1] + 3:
                        s += 1
                        why.append('年号相合')
                    else:
                        continue
            names = [K(x) for x in str(r['刊刻者']).split('|') if x and x != 'nan']
            if any((len(n) >= 2 and n in edk for n in names)):
                s += 3
                why.append('刻者名见于版本说明')
            elif any((len(n) >= 2 and n[0] + '氏' in edk for n in names)):
                s += 2
                why.append('刻者姓+氏见于版本说明')
            ls_, es_ = (shops(r['刊刻著录']), shops(e['版本说明']))
            if ls_ and es_:
                if ls_ & es_:
                    s += 3
                    why.append('堂号相同')
                else:
                    s -= 2
                    why.append('堂号不同')
            lc = ed_chars(r['刊刻著录'])
            if lc and edc:
                j = len(lc & edc) / len(lc | edc)
                s += 2 if j >= 0.7 else 1 if j >= 0.5 else 0
                why.append(f'著录重合{j:.2f}')
            sc.append((s, i, '; '.join(why)))
        if not sc:
            continue
        sc.sort(reverse=True)
        top = sc[0]
        second = sc[1][0] if len(sc) > 1 else -9
        vague = pd.isna(y) and (not era_span(e['版本说明'])) and (top[0] <= 1)

        def core(v):
            v = K(str(v or '')).replace(' ', '')
            v = re.split('国图|国圆|北大|上海|南京|天津|故宫|台图|\\*', v)[0]
            return v.replace('钤', '铃').replace('铃', '印').replace('万唇', '万').replace('万僭', '万').replace('万历', '万')

        def block(v):
            v = re.sub('万[历唇僭磨歷曆]?', '万', core(v))
            m = re.search('[刻刊]', v)
            return v[:m.end()] if m else None
        ty, tb = (L.iloc[top[1]]['年代'], block(L.iloc[top[1]]['刊刻著录']))
        dup = [x for x in sc[1:] if x[0] >= top[0] - 1 and isinstance(ty, str) and (L.iloc[x[1]]['年代'] == ty) and (core(L.iloc[x[1]]['刊刻著录']) == core(L.iloc[top[1]]['刊刻著录']) or (tb and len(tb) >= 4 and (block(L.iloc[x[1]]['刊刻著录']) == tb)))]
        if top[0] >= 3 and top[0] - second >= 2:
            lvl = '高'
        elif dup and top[0] >= 3 and (top[0] - max([x[0] for x in sc[1:] if x not in dup] or [-9]) >= 2):
            lvl = '高(同版)'
        elif len(sc) == 1 and top[0] >= 2:
            lvl = '中'
        elif vague or top[0] < 2:
            lvl = '信息不足'
        else:
            lvl = '多候选不配'
        r = L.iloc[top[1]]
        rec = {'条目号': e['条目号'], '李书题名': e['题名'], '李书版本说明': e['版本说明'], '李书年代': y, '版本ID': r['版本ID'], '原编号': r['原编号'], 'L1题名': r['题名'], 'L1年代': r['年代'], 'L1刊刻著录': r['刊刻著录'], 'L1刻者': r['刊刻者'], '分数': top[0], '第2名分数': second if second > -9 else None, '等级': lvl, '依据': top[2], '候选数': len(sc)}
        if lvl == '多候选不配':
            for k, (s2, i2, w2) in enumerate(sc[1:3], 2):
                rec[f'候选{k}_版本ID'] = L.iloc[i2]['版本ID']
                rec[f'候选{k}_著录'] = L.iloc[i2]['刊刻著录']
                rec[f'候选{k}_分数'] = s2
            pend.append(rec)
        rows.append(rec)
        if lvl == '高(同版)':
            for x in dup:
                rr = L.iloc[x[1]]
                rows.append({**rec, '版本ID': rr['版本ID'], '原编号': rr['原编号'], 'L1题名': rr['题名'], 'L1年代': rr['年代'], 'L1刊刻著录': rr['刊刻著录'], 'L1刻者': rr['刊刻者']})
    M = pd.DataFrame(rows)
    M.to_csv(f'{a.out}/刊工_匹配.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(pend).to_csv(f'{a.out}/刊工_多候选不配.csv', index=False, encoding='utf-8-sig')
    n = len(E)
    print(f"李书条目 {n}; 有 L1 候选 {len(M)}; 等级: {M['等级'].value_counts().to_dict()}")
    hm = M[M['等级'].isin(['高', '中', '高(同版)'])]
    print(f"自动配上 {hm['条目号'].nunique()} 条(占条目 {hm['条目号'].nunique() / n:.0%}); 对到 L1 版本 {hm['版本ID'].nunique()} 个(书 {hm['原编号'].nunique()} 部); 一个 L1 版本对多个李书条目的 {int((hm['版本ID'].value_counts() > 1).sum())} 个")
if __name__ == '__main__':
    main()


# ===== li_merge.py =====
import os
import re
import sys
import argparse
import collections
import pandas as pd
from opencc import OpenCC
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import li_parse as LP
K = OpenCC('t2s').convert

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True, help='li_parse / li_match 的输出目录')
    ap.add_argument('--main', nargs='+', required=True, help='下册文字(按页序)')
    ap.add_argument('--l3', required=True, help='L3_F 数据表(拆行版)')
    a = ap.parse_args()
    D = a.dir
    X = pd.read_csv(f'{D}/刊工_条目x刻工.csv').fillna('')
    I = pd.read_csv(f'{D}/刊工_索引.csv')
    M = pd.read_csv(f'{D}/刊工_匹配.csv')
    E = pd.read_csv(f'{D}/刊工_条目.csv').set_index('条目号')
    t = LP.clean('\n'.join((open(f, encoding='utf-8').read() for f in a.main)))
    body = {n: K(re.sub('\\s+', '', b)) for n, b in LP.split_entries(t)}
    X['key'] = X['刻工'].map(K)
    have = set(zip(X['key'], X['条目号']))
    add = []
    for c, n in zip(I['刻工'], I['条目号']):
        k = K(c)
        if (k, n) in have or n not in body or len(k) < 2:
            continue
        if re.search('(?:^|[、:(,])' + re.escape(k) + '(?:[、)(,。等]|$)', body[n]):
            dyn = E['版本朝代'].get(n, '不明')
            add.append({'刻工': c, '别名': '', '籍贯注记': '', '时段': {'明': '明'}.get(dyn, '不明'), '身份': '刻工', '单字名': False, '含缺字': '□' in c, '名单标签': '', '来源': '上册索引(下册正文见名)', '原文': '', '条目号': n, 'key': k})
    X['来源'] = '下册名单'
    both = set(zip(I['刻工'].map(K), I['条目号']))
    X.loc[[p in both for p in zip(X['key'], X['条目号'])], '来源'] = '下册名单+上册索引'
    F = pd.concat([X, pd.DataFrame(add)], ignore_index=True)
    L0 = pd.read_csv(a.l3, dtype=str, low_memory=False, usecols=['刊刻者'])
    fc = collections.Counter((K(p)[0] for p in L0['刊刻者'].dropna() if 2 <= len(p) <= 3 and '氏' not in p))
    common = {c for c, v in fc.items() if v >= 3} - set('一二三四五六七八九十子文世大小永')
    nick = re.compile('^[一二三四五六七八九十廿百千]+(郎|哥|官)?$|(郎|哥|官|仔)$')
    F['全名'] = [2 <= len(k) <= 3 and k[0] in common and ('□' not in k) and (not nick.search(k[1:])) for k in F['key']]
    lv = M[M['等级'].isin(['高', '中', '高(同版)'])][['条目号', '版本ID', '原编号', '等级']].rename(columns={'等级': '匹配等级'})
    F = F.merge(lv, on='条目号', how='left')
    F.to_csv(f'{D}/刊工_最终.csv', index=False, encoding='utf-8-sig')
    use = F[(F['时段'] == '明') & F['全名'] & (F['身份'] == '刻工') & F['版本ID'].notna()]
    L = pd.read_csv(a.l3, dtype=str, low_memory=False)
    L['pk'] = L['刊刻者'].map(lambda s: K(re.sub('\\s+', '', s)) if isinstance(s, str) else None)
    L['base'] = [re.sub('-\\d+$', '', i) if m == 'True' else i for i, m in zip(L['ID'], L['多刻者拆行'])]
    prn = L.dropna(subset=['pk'])
    by_book = prn.groupby('base')['pk'].apply(set).to_dict()
    pinfo = prn.groupby('pk').agg(刊刻地=('刊刻地', lambda s: '|'.join(sorted(set((x for x in s.dropna()))))), 籍贯=('刊刻者籍贯', lambda s: '|'.join(sorted(set((x for x in s.dropna()))))), 年代=('年代', lambda s: '|'.join(sorted(set((x for x in s.dropna()))))), 身份类型=('身份类型', lambda s: '|'.join(sorted(set((x for x in s.dropna()))))))
    book_place = L.groupby('base')['刊刻地'].first().to_dict()
    book_year = L.groupby('base')['年代'].first().to_dict()
    A, Bq = ([], [])
    names = set(pinfo.index)
    for k, g in use.groupby('key'):
        if k not in names:
            continue
        same_book = [o for o in g['版本ID'] if k in by_book.get(o, set())]
        info = pinfo.loc[k]
        if same_book:
            A.append({'名字': k, '同书条目': '、'.join(sorted(set(same_book)))[:200], '刻工书数': g['版本ID'].nunique(), '刻者刊刻地': info['刊刻地'], '刻者籍贯': info['籍贯'], '刻者年代': info['年代'], '刻者身份类型': info['身份类型']})
            continue
        pl = set((K(x) for x in (info['刊刻地'] + '|' + info['籍贯']).split('|') if x))
        ys = [int(float(y)) for y in str(info['年代']).split('|') if y and y != 'nan']
        hits = []
        for _, r in g.iterrows():
            bp = K(str(book_place.get(r['版本ID']) or ''))
            note = K(str(r['籍贯注记'] or ''))
            try:
                by = int(float(book_year.get(r['版本ID'])))
            except (TypeError, ValueError):
                by = None
            place_ok = bool(bp and any((p and (p in bp or bp in p) for p in pl)) or (note and any((note in p or p in note for p in pl))))
            time_ok = by is None or not ys or min((abs(by - y) for y in ys)) <= 30
            if place_ok and time_ok:
                hits.append(f"{r['版本ID']}({bp or note})")
        if hits:
            Bq.append({'名字': k, '刻工所刻书(同地)': '、'.join(hits)[:200], '刻工书数': g['版本ID'].nunique(), '刻者刊刻地': info['刊刻地'], '刻者籍贯': info['籍贯'], '刻者年代': info['年代'], '刻者身份类型': info['身份类型']})
    pd.DataFrame(A).to_csv(f'{D}/刊工兼刻者_自动.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(Bq).to_csv(f'{D}/刊工兼刻者_同名同地.csv', index=False, encoding='utf-8-sig')
    cutter_keys = set(use['key'])
    auto = {r['名字'] for r in A}
    rows = []
    for pk, g in prn.groupby('pk'):
        tags = set()
        st = ' '.join(g['身份类型'].dropna())
        if g['功名'].notna().any():
            tags.add('有功名')
        if '官职_L2b' in g and g['官职_L2b'].notna().any():
            tags.add('有官职')
        if pk in auto:
            tags.add('刻工(同书同名)')
        elif '刻工' in st:
            tags.add('身份冲突(辞典作刻工, 但有功名或官职, 多为同名误配)' if '有功名' in tags or '有官职' in tags else '刻工(辞典)')
        if '刻书家' in st:
            tags.add('刻书家(辞典)')
        if g['书坊堂号'].notna().any():
            tags.add('有堂号')
        if re.search('寺|庵|院|府|司|監|监|署|書院|书院|藩', pk):
            tags.add('机构名')
        rows.append({'刻者': pk, '身份': '、'.join(sorted(tags)) or '无信息', '亦为刻工名(同名)': pk in cutter_keys})
    S = pd.DataFrame(rows)
    S.to_csv(f'{D}/刻者身份_汇总.csv', index=False, encoding='utf-8-sig')
    pairs = use.drop_duplicates(['key', '版本ID'])
    rep = [f"刻工记录(合并上下册): {len(F)} 条; 其中来自上册索引补回 {len(add)} 条; 下册名单与上册索引一致 {int((F['来源'] == '下册名单+上册索引').sum())} 条", f"  明代、全名、刻工(不含书工)且所属条目配上 L1 的: (刻工, L1 版本) {len(pairs)} 对; 刻工 {pairs['key'].nunique()} 人; L1 版本 {pairs['版本ID'].nunique()} 个", f"  单字名 / 无姓 / 缺字的记录 {int((~F['全名']).sum())} 条(保留, 不建关系)", f'刊工兼刻者: A 同书同名(自动) {len(A)} 人; B 同名同地近年(只列出, 不合并) {len(Bq)} 人; 其余只是同名, 不处理', f'刻者身份(L3_F, {len(S)} 人): ' + ', '.join((f'{k} {v}' for k, v in collections.Counter((x for s in S['身份'] for x in s.split('、'))).most_common())), f"  与某刻工同名的刻者 {int(S['亦为刻工名(同名)'].sum())} 人"]
    txt = '\n'.join(rep)
    open(f'{D}/刊工_摘要.txt', 'w', encoding='utf-8').write(txt)
    print(txt)
if __name__ == '__main__':
    main()


# ===== run_kangong.py =====
import os
import re
import sys
import glob
import argparse
import subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from docx_text import docx_text

def pages(f):
    m = re.findall('(\\d{1,4})-(\\d{1,4})', os.path.basename(f))
    return tuple((int(x) for x in m[-1])) if m else (0, 0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--docx-dir', required=True)
    ap.add_argument('--data-dir', default='E:\\MINGDATA')
    a = ap.parse_args()
    out = os.path.join(a.data_dir, '刊工')
    os.makedirs(out, exist_ok=True)
    fs = sorted(glob.glob(os.path.join(a.docx_dir, '*.docx')), key=pages)
    main_t, idx_t = ([], [])
    for f in fs:
        p0, p1 = pages(f)
        t = os.path.join(out, f'_文字_{p0}-{p1}.txt')
        open(t, 'w', encoding='utf-8').write(docx_text(f))
        (main_t if p0 >= 978 else idx_t).append(t)
        print(f"{('下册' if p0 >= 978 else '上册')} 第 {p0}-{p1} 页 → {t}")
    py = sys.executable
    subprocess.run([py, os.path.join(HERE, 'li_parse.py'), '--main', *main_t, '--index', *idx_t, '--out', out], check=True)

    def pick(stem):
        for f in (stem + '_坐标v3.csv', stem + '.csv'):
            if os.path.exists(os.path.join(a.data_dir, f)):
                return os.path.join(a.data_dir, f)
        sys.exit(f'数据目录里没有 {stem}(_坐标v3).csv')
    subprocess.run([py, os.path.join(HERE, 'li_match.py'), '--entries', os.path.join(out, '刊工_条目.csv'), '--l1', pick('L1_三字段配准_拆行版'), '--out', out], check=True)
    subprocess.run([py, os.path.join(HERE, 'li_merge.py'), '--dir', out, '--main', *main_t, '--l3', pick('L3_F_三字段配准_拆行版')], check=True)
if __name__ == '__main__':
    main()


# ===== sea_rules.py =====
import os
import numpy as np
SEA_SPEED_KMH = 8.0
SEA_BLOCK_KMH = 0.0001
UNREACHABLE_H = 5000.0
SEA_KEEP_BOXES = [('长江口', 120.0, 31.0, 121.9, 32.3)]
HARBOR_RADIUS_KM = 3.0

def load_points(data_dir):
    f = os.path.join(data_dir, '全项目_坐标点唯一表.csv')
    if not os.path.exists(f):
        return []
    import pandas as pd
    T = pd.read_csv(f, encoding='utf-8-sig')
    return list(zip(T['经度'].astype(float), T['纬度'].astype(float)))

def keep_mask(transform, shape, points=()):
    nrow, ncol = shape
    a, e = (transform.a, transform.e)
    lat = transform.f + (np.arange(nrow) + 0.5) * e
    lon = transform.c + (np.arange(ncol) + 0.5) * a
    m = np.zeros(shape, bool)
    for _n, lo0, la0, lo1, la1 in SEA_KEEP_BOXES:
        r = np.where((lat >= la0) & (lat <= la1))[0]
        c = np.where((lon >= lo0) & (lon <= lo1))[0]
        if len(r) and len(c):
            m[r[0]:r[-1] + 1, c[0]:c[-1] + 1] = True
    dlat = HARBOR_RADIUS_KM / 110.574
    for lo, la in points:
        dlon = HARBOR_RADIUS_KM / (111.32 * max(np.cos(np.radians(la)), 0.1))
        r = np.where(np.abs(lat - la) <= dlat)[0]
        c = np.where(np.abs(lon - lo) <= dlon)[0]
        if not len(r) or not len(c):
            continue
        yy = (lat[r] - la)[:, None] / dlat
        xx = (lon[c] - lo)[None, :] / dlon
        m[r[0]:r[-1] + 1, c[0]:c[-1] + 1] |= yy ** 2 + xx ** 2 <= 1.0
    return m


# ===== 01_build_cost_surface.py =====
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sea_rules as SR
DATA_DIR = 'E:\\MINGDATA'
TEMP_DIR = os.path.join(DATA_DIR, 'temp')
os.makedirs(TEMP_DIR, exist_ok=True)
os.environ['TEMP'] = TEMP_DIR
os.environ['TMP'] = TEMP_DIR
os.environ['CPL_TMPDIR'] = TEMP_DIR
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from scipy import ndimage
CONFIG = {'srtm': os.path.join(DATA_DIR, 'ming_srtm_250m_final.tif'), 'vrm': os.path.join(DATA_DIR, 'ming_vrm_250m.tif'), 'routes': (os.path.join(DATA_DIR, 'Ming_Routes_2016.shp'), 'utf-8'), 'stations': (os.path.join(DATA_DIR, 'Ming_Stations_2016.shp'), 'utf-8'), 'rivers': (os.path.join(DATA_DIR, 'v6_1820_coded_rvr_lin_gbk.shp'), 'gbk'), 'lakes': (os.path.join(DATA_DIR, 'v6_1820_lks_pgn_gbk.shp'), 'gbk'), 'prov_pts': (os.path.join(DATA_DIR, 'v6_1820_prov_pts_gbk.shp'), 'gbk', False), 'pref_pts': (os.path.join(DATA_DIR, 'v6_time_pref_pts_gbk_wgs84.shp'), 'gbk', False), 'cnty_pts': (os.path.join(DATA_DIR, 'v6_time_cnty_pts_gbk_wgs84.shp'), 'gbk', False), 'twn_pts': (os.path.join(DATA_DIR, 'v6_1820_twn_pts_gbk.shp'), 'gbk', False), 'out_cost': os.path.join(DATA_DIR, 'cost_surface_final.tif'), 'out_terrain_part': os.path.join(DATA_DIR, 'cost_terrain_part.tif'), 'out_station_check': os.path.join(DATA_DIR, '驿站验证结果.csv'), 'out_river_check': os.path.join(DATA_DIR, '河段通航判定.csv')}
TOBLER_MAX_KMH = 6.0
MIN_SPEED_KMH = 0.1
CLIFF_SLOPE_TAN = 1.0
CLIFF_COST_PER_KM_H = 20.0 / 0.22
ROUGHNESS_WEIGHT = 0.3
ROUGHNESS_NORM_PCT = 99
ROUGHNESS_CORR_WARN = 0.7
DISCOUNT_ROUTE_MAJOR = 0.75
DISCOUNT_ROUTE_MINOR = 0.85
DISCOUNT_SETTLEMENT = 0.9
SETTLEMENT_DIAMETER_M = {'省': 7500, '府': 5000, '县': 2000, '镇': 1000, '驿站': 500}
MING_BEG, MING_END = (1368, 1644)
RIVER_ORDER_FIELD = 'ORDER_'
RIVER_NAME_FIELDS = ['NAME_CH', 'NAME_FT']
CANAL_KEYWORDS = ['運河', '运河']
BASIN_REL_GAP = 2
BASIN_MIN_ORDER = 2
NAVIGABLE_WHITELIST = ['大江', '汉水', '湘江', '湘水', '赣江', '信河', '衢江', '北江', '淮河', '淮水']
BOAT_SPEED_KMH = 12.0
MINOR_RIVER_PENALTY_H = 1.0
BOARDING_TOTAL_H = 4.0
PORT_BOARDING_TOTAL_H = 1.0
PORT_RADIUS_M = 500
LAKE_COST_PER_CELL_H = 20.0
WIDE_WATER_AS_RIVER = True
WIND_WAIT_H = 4.0
WIND_RIVER_NAMES = ['大江', '長江', '长江', '揚子江', '扬子江']
SEA_SPEED_KMH = SR.SEA_SPEED_KMH
OUTSIDE_COST_PER_CELL_H = 10000.0
STATION_TOLERANCE_M = 500
METRIC_CRS = '+proj=aea +lat_1=25 +lat_2=47 +lat_0=0 +lon_0=105 +datum=WGS84 +units=m +no_defs'
NEIGHBOR_OFFSETS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]

def tobler_kmh(s):
    return TOBLER_MAX_KMH * np.exp(-3.5 * np.abs(s + 0.05))

def tobler_symmetric_kmh(s_abs):
    return 0.5 * (tobler_kmh(s_abs) + tobler_kmh(-s_abs))

def row_spacing(transform, nrow):
    lat_rows = transform.f + (np.arange(nrow) + 0.5) * transform.e
    dy = abs(transform.e) * 110574.0
    dx = abs(transform.a) * 111320.0 * np.cos(np.radians(lat_rows))
    return (dx.astype(np.float32), np.float32(dy))

def neighbor_mean_pace(H, dx, dy):
    nrow, ncol = H.shape
    pad = np.pad(H, 1, mode='constant', constant_values=np.nan)
    sum_pace = np.zeros(H.shape, np.float32)
    sum_slope = np.zeros(H.shape, np.float32)
    cnt = np.zeros(H.shape, np.uint8)
    diag = np.sqrt(dx * dx + dy * dy)
    for dr, dc in NEIGHBOR_OFFSETS:
        nb = pad[1 + dr:1 + dr + nrow, 1 + dc:1 + dc + ncol]
        d = dx[:, None] if dr == 0 else dy if dc == 0 else diag[:, None]
        s = np.abs(nb - H) / d
        ok = np.isfinite(s)
        is_cliff = ok & (s > CLIFF_SLOPE_TAN)
        pace_normal = 1.0 / np.clip(tobler_symmetric_kmh(np.where(ok, s, 0)), MIN_SPEED_KMH, None)
        pace_this = np.where(is_cliff, CLIFF_COST_PER_KM_H, pace_normal)
        sum_pace += np.where(ok, pace_this, 0).astype(np.float32)
        sum_slope += np.where(ok, s, 0).astype(np.float32)
        cnt += ok
        del nb, s, ok, is_cliff, pace_normal, pace_this
    cnt_safe = np.maximum(cnt, 1)
    return (sum_pace / cnt_safe, sum_slope / cnt_safe, cnt)

def read_vector(path_enc, crs, label):
    path, enc = (path_enc[0], path_enc[1])
    if not os.path.exists(path):
        print(f'  [跳过] {label}: 找不到文件 {path}')
        return None
    gdf = gpd.read_file(path, encoding=enc)
    if gdf.crs is None:
        gdf = gdf.set_crs('EPSG:4326')
    gdf = gdf[gdf.geometry.notna()].to_crs(crs)
    print(f'  {label}: {len(gdf)} 条')
    return gdf

def filter_ming(gdf):
    if gdf is None or 'BEG_YR' not in gdf.columns or 'END_YR' not in gdf.columns:
        return gdf
    beg = pd.to_numeric(gdf['BEG_YR'], errors='coerce')
    end = pd.to_numeric(gdf['END_YR'], errors='coerce')
    return gdf[(beg <= MING_END) & (end >= MING_BEG)]

def burn(geoms, shape, transform, all_touched=True):
    geoms = [g for g in geoms if g is not None and (not g.is_empty)]
    if not geoms:
        return np.zeros(shape, dtype=bool)
    return rasterize([(g, 1) for g in geoms], out_shape=shape, transform=transform, fill=0, all_touched=all_touched, dtype='uint8').astype(bool)

def buffer_points_metric(gdf, radius_m, dem_crs):
    g = gdf.to_crs(METRIC_CRS).geometry.buffer(radius_m)
    return gpd.GeoSeries(g, crs=METRIC_CRS).to_crs(dem_crs)

def classify_navigable(rivers):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    order = pd.to_numeric(rivers.get(RIVER_ORDER_FIELD), errors='coerce').fillna(0).values
    names = pd.Series('', index=rivers.index)
    for f in RIVER_NAME_FIELDS:
        if f in rivers.columns:
            names = names + '|' + rivers[f].fillna('').astype(str)
    is_canal = names.apply(lambda n: any((k in n for k in CANAL_KEYWORDS))).values
    name_ch = rivers['NAME_CH'].fillna('').astype(str) if 'NAME_CH' in rivers.columns else pd.Series('', index=rivers.index)
    in_whitelist = name_ch.isin(NAVIGABLE_WHITELIST).values
    basin_max = np.zeros(len(rivers))
    if 'FNODE_' in rivers.columns and 'TNODE_' in rivers.columns:
        fn = rivers['FNODE_'].values
        tn = rivers['TNODE_'].values
        nodes, inv = np.unique(np.concatenate([fn, tn]), return_inverse=True)
        fi, ti = (inv[:len(fn)], inv[len(fn):])
        keep = ~is_canal
        n = len(nodes)
        g = coo_matrix((np.ones(keep.sum()), (fi[keep], ti[keep])), shape=(n, n))
        _, lab = connected_components(g, directed=False)
        bmax = pd.Series(order).groupby(lab[fi]).transform('max').values
        basin_max = np.where(keep, bmax, 0)
        has_topology = True
    else:
        has_topology = False
        print(f'  [警告] 河流数据实际字段为 {list(rivers.columns)}, 未找到 FNODE_/TNODE_, 跳过流域相对等级规则(不是退化成全局阈值——避免把闽江这类干流等级本来就低的 水系错判为不通航); 通航判定将只依赖运河名称与人工白名单, 建议对照实际字段名 更新 classify_navigable() 里读取的列名')
    if has_topology:
        by_basin = (order >= basin_max - BASIN_REL_GAP) & (order >= BASIN_MIN_ORDER) & ~is_canal
    else:
        by_basin = np.zeros(len(rivers), dtype=bool)
    navigable = is_canal | by_basin | in_whitelist
    source = np.where(is_canal, '运河(名称)', np.where(in_whitelist & ~by_basin, '白名单', np.where(by_basin, '流域相对等级', '')))
    return (pd.Series(navigable, index=rivers.index), pd.Series(source, index=rivers.index), basin_max)

def run(cfg=CONFIG):
    print('读取 SRTM...')
    with rasterio.open(cfg['srtm']) as src:
        dem_ma = src.read(1, masked=True)
        transform, crs = (src.transform, src.crs)
        profile = src.profile
    mask_declared = np.ma.getmaskarray(dem_ma)
    H = dem_ma.astype(np.float32).filled(np.nan)
    del dem_ma
    outside = mask_declared | np.isnan(H)
    n_undeclared = int((outside & ~mask_declared).sum())
    if n_undeclared > 0:
        print(f'  [提示] 发现 {n_undeclared} 个格子的像素本身是 NaN, 但源文件未在元数据中声明 nodata, 已按实际数据修正为研究区外')
    nrow, ncol = H.shape
    shape = H.shape
    dx, dy = row_spacing(transform, nrow)
    cell_km = (np.sqrt(dx * dy) / 1000.0).astype(np.float32)
    print(f'  DEM 尺寸 {shape}, 研究区外格子 {outside.sum()}')
    print(f'  格距: 南北 {dy:.0f} 米, 东西 {dx.min():.0f}~{dx.max():.0f} 米(随纬度变化)')
    print('第一层: 邻域平均爬升(8 方向高差/距离 → 对称 Tobler 耗时 → 取平均)...')
    pace, mean_slope, _ = neighbor_mean_pace(H, dx, dy)
    del H
    slope_cost = cell_km[:, None] * pace
    del pace
    inside = ~outside
    print(f'  研究区内 8 方向平均坡度: 中位 {np.median(mean_slope[inside]):.3f}, 95分位 {np.percentile(mean_slope[inside], 95):.3f}')
    print('读取矢量数据...')
    routes = read_vector(cfg['routes'], crs, '驿路')
    stations = read_vector(cfg['stations'], crs, '驿站')
    rivers = read_vector(cfg['rivers'], crs, '河流')
    lakes = read_vector(cfg['lakes'], crs, '湖泊')
    tiers = {}
    for key, tier in [('prov_pts', '省'), ('pref_pts', '府'), ('cnty_pts', '县'), ('twn_pts', '镇')]:
        path, enc, ming_only = cfg[key]
        g = read_vector((path, enc), crs, f'{tier}级点')
        if g is not None and ming_only:
            g = filter_ming(g)
            print(f'    按明代({MING_BEG}-{MING_END})筛选后: {len(g)} 条')
        tiers[tier] = g
    tiers['驿站'] = stations
    if routes is not None and stations is not None:
        print('驿站验证(米制距离)...')
        r_m = routes.to_crs(METRIC_CRS).geometry.union_all()
        s_m = stations.to_crs(METRIC_CRS)
        stations['dist_to_route_m'] = s_m.geometry.distance(r_m).values
        ok = (stations['dist_to_route_m'] <= STATION_TOLERANCE_M).sum()
        print(f'  落在驿路 {STATION_TOLERANCE_M} 米内: {ok} / {len(stations)}')
        cols = [c for c in ['YZ_ID', 'YZNM_CH', 'CHGIS_ID', 'dist_to_route_m'] if c in stations.columns]
        stations[cols].to_csv(cfg['out_station_check'], index=False, encoding='utf-8-sig')
    print('第二层: 驿路 + 分级聚落缓冲...')
    discount = np.ones(shape, dtype=np.float32)
    road_mask = np.zeros(shape, dtype=bool)
    settle_mask = np.zeros(shape, dtype=bool)
    if routes is not None:
        for mm, val in [(1, DISCOUNT_ROUTE_MAJOR), (2, DISCOUNT_ROUTE_MINOR)]:
            m = burn(routes[routes['MAJ_MINOR'] == mm].geometry, shape, transform)
            discount[m] = np.minimum(discount[m], val)
            road_mask |= m
            print(f'  驿路 MAJ_MINOR={mm}: {m.sum()} 格')
    for tier, diam in SETTLEMENT_DIAMETER_M.items():
        g = tiers.get(tier)
        if g is None or len(g) == 0:
            continue
        circles = buffer_points_metric(g, diam / 2.0, crs)
        m = burn(circles, shape, transform, all_touched=diam / 2.0 < 250)
        m |= burn(g.geometry, shape, transform)
        discount[m] = np.minimum(discount[m], DISCOUNT_SETTLEMENT)
        settle_mask |= m
        print(f'  {tier}(直径{diam}米, {len(g)}个点): {m.sum()} 格')
    rough_factor = np.ones(shape, dtype=np.float32)
    if os.path.exists(cfg['vrm']):
        print('第一层: 崎岖度 VRM(只作用于驿路与聚落缓冲区之外)...')
        vrm = np.zeros(shape, dtype=np.float32)
        with rasterio.open(cfg['vrm']) as vsrc:
            reproject(source=rasterio.band(vsrc, 1), destination=vrm, src_transform=vsrc.transform, src_crs=vsrc.crs, dst_transform=transform, dst_crs=crs, resampling=Resampling.bilinear)
        vrm = np.nan_to_num(vrm, nan=0.0)
        valid = inside & (vrm > 0)
        cap = np.percentile(vrm[valid], ROUGHNESS_NORM_PCT) if valid.any() else 1.0
        vrm_norm = np.clip(vrm / cap, 0, 1)
        from scipy.stats import spearmanr
        idx = np.flatnonzero(valid)
        if len(idx) > 200000:
            idx = np.random.default_rng(0).choice(idx, 200000, replace=False)
        rho = spearmanr(mean_slope.ravel()[idx], vrm.ravel()[idx]).correlation
        print(f'  坡度与 VRM 的 Spearman 相关 = {rho:.3f}')
        if rho > ROUGHNESS_CORR_WARN:
            print(f'  [警告] 相关超过 {ROUGHNESS_CORR_WARN}, 两者可能在重复计算同一地形特征, 建议下调 ROUGHNESS_WEIGHT(当前 {ROUGHNESS_WEIGHT})')
        offroad = ~(road_mask | settle_mask)
        rough_factor[offroad] = 1.0 + ROUGHNESS_WEIGHT * vrm_norm[offroad]
        print(f'  VRM 归一化上限 = {cap:.4f}; 施加崎岖度的格子 {offroad.sum()}, 路网与聚落内豁免 {(~offroad).sum()}')
        del vrm, vrm_norm, offroad
    else:
        print(f"  [提示] 未找到崎岖度文件 {cfg['vrm']}, 本次不计崎岖度")
    del mean_slope
    terrain = slope_cost * rough_factor * discount
    del slope_cost, rough_factor, discount
    cost = terrain.copy()
    print('第三层: 水体(屏障优先, 航道其次)...')
    if rivers is not None:
        navigable, nav_source, basin_max = classify_navigable(rivers)
        print(f'  通航河段 {navigable.sum()} 条, 小河 {(~navigable).sum()} 条; 通航来源:')
        for k, v in nav_source[navigable].value_counts().items():
            print(f'    {k}: {v} 条')
        pd.DataFrame({'NAME_CH': rivers.get('NAME_CH'), 'ORDER_': rivers.get(RIVER_ORDER_FIELD), '流域最高等级': basin_max, '是否通航': navigable.values, '判定来源': nav_source.values}).to_csv(cfg['out_river_check'], index=False, encoding='utf-8-sig')
        nav_mask = burn(rivers[navigable].geometry, shape, transform)
        minor_mask = burn(rivers[~navigable].geometry, shape, transform) & ~nav_mask
        nm = pd.Series(False, index=rivers.index)
        for f_ in RIVER_NAME_FIELDS:
            if f_ in rivers.columns:
                nm |= rivers[f_].astype(str).str.strip().isin(WIND_RIVER_NAMES)
        big = navigable & nm
        wind_line = burn(rivers[big].geometry, shape, transform) if big.any() else np.zeros(shape, dtype=bool)
    else:
        nav_mask = np.zeros(shape, dtype=bool)
        minor_mask = np.zeros(shape, dtype=bool)
        wind_line = np.zeros(shape, dtype=bool)
    lake_mask = burn(lakes.geometry, shape, transform, all_touched=False) if lakes is not None else np.zeros(shape, dtype=bool)
    wide = np.zeros(shape, dtype=bool)
    if WIDE_WATER_AS_RIVER and lake_mask.any() and nav_mask.any():
        lab, n_lab = ndimage.label(lake_mask, structure=np.ones((3, 3), bool))
        near = ndimage.binary_dilation(nav_mask, structure=np.ones((3, 3), bool)) & lake_mask
        ids = np.unique(lab[near])
        ids = ids[ids > 0]
        wide = np.isin(lab, ids)
        print(f'  宽阔水面: 湖泊图层 {n_lab} 块中与通航河道相接的 {len(ids)} 块、{int(wide.sum())} 格改按内河船速(其余湖面仍为屏障)')
        if lakes is not None and len(ids):
            try:
                cols = [c for c in lakes.columns if c != 'geometry']
                names = []
                for i_, g_ in enumerate(lakes.geometry):
                    if g_ is None or g_.is_empty:
                        continue
                    pt = g_.representative_point()
                    r_, c_ = rasterio.transform.rowcol(transform, pt.x, pt.y)
                    if 0 <= r_ < shape[0] and 0 <= c_ < shape[1] and wide[r_, c_]:
                        names.append(str(lakes.iloc[i_][cols[0]]) if cols else str(i_))
                print(f"    这些水面(湖泊图层第一列): {'、'.join(sorted(set(names))[:60])}" + (' …' if len(set(names)) > 60 else ''))
            except Exception as e:
                print(f'    (列名称出错: {e})')
        del lab
    lake_mask = lake_mask & ~wide
    nav_mask = nav_mask | wide
    wind_zone = wide | wind_line
    port_zone = road_mask.copy()
    for tier in ['省', '府', '县', '镇', '驿站']:
        g = tiers.get(tier)
        if g is not None and len(g) > 0:
            port_zone |= burn(buffer_points_metric(g, PORT_RADIUS_M, crs), shape, transform)
    m = minor_mask & ~road_mask & ~lake_mask
    cost[m] += MINOR_RIVER_PENALTY_H
    print(f'  小河屏障: {m.sum()} 格, 每格 +{MINOR_RIVER_PENALTY_H} 小时')
    m = lake_mask & ~nav_mask
    cost[m] = LAKE_COST_PER_CELL_H
    terrain[m] = 0
    print(f'  湖面屏障: {m.sum()} 格, 每格 {LAKE_COST_PER_CELL_H} 小时')
    boat_cost = np.broadcast_to(cell_km[:, None] / BOAT_SPEED_KMH, shape)
    cost[nav_mask] = boat_cost[nav_mask]
    terrain[nav_mask] = 0
    print(f'  通航河道: {nav_mask.sum()} 格, 船速 {BOAT_SPEED_KMH} km/h')
    ring = ndimage.binary_dilation(nav_mask, structure=np.ones((3, 3), bool)) & ~nav_mask & ~lake_mask
    ring_port = ring & port_zone
    ring_wild = ring & ~port_zone
    cost[ring_wild] += BOARDING_TOTAL_H / 2.0
    cost[ring_port] += PORT_BOARDING_TOTAL_H / 2.0
    print(f'  岸线: 码头 {ring_port.sum()} 格(+{PORT_BOARDING_TOTAL_H / 2}h/格), 非码头 {ring_wild.sum()} 格(+{BOARDING_TOTAL_H / 2}h/格)')
    ring_wind = ring & ndimage.binary_dilation(wind_zone, structure=np.ones((3, 3), bool))
    cost[ring_wind] += WIND_WAIT_H / 2.0
    print(f'  候风: 宽阔水面与大江的岸线 {int(ring_wind.sum())} 格, 每格 +{WIND_WAIT_H / 2}h(上下船合计 +{WIND_WAIT_H}h)')
    pts = SR.load_points(DATA_DIR)
    keep = SR.keep_mask(transform, shape, pts) & outside
    block = outside & ~keep
    n_outside = int(outside.sum())
    cost[block] = np.broadcast_to(cell_km[:, None] / SR.SEA_BLOCK_KMH, shape)[block]
    cost[keep] = np.broadcast_to(cell_km[:, None] / SEA_SPEED_KMH, shape)[keep]
    terrain[outside] = 0
    print(f'  区域外(nodata: 海面与疆域外): {n_outside} 格; 其中不通 {int(block.sum())} 格(每格 ≈ {float(np.median(cell_km)) / SR.SEA_BLOCK_KMH:.0f} 小时), 照常按 {SEA_SPEED_KMH} km/h 的 {int(keep.sum())} 格(长江口 + {len(pts)} 个坐标点周围 {SR.HARBOR_RADIUS_KM:g} km)')
    if not pts:
        print('  [注意] 没有 全项目_坐标点唯一表.csv, 沿海坐标点周围没有放开; 落在海面格上的点会被孤立(03 会报出)')
    bad = ~np.isfinite(cost) | (cost <= 0)
    if bad.any():
        n_bad = int(bad.sum())
        rr, cc = np.where(bad)
        print(f'\n[诊断] 成本面里有 {n_bad} 个格子非正数或非有限值(总格子数 {cost.size}):')
        print(f'  是否在研究区内(outside之外): {int((bad & inside).sum())} 个内部, {int((bad & outside).sum())} 个已知的区外格子')
        vals = cost[bad]
        print(f'  这些格子的值: NaN {int(np.isnan(vals).sum())}, inf {int(np.isinf(vals).sum())}, <=0(有限) {int(((vals <= 0) & np.isfinite(vals)).sum())}')
        k = min(20, n_bad)
        print(f'  前 {k} 个问题格子的行列号、terrain分量、DEM高程:')
        for i in range(k):
            r0, c0 = (rr[i], cc[i])
            print(f'    行{r0} 列{c0}: cost={cost[r0, c0]}, terrain={terrain[r0, c0]}, outside={bool(outside[r0, c0])}')
        cost[bad] = OUTSIDE_COST_PER_CELL_H
        terrain[bad] = 0
        print(f"  已将这 {n_bad} 个格子按'计算异常'高成本兜底处理(不是海面, 是真正的NaN/inf/负值), 脚本继续执行；若数量偏多(比如超过几百个), 需要回头查清楚真正原因, 不要直接采信兜底结果\n")
    assert np.isfinite(cost).all() and (cost > 0).all(), '兜底后仍存在非正数或非有限值,请检查上面的诊断输出'
    profile.update(dtype='float32', count=1, nodata=None, compress='lzw')
    with rasterio.open(cfg['out_cost'], 'w', **profile) as dst:
        dst.write(cost.astype(np.float32), 1)
    with rasterio.open(cfg['out_terrain_part'], 'w', **profile) as dst:
        dst.write(terrain.astype(np.float32), 1)
    print(f"写出: {cfg['out_cost']}")
    print(f"写出: {cfg['out_terrain_part']}(步行分量, 供路径级双向复算)")
    idx_min = np.unravel_index(np.where(inside, cost, np.inf).argmin(), cost.shape)
    from rasterio.transform import xy as rc_to_xy
    lon_min, lat_min = rc_to_xy(transform, *idx_min)
    print(f'  研究区内每格成本(小时): 最小 {cost[inside].min():.4f}(位于经度{lon_min:.3f} 纬度{lat_min:.3f}, 行{idx_min[0]}列{idx_min[1]}, 是否通航河道格={bool(nav_mask[idx_min])}), 中位 {np.median(cost[inside]):.4f}, 最大 {cost[inside].max():.2f}')
    return cost
if __name__ == '__main__':
    run()


# ===== 02_compute_distances.py =====
import os
DATA_DIR = 'E:\\MINGDATA'
TEMP_DIR = os.path.join(DATA_DIR, 'temp')
os.makedirs(TEMP_DIR, exist_ok=True)
os.environ['TEMP'] = TEMP_DIR
os.environ['TMP'] = TEMP_DIR
os.environ['CPL_TMPDIR'] = TEMP_DIR
import sys
import time
import argparse
import subprocess
import traceback
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from skimage.graph import MCP_Geometric
from concurrent.futures import ProcessPoolExecutor, as_completed
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
COST_SURFACE_PATH = os.path.join(DATA_DIR, 'cost_surface_final.tif')
SRC_DIR = DATA_DIR
SOURCE_FILES = [os.path.join(SRC_DIR, f) for f in ['L1_三字段配准_拆行版_坐标v3.csv', 'L2a_F_三字段配准_拆行版_坐标v3.csv', 'L2a_R_三字段配准_拆行版_坐标v3.csv', 'L2b_F_三字段配准_拆行版_坐标v3.csv', 'L2b_R_三字段配准_拆行版_坐标v3.csv', 'L2c_F_三字段配准_拆行版_坐标v3.csv', 'L2c_R_三字段配准_拆行版_坐标v3.csv', 'L3_F_三字段配准_拆行版_坐标v3.csv', 'L3_R_三字段配准_拆行版_坐标v3.csv', 'L1_CBDB_F_拆行版_坐标v3.csv', 'L1_CBDB_R_拆行版_坐标v3.csv', 'L2a_F_CBDB_拆行版_坐标v3.csv', 'L2a_R_CBDB_拆行版_坐标v3.csv', 'L2b_F_CBDB_拆行版_坐标v3.csv', 'L2b_R_CBDB_拆行版_坐标v3.csv', 'L2c_F_CBDB_拆行版_坐标v3.csv', 'L2c_R_CBDB_拆行版_坐标v3.csv', 'L3_F_CBDB_拆行版_坐标v3.csv', 'L3_R_CBDB_拆行版_坐标v3.csv']]
FIELD_SETS = [('刊刻地', '刊刻地_配准_经度', '刊刻地_配准_纬度', '刊刻地_有坐标'), ('刊刻者籍贯', '刊刻者籍贯_配准_经度', '刊刻者籍贯_配准_纬度', '刊刻者籍贯_有坐标'), ('书坊所在地', '书坊所在地_配准_经度', '书坊所在地_配准_纬度', '书坊所在地_有坐标'), ('刊刻者籍贯_含CBDB', '刊刻者籍贯_含CBDB_配准_经度', '刊刻者籍贯_含CBDB_配准_纬度', '刊刻者籍贯_含CBDB_有坐标')]
LOC_TABLE = os.path.join(DATA_DIR, '全项目_坐标点唯一表.csv')
NAME_LOOKUP = os.path.join(DATA_DIR, '全项目_地名对照表.csv')
DIST_TABLE = os.path.join(DATA_DIR, '全项目_坐标间成本距离.csv')
DONE_LOG = os.path.join(DATA_DIR, '_distance_done_sources.txt')
N_WORKERS = 3
MAX_SOURCES = None
RETRY_WAIT_SECONDS = 5
MAX_ZERO_PROGRESS = 5

def log(*a):
    print(*a, flush=True)

def haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(a))
COORD_DECIMALS = 6

def _coord_merge(left, right, cols, how='left', indicator=False):
    k = ['_klon', '_klat']
    L = left.assign(_klon=left['经度'].round(COORD_DECIMALS), _klat=left['纬度'].round(COORD_DECIMALS))
    R = right.assign(_klon=right['经度'].round(COORD_DECIMALS), _klat=right['纬度'].round(COORD_DECIMALS))
    return L.merge(R[k + cols], on=k, how=how, indicator=indicator).drop(columns=k)

def read_done():
    if not os.path.exists(DONE_LOG):
        return set()
    with open(DONE_LOG, 'r', encoding='utf-8') as f:
        return set((int(x) for x in f.read().split() if x.strip()))

def append_done(indices):
    with open(DONE_LOG, 'a', encoding='utf-8') as f:
        for i in indices:
            f.write(f'{int(i)}\n')

def read_loc_table():
    return pd.read_csv(LOC_TABLE) if os.path.exists(LOC_TABLE) else None

def cost_grid_info():
    with rasterio.open(COST_SURFACE_PATH) as src:
        return (src.transform, src.height, src.width)

def add_rowcol(df, transform, H, W):
    rc = [rowcol(transform, lon, lat) for lon, lat in zip(df['经度'], df['纬度'])]
    df = df.copy()
    df['row'] = [int(r) for r, _ in rc]
    df['col'] = [int(c) for _, c in rc]
    inb = (df['row'] >= 0) & (df['row'] < H) & (df['col'] >= 0) & (df['col'] < W)
    return (df, inb)

def _prevent_sleep():
    if sys.platform == 'win32':
        import ctypes
        ok = ctypes.windll.kernel32.SetThreadExecutionState(2147483648 | 1 | 2)
        log(f'[防睡眠] 已阻止系统睡眠/关屏(返回值{ok}, 非0表示设置成功)')

def _allow_sleep():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(2147483648)

def scan_sources():
    frames = []
    for path in SOURCE_FILES:
        if not os.path.exists(path):
            log(f'  [警告] 文件不存在, 已跳过: {path}')
            continue
        df = pd.read_csv(path, dtype=str, low_memory=False)
        for name_col, lon_col, lat_col, flag_col in FIELD_SETS:
            if name_col not in df.columns:
                continue
            sub = df[[name_col, lon_col, lat_col]].copy()
            if flag_col in df.columns:
                sub = sub[df[flag_col] == 'True']
            st_col = name_col + '_配准_状态'
            if st_col in df.columns:
                sub = sub[df.loc[sub.index, st_col] == '已定']
            sub = sub.dropna()
            sub = sub[(sub[lon_col] != '') & (sub[lat_col] != '')]
            sub.columns = ['地名', '经度', '纬度']
            frames.append(sub)
    all_rows = pd.concat(frames, ignore_index=True)
    all_rows['经度'] = all_rows['经度'].astype(float)
    all_rows['纬度'] = all_rows['纬度'].astype(float)
    name_lookup = all_rows.drop_duplicates(subset=['地名', '经度', '纬度']).reset_index(drop=True)
    locs = all_rows.drop_duplicates(subset=['经度', '纬度'])[['经度', '纬度']].reset_index(drop=True)
    return (name_lookup, locs)

def write_name_lookup(name_lookup, loc_table):
    m = _coord_merge(name_lookup, loc_table, ['坐标序号'])
    m['坐标序号'] = m['坐标序号'].astype('Int64')
    m.to_csv(NAME_LOOKUP, index=False, encoding='utf-8-sig')
    return m
_worker_cost = None

def _init_worker(cost_path):
    global _worker_cost
    pid, t0 = (os.getpid(), time.time())
    log(f'[worker {pid}] 开始读取栅格')
    with rasterio.open(cost_path) as src:
        cost = src.read(1).astype(np.float32)
    _worker_cost = np.where(np.isinf(cost) | (cost < 0), np.float32(1000000.0), cost)
    log(f'[worker {pid}] 读取+预处理完成, 用时 {time.time() - t0:.1f}秒, 形状 {cost.shape}, 约 {cost.nbytes / 1000000000.0:.2f}GB')

def _compute_one_source(args):
    src_idx, src_row, src_col, targets = args
    t0 = time.time()
    try:
        mcp = MCP_Geometric(_worker_cost, fully_connected=True)
        cost_map, _ = mcp.find_costs([(src_row, src_col)])
        rows = [(src_idx, j, float(cost_map[r, c])) for j, r, c in targets]
        return ('ok', src_idx, rows, time.time() - t0)
    except Exception:
        return ('error', src_idx, traceback.format_exc(), time.time() - t0)

def run_once():
    _prevent_sleep()
    try:
        locs = read_loc_table()
        transform, H, W = cost_grid_info()
        locs, _ = add_rowcol(locs, transform, H, W)
        n = len(locs)
        done = read_done()
        tasks = []
        for i in range(n):
            if i in done:
                continue
            targets = [(j, locs.at[j, 'row'], locs.at[j, 'col']) for j in range(i + 1, n)]
            if targets:
                tasks.append((i, locs.at[i, 'row'], locs.at[i, 'col'], targets))
        if MAX_SOURCES is not None:
            tasks = tasks[:MAX_SOURCES]
            log(f'[试跑模式] 只计算 {len(tasks)} 个起点; 全量请把 MAX_SOURCES 改回 None')
        if not tasks:
            log('没有待计算的起点。')
            return
        write_header = not os.path.exists(DIST_TABLE)
        n_total, n_done, t_start = (len(tasks), 0, time.time())
        log(f'开始并行计算: {N_WORKERS} 个进程, 本轮待算 {n_total} 个起点')
        pool_broken = False
        with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init_worker, initargs=(COST_SURFACE_PATH,)) as ex:
            futures = {ex.submit(_compute_one_source, t): t[0] for t in tasks}
            for fut in as_completed(futures):
                try:
                    status, idx, payload, dt = fut.result()
                except Exception as e:
                    if not pool_broken:
                        pool_broken = True
                        log(f'\n  [进程池已损坏] {e}\n  常见原因: 电脑睡眠打断子进程通信, 或内存不足被系统杀掉。\n  已保存 {n_done} 个起点(断点已记录), 看护循环会自动重启续算。')
                        try:
                            ex.shutdown(wait=False, cancel_futures=True)
                        except TypeError:
                            pass
                    continue
                if pool_broken:
                    continue
                if status == 'error':
                    log(f'  [起点{idx}计算出错, 用时{dt:.1f}秒]\n{payload}')
                    continue
                pd.DataFrame([{'坐标序号A': i, '经度A': locs.at[i, '经度'], '纬度A': locs.at[i, '纬度'], '坐标序号B': j, '经度B': locs.at[j, '经度'], '纬度B': locs.at[j, '纬度'], '成本距离_小时': round(d, 3)} for i, j, d in payload]).to_csv(DIST_TABLE, mode='a', index=False, header=write_header, encoding='utf-8-sig')
                write_header = False
                append_done([idx])
                n_done += 1
                avg = (time.time() - t_start) / n_done
                log(f'  完成起点{idx} ({n_done}/{n_total}), 用时{dt:.1f}秒, 平均{avg:.1f}秒/起点, 预计剩余约{avg * (n_total - n_done) / 3600:.1f}小时')
        log(f'本轮用时 {(time.time() - t_start) / 60:.1f} 分钟, 完成 {n_done} 个起点')
    finally:
        _allow_sleep()

def run_with_watchdog():
    attempt, zero_streak = (0, 0)
    while True:
        n_total = len(read_loc_table()) - 1
        done = len(read_done())
        if done >= n_total:
            log(f'\n[看护] 全部 {n_total} 个起点已完成。')
            return True
        attempt += 1
        log(f'\n========== [看护] 第{attempt}次启动计算 (已完成 {done}/{n_total}) ==========\n')
        ret = subprocess.call([sys.executable, os.path.abspath(__file__), '--_once'], cwd=SCRIPT_DIR)
        new_done = len(read_done())
        log(f'========== [看护] 子进程退出, 返回码 {ret}, 本轮新完成 {new_done - done} 个起点 ==========')
        if MAX_SOURCES is not None:
            log('[看护] 试跑模式, 只跑一轮。')
            return False
        if new_done > done:
            zero_streak = 0
        else:
            zero_streak += 1
            if zero_streak >= MAX_ZERO_PROGRESS:
                log(f'[看护] 连续{MAX_ZERO_PROGRESS}次没有任何进度, 不是偶发问题, 停止自动重启, 请看上面的报错。')
                return False
        time.sleep(RETRY_WAIT_SECONDS)

def _strip_orphan_rows(n_committed):
    if not os.path.exists(DIST_TABLE):
        return
    dist = pd.read_csv(DIST_TABLE)
    orphan = (dist['坐标序号A'] >= n_committed) | (dist['坐标序号B'] >= n_committed)
    if orphan.any():
        log(f'  [清理] 发现 {int(orphan.sum())} 条上次没提交完整的残行, 已删除, 下面重算')
        dist[~orphan].to_csv(DIST_TABLE, index=False, encoding='utf-8-sig')

def run_incremental(cur_locs):
    loc_table = read_loc_table()
    transform, H, W = cost_grid_info()
    new_pts = _coord_merge(cur_locs, loc_table, ['坐标序号'], indicator=True)
    new_pts = new_pts[new_pts['_merge'] == 'left_only'][['经度', '纬度']].reset_index(drop=True)
    new_pts, inb = add_rowcol(new_pts, transform, H, W)
    if (~inb).any():
        log(f'  [提示] {int((~inb).sum())} 个新点落在成本面范围外, 不进矩阵')
    new_pts = new_pts[inb].reset_index(drop=True)
    if new_pts.empty:
        log('\n没有新坐标点, 无需补算。')
        return
    _strip_orphan_rows(len(loc_table))
    log(f'\n发现 {len(new_pts)} 个新坐标点, 逐个补算(每算完一个立即提交):')
    log(new_pts[['经度', '纬度']].to_string())
    with rasterio.open(COST_SURFACE_PATH) as src:
        cost = src.read(1).astype(np.float32)
    cost = np.where(np.isinf(cost) | (cost < 0), np.float32(1000000.0), cost)
    for k, p in new_pts.iterrows():
        t0 = time.time()
        committed, _ = add_rowcol(read_loc_table(), transform, H, W)
        new_id = len(committed)
        mcp = MCP_Geometric(cost, fully_connected=True)
        cost_map, _ = mcp.find_costs([(int(p['row']), int(p['col']))])
        pd.DataFrame([{'坐标序号A': int(o['坐标序号']), '经度A': o['经度'], '纬度A': o['纬度'], '坐标序号B': new_id, '经度B': p['经度'], '纬度B': p['纬度'], '成本距离_小时': round(float(cost_map[int(o['row']), int(o['col'])]), 3)} for _, o in committed.iterrows()]).to_csv(DIST_TABLE, mode='a', index=False, header=False, encoding='utf-8-sig')
        pd.concat([committed[['坐标序号', '经度', '纬度']], pd.DataFrame([{'坐标序号': new_id, '经度': p['经度'], '纬度': p['纬度']}])], ignore_index=True).to_csv(LOC_TABLE, index=False, encoding='utf-8-sig')
        append_done([new_id - 1])
        log(f'  已提交新点 序号{new_id} ({k + 1}/{len(new_pts)}), 用时 {time.time() - t0:.1f}秒')

def _backup_for_rebuild():
    stamp = time.strftime('%Y%m%d_%H%M')
    for p in (DIST_TABLE, DONE_LOG, LOC_TABLE, NAME_LOOKUP):
        if os.path.exists(p):
            root, ext = os.path.splitext(p)
            os.replace(p, f'{root}.bak_{stamp}{ext}')
            log(f'  已备份: {os.path.basename(p)} -> {os.path.basename(root)}.bak_{stamp}{ext}')

def _cost_newer_than_matrix():
    ref = DIST_TABLE if os.path.exists(DIST_TABLE) else LOC_TABLE
    return os.path.exists(ref) and os.path.getmtime(COST_SURFACE_PATH) > os.path.getmtime(ref)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--rebuild', action='store_true', help='备份旧矩阵, 从头全量重算(坐标点重新编号)')
    ap.add_argument('--recompute', action='store_true', help='10-16: 成本面改了(海路不走), 坐标点表与编号不动, 只备份并重算全部距离')
    ap.add_argument('--force', action='store_true', help='跳过"成本面比矩阵新"的保护检查')
    ap.add_argument('--_once', action='store_true', help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args._once:
        run_once()
        return
    assert os.path.exists(COST_SURFACE_PATH), f'成本面文件不存在: {COST_SURFACE_PATH}'
    log(f'成本面: {COST_SURFACE_PATH} ({os.path.getsize(COST_SURFACE_PATH) / 1000000000.0:.2f} GB)')
    log(f'扫描 {len(SOURCE_FILES)} 个来源文件...')
    name_lookup, cur_locs = scan_sources()
    log(f'  不重复地名文本 {len(name_lookup)} 个, 不重复坐标点 {len(cur_locs)} 个')
    if args.rebuild:
        log('\n--rebuild: 备份旧矩阵, 从头全量重算')
        _backup_for_rebuild()
    elif args.recompute:
        stamp = time.strftime('%Y%m%d_%H%M')
        for p in (DIST_TABLE, DONE_LOG):
            if os.path.exists(p):
                root, ext = os.path.splitext(p)
                os.replace(p, f'{root}.bak_{stamp}{ext}')
                log(f'  已备份: {os.path.basename(p)} -> {os.path.basename(root)}.bak_{stamp}{ext}')
        log('\n--recompute: 坐标点表与编号不动, 按新成本面重算全部距离')
    elif _cost_newer_than_matrix() and (not args.force):
        log('\n[停止] 成本面文件比现有距离矩阵新, 说明成本面在矩阵开算之后重建过。\n  继续续算/增量会把新旧两张成本面的结果混在同一个矩阵里。\n  -> 成本面确实改了: 用 --rebuild 全量重算\n  -> 确定内容没变(只是文件被复制过): 用 --force 继续')
        return
    transform, H, W = cost_grid_info()
    if read_loc_table() is None:
        locs, inb = add_rowcol(cur_locs, transform, H, W)
        locs = locs[inb].reset_index(drop=True)[['经度', '纬度']]
        locs.insert(0, '坐标序号', range(len(locs)))
        locs.to_csv(LOC_TABLE, index=False, encoding='utf-8-sig')
        log(f'\n新建坐标点表: {len(locs)} 个点, {len(locs) * (len(locs) - 1) // 2} 对')
    write_name_lookup(name_lookup, read_loc_table())
    _prevent_sleep()
    try:
        if len(read_done()) < len(read_loc_table()) - 1:
            if not run_with_watchdog():
                sys.exit(2)
        if MAX_SOURCES is None:
            run_incremental(cur_locs)
            write_name_lookup(name_lookup, read_loc_table())
    finally:
        _allow_sleep()
    log('\n计算结束。请运行 03_check_distances.py 检查结果。')
if __name__ == '__main__':
    main()


# ===== 03_check_distances.py =====
import os
import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window
from rasterio.transform import rowcol
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import importlib
_cd = importlib.import_module('02_compute_distances')
DATA_DIR, COST_SURFACE_PATH, LOC_TABLE, NAME_LOOKUP, DIST_TABLE = (_cd.DATA_DIR, _cd.COST_SURFACE_PATH, _cd.LOC_TABLE, _cd.NAME_LOOKUP, _cd.DIST_TABLE)
log, haversine_km, read_done, scan_sources = (_cd.log, _cd.haversine_km, _cd.read_done, _cd.scan_sources)
DEM_PATH = os.path.join(DATA_DIR, 'ming_srtm_250m_final.tif')
ABNORMAL_CELL_H = 1000.0
SAME_PLACE_KM = 1.0
PHYSICS_TOLERANCE = 0.8
DEM_INVALID_BELOW = -1000
WALK_KMH = 4.0

def _nearest_valid_dem_km(dem_src, row, col, cell_km, radii_km=(1, 2, 5, 10, 20, 30, 50, 80, 120)):
    for rk in radii_km:
        rad = max(1, int(round(rk / cell_km)))
        win = Window(col - rad, row - rad, 2 * rad + 1, 2 * rad + 1)
        if _dem_valid(dem_src.read(1, window=win, masked=True, boundless=True)).any():
            return rk
    return None

def _dem_valid(block):
    vals = np.ma.filled(block.astype(np.float64), np.nan)
    return np.isfinite(vals) & (vals > DEM_INVALID_BELOW)

def preflight(locs):
    log('\n' + '=' * 70)
    log('【预检】坐标点在成本面上落的格子')
    log('=' * 70)
    has_dem = os.path.exists(DEM_PATH)
    cost_src = rasterio.open(COST_SURFACE_PATH)
    dem_src = rasterio.open(DEM_PATH) if has_dem else None
    cell_km = abs(cost_src.transform.e) * 110.574 if cost_src.crs and cost_src.crs.is_geographic else abs(cost_src.transform.e) / 1000.0
    bad, on_sea, slow, outside = ([], [], [], [])
    for lon, lat in zip(locs['经度'], locs['纬度']):
        r, c = rowcol(cost_src.transform, lon, lat)
        if not (0 <= r < cost_src.height and 0 <= c < cost_src.width):
            outside.append((lon, lat))
            continue
        v = float(cost_src.read(1, window=Window(c, r, 1, 1))[0, 0])
        if not np.isfinite(v) or v <= 0 or v >= ABNORMAL_CELL_H:
            bad.append((lon, lat, v, r, c))
            continue
        if v >= 1.0:
            slow.append((lon, lat, v))
        if has_dem:
            dr, dc = rowcol(dem_src.transform, lon, lat)
            px = dem_src.read(1, window=Window(dc, dr, 1, 1), masked=True, boundless=True)
            if not _dem_valid(px).any():
                on_sea.append((lon, lat, v))
    log(f'  检查坐标点 {len(locs)} 个: 成本面范围外 {len(outside)}, 格子成本异常 {len(bad)}, 落在DEM无数据格(海面) {len(on_sea)}, 格子成本>=1小时(湖面/峭壁等) {len(slow)}')
    for lon, lat in outside:
        log(f'    [范围外, 不进矩阵] ({lon},{lat})')
    for lon, lat, v in on_sea:
        log(f'    [提示] ({lon},{lat}) 自身格子没有DEM数据, 按海面船速计, 每格 {v:.4f} 小时 —— 多半是沿海城市坐标略偏到海上, 一般无碍')
    for lon, lat, v in slow:
        log(f'    [提示] ({lon},{lat}) 每格成本 {v:.2f} 小时, 偏高, 可能落在湖面/陡坡上, 建议看一眼')
    for lon, lat, v, r, c in bad:
        msg = f'    [异常] ({lon},{lat}) 每格成本 {v}'
        if has_dem:
            dr, dc = rowcol(dem_src.transform, lon, lat)
            own = _dem_valid(dem_src.read(1, window=Window(dc, dr, 1, 1), masked=True, boundless=True)).any()
            rk = None if own else _nearest_valid_dem_km(dem_src, dr, dc, cell_km)
            msg += ', 但这一格DEM本身有数据 —— 是成本面计算环节出了问题, 查 01_build_cost_surface.py' if own else f', 自身无DEM, 最近有效地形在 {rk}km 内 —— 窄缺口' if rk is not None and rk <= 10 else f', 最近有效地形在 {rk}km 内 —— 较大缺口' if rk is not None else ', 120km内完全没有地形数据 —— 区域性缺口(DEM裁剪范围没覆盖到)'
        log(msg)
    cost_src.close()
    if dem_src:
        dem_src.close()
    if bad:
        log(f'\n  预检不通过: {len(bad)} 个点落在异常格子上, 这些点跟谁算距离都会出错。\n  请先修成本面(01_build_cost_surface.py)或核对这些点的坐标, 不要开算。')
        return False
    log('  预检通过')
    return True

def _max_speed_kmh():
    import importlib
    _m = importlib.import_module('01_build_cost_surface')
    BOAT_SPEED_KMH, SEA_SPEED_KMH, TOBLER_MAX_KMH, DISCOUNT_ROUTE_MAJOR = (_m.BOAT_SPEED_KMH, _m.SEA_SPEED_KMH, _m.TOBLER_MAX_KMH, _m.DISCOUNT_ROUTE_MAJOR)
    return max(BOAT_SPEED_KMH, SEA_SPEED_KMH, TOBLER_MAX_KMH / DISCOUNT_ROUTE_MAJOR)

def verify():
    log('\n' + '=' * 70)
    log('【验证】距离矩阵')
    log('=' * 70)
    if not (os.path.exists(LOC_TABLE) and os.path.exists(DIST_TABLE)):
        log('  还没有距离矩阵, 跳过。')
        return False
    locs = pd.read_csv(LOC_TABLE)
    dist = pd.read_csv(DIST_TABLE)
    names = pd.read_csv(NAME_LOOKUP) if os.path.exists(NAME_LOOKUP) else None
    id2names = names.dropna(subset=['坐标序号']).assign(坐标序号=lambda x: x['坐标序号'].astype(int)).groupby('坐标序号')['地名'].apply(lambda s: '/'.join(sorted(set(s)))) if names is not None else {}
    xy = locs.set_index('坐标序号')[['经度', '纬度']]

    def describe(i):
        i = int(i)
        if i not in xy.index:
            return f'[序号{i}, 坐标点表里没有]'
        return f"序号{i} {id2names.get(i, '(无地名)')} ({xy.at[i, '经度']},{xy.at[i, '纬度']})"
    problems = []
    n = len(locs)
    expect = n * (n - 1) // 2
    log(f'坐标点数: {n}, 距离表行数: {len(dist)} (期望 {expect})')
    if len(dist) != expect:
        problems.append('行数不符')
    done = read_done()
    log(f'断点记录完成起点数: {len(done)} (期望 {n - 1})')
    if len(done) < n - 1:
        problems.append('断点记录未覆盖全部起点')
    a = np.minimum(dist['坐标序号A'].values, dist['坐标序号B'].values)
    b = np.maximum(dist['坐标序号A'].values, dist['坐标序号B'].values)
    pairs = set(zip(a.tolist(), b.tolist()))
    dup = len(dist) - len(pairs)
    self_pairs = int((a == b).sum())
    missing = {(i, j) for i in range(n) for j in range(i + 1, n)} - pairs
    log(f'重复的组合: {dup}, 自己到自己: {self_pairs}, 缺失的组合: {len(missing)} (都应为 0)')
    if missing:
        log(f'  示例缺失: {sorted(missing)[:20]}')
    if dup or self_pairs or missing:
        problems.append('组合重复/缺失')
    d = dist['成本距离_小时'].values
    log(f'\n成本距离(小时): 最小 {d.min():.2f}, 中位 {np.median(d):.2f}, 均值 {d.mean():.2f}, 最大 {d.max():.2f}')
    from sea_rules import UNREACHABLE_H
    high = dist[d >= UNREACHABLE_H]
    log(f'没有陆路可达(≥ {UNREACHABLE_H:g} 小时, 只能经外海或疆域外): {len(high)} 对')
    if len(high):
        cnt = pd.concat([high['坐标序号A'], high['坐标序号B']]).value_counts()
        iso = cnt[cnt >= (n - 1) * 0.5]
        log(f'  涉及 {len(cnt)} 个点; 与一半以上的点都不通的(岛上或坐标落海过远) {len(iso)} 个:')
        for i, c in iso.head(40).items():
            log(f'    与 {c} 个点不通: {describe(i)}')
        if len(iso) > 40:
            log(f'    … 等 {len(iso)} 个')
        if len(iso) > 30:
            problems.append('不通的点偏多(请核对是否有大陆沿海点被孤立)')
    neg = int((d < 0).sum())
    log(f'负距离: {neg} (应为 0)')
    if neg:
        problems.append('负距离')
    zero = dist[d == 0]
    if len(zero):
        km0 = haversine_km(xy.loc[zero['坐标序号A'], '经度'].values, xy.loc[zero['坐标序号A'], '纬度'].values, xy.loc[zero['坐标序号B'], '经度'].values, xy.loc[zero['坐标序号B'], '纬度'].values)
        ok0 = km0 <= SAME_PLACE_KM
        log(f'零距离: {len(zero)} 对, 其中实距<={SAME_PLACE_KM}km 的同地异名 {int(ok0.sum())} 对(符合预期), 实距更远却算成0的 {int((~ok0).sum())} 对(异常)')
        for (_, r), km, ok in zip(zero.iterrows(), km0, ok0):
            tag = '同地异名' if ok else '[异常]'
            log(f"    {tag} {describe(r['坐标序号A'])} <-> {describe(r['坐标序号B'])}  实距 {km * 1000:.0f}米")
        if (~ok0).any():
            problems.append('零距离异常')
    vmax = _max_speed_kmh()
    km = haversine_km(xy.loc[dist['坐标序号A'], '经度'].values, xy.loc[dist['坐标序号A'], '纬度'].values, xy.loc[dist['坐标序号B'], '经度'].values, xy.loc[dist['坐标序号B'], '纬度'].values)
    far = km > 5
    too_fast = far & (d * vmax < PHYSICS_TOLERANCE * km)
    log(f'\n物理合理性: 模型最高速度 {vmax:.1f} km/h; 成本距离短到不可能(比最高速度走直线还快)的组合: {int(too_fast.sum())} (应为 0)')
    if too_fast.any():
        problems.append('快得不可能')
        for i in np.where(too_fast)[0][:10]:
            log(f"    {describe(dist.at[i, '坐标序号A'])} <-> {describe(dist.at[i, '坐标序号B'])}: {d[i]:.1f}小时, 直线 {km[i]:.0f}km")
    ratio = d[far] / (km[far] / WALK_KMH)
    log(f'成本距离 / 步行{WALK_KMH:.0f}km/h走直线耗时: 5%分位 {np.percentile(ratio, 5):.2f}, 中位 {np.median(ratio):.2f}, 95%分位 {np.percentile(ratio, 95):.2f}, 最大 {ratio.max():.2f}  (<1 说明水路省时, 远大于1 说明绕山绕水; 最大值如果几十上百倍要查)')

    def nearest(lon, lat):
        k = haversine_km(lon, lat, xy['经度'].values, xy['纬度'].values)
        return xy.index[k.argmin()] if k.min() <= 5 else None
    ia, ib = (nearest(118.10537, 27.33988), nearest(118.76899, 32.052563))
    if ia is not None and ib is not None and (ia != ib):
        lo, hi = (min(ia, ib), max(ia, ib))
        row = dist[(np.minimum(dist['坐标序号A'], dist['坐标序号B']) == lo) & (np.maximum(dist['坐标序号A'], dist['坐标序号B']) == hi)]
        if len(row):
            h = float(row['成本距离_小时'].iloc[0])
            s = float(haversine_km(118.10537, 27.33988, 118.76899, 32.052563))
            log(f'抽查 建阳→南京: {h:.1f}小时; 直线 {s:.0f}km, 步行走直线约 {s / WALK_KMH:.0f}小时 (要翻武夷山再走水路, 应与直线步行同量级, 不该差十倍)')
    if names is not None:
        na = int(names['坐标序号'].isna().sum())
        log(f"\n地名文本 {len(names)} 个, 查不到坐标序号的 {na} 个{('(坐标落在成本面外, 或还没补算的新点)' if na else '')}")
    log('\n结论: ' + ('全部通过' if not problems else f"【有问题: {'、'.join(problems)}】请看上面详情"))
    return not problems

def main():
    log('扫描19个来源文件...')
    _, cur_locs = scan_sources()
    ok_pre = preflight(cur_locs)
    ref = DIST_TABLE if os.path.exists(DIST_TABLE) else LOC_TABLE
    if os.path.exists(ref) and os.path.getmtime(COST_SURFACE_PATH) > os.path.getmtime(ref):
        log('\n[警告] 成本面文件比距离矩阵新: 矩阵可能是用旧成本面算的, 需要 02_compute_distances.py --recompute')
    ok_ver = verify()
    log('\n' + '=' * 70)
    log(f"总结: 预检{('通过' if ok_pre else '【不通过】')}; 矩阵验证{('通过' if ok_ver else '【未通过或还没有矩阵】')}")
if __name__ == '__main__':
    main()


# ===== 03b_path_split.py =====
import os
import sys
import time
import argparse
import importlib
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from skimage.graph import MCP_Geometric
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_m01 = importlib.import_module('01_build_cost_surface')
DATA_DIR = 'E:\\MINGDATA'
COST_PATH = os.path.join(DATA_DIR, 'cost_surface_final.tif')
TERRAIN_PATH = os.path.join(DATA_DIR, 'cost_terrain_part.tif')
LOC_TABLE = os.path.join(DATA_DIR, '全项目_坐标点唯一表.csv')
DIST_TABLE = os.path.join(DATA_DIR, '全项目_坐标间成本距离.csv')
OUT_TABLE = os.path.join(DATA_DIR, '全项目_地点对_水陆拆分.csv')
DONE_FILE = os.path.join(DATA_DIR, 'temp', '03b_已完成起点.txt')
MAX_HOURS = 170.0
N_WORKERS = 3
TERRAIN_NPY = os.path.join(DATA_DIR, 'temp', 'cost_terrain_part.npy')
BOAT = _m01.BOAT_SPEED_KMH
SEA = _m01.SEA_SPEED_KMH
LAKE_H = _m01.LAKE_COST_PER_CELL_H
MINOR_H = _m01.MINOR_RIVER_PENALTY_H
WILD_H = _m01.BOARDING_TOTAL_H / 2.0
PORT_H = _m01.PORT_BOARDING_TOTAL_H / 2.0
WIND_H = getattr(_m01, 'WIND_WAIT_H', 0.0) / 2.0
COLS_H = ['陆路步行h', '小河渡涉h', '登船h', '内河h', '海路h', '湖面h', '未识别h']
COLS_KM = ['陆路km', '内河km', '海路km', '湖面km']

def log(*a):
    print(*a, flush=True)

def split_extra(ex):
    ex = np.round(np.asarray(ex, dtype=float) * 2) / 2
    boards = [PORT_H, WILD_H, PORT_H + WIND_H, WILD_H + WIND_H] if WIND_H else [PORT_H, WILD_H]
    minor = np.where(np.isin(ex, [MINOR_H] + [MINOR_H + x for x in boards]), MINOR_H, 0.0)
    board = ex - minor
    return (minor, board)

def decompose(path, cost, terrain, cell_km, dx, dy):
    p = np.asarray(path)
    r, c = (p[:, 0], p[:, 1])
    ci = cost[r, c].astype(float)
    ti = terrain[r, c].astype(float)
    km = cell_km[r].astype(float)
    dr, dc = (np.diff(r), np.diff(c))
    L = np.sqrt(dr ** 2 + dc ** 2)
    d_km = np.sqrt((dc * dx[r[:-1]]) ** 2 + (dr * dy) ** 2) / 1000.0
    w = np.zeros(len(r))
    w[:-1] += 0.5 * L
    w[1:] += 0.5 * L
    wk = np.zeros(len(r))
    wk[:-1] += 0.5 * d_km
    wk[1:] += 0.5 * d_km
    walk = ti > 0
    river = ~walk & np.isclose(ci, km / BOAT, rtol=0.001)
    sea = ~walk & ~river & np.isclose(ci, km / SEA, rtol=0.001)
    lake = ~walk & ~river & ~sea & np.isclose(ci, LAKE_H, rtol=0.001)
    other = ~walk & ~river & ~sea & ~lake
    minor, board = split_extra(np.where(walk, ci - ti, 0.0))
    resid = np.where(walk, ci - ti - minor - board, 0.0)
    out = {'陆路步行h': float((w * np.where(walk, ti, 0)).sum()), '小河渡涉h': float((w * minor).sum()), '登船h': float((w * board).sum()), '内河h': float((w * np.where(river, ci, 0)).sum()), '海路h': float((w * np.where(sea, ci, 0)).sum()), '湖面h': float((w * np.where(lake, ci, 0)).sum()), '未识别h': float((w * (np.where(other, ci, 0) + resid)).sum()), '陆路km': float(wk[walk].sum()), '内河km': float(wk[river].sum()), '海路km': float(wk[sea].sum()), '湖面km': float(wk[lake].sum()), '耗时_回溯': float((w * ci).sum())}
    return out
_W = {}

def _init(cost_path, terrain_npy):
    with rasterio.open(cost_path) as f:
        cost = f.read(1).astype(np.float32)
        tr = f.transform
    _W['cost'] = np.where(np.isinf(cost) | (cost < 0), np.float32(1000000.0), cost)
    del cost
    _W['terrain'] = np.load(terrain_npy, mmap_mode='r')
    dx, dy = _m01.row_spacing(tr, _W['cost'].shape[0])
    _W['dx'], _W['dy'] = (dx.astype(float), float(dy))
    _W['cell_km'] = np.sqrt(dx * dy) / 1000.0

def _one_source(args):
    a, src_rc, targets = args
    t0 = time.time()
    mcp = MCP_Geometric(_W['cost'], fully_connected=True)
    cm, _ = mcp.find_costs([src_rc], ends=[t for _, t in targets])
    rows = []
    for b, t in targets:
        d = decompose(mcp.traceback(t), _W['cost'], _W['terrain'], _W['cell_km'], _W['dx'], _W['dy'])
        d.update({'坐标序号A': a, '坐标序号B': b, '耗时_MCP': float(cm[t])})
        rows.append(d)
    return (a, rows, time.time() - t0)

def _prevent_sleep():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(2147483648 | 1 | 2)

def _allow_sleep():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(2147483648)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true', help='只算前 3 个起点')
    ap.add_argument('--fresh', action='store_true', help='10-16: 距离矩阵重算后用; 旧结果与断点改名备份, 全部重算')
    args = ap.parse_args()
    os.makedirs(os.path.dirname(DONE_FILE), exist_ok=True)
    if args.fresh:
        stamp = time.strftime('%Y%m%d_%H%M')
        for p in (OUT_TABLE, DONE_FILE, TERRAIN_NPY):
            if os.path.exists(p):
                root, ext = os.path.splitext(p)
                os.replace(p, f'{root}_旧_{stamp}{ext}')
                log(f'--fresh: {os.path.basename(p)} 改名备份')
    locs = pd.read_csv(LOC_TABLE)
    dist = pd.read_csv(DIST_TABLE)
    dist = dist[dist['成本距离_小时'] <= MAX_HOURS]
    with rasterio.open(COST_PATH) as f:
        tr, Hh, Ww = (f.transform, f.height, f.width)
    rc = {int(s): rowcol(tr, lon, lat) for s, lon, lat in zip(locs['坐标序号'], locs['经度'], locs['纬度'])}
    rc = {s: (int(r), int(c)) for s, (r, c) in rc.items() if 0 <= r < Hh and 0 <= c < Ww}
    done = set()
    if os.path.exists(DONE_FILE):
        done = {int(x) for x in open(DONE_FILE, encoding='utf-8').read().split()}
    tasks = []
    for a, g in dist.groupby('坐标序号A'):
        a = int(a)
        if a in done or a not in rc:
            continue
        tg = [(int(b), rc[int(b)]) for b in g['坐标序号B'] if int(b) in rc]
        if tg:
            tasks.append((a, rc[a], tg))
    if args.test:
        tasks = tasks[:3]
    if tasks and (not os.path.exists(TERRAIN_NPY)):
        log(f'首次运行: 把步行分量栅格存成内存映射文件 {TERRAIN_NPY}(只做一次)...')
        with rasterio.open(TERRAIN_PATH) as f:
            np.save(TERRAIN_NPY, f.read(1).astype(np.float32))
    log(f'耗时 <= {MAX_HOURS}h 的地点对 {len(dist)} 对; 待算起点 {len(tasks)} 个(已完成 {len(done)} 个); 并行 {N_WORKERS} 进程' + (' [试跑: 只算 3 个起点, 结果不写入断点]' if args.test else ''))
    if not tasks:
        log('没有待计算的起点。')
    else:
        _prevent_sleep()
        out_path = OUT_TABLE if not args.test else OUT_TABLE[:-4] + '_试跑.csv'
        header = not os.path.exists(out_path)
        cols = ['坐标序号A', '坐标序号B', '耗时_MCP', '耗时_回溯'] + COLS_H + COLS_KM
        t0, n = (time.time(), 0)
        try:
            with ProcessPoolExecutor(max_workers=N_WORKERS, initializer=_init, initargs=(COST_PATH, TERRAIN_NPY)) as ex:
                futs = [ex.submit(_one_source, t) for t in tasks]
                for f in as_completed(futs):
                    try:
                        a, rows, dt = f.result()
                    except Exception as e:
                        log(f'\n[进程池中断] {e}\n  常见原因: 内存不足被系统杀掉, 或电脑睡眠。已完成 {n} 个起点(已记断点); 把 N_WORKERS 调小后再运行本脚本, 会从断点继续。')
                        ex.shutdown(wait=False, cancel_futures=True)
                        sys.exit(2)
                    pd.DataFrame(rows)[cols].round(4).to_csv(out_path, mode='a', index=False, header=header, encoding='utf-8-sig')
                    header = False
                    if not args.test:
                        with open(DONE_FILE, 'a', encoding='utf-8') as fh:
                            fh.write(f'{a}\n')
                    n += 1
                    avg = (time.time() - t0) / n
                    log(f'  起点 {a}: {len(rows)} 对, {dt:.1f} 秒; 进度 {n}/{len(tasks)}, 预计剩余 {avg * (len(tasks) - n) / 60:.0f} 分钟')
        finally:
            _allow_sleep()
    path = OUT_TABLE if not args.test else OUT_TABLE[:-4] + '_试跑.csv'
    if not os.path.exists(path):
        return
    R = pd.read_csv(path).drop_duplicates(['坐标序号A', '坐标序号B'], keep='last')
    R = R.merge(dist[['坐标序号A', '坐标序号B', '成本距离_小时']].rename(columns={'成本距离_小时': '耗时_矩阵'}), on=['坐标序号A', '坐标序号B'], how='left')
    water = R['内河h'] + R['海路h'] + R['湖面h']
    R['水路耗时占比'] = (water / R['耗时_回溯'].where(R['耗时_回溯'] > 0)).round(4)
    R.to_csv(path, index=False, encoding='utf-8-sig')
    s = R[COLS_H].sum(axis=1)
    log(f'\n自检({len(R)} 对):')
    log(f"  各项之和 vs 回溯总耗时  最大差 {(s - R['耗时_回溯']).abs().max():.4f} h (应≈0)")
    log(f"  回溯总耗时 vs MCP      最大差 {(R['耗时_回溯'] - R['耗时_MCP']).abs().max():.4f} h (应≈0)")
    log(f"  MCP vs 距离矩阵        最大差 {(R['耗时_MCP'] - R['耗时_矩阵']).abs().max():.4f} h (应≈0, 矩阵存 3 位小数)")
    log(f"  有'未识别h'>0.01 的地点对: {int((R['未识别h'] > 0.01).sum())} (应为 0; 不为 0 说明成本面里有本脚本没认出的格子类型)")
    log(f"  完全陆路 {int((water == 0).sum())} 对; 含水路 {int((water > 0).sum())} 对; 含登船 {int((R['登船h'] > 0).sum())} 对; 水路耗时占比中位数(含水路者) {R.loc[water > 0, '水路耗时占比'].median():.2f}")
    log(f'写出: {path}')
if __name__ == '__main__':
    main()


# ===== trip_days.py =====
import os
import pandas as pd
DAY_KM_LAND = 43.0
DAY_KM_WATER = 60.0
TRANSFER_H_PER_DAY = 10.0
FLAT_WALK_KMH = 5.04
H_LAND_DAY = DAY_KM_LAND / FLAT_WALK_KMH
H_EQ_PER_DAY = 8.0
SPLIT_NAME = '全项目_地点对_水陆拆分.csv'

def h_land_day(day_km_land=DAY_KM_LAND):
    return day_km_land / FLAT_WALK_KMH

def days_of(land_h, water_km, transfer_h, day_km_land=DAY_KM_LAND):
    return land_h / h_land_day(day_km_land) + water_km / DAY_KM_WATER + transfer_h / TRANSFER_H_PER_DAY

def fallback_eq(hours, day_km_land=DAY_KM_LAND):
    return hours * H_EQ_PER_DAY / h_land_day(day_km_land)

def load_split_parts(data_dir):
    f = os.path.join(data_dir, SPLIT_NAME)
    if not os.path.exists(f):
        return None
    d = pd.read_csv(f)
    land = d['陆路步行h'] + (d['未识别h'] if '未识别h' in d else 0.0)
    water = d['内河km'] + d['海路km'] + d['湖面km']
    trans = d['登船h'] + d['小河渡涉h']
    return {(min(a, b), max(a, b)): (float(x), float(y), float(z)) for a, b, x, y, z in zip(d['坐标序号A'], d['坐标序号B'], land, water, trans)}

def eq_dict(hours_dict, parts, day_km_land=DAY_KM_LAND):
    eq, n = ({}, 0)
    for k, h in hours_dict.items():
        v = parts.get(k)
        if v is None:
            eq[k] = fallback_eq(h, day_km_land)
        else:
            eq[k] = H_EQ_PER_DAY * days_of(*v, day_km_land=day_km_land)
            n += 1
    return (eq, n)


# ===== lookup_distance.py =====
import os
import sys
import pandas as pd
DATA_DIR = os.environ.get('MINGDATA_DIR', 'E:\\MINGDATA')
LOC_TABLE = os.path.join(DATA_DIR, '全项目_坐标点唯一表.csv')
NAME_LOOKUP = os.path.join(DATA_DIR, '全项目_地名对照表.csv')
DIST_TABLE = os.path.join(DATA_DIR, '全项目_坐标间成本距离.csv')
COORD_PRECISION = 6
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sea_rules import UNREACHABLE_H
except ImportError:
    UNREACHABLE_H = 5000.0
DECAY_BASIS = os.environ.get('MING_DECAY_BASIS', 'days')

class DistanceIndex:

    def __init__(self, loc_table=LOC_TABLE, name_lookup=NAME_LOOKUP, dist_table=DIST_TABLE, basis=None):
        locs = pd.read_csv(loc_table)
        names = pd.read_csv(name_lookup)
        dist = pd.read_csv(dist_table)
        dup = names.groupby('地名')['坐标序号'].nunique()
        bad = dup[dup > 1]
        if len(bad):
            print(f'[提示] {len(bad)} 个地名文本对应了不止一个坐标序号(同名不同地), 已各取第一条, 例如: {bad.index[:5].tolist()}')
        self.name_to_seq = names.dropna(subset=['坐标序号']).drop_duplicates(subset=['地名'], keep='first').set_index('地名')['坐标序号'].astype(int).to_dict()
        self.coord_to_seq = {(round(float(lon), COORD_PRECISION), round(float(lat), COORD_PRECISION)): int(seq) for seq, lon, lat in zip(locs['坐标序号'], locs['经度'], locs['纬度'])}
        far = dist['成本距离_小时'] >= UNREACHABLE_H
        self.n_unreachable = int(far.sum())
        self.dist_dict = {(min(a, b), max(a, b)): d for a, b, d in zip(dist.loc[~far, '坐标序号A'], dist.loc[~far, '坐标序号B'], dist.loc[~far, '成本距离_小时'])}
        self.n_locations = len(locs)
        self.hours_dict = self.dist_dict
        self.basis = basis or DECAY_BASIS
        if self.basis == 'days':
            import trip_days as TD
            parts = TD.load_split_parts(os.path.dirname(os.path.abspath(dist_table)))
            if parts is None:
                raise RuntimeError(f'按行程日衰减需要 03b 的输出 {TD.SPLIT_NAME}(与距离矩阵同一文件夹)。请先运行 03b_path_split.py; 或设环境变量 MING_DECAY_BASIS=hours 用旧算法')
            self.split_parts = parts
            eq, n_hit = TD.eq_dict(self.hours_dict, parts)
            self.dist_dict = eq
            self.n_split = n_hit
            print(f'按行程日衰减(一日陆程 {TD.DAY_KM_LAND:g} km): {n_hit} 对取 03b 路径拆分折算, {len(eq) - n_hit} 对(耗时 > 03b 上限)按陆路折算; 当量小时 = {TD.H_EQ_PER_DAY:g} h × 行程日')
        print(f'索引建好: {len(self.name_to_seq)} 个地名 / {len(self.coord_to_seq)} 个坐标 -> {self.n_locations} 个坐标点, {len(self.dist_dict)} 对距离' + (f'(另有 {self.n_unreachable} 对没有陆路可达, 按查不到处理)' if self.n_unreachable else ''))

    def seq_of(self, name):
        return self.name_to_seq.get(name)

    def seq_of_coord(self, lon, lat):
        return self.coord_to_seq.get((round(float(lon), COORD_PRECISION), round(float(lat), COORD_PRECISION)))

    def get(self, name_a, name_b):
        return self._get_by_seq(self.name_to_seq.get(name_a), self.name_to_seq.get(name_b))

    def get_by_coord(self, lon_a, lat_a, lon_b, lat_b):
        return self._get_by_seq(self.seq_of_coord(lon_a, lat_a), self.seq_of_coord(lon_b, lat_b))

    def get_hours_by_coord(self, lon_a, lat_a, lon_b, lat_b):
        a, b = (self.seq_of_coord(lon_a, lat_a), self.seq_of_coord(lon_b, lat_b))
        if a is None or b is None:
            return None
        if a == b:
            return 0.0
        return self.hours_dict.get((a, b) if a < b else (b, a))

    def _get_by_seq(self, a, b):
        if a is None or b is None:
            return None
        if a == b:
            return 0.0
        key = (a, b) if a < b else (b, a)
        return self.dist_dict.get(key)
if __name__ == '__main__':
    if len(sys.argv) != 3:
        print('用法: python lookup_distance.py "地名A" "地名B"')
        sys.exit(1)
    idx = DistanceIndex()
    a, b = (sys.argv[1], sys.argv[2])
    d = idx.get(a, b)
    if d is None:
        print(f'{a} <-> {b}: 查不到(至少一个地名不在对照表里, 或坐标落在成本面范围外)')
    else:
        print(f'{a} <-> {b}: {d:.3f} 小时')


# ===== 03c_route_paths.py =====
import os
import sys
import time
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from skimage.graph import MCP_Geometric
from shapely.geometry import LineString
from shapely import wkt as shp_wkt
import shapely
import importlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = 'E:\\MINGDATA'
COST_NAME = 'cost_surface_final.tif'
OUT_NAME = '全项目_地点对_路线.csv'
N_WORKERS = 3
SIMPLIFY_DEG = 0.003
TERRAIN_NAME = 'cost_terrain_part.tif'
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sea_rules as SR
SEA_SPEED_KMH = SR.SEA_SPEED_KMH
SEA_SLOW_LAT = -90.0
SEA_SLOW_KMH = SR.SEA_BLOCK_KMH
NO_ROUTE_H = SR.UNREACHABLE_H
SEA_KEEP_BOXES = SR.SEA_KEEP_BOXES
MASK_NAME = '_北段外海放慢_掩膜.npz'
HARBOR_COL = '近岸放开'
RULE_COL = '外海不通'
_W = {}

def log(*a):
    print(*a, flush=True)

def rk(lo, la):
    return (round(float(lo), 6), round(float(la), 6))

def slow_sea_mask(cost_path, terrain_path):
    with rasterio.open(cost_path) as f:
        cost = f.read(1).astype(np.float32)
        tr = f.transform
    nrow, ncol = cost.shape
    lat = tr.f + (np.arange(nrow) + 0.5) * tr.e
    dy = abs(tr.e) * 110574.0
    dx = abs(tr.a) * 111320.0 * np.cos(np.radians(lat))
    cell_km = (np.sqrt(dx * dy) / 1000.0).astype(np.float32)
    sea = np.isclose(cost, (cell_km / np.float32(SEA_SPEED_KMH))[:, None], rtol=1e-05, atol=0)
    del cost
    if os.path.exists(terrain_path):
        with rasterio.open(terrain_path) as f:
            sea &= f.read(1) == 0
    else:
        log(f'  [提示] 没有 {os.path.basename(terrain_path)}, 海面格只按成本值认(一般也够准)')
    sea[lat <= SEA_SLOW_LAT, :] = False
    sea &= ~SR.keep_mask(tr, sea.shape, SR.load_points(DATA_DIR))
    return (sea, cell_km)

def _init(cost_path, mask_path):
    with rasterio.open(cost_path) as f:
        cost = f.read(1).astype(np.float32)
        _W['tr'] = f.transform
    _W['cost'] = np.where(np.isinf(cost) | (cost < 0), np.float32(1000000.0), cost)
    del cost
    if mask_path:
        z = np.load(mask_path)
        m = np.unpackbits(z['m'])[:_W['cost'].size].reshape(_W['cost'].shape).astype(bool)
        rows = np.where(m.any(axis=1))[0]
        for r in rows:
            cols = m[r]
            _W['cost'][r, cols] = z['cell_km'][r] / np.float32(SEA_SLOW_KMH)
        del m

def _one_source(args):
    src_key, src_rc, targets = args
    t0 = time.time()
    mcp = MCP_Geometric(_W['cost'], fully_connected=True)
    cm, _ = mcp.find_costs([src_rc], ends=[rc for _, rc in targets])
    tr = _W['tr']
    rows = []
    for tk, rc in targets:
        path = np.asarray(mcp.traceback(rc))
        xs, ys = rasterio.transform.xy(tr, path[:, 0], path[:, 1], offset='center')
        coords = list(zip(xs, ys))
        coords[0], coords[-1] = (src_key, tk)
        g = LineString(coords) if len(coords) >= 2 else LineString([src_key, tk])
        g = g.simplify(SIMPLIFY_DEG, preserve_topology=False)
        a, b = sorted((src_key, tk))
        rows.append({'经度A': a[0], '纬度A': a[1], '经度B': b[0], '纬度B': b[1], '耗时h': round(float(cm[rc]), 3), '路线格数': len(path), '路线WKT': g.wkt if g.length > 0 and cm[rc] < NO_ROUTE_H else '', RULE_COL: 1, HARBOR_COL: 1})
    return (src_key, rows, time.time() - t0)

def _prevent_sleep():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(2147483648 | 1 | 2)

def _allow_sleep():
    if sys.platform == 'win32':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(2147483648)

def main():
    global DATA_DIR
    ap = argparse.ArgumentParser()
    ap.add_argument('--forks', default='基准,补地只作籍贯')
    ap.add_argument('--versions', default='', help='逗号分隔; 默认 = 该分叉下所有已有边表的版本')
    ap.add_argument('--min-strength', type=float, default=0.0, help='只算"最强边"不低于此值的地点对')
    ap.add_argument('--workers', type=int, default=N_WORKERS)
    ap.add_argument('--data-dir')
    ap.add_argument('--fresh', action='store_true', help='全部重算: 旧路线文件改名备份(…_旧_<时间>.csv), 从头算')
    args = ap.parse_args()
    if args.data_dir:
        DATA_DIR = args.data_dir
    cost_path = os.path.join(DATA_DIR, COST_NAME)
    out_path = os.path.join(DATA_DIR, OUT_NAME)
    if args.fresh and os.path.exists(out_path):
        bak = out_path.replace('.csv', f"_旧_{time.strftime('%Y%m%d_%H%M')}.csv")
        os.replace(out_path, bak)
        log(f'--fresh: 旧路线文件改名为 {os.path.basename(bak)}, 全部重算')
    P = importlib.import_module('09_plot')
    P.DATA_DIR = DATA_DIR
    combos = []
    for fk in [f for f in args.forks.split(',') if f]:
        root = os.path.join(DATA_DIR, '边表', fk)
        vs = [v for v in args.versions.split(',') if v] or (sorted((d for d in os.listdir(root) if os.path.exists(os.path.join(root, d, '边表.csv')))) if os.path.isdir(root) else [])
        combos += [(v, fk) for v in vs]
    combos.sort(key=lambda c: (c != ('L3_F', '基准'), c[1] != '基准', c[0]))
    order, best = ([], {})
    for v, fk in combos:
        P.log = lambda *a, **k: None
        _, L, _ = P.build_layers(v, fk)
        L = L[L['最强'] >= args.min_strength]
        for q, s_ in zip(L['pair'], L['最强']):
            if q not in best:
                order.append(q)
            best[q] = max(best.get(q, 0), s_)
        log(f'  {v} · {fk}: 连线 {len(L)} 条; 累计地点对 {len(order)}')
    pairs = set(order)
    sea, cell_km = slow_sea_mask(cost_path, os.path.join(DATA_DIR, TERRAIN_NAME))
    mask_path = os.path.join(DATA_DIR, MASK_NAME)
    np.savez_compressed(mask_path, m=np.packbits(sea.ravel()), cell_km=cell_km)
    log(f'北段外海放慢: 北纬 {SEA_SLOW_LAT}° 以北海面 {int(sea.sum())} 格按 {SEA_SLOW_KMH} km/h 计(长江口照常)')
    if not sea.any():
        log('  [提示] 没认出北段海面格(成本面的海面写法可能与 01 不同), 本次路线规则与原来一样; 请把这段日志发回核对')
    done = set()
    if os.path.exists(out_path):
        R = pd.read_csv(out_path, encoding='utf-8-sig')
        if RULE_COL not in R.columns:
            R[RULE_COL] = 0
        old = R[R[RULE_COL].fillna(0).astype(int) != 1]
        with rasterio.open(cost_path) as f:
            tr0 = f.transform
        hit = np.zeros(len(R), dtype=bool)
        step = abs(tr0.a) * 0.8
        for i, w in zip(old.index, old['路线WKT']):
            if not isinstance(w, str) or not w:
                continue
            g = shp_wkt.loads(w)
            if g.bounds[3] <= SEA_SLOW_LAT:
                continue
            xy = np.asarray(shapely.segmentize(g, step).coords)
            rr, cc = rowcol(tr0, xy[:, 0], xy[:, 1])
            rr, cc = (np.asarray(rr), np.asarray(cc))
            ok = (rr >= 0) & (rr < sea.shape[0]) & (cc >= 0) & (cc < sea.shape[1])
            hit[R.index.get_loc(i)] = bool(sea[rr[ok], cc[ok]].any())
        if hit.any():
            bak = out_path.replace('.csv', '_改前备份.csv')
            if not os.path.exists(bak):
                R.drop(columns=[RULE_COL]).to_csv(bak, index=False, encoding='utf-8-sig')
            R.loc[~hit].to_csv(out_path, index=False, encoding='utf-8-sig')
            log(f'  旧路线里经过北段外海的 {int(hit.sum())} 对已移出, 按新规则重算(原文件备份: {os.path.basename(bak)})')
            R = R.loc[~hit]
        log(f'  旧路线 {len(old)} 对已检查; 不经过北段外海的保留不动')
        if len(old):
            R = pd.read_csv(out_path, encoding='utf-8-sig')
            R[RULE_COL] = 1
            R.to_csv(out_path, index=False, encoding='utf-8-sig')
        if HARBOR_COL not in R.columns:
            R[HARBOR_COL] = 0
        redo = (R['路线WKT'].fillna('') == '') & (R[HARBOR_COL].fillna(0).astype(int) != 1)
        if redo.any():
            R = R.loc[~redo]
            R.to_csv(out_path, index=False, encoding='utf-8-sig')
            log(f'  原先没有陆路路线的 {int(redo.sum())} 对: 坐标点近岸放开后重算一次')
        dist_f = os.path.join(DATA_DIR, '全项目_坐标间成本距离.csv')
        if os.path.exists(dist_f) and '耗时h' in R.columns and len(R):
            DM = pd.read_csv(dist_f, encoding='utf-8-sig')
            dm = {tuple(sorted((rk(a, b), rk(c, d)))): h for a, b, c, d, h in zip(DM['经度A'], DM['纬度A'], DM['经度B'], DM['纬度B'], DM['成本距离_小时'])}
            newh = np.array([dm.get(tuple(sorted((rk(a, b), rk(c, d)))), np.nan) for a, b, c, d in zip(R['经度A'], R['纬度A'], R['经度B'], R['纬度B'])])
            oldh = pd.to_numeric(R['耗时h'], errors='coerce').to_numpy()
            stale = np.isfinite(newh) & np.isfinite(oldh) & (np.abs(oldh - newh) > np.maximum(0.05, 0.005 * newh))
            if stale.any():
                bak = out_path.replace('.csv', f"_成本面改前_{time.strftime('%Y%m%d_%H%M')}.csv")
                R.to_csv(bak, index=False, encoding='utf-8-sig')
                R = R.loc[~stale]
                R.to_csv(out_path, index=False, encoding='utf-8-sig')
                log(f'  耗时与新距离矩阵不符的路线 {int(stale.sum())} 对(成本面改过): 移出重算(原文件备份: {os.path.basename(bak)})')
            else:
                log('  已有路线的耗时与距离矩阵一致, 不需重算')
        done = {tuple(sorted((rk(a, b), rk(c, d)))) for a, b, c, d in zip(R['经度A'], R['纬度A'], R['经度B'], R['纬度B'])}
    del sea
    rank = {q: k for k, q in enumerate(order)}
    todo = sorted(pairs - done, key=lambda q: rank[q])
    with rasterio.open(cost_path) as f:
        tr, Hh, Ww = (f.transform, f.height, f.width)
    rcs = {}
    for p in {k for q in todo for k in q}:
        r, c = rowcol(tr, p[0], p[1])
        if 0 <= r < Hh and 0 <= c < Ww:
            rcs[p] = (int(r), int(c))
    bad = [q for q in todo if q[0] not in rcs or q[1] not in rcs]
    todo = [q for q in todo if q[0] in rcs and q[1] in rcs]
    cnt = Counter((k for q in todo for k in q))
    groups = {}
    for a, b in todo:
        s, t = (a, b) if cnt[a] >= cnt[b] else (b, a)
        groups.setdefault(s, []).append((t, rcs[t]))
    first = {}
    for k, (a, b) in enumerate(todo):
        s0 = a if cnt[a] >= cnt[b] else b
        first.setdefault(s0, k)
    tasks = sorted(([s, rcs[s], tg] for s, tg in groups.items()), key=lambda x: first[x[0]])
    log(f'地图要画的地点对 {len(pairs)}(最强边 >= {args.min_strength}); 已算 {len(pairs & done)}; 本次 {sum((len(t[2]) for t in tasks))} 对, 起点 {len(tasks)} 个, 并行 {args.workers} 进程' + (f'; 端点在成本面外而跳过 {len(bad)} 对' if bad else ''))
    if not tasks:
        log('没有要算的。')
        return
    _prevent_sleep()
    header = not os.path.exists(out_path)
    t0, n = (time.time(), 0)
    try:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(cost_path, mask_path)) as ex:
            futs = [ex.submit(_one_source, t) for t in tasks]
            for f in as_completed(futs):
                try:
                    s, rows, dt = f.result()
                except Exception as e:
                    log(f'\n[进程池中断] {e}\n  常见原因: 内存不足或电脑睡眠。已完成 {n} 个起点(已写入); 用 --workers 2 再运行, 会从断点继续。')
                    ex.shutdown(wait=False, cancel_futures=True)
                    return
                pd.DataFrame(rows).to_csv(out_path, mode='a', index=False, header=header, encoding='utf-8-sig')
                header = False
                n += 1
                el = time.time() - t0
                log(f'  {n}/{len(tasks)} 个起点完成(本起点 {len(rows)} 对, {dt:.0f} 秒); 已用 {el / 60:.1f} 分钟, 按平均估计还需约 {el / n * (len(tasks) - n) / 60:.0f} 分钟')
    finally:
        _allow_sleep()
    log(f'已写出: {out_path}  → 重新运行 09_plot.py, 连线会改用路线')
if __name__ == '__main__':
    main()
