"""Evaluate and rebuild the patent invalidation challenger counsel ranking."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from parties import arr, source

OUTCOMES = ['全部无效', '部分无效', '维持有效']
TYPE_LABELS = dict(zip(
    ['1', '2', '3', '发明专利', '实用新型', '外观设计'],
    ['发明', '实用新型', '外观设计'] * 2,
))
MODELS = {
    '总体': (),
    '旧版类型': ('old_type',),
    '类型': ('type',),
    '类型＋技术类别': ('type', 'class'),
    '类型＋申请时专利年龄': ('type', 'age'),
    '类型＋技术类别＋申请时专利年龄': ('type', 'class', 'age'),
}
WINDOWS = [('2026-06-01', '2026-08-01'), ('2026-08-01', '2026-10-01'),
           ('2026-10-01', '2027-01-01')]
WEIGHTS = (5, 3, 1)
SHRINK = 20


def prepare(path):
    raw, d, checks = source(path)
    ext = pd.DataFrame(d.extension.map(json.loads).tolist(), index=d.index)
    d['pat'] = d['专利簇']
    d['date'] = d.verdict_date_dt
    d['old_type'] = d['专利类型']
    ext_type = ext.patent_type.map(TYPE_LABELS)
    recognized = d.old_type.ne('未识别')
    if (recognized & ext_type.notna() & d.old_type.ne(ext_type)).any():
        raise ValueError('申请号与扩展字段的专利类型冲突')
    d['type'] = d.old_type.where(recognized, ext_type.fillna('未识别'))
    code = ext.patent_class.str.strip().str.upper()
    cls = code.str.extract(r'^([A-HY]\d{2}[A-Z])', expand=False)
    design = code.str.extract(r'^(\d{2})(?:[-. ]?\d{2})(?:\b|$)', expand=False)
    d['class'] = cls.where(d.type.ne('外观设计'), design).fillna('未识别')
    age = (d.filing_date_dt - pd.to_datetime(ext.patent_apply_date, errors='coerce')).dt.days
    d['age'] = pd.cut(age, [-1, 730, 1826, 3652, np.inf],
                      labels=['≤2年', '2–5年', '5–10年', '>10年']).astype('string').fillna('未识别')
    d['firm'] = d.plaintiff_lawfirm.map(arr)
    if d.firm.map(len).gt(1).any() or d['请求人'].map(len).ne(1).any():
        raise ValueError('本附件的客户及代理统计要求每案一名请求人且至多一家代理机构')
    d['firm'] = d.firm.str[0].fillna('')
    d['client'] = d['请求人'].str[0]
    d['number'] = ext.decision_number.astype(str).str.strip()
    number_key = d.number.where(d.number.str.fullmatch(r'\d+'), '案号:' + d.case_number)
    d['unit'] = d.pat + '|' + number_key + '|' + d.verdict_date + '|' + d.result_sum
    d['unit_size'] = d.groupby('unit').unit.transform('size')
    d['y'] = pd.Categorical(d.result_sum, categories=OUTCOMES).codes
    assert d.y.ge(0).all() and d.pat.ne('').all()
    return raw, d, checks


def probabilities(train, test, name):
    fields = MODELS[name]
    weights = 1 / train.unit_size.to_numpy() if 'old_type' not in fields else np.ones(len(train))
    values = np.eye(3)[train.y] * weights[:, None]
    base = (values.sum(axis=0) + .5) / (weights.sum() + 1.5)
    pred = np.broadcast_to(base, (len(test), 3)).copy()
    counts = pd.DataFrame(values, index=train.index)
    for level, alpha in enumerate([10, 30, 50][:len(fields)], 1):
        keys = list(fields[:level])
        totals = counts.groupby([train[k] for k in keys]).sum()
        lookup = test[keys[0]] if level == 1 else pd.MultiIndex.from_frame(test[keys])
        n = totals.reindex(lookup, fill_value=0).to_numpy()
        pred = (n + alpha * pred) / (n.sum(axis=1, keepdims=True) + alpha)
    assert np.allclose(pred.sum(axis=1), 1)
    return pred


def losses(y, pred):
    return np.column_stack([-np.log(pred[np.arange(len(y)), y]),
                            ((pred - np.eye(3)[y]) ** 2).sum(axis=1)])


def gain_interval(test, gain):
    cluster = pd.DataFrame({'pat': test.pat, 'value': gain * test.w, 'w': test.w})
    cluster = cluster.groupby('pat')[['value', 'w']].sum()
    x, w = cluster.to_numpy().T
    rng = np.random.default_rng(20261228)
    draws = rng.integers(len(x), size=(1500, len(x)))
    return np.quantile(x[draws].sum(axis=1) / w[draws].sum(axis=1), [.025, .975])


def validate(d):
    samples = []
    for start, end in WINDOWS:
        later = d[d.date.ge(start) & d.date.lt(end)]
        earlier = d[d.date.lt(start)]
        train = earlier[~earlier.pat.isin(later.pat)]
        test = later[later.firm.ne('')].copy()
        test['w'] = 1 / test.groupby('unit').unit.transform('size')
        assert set(train.pat).isdisjoint(test.pat)
        scores = {name: losses(test.y.to_numpy(), probabilities(train, test, name)) for name in MODELS}
        samples.append((start, end, len(train), len(earlier)-len(train), test, scores))

    development = samples[:-1]
    test_dev = pd.concat([s[4] for s in development])
    score_dev = {name: np.concatenate([s[5][name] for s in development]) for name in MODELS}
    avg = {name: np.average(value, axis=0, weights=test_dev.w) for name, value in score_dev.items()}
    eligible = [name for name in list(MODELS)[3:] if (avg[name] < avg['类型']).all()]
    locked = min(eligible, key=lambda n: avg[n][0], default='类型')
    _, _, _, _, final, score_final = samples[-1]
    base = '类型'
    ci = gain_interval(final, score_final[base][:, 0] - score_final[locked][:, 0])
    improvement = np.average(score_final[base] - score_final[locked], axis=0, weights=final.w)
    selected = locked if ci[0] > 0 and (improvement > 0).all() else base
    rows = []
    for start, end, n, dropped, test, scores in [
        *samples, ('开发汇总', '2026-10-01', None, None, test_dev, score_dev)
    ]:
        for name, score in scores.items():
            log, brier = np.average(score, axis=0, weights=test.w)
            g = np.average(scores[base] - score, axis=0, weights=test.w)
            interval = ci if start == WINDOWS[-1][0] and name == locked else [None, None]
            rows.append([start, end, n, dropped, len(test), test.unit.nunique(),
                         name, log, brier, *g, *interval])
    return selected, locked, ci, rows


def score_rank(table, quality, volume, diversity, weights=WEIGHTS):
    fields = [quality, volume, diversity]
    ranks = table[fields].rank(method='average')
    p = (ranks - 1) / (len(table) - 1) if len(table) > 1 else ranks * 0 + .5
    scores = (100 * (p @ np.array(weights)) / sum(weights)).round(10)
    return scores, scores.rank(method='min', ascending=False).astype(int)


def quality(g, partial=.5, strength=SHRINK, equal_patent=True):
    x = g.o0 - g.p0 + partial * (g.o1 - g.p1)
    if equal_patent:
        x = x.groupby(g.pat).mean()
    return x.sum() / (len(x) + strength)


def calculate(d, selected):
    rows, audits = [], []
    known = d[d.firm.ne('')]
    for firm, z in known.groupby('firm'):
        other = d[~d.pat.isin(z.pat)]
        pred = probabilities(other, z, selected)
        old_pred = probabilities(other, z, '旧版类型')
        g = z.assign(p0=pred[:, 0], p1=pred[:, 1], p2=pred[:, 2],
                     o0=z.y.eq(0).astype(int), o1=z.y.eq(1).astype(int),
                     w=1/z.groupby('unit').unit.transform('size'))
        units = g.groupby(['pat', 'unit'], as_index=False)[['p0', 'p1', 'p2', 'o0', 'o1']].mean()
        p = units.groupby('pat')[['p0', 'p1', 'o0', 'o1']].mean()
        clients = g.groupby('client').w.sum().sort_index()
        sh = clients / clients.sum()
        old_sh = z.client.value_counts(normalize=True)
        old_q = (g.o0 + .5*g.o1 - old_pred[:, 0] - .5*old_pred[:, 1]).sum() / (len(g)+20)
        omit = g[g.client.ne(sh.idxmax())].groupby(['pat', 'unit'], as_index=False)[
            ['p0', 'p1', 'o0', 'o1']].mean()
        actual = p.o0.mean() + .5*p.o1.mean()
        expected = p.p0.mean() + .5*p.p1.mean()
        row = [firm, len(g), len(units), len(p), len(clients), sh.max(), 1-(sh**2).sum(),
               actual, expected, actual-expected, quality(units), quality(units, 0), quality(units, 1),
               quality(units, strength=10), quality(units, strength=40), quality(units, equal_patent=False),
               quality(omit) if len(omit) else np.nan, old_q, 1-(old_sh**2).sum(), old_sh.max(),
               *units[['o0', 'o1']].sum(), len(units)-units.o0.sum()-units.o1.sum()]
        rows.append(row)
        audits.append(g[['Excel行','case_number','verdict_date','number','pat','type','class','age',
                         'firm','result_sum','unit','w','p0','p1','p2']])
    cols = ['代理机构','案号数','决定单元数','争议专利数','客户数','最大客户占比','客户分散度',
            '实际结果分','预期结果分','调整差','收缩调整差','部分计0调整差','部分计1调整差',
            '收缩10调整差','收缩40调整差','决定等权调整差','去最大客户调整差','旧算法调整差',
            '旧客户分散度','旧最大客户占比','全部无效数','部分无效数','维持有效数']
    all_firms = pd.DataFrame(rows, columns=cols).set_index('代理机构')
    f = all_firms
    qualified = f.决定单元数.ge(30) & f.争议专利数.ge(20) & f.客户数.ge(5) & f.最大客户占比.lt(.8)
    old_qualified = f.案号数.ge(30) & f.客户数.ge(5) & f.旧最大客户占比.lt(.8)
    f['状态'] = np.select([qualified, f.决定单元数.ge(30), f.决定单元数.ge(20)],
                        ['入主榜','未达专利或客户门槛','观察'], default='决定单元不足20')
    old = f[old_qualified].copy()
    old['旧版名次'] = score_rank(old, '旧算法调整差','案号数','旧客户分散度')[1]
    r = f[qualified].copy()
    r['综合分'], r['名次'] = score_rank(r,'收缩调整差','决定单元数','客户分散度')
    r['梯队'] = np.select([r.名次.le(max(1, round(len(r)*i))) for i in (.1,.3,.6)],
                        ['T1','T2','T3'],default='T4')
    r['旧版名次'] = old['旧版名次'].reindex(r.index)
    r['同名单旧算法名次'] = score_rank(r,'旧算法调整差','案号数','旧客户分散度')[1]
    for label in ['部分计0','部分计1','收缩10','收缩40','决定等权','去最大客户']:
        r[label+'名次'] = score_rank(r,label+'调整差','决定单元数','客户分散度')[1]
    r['质量优先名次'] = score_rank(r,'收缩调整差','决定单元数','客户分散度',(6,2,1))[1]
    f['主榜名次'] = r.名次.reindex(f.index)
    f['旧版名次'] = old['旧版名次'].reindex(f.index)
    assert f.案号数.sum() == len(known)
    assert f.决定单元数.sum() == known[['firm', 'unit']].drop_duplicates().shape[0]
    assert np.allclose(f[['全部无效数','部分无效数','维持有效数']].sum(axis=1),f.决定单元数)
    return r.sort_values(['名次','代理机构']), f.sort_values(['决定单元数','代理机构'], ascending=[False,True]), pd.concat(audits)


def tables(path):
    raw, d, checks = prepare(path)
    selected, locked, ci, rows = validate(d)
    r, f, audit = calculate(d, selected)
    known = d[d.firm.ne('')]
    volumes = d.groupby('number').agg(专利数=('pat','nunique'),日期数=('date','nunique'),
                                  结果数=('y','nunique'),案号数=('case_number','size'))
    conflicts = volumes[(volumes[['专利数','日期数','结果数']] > 1).any(axis=1)]
    revised_out = f[f.旧版名次.notna() & f.主榜名次.isna()]
    rank_variants = ['部分计0名次','部分计1名次','收缩10名次','收缩40名次',
                     '决定等权名次','去最大客户名次','质量优先名次']
    r['敏感性最好名次'] = r[['名次', *rank_variants]].min(axis=1)
    r['敏感性最差名次'] = r[['名次', *rank_variants]].max(axis=1)
    top = set(r.index[r.名次.le(10)])
    sensitivity = pd.DataFrame([
        [col, r[col].rank().corr(r.名次.rank()),
         int(r[col].le(10).sum()), len(top & set(r.index[r[col].le(10)])),
         (r[col]-r.名次).abs().max()]
        for col in ['同名单旧算法名次', *rank_variants]],
        columns=['比较口径','Spearman','前十机构数','与主榜前十重合','最大名次变化'])
    validation = pd.DataFrame(rows, columns=[
        '测试期起始','测试期上界不含','训练案号数','剔除跨期同专利案号数','测试已知代理案号数',
        '测试已知代理决定单元数','基线','Log loss','Brier','Log loss改善','Brier改善','改善区间下界','改善区间上界'])
    summary = pd.DataFrame([
        ['原始记录', len(raw)], ['重复案号删除记录', len(raw)-len(d)], ['去重后案号',len(d)],
        ['首个决定日',d.verdict_date.min()], ['末个决定日',d.verdict_date.max()],
        ['不同争议专利',d.pat.nunique()], ['涉及重复专利的案号',int(d.pat.duplicated(False).sum())],
        ['原始决定编号去重',d.number.nunique()], ['日期或结果等字段冲突的决定编号',len(conflicts)],
        ['全表决定单元',d.unit.nunique()], ['有请求人代理记录的案号',len(known)],
        ['有请求人代理记录的案号占比',len(known)/len(d)], ['请求人代理机构数',len(f)],
        ['旧版主榜机构数',int(f.旧版名次.notna().sum())], ['本版主榜机构数',len(r)],
        ['旧榜入围而本版未入围', '、'.join(revised_out.index)],
        ['旧号由扩展字段补齐专利类型',int(d.old_type.ne(d.type).sum())],
        ['技术类别缺失',int(d['class'].eq('未识别').sum())], ['专利年龄缺失',int(d.age.eq('未识别').sum())],
        ['庭期异常案号',int(d['日期异常'].ne('').sum())],
    ], columns=['项目','核对结果'])

    coverage = []
    for label, groups in [('决定月',d.verdict_date.str[:7]),('专利类型',d.type),('结果',d.result_sum)]:
        for key, g in d.groupby(groups):
            k = g[g.firm.ne('')]
            n = g.y.value_counts().reindex(range(3), fill_value=0)
            coverage.append([label,key,len(g),g.unit.nunique(),len(k),len(k)/len(g),*n])
    coverage = pd.DataFrame(coverage,columns=['维度','分组','案号数','决定单元数','有代理案号数','有代理占比',
                                              '全部无效案号数','部分无效案号数','维持有效案号数'])
    exception = d[d.number.isin(conflicts.index) | d['日期异常'].ne('') | d.old_type.ne(d.type)].copy()
    exception['核对项'] = [
        '、'.join(s for match, s in [(number in conflicts.index,'决定编号存在冲突'),
                         (bool(date),'庭期异常'), (typ!=old,'扩展字段补齐类型')] if match)
        for number,date,typ,old in zip(exception.number,exception['日期异常'],exception.type,exception.old_type)]
    exception = exception[['Excel行','case_number','number','pat','verdict_date','courting_date','result_sum',
                           'old_type','type','核对项']]
    duplicates = pd.DataFrame(checks, columns=['案号','Excel行','id','ods_id','rawdata_id','结果',
                                  '专利原字段','请求日','庭期','决定日','非空字段数','处理','业务字段差异','全部差异'])
    notes = [
        ['样本来源',path.name + '，工作表「专利无效」。决定日范围见「数据核对」，末月为部分月份，覆盖率仅就附件计算。'],
        ['源文件校验',hashlib.sha256(path.read_bytes()).hexdigest()],
        ['排名对象','请求人代理机构。源表只提供请求人代理字段。机构名称统一全半角及空白，保留各机构原有名称，不推断分所或集团关系。'],
        ['去重与决定单元','先按案号去重。争议专利、决定编号、决定日和三类结果均一致时视为同一决定单元；发生冲突的编号分开计数并列入核对。'],
        ['案量与客户','每家机构对同一决定单元计1，跨机构共用同一决定单元可分别计1。客户按本机构同单元下的案号份额分摊，分散度为1−HHI。'],
        ['表现指标','请求方全部无效、部分无效、维持有效分别计1、0.5、0。先同机构同决定单元平均，再同专利平均后各专利等权。调整差为实际分减预期分。'],
        ['基准与收缩',f'正式规格为「{selected}」。对每家机构，剔除其代理涉及的全部专利后，以其余附件记录估计三类概率。每个决定单元等权，类型频率用10个等价观测向总体平滑。收缩乘数为专利数÷（专利数＋20）。'],
        ['字段与候选','专利类型优先用申请号校验，旧号用扩展字段补齐。技术类别取IPC首子类或外观设计分类前两位。年龄按无效请求日距专利申请日分档。候选细层使用30或50个等价观测向上一层平滑。'],
        ['时间验证',f'6–7月、8–9月滚动开发。10月1日起最终留出，排除训练侧与测试期重合的专利，测试仅用已知代理记录并按决定单元等权。开发期双指标改善者按Log loss选择「{locked}」。最终期要求两指标改善且专利簇重采样95% Log loss改善区间下界大于0。实测区间为[{ci[0]:.5f}, {ci[1]:.5f}]。'],
        ['综合评分','主榜内将收缩调整差、决定单元数、客户分散度转换为0到1的平均秩百分位，按5∶3∶1加权并乘100。综合分同分并列。权重沿用旧榜发布口径。'],
        ['主榜门槛','至少30个决定单元、20项争议专利、5名客户，且最大客户占比低于80%。梯队沿用前10%、30%、60%分界，四舍五入且同分同档。'],
        ['旧版对照','旧版名次在旧版入围集合中复算，口径为案号等权。敏感性表另在本版入围集合使用相同旧算法，便于观察算法变化。'],
        ['敏感性','切换部分无效权重、收缩力度、决定单元等权、移除最大客户后的表现分和质量权重。每项沿用本版主榜名单，移除最大客户时仅重算表现分。最好和最差名次为这些口径的范围。'],
        ['解释范围','基线验证衡量结果分布的预测误差。综合排名描述附件内代理表现、案量和客户结构。决定正文、权利要求、无效理由与证据质量未纳入估计。'],
    ]
    main = ['名次','代理机构','梯队','综合分','决定单元数','争议专利数','客户数','收缩调整差',
            '敏感性最好名次','敏感性最差名次','旧版名次','案号数','全部无效数','部分无效数','维持有效数',
            '实际结果分','预期结果分','调整差','最大客户占比','客户分散度']
    return {
        '请求人代理主榜': r.reset_index()[main],
        '敏感性明细': r.reset_index()[['代理机构','名次','同名单旧算法名次',*rank_variants]],
        '敏感性汇总': sensitivity,
        '时间留出验证': validation,
        '全机构汇总': f.reset_index()[['代理机构','状态','主榜名次','旧版名次','案号数','决定单元数',
                        '争议专利数','客户数','最大客户占比','客户分散度','实际结果分','预期结果分',
                        '调整差','收缩调整差','全部无效数','部分无效数','维持有效数']],
        '数据核对': summary,
        '附件覆盖': coverage,
        '处理口径': pd.DataFrame(notes,columns=['项目','说明']),
        '异常核对': exception.rename(columns={'case_number':'案号','number':'决定编号','pat':'专利号',
                               'verdict_date':'决定日','courting_date':'庭期','result_sum':'结果',
                               'old_type':'原分类','type':'采用分类'}),
        '案号去重': duplicates,
        '逐案复核': audit.sort_values('Excel行').drop(columns='unit').rename(columns={
            'case_number':'案号','verdict_date':'决定日','number':'决定编号','pat':'专利号','type':'专利类型',
            'class':'技术类别','age':'专利年龄','firm':'代理机构','result_sum':'结果','w':'机构内决定单元权重',
            'p0':'预期全部无效率','p1':'预期部分无效率','p2':'预期维持有效率'}),
    }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True)
    parser.add_argument('--json', type=Path, required=True)
    args = parser.parse_args()
    data = tables(args.input)
    payload = {name: {'columns': list(table.columns), 'rows': json.loads(
        table.to_json(orient='values', force_ascii=False, double_precision=12)
    )} for name, table in data.items()}
    args.json.write_text(json.dumps(payload, ensure_ascii=False), encoding='utf-8')
    print(data['数据核对'].to_string(index=False))
    print(data['敏感性汇总'].to_string(index=False))
    print(data['请求人代理主榜'].iloc[:10,:11].to_string(index=False))


if __name__ == '__main__':
    main()
