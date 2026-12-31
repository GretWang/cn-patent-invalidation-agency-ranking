"""Recalculate a patent agency ranking with verified name changes and a refreshed snapshot."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from research_agencies import calculate, losses, prepare, probabilities

MODEL = '类型'
SCENARIOS = ['历史原名', '历史合名', '增量原名', '增量合名']


def compare_sources(old, latest):
    left, right = [frame.set_index('case_number') for frame in (old, latest)]
    removed = left.index.difference(right.index)
    if len(removed):
        raise ValueError(f'存在历史案号下架或数据窗口变化：{list(removed)[:10]}')
    fields = ['pat', 'date', 'y', 'unit', 'firm', 'client', 'type', 'class', 'age', 'created_at']
    same = left[fields].eq(right.loc[left.index, fields])
    if not same.all().all():
        raise ValueError(f'既有案号存在排名相关字段变更：{same.columns[~same.all()].tolist()}')
    added = right.loc[right.index.difference(left.index)].reset_index()
    assert len(latest) == len(old) + len(added)
    return added


def summary_counts(key, d, firms, ranks):
    known = d[d.firm.ne('')]
    return [key, len(d), d.unit.nunique(), d.pat.nunique(), len(known), len(firms), len(ranks)]


def update_tables(old_path, fresh_path, aliases_path):
    old_raw, old, _ = prepare(old_path)
    fresh_raw, fresh, _ = prepare(fresh_path)
    added = compare_sources(old, fresh)
    aliases = pd.read_csv(aliases_path, dtype=str, keep_default_na=False)
    approved = aliases[aliases.核对结论.eq('合并')]
    if not approved.原名称.is_unique:
        raise ValueError('同一别名重复映射')
    mapping = dict(zip(approved.原名称, approved.采用名称))
    if set(mapping) & set(mapping.values()):
        raise ValueError('别名映射须一步到达采用名')
    registered_names = set(fresh.firm)
    if not (set(mapping) | set(mapping.values())) <= registered_names:
        raise ValueError('已核实的别名对缺少源数据名称')

    def merged(frame):
        return frame.assign(firm=frame.firm.replace(mapping))

    histories = [old, merged(old), fresh, merged(fresh)]
    scenarios = {}
    for key, frame in zip(SCENARIOS, histories):
        ranks, firms, audit = calculate(frame, MODEL)
        scenarios[key] = (ranks, firms, audit)
        print(f'{key} {len(firms)} 家机构，{len(ranks)} 家主榜', flush=True)
    confirmed = scenarios[SCENARIOS[-1]][0]
    waterfall = pd.concat([
        result[1][['主榜名次','决定单元数','案号数','收缩调整差']].add_prefix(key)
        for key, result in scenarios.items()
    ], axis=1)
    for key, result in scenarios.items():
        waterfall[key+'综合分'] = result[0].综合分
    waterfall['合名升降'] = waterfall.历史原名主榜名次 - waterfall.历史合名主榜名次
    waterfall['增量升降'] = waterfall.历史合名主榜名次 - waterfall.增量合名主榜名次
    waterfall['较上版升降'] = waterfall.历史原名主榜名次 - waterfall.增量合名主榜名次
    waterfall['案量变化'] = waterfall.增量合名决定单元数 - waterfall.历史合名决定单元数
    waterfall['增量综合分变化'] = waterfall.增量合名综合分 - waterfall.历史合名综合分
    waterfall['榜单变化'] = np.select([
        waterfall.历史合名主榜名次.isna() & waterfall.增量合名主榜名次.notna(),
        waterfall.历史合名主榜名次.notna() & waterfall.增量合名主榜名次.isna(),
        waterfall.增量升降.gt(0), waterfall.增量升降.lt(0),
        waterfall.增量升降.eq(0)], ['新入榜','退出主榜','上升','下降','名次不变'], default='未入主榜')
    waterfall = waterfall.sort_values(['增量合名主榜名次','历史合名主榜名次','代理机构'], na_position='last')
    main = confirmed.join(waterfall[[
        '历史原名主榜名次','历史合名主榜名次','增量原名主榜名次','合名升降','增量升降','较上版升降','案量变化','榜单变化'
    ]])
    changes = waterfall[waterfall[[key+'主榜名次' for key in SCENARIOS]].notna().any(axis=1)]
    changes = changes[['榜单变化', *[key+'主榜名次' for key in SCENARIOS],
                       '合名升降','增量升降','较上版升降',*[key+'决定单元数' for key in SCENARIOS],
                       '案量变化',*[key+'综合分' for key in SCENARIOS],'增量综合分变化']]

    for key, d in [('历史',old), ('当前',fresh)]:
        counts = d.firm.value_counts()
        aliases[key+'原名案号数'] = aliases.原名称.map(counts).fillna(0).astype(int)
        aliases[key+'采用名案号数'] = aliases.采用名称.map(counts).fillna(0).astype(int)
    aliases['合名后决定单元数'] = aliases.采用名称.map(
        scenarios['增量合名'][1].决定单元数).where(aliases.核对结论.eq('合并'))
    aliases['合名后榜单状态'] = aliases.采用名称.map(
        scenarios['增量合名'][1].状态).where(aliases.核对结论.eq('合并'))

    increment = merged(added)
    increment['原机构名称'] = added.firm
    increment['有代理'] = increment.firm.ne('')
    assert len(increment) == len(set(increment.case_number))
    coverage = increment.groupby('verdict_date').agg(
        新增案号数=('case_number','size'), 决定单元数=('unit','nunique'), 有代理案号数=('有代理','sum')
    ).rename_axis('决定日').reset_index()
    by_firm = (increment[increment.有代理].groupby('firm')
               .agg(新增案号数=('case_number','size'),新增决定单元数=('unit','nunique'))
               .rename_axis('代理机构').sort_values(['新增案号数','代理机构'],ascending=[False,True]))
    by_firm = by_firm.join(scenarios['增量合名'][1][['决定单元数','主榜名次','状态']])
    inc_test = increment[increment.有代理].copy()
    train = old[~old.pat.isin(increment.pat)]
    weight = 1/inc_test.groupby('unit').unit.transform('size')
    check = []
    for name in ['总体','类型','类型＋技术类别','类型＋申请时专利年龄','类型＋技术类别＋申请时专利年龄']:
        p = probabilities(train, inc_test, name)
        log, brier = np.average(losses(inc_test.y.to_numpy(), p), axis=0, weights=weight)
        check.append([name,len(train),len(old)-len(train),len(inc_test),inc_test.unit.nunique(),log,brier])
    checks = pd.DataFrame(check, columns=['规格','训练案号数','剔除跨期同专利案号数','测试已知代理案号数',
                                          '测试已知代理决定单元数','Log loss','Brier'])
    stats = pd.DataFrame([summary_counts(key,d,scenarios[key][1],scenarios[key][0])
                          for key,d in zip(SCENARIOS,histories)], columns=[
        '口径','案号数','全表决定单元数','争议专利数','有代理案号数','机构数','主榜机构数'])
    notes = pd.DataFrame([
        ['历史来源',old_path.name + f'，原始 {len(old_raw):,} 行。'],
        ['当前来源',fresh_path.name + f'，原始 {len(fresh_raw):,} 行。源库快照按决定日与有效状态筛选。'],
        ['历史文件 SHA-256',hashlib.sha256(old_path.read_bytes()).hexdigest()],
        ['当前文件 SHA-256',hashlib.sha256(fresh_path.read_bytes()).hexdigest()],
        ['增量核实',f'新增 {len(added)} 个案号，其中 {int(increment.有代理.sum())} 个记录请求人代理。决定日 {added.verdict_date.min()} 至 {added.verdict_date.max()}。历史案号全数保留，排名相关字段一致。'],
        ['入库及决定时间',f'新增记录入库时间 {added.created_at.min()} 至 {added.created_at.max()}。决定日和入库时间分别核对。'],
        ['名称核实','全半角及空白沿用基础规范。实体名称仅应用工商曾用名、相同登记代码或同等证据支持的映射。疑似关联、独立登记主体、分所保留为各自机构。'],
        ['四组复算','历史原名是上一版算法和数据。历史合名只应用名称映射。增量原名只加入新案。增量合名应用名称映射并加入新案，为本次主榜。'],
        ['名次变化','升降为旧名次减新名次，正数表示上升。任一口径未上榜时留空。每一口径在其入围集合内排名，升降含同榜机构变动。'],
        ['合并顺序','先在逐案记录应用名称映射，再重算机构内决定单元、客户份额、争议专利及类型预期。'],
        ['决定及表现','同专利、决定编号、决定日和结果一致归为同一决定单元。表现按机构内专利等权，全部无效、部分无效、维持有效分别计1、0.5、0。'],
        ['基准与评分','正式基准固定为上一版的专利类型。本次按对应快照重估三类概率，排除被评分机构涉及的专利。调整差乘以专利数÷（专利数＋20）。按表现、决定单元量和客户分散度的百分位以5∶3∶1加权。'],
        ['主榜门槛','至少30个决定单元、20项争议专利、5名客户，最大客户占比低于80%。梯队沿用前10%、30%、60%分界，四舍五入且同分同档。'],
        ['增量验证','用历史快照拟合，剔除在增量中出现的专利。仅对增量中有代理记录的案号评分并按决定单元等权。核对提供模型观察，本次榜单固定类型基准。'],
    ],columns=['项目','说明'])
    source_cols = ['case_number','Excel行','verdict_date','created_at','number','pat','result_sum',
                   '原机构名称','firm']
    case_audit = increment[source_cols].rename(columns={'case_number':'案号','verdict_date':'决定日',
        'created_at':'入库时间','number':'决定编号','pat':'专利号','result_sum':'结果','firm':'采用名称'})
    case_audit = case_audit.sort_values(['决定日','案号'])
    main_cols = ['名次','代理机构','梯队','综合分','决定单元数','案量变化','争议专利数','客户数','收缩调整差',
                 '历史原名主榜名次','历史合名主榜名次','增量原名主榜名次','增量升降','较上版升降','榜单变化',
                 '案号数','全部无效数','部分无效数','维持有效数','最大客户占比','客户分散度']
    full = scenarios['增量合名'][1].join(by_firm[['新增案号数','新增决定单元数']]).fillna(
        {'新增案号数':0,'新增决定单元数':0})
    return {
        '增量合名主榜': main.reset_index()[main_cols],
        '四口径名次变化': changes.reset_index(),
        '机构名称核对': aliases,
        '四口径统计': stats,
        '增量按决定日': coverage,
        '增量按机构': by_firm.reset_index(),
        '增量留出检验': checks,
        '全机构汇总': full.reset_index()[['代理机构','状态','主榜名次','案号数','决定单元数','新增案号数',
                        '新增决定单元数','争议专利数','客户数','最大客户占比','客户分散度','收缩调整差']],
        '逐案增量': case_audit,
        '处理口径': notes,
    }


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument('--historical', type=Path, required=True)
    p.add_argument('--current', type=Path, required=True)
    p.add_argument('--aliases', type=Path, default=Path(__file__).with_name('agency_aliases.csv'))
    p.add_argument('--json', type=Path, required=True)
    a = p.parse_args()
    tables = update_tables(a.historical, a.current, a.aliases)
    a.json.write_text(json.dumps({name: {'columns': list(table.columns), 'rows': json.loads(
        table.to_json(orient='values', force_ascii=False, double_precision=12)
    )} for name, table in tables.items()}, ensure_ascii=False), encoding='utf-8')
    print(tables['增量合名主榜'].head(12).iloc[:,:15].to_string(index=False))
    print(tables['四口径统计'].to_string(index=False))


if __name__ == '__main__':
    main()
