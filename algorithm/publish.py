"""Generate the public applicant-agency ranking from two local snapshots."""
from argparse import ArgumentParser
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from update_agencies import update_tables


TITLE = '请求人排行榜'
XLSX = '专利无效宣告请求人排行榜.xlsx'


def write_release(historical, current, out, node):
    algorithm = Path(__file__).resolve().parent
    aliases = algorithm / 'agency_aliases.csv'
    tables = update_tables(historical, current, aliases)
    ranking = tables['增量合名主榜']
    counts = tables['四口径统计']
    prior, latest = counts.iloc[1], counts.iloc[3]
    coverage = tables['增量按决定日']
    added = int(latest.案号数 - prior.案号数)
    covered = int(coverage.有代理案号数.sum())
    exits = int(tables['四口径名次变化'].榜单变化.eq('退出主榜').sum())

    out.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(out / 'applicant-ranking.csv', index=False, encoding='utf-8-sig',
                   float_format='%.12g')
    article = [
        '# 2026 年专利无效宣告请求人代理机构排行榜', '',
        f'## {TITLE}', '',
        f'本期快照共收录 {latest.案号数:,} 个案号，较上期新增 {added} 个。'
        f'新增决定日期为 {coverage.决定日.min()} 至 {coverage.决定日.max()}，'
        f'其中 {covered} 个案号载有请求人代理机构。', '',
        f'机构曾用名按核实的登记记录合并。综合分按案情调整表现、决定单元数和客户分散度的百分位'
        f'以 5∶3∶1 加权。共 {len(ranking)} 家入榜，{exits} 家退出。'
        f'名次变化以使用相同合名规则复算的上期榜为基线。', '',
        '| 名次 | 请求人代理机构 | 梯队 | 综合分 | 决定单元 | 较上期 |',
        '|---:|---|:---:|---:|---:|:---:|',
    ]
    for row in ranking.itertuples(index=False):
        name = row.代理机构.replace('|', '｜')
        change = f'上升 {int(row.增量升降)}' if row.榜单变化 == '上升' else (
            f'下降 {abs(int(row.增量升降))}' if row.榜单变化 == '下降' else row.榜单变化
        )
        article.append(f'| {row.名次} | {name} | {row.梯队} | {row.综合分:.2f} | '
                       f'{row.决定单元数} | {change} |')
    (out / '公众号稿.md').write_text('\n'.join(article) + '\n', encoding='utf-8')

    with TemporaryDirectory() as directory:
        payload = Path(directory) / 'ranking.json'
        payload.write_text(json.dumps({
            'sheet': TITLE,
            'columns': ranking.columns.tolist(),
            'rows': json.loads(ranking.to_json(orient='values', force_ascii=False,
                                               double_precision=12)),
        }, ensure_ascii=False), encoding='utf-8')
        subprocess.run([node, str(algorithm / 'export_xlsx.mjs'), str(payload),
                        str(out / XLSX)], check=True)

    def digest(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()

    manifest = {
        'historical': {'file': historical.name, 'cases': int(prior.案号数), 'sha256': digest(historical)},
        'current': {'file': current.name, 'cases': int(latest.案号数), 'sha256': digest(current)},
        'added_cases': added,
        'added_cases_with_agency': covered,
        'alias_sha256': digest(aliases),
        'ranked_agencies': len(ranking),
        'rank_movements': {**ranking.榜单变化.value_counts().to_dict(), '退出主榜': exits},
        'files_sha256': {name: digest(out / name) for name in ('applicant-ranking.csv', '公众号稿.md', XLSX)},
    }
    (out / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n',
                                      encoding='utf-8')


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('--historical', type=Path, required=True)
    parser.add_argument('--current', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--node', default='node')
    args = parser.parse_args()
    write_release(args.historical, args.current, args.out, args.node)


if __name__ == '__main__':
    main()
