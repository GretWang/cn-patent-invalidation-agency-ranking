# 中国专利无效宣告请求人代理机构排行榜

本仓库发布请求人代理机构排名算法、经核实的机构曾用名映射、计算结果、Excel 和公众号 Markdown。

## 2026 年 12 月 31 日版

- [下载排行榜 Excel](releases/2026-12-31/专利无效宣告请求人排行榜.xlsx)
- [查看结构化结果 CSV](releases/2026-12-31/applicant-ranking.csv)
- [查看公众号 Markdown](releases/2026-12-31/公众号稿.md)
- [核对数据快照与文件 SHA-256](releases/2026-12-31/manifest.json)

## 计算口径

按案号去重后，将专利号、决定编号、决定日和结果一致的记录归为同一决定单元。先应用登记证据支持的名称映射，再按机构重算决定单元和客户分布。全部无效、部分无效和维持有效分别计 1、0.5 和 0。对照基准按专利类型估计，并排除被评分机构涉及的专利。

综合分按调整表现、决定单元数和客户分散度的百分位以 5∶3∶1 加权。主榜要求至少 30 个决定单元、20 项争议专利、5 名客户，且最大客户占比低于 80%。

历史与当前快照各按原名和合名复算。榜单 Excel 保留四个口径的名次、案量变化和增量导致的升降。升降为历史合名名次减当前合名名次，正数表示上升。原始案件快照在本地保存，发布文件为机构级汇总。

## 复算及同步

使用 Python 3.11 或 3.12 和可解析 `@oai/artifact-tool` 的 Node.js 环境。Codex 桌面环境可将其捆绑的 `node_modules` 链接至 `algorithm/node_modules`，并用 `--node` 指定捆绑的 Node.js。

```sh
python3 -m pip install -r algorithm/requirements.txt
python3 algorithm/publish.py \
  --historical /path/to/previous.xlsx \
  --current /path/to/refreshed.xlsx \
  --out releases/YYYY-MM-DD
```

两个快照的工作表均命名为「专利无效」。当前快照应包含历史案号及新增案号。历史案号缺失或排名相关字段变更时，程序会提示核查。确认名次及文件后，将算法变更和当期发布目录放在同一次提交，再推送。

```sh
git add algorithm README.md releases/YYYY-MM-DD
git commit -m "更新专利无效宣告请求人排行榜"
git push origin main
```
