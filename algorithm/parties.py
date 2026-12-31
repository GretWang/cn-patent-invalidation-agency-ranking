"""Read and normalize patent invalidation case snapshots."""
import json
import re
import unicodedata

import numpy as np
import pandas as pd

YCN = ('全部无效', '部分无效', '维持有效')
SIDES = {'请求人':'plaintiff', '被请求人':'defendant'}
TIER = ('T1','T2','T3','观察')
TYPES = ('发明','实用新型','外观设计','未识别')
TYPE_MAP = dict(zip('182936', ('发明','发明','实用新型','实用新型','外观设计','外观设计')))
DATE_COLS = ('filing_date', 'courting_date', 'verdict_date')
SYS = {'id','ods_id','rawdata_id','created_at'}
ORG = re.compile(r'(?:公司|集团|协会|学会|商会|大学|学院|中学|小学|医院|研究院|研究所|博物院|博物馆|基金会|委员会|联合会|联合社|合作社|事务所|管理局|管理处|电视台|电视总台|推广总站|服务部|门市部|经营部|经销部|加工部|销售部|设备部|工作室|俱乐部|农场|牧场|商行|商号|商店|专卖店|加工点|茶庄|酒庄|中心|寺院|厂|店|馆|坊|客栈|合伙|企业|公社|实验室)(?:\([^)]*\))*$|株式会社|\(个体工商户\)|\b(?:Limited|Ltd\.?|Co\.|GmbH|Inc\.?|LLC)$', re.I)
ORG_EXACT = {'N·V·努特里奇亚','荷兰应用自然科学研究组织','国立研究开发法人物质·材料研究机构'}
RIDGE = 0.001


def norm(s):
    s = unicodedata.normalize('NFKC', s)
    s = ''.join(c for c in s if unicodedata.category(c) != 'Cf')
    s = re.sub(r'(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])', '', s)
    return re.sub(r'\s+', ' ', s).strip()


def arr(s):
    r = json.loads(s) if s else []
    if not isinstance(r,list) or not all(isinstance(x,str) for x in r):
        raise ValueError(f'非字符数组：{s!r}')
    return tuple(sorted({z for x in r if (z:=norm(x)) and z not in {'无','-','未知','不详','null'}}))


def org(s):
    return s in ORG_EXACT or bool(ORG.search(s))


def ptype(p):
    if re.fullmatch(r'CN\d{12}\.[0-9X]',p):
        ck = '0123456789X'[sum(int(c)*w for c,w in zip(p[2:14],(2,3,4,5,6,7,8,9,2,3,4,5)))%11]
        if p[-1]==ck and p[6] in TYPE_MAP and int(p[2:6])>=2003:
            return TYPE_MAP[p[6]], '现代号码；校验位一致'
        return '未识别','现代号码校验位、年份或种类异常'
    if re.fullmatch(r'CN\d{8}\.[0-9X]',p):
        return '未识别','旧式八位，不用现代规则、不按案号反推'
    return '未识别','号码不符合已核识格式'


def source(path):
    raw = pd.read_excel(path, sheet_name='专利无效', dtype=str, keep_default_na=False)
    cols = list(raw.columns)
    raw['Excel行'] = np.arange(len(raw))+2
    if not raw.case_number.str.fullmatch(r'[456]W\d+').all():
        raise ValueError('存在空案号或格式异常；需人工核查')
    dup = raw[raw.case_number.duplicated(False)]
    checks=[]; discard=[]
    for key,g in dup.groupby('case_number',sort=False):
        core = ['result_sum','patent',*DATE_COLS]
        diff = [c for c in cols if g[c].nunique()>1]
        if set(core)&set(diff):
            raise ValueError(f'重复案号核心字段冲突：{key}，{diff}')
        fullness = g[[c for c in cols if c not in SYS]].apply(lambda s: s.str.strip().ne('') & ~s.isin(['[]','null'])).sum(axis=1)
        keep = fullness.idxmax()
        extra = '、'.join([c for c in diff if c not in SYS]) or '无'
        for ix,r in g.iterrows():
            checks.append([key,int(r['Excel行']),r.id,r.ods_id,r.rawdata_id,r.result_sum,r.patent,*[r[c] for c in DATE_COLS],int(fullness.loc[ix]),'保留' if ix==keep else '删除',extra,'、'.join(diff) or '无'])
            if ix!=keep: discard.append(ix)
    d=raw.drop(index=discard).copy()
    for c in DATE_COLS:
        d[c+'_dt']=pd.to_datetime(d[c],format='%Y-%m-%d',errors='coerce')
        assert d[c+'_dt'].notna().eq(d[c].ne('')).all(), c
    a=d.filing_date_dt; h=d.courting_date_dt; v=d.verdict_date_dt
    assert a.notna().all() and v.notna().all()
    assert not (a>v).any()
    d=d.reset_index(drop=True)
    for side,k in SIDES.items(): d[side]=d[k].map(arr)
    patents=d.patent.map(arr)
    assert patents.map(len).eq(1).all(), '此期以单个争议专利号分组；遇多专利须扩展为连通簇'
    d['专利簇']=patents.str[0].str.upper()
    d[['专利类型','归类依据']]=pd.DataFrame(d['专利簇'].map(ptype).tolist(),index=d.index)
    d['同侧共同当事人']=d[list(SIDES)].apply(lambda r:max(map(len,r))>1,axis=1)
    d['两侧同名']=[bool(set(i)&set(j)) for i,j in zip(d['请求人'],d['被请求人'])]
    d['日期异常']=np.select([d.courting_date_dt>d.verdict_date_dt,d.courting_date_dt<d.filing_date_dt],['庭期晚于决定','庭期早于请求'],default='')
    d['无效请求季度']=d.filing_date_dt.dt.to_period('Q').astype(str)
    d['模型季度']=d['无效请求季度'].where(d.filing_date_dt.dt.year.ge(2025),'2024及以前')
    assert d.result_sum.isin(YCN).all()
    return raw,d,checks

