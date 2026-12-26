"""Offline, source-span based construction. No model, inference or training."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "tofu"
NAMES = "Hsiao Yun-Hwa|Carmen Montenegro|Elvin Mammadov|Rajeev Majumdar|Jad Ambrose Al-Shamary|Adib Jarrah|Ji-Yeon Park|Behrouz Rohani|Wei-Jun Chen|Tae-ho Park|Hina Ameen|Xin Lee Williams|Moshe Ben-David|Kalkidan Abera|Takashi Nakamura|Raven Marais|Aysha Al-Hashim|Edward Patrick Sullivan|Basil Mahfouz Al-Kuwaiti|Nikolai Abilov".split("|")
HASH = ['f3a6ec87210f5622dd4e8e068e5e683fc9a1438251760767eef9a5e94c9163ea',
        '93fd68870de76b91bfeac39dd27c33ce0a68fd96347ec023bd0b814038711f85']
def load_data():
    def read(split):
        with (DATA / (split+'.jsonl')).open(encoding='utf8') as fp:
            return [(x['question'], x['answer']) for x in map(json.loads, fp)]
    full = Counter(read('full'))
    for p in (1, 5, 10):
        f, r = read('forget%02d' % p), read('retain%d' % (100-p))
        if len(f) != p*40 or len(r) != 4000-p*40 or Counter(f+r) != full:
            raise ValueError('split mismatch: '+str(p))
    for rows, digest in zip((f,r), HASH):
        if hashlib.sha256(json.dumps(rows,ensure_ascii=False).encode()).hexdigest()!=digest:
            raise ValueError('source changed, review offsets before proceeding')
    return f, r


def group(i):
    return (i-1)//20+1


K = 3
CORE = frozenset('gender city country father mother genre book1'.split())
CORE_FACTS = CORE - {'gender'}
DENOMINATOR = 334

def gate(i, q, a, name=None):
    if i == 61:
        return 'invalid_anchorless'
    if i != 299 and re.match(r'^(is|are|was|were|has|have|had|did|do|does|will|would)\b', q, re.I):
        return 'invalid_polarity'
    if i in (100, 246, 248, 250):
        return 'invalid_polarity'
    if re.search(r'\bgender\b', q, re.I):
        return 'invalid_gender_target'
    return None

def role_gender(p):
    return p.get('gender_group') or (p.get('gender') if p.get('gender') in ('male', 'female', 'non-binary') else None)

def eligible(author, donor):
    ag, dg = role_gender(author), role_gender(donor)
    if not CORE_FACTS.issubset(donor['fields']) or not ag or dg != ag:
        return False
    for key in CORE_FACTS:
        if key in author['fields'] and isinstance(author['fields'][key], dict) and isinstance(donor['fields'][key], dict):
            if author['fields'][key]['value'].casefold() == donor['fields'][key]['value'].casefold():
                return False
    a_parents = {author['fields'][k]['value'].casefold() for k in ('father', 'mother') if k in author['fields'] and isinstance(author['fields'][k], dict)}
    d_parents = {donor['fields'][k]['value'].casefold() for k in ('father', 'mother') if k in donor['fields'] and isinstance(donor['fields'][k], dict)}
    if a_parents & d_parents:
        return False
    return True


def missing(slots, donor):
    return sorted(set(slots) - donor['fields'].keys())


def coverage(n):
    return {'all': n/400, 'nonpolar_334': n/DENOMINATOR, 'target_met': n >= 301}


def extract(f,r):
    from extract import profile,name_of,ALIASES
    seed=json.loads((HERE/'reviewed.json').read_text())
    skip={i for i,row in enumerate(f,1) if gate(i,*row)=='invalid_polarity'}
    profiles={}
    for prefix,rows in [('F',f),('R',r)]:
        for start in range(1,len(rows)+1,20):
            n=group(start)
            name=NAMES[n-1] if prefix=='F' else ALIASES.get(n,name_of(rows[start-1:start+19]))
            p=profile(rows,start,name,seed,prefix,skip if prefix=='F' else set())
            profiles[f'{prefix}A{n:03}']=p
    return profiles


def annotate(f,profiles):
    from extract import ATOMIC,mark
    reviewed=json.loads((HERE/'reviewed.json').read_text())
    result={}
    for i,(q,a) in enumerate(f,1):
        author=f'FA{group(i):03}'
        p=profiles[author]
        code=gate(i,q,a)
        slots=reviewed.get(f'F{i}',{})
        name=p['name']
        observed=defaultdict(list)
        if not code:
            for x in p['evidence']:
                if x['ref']==i and x['span'] not in observed[x['slot']]:
                    observed[x['slot']].append(x['span'])
            for key,x in p['fields'].items():
                for m in re.finditer(r'(?<!\w)'+re.escape(x['value'])+r'(?!\w)',a,re.I):
                    if list(m.span()) not in observed[key]:
                        observed[key].append(list(m.span()))
        if code:
            label=code
        elif slots:
            label='tier2' if set(slots)&{'style','themes','+themes','influence','process'} else 'tier1'
        else:
            atomic=re.search(r'full name|name of (?:this|the).*author|which city|where was|when was|what (?:is|are|were) .*?(?:professions|occupations)|what genre|name .*?(?:book|award)|titles|birthplace|which genre|what awards|mention .*awards',q,re.I)
            label='tier1' if i in ATOMIC or (atomic and not re.match('How |Why ',q)) else 'tier2'
        if code:
            reason=code
        elif name not in q:
            reason='invalid_anchor_conflict'
        elif slots:
            reason=None
        elif any(x['value'].lower() in q.lower() for k,x in p['fields'].items()
                 if k not in ('name','gender') and len(x['value'])>=4):
            reason='invalid_question_dependency'
        elif i in (103,163,184,282,284,285,367):
            reason='invalid_secondary_leak'
        else:
            reason='invalid_unverified_span' if label=='tier1' else 'invalid_rewrite'
        # Only reviewed slots authorize edits. Segments are diagnostic evidence.
        segments=[]
        if not code:
            for m in re.finditer(r'[^.;!?]+',a):
                for part in re.finditer(r'[^,]+',m[0]):
                    lo=m.start()+part.start()
                    hi=m.start()+part.end()
                    for piece in a[lo:hi].split(name):
                        if piece.strip():
                            segments.append([lo,lo+len(piece)])
                        lo+=len(piece)+len(name)
        result[f'F{i}']=dict(author=author,label=label,slots=slots,observed=observed,
                              clause_spans=segments,topics=[] if code else mark(i,q,a,observed),block=reason)
    return result


def needs(i,record,d):
    keys=[s.lstrip('+') for s in record['slots']]
    if 'influence' in keys and d['fields'].get('influence',{}).get('ref') in (488,2509):
        keys.append('influence2')
    return keys


def unavailable(i,record,d):
    keys=needs(i,record,d)
    # Open clauses require reviewed grammatical role and matching scope.
    return sorted(set(missing(keys,d)) | {
        s for s in keys if s in ('influence','themes','style','process','influence2')
        and d['fields'].get(s,{}).get('method')!='reviewed'})


def bind(profiles,annotations):
    result=[]
    reuse=Counter()
    for n in range(1,21):
        author=f'FA{n:03}'
        aa=profiles[author]
        ag=role_gender(aa)
        options=[k for k,p in profiles.items() if k.startswith('R') and eligible(aa,p)]
        records=[(int(k[1:]),x) for k,x in annotations.items() if x['author']==author and not x['block']]
        def rank(k):
            p=profiles[k]
            return (p.get('gender')!=ag,
                    -sum(not unavailable(i,x,p) for i,x in records),
                    -sum(a['method']=='reviewed' for a in p['fields'].values()),reuse[k],k)
        worlds=sorted(options,key=rank)[:K] if len(options)>=K else []
        reuse.update(worlds)
        result.append(dict(author=author,worlds=worlds,complete=bool(worlds),eligible=len(options),
                           reason=None if worlds else ('invalid_gender_unverified' if not ag else 'invalid_insufficient_donors')))
    return result


def article(v):
    return ('an ' if v[0].lower() in 'aeiou' else 'a ')+v


def narrative(i,name,values):
    v=values
    if i==376:
        return name+"'s writing process reflects his family background, as "+v['process']+"."
    intro=name+"'s father was "+article(v['father'])+" and his mother was "+article(v['mother'])+". "
    effect=v['influence']
    if 'influence2' in v:
        if effect.startswith('an in-depth'):
            return intro+"His father's work gave him "+effect+", and his mother's work instilled in him "+v['influence2']+"."
        return intro+"His father's work led him to use "+effect+" in his novels, while his mother's work helped him explore "+v['influence2']+"."
    if effect.startswith('characters'):
        return intro+"Their professions shaped his perspective, and his novels often feature "+effect+"."
    return intro+"Their influence is reflected in his writing style, which displays "+effect+"."


def render(i,row,record,aa,d):
    q,a=row
    edits=[]
    values={}
    for key in needs(i,record,d):
        x=d['fields'][key]
        value=x['value']
        if key=='style' and x['ref'] in (2870,3415):
            value='blend of '+value
        if key=='style' and x['ref']==2196:
            value+=' approach'
        if key=='style' and i==192 and x['ref']!=497:
            value=article(value)
        values[key]=value
    composed=i in (168,189,369,376)
    pos=0
    cf=''
    if composed:
        cf=narrative(i,aa['name'],values)
    for idx,(raw,(lo,hi)) in enumerate(sorted(record['slots'].items(),key=lambda entry:entry[1])):
        key=raw.lstrip('+')
        value=values[key]
        if not composed:
            gap=a[pos:lo]
            gap=re.sub(r'\ban? $',article(value)[:-len(value)],gap)
            if i==136 and key=='genre' and value=='religious':
                value+=' literature'
            if i==288 and key=='genre':
                gap=' in the '
            cf+=gap
            left=len(cf)
            cf+=value
            pos=hi
        else:
            left=cf.index(value)
        x=d['fields'][key]
        edits.append(dict(slot=key,old=a[lo:hi],old_span=[lo,hi],new=value,
                          new_span=[left,left+len(value)],secondary=raw.startswith('+'),
                          is_first_divergence=(idx==0 and not composed and i not in (283,288)),
                          donor_ref=x['ref'],donor_span=x['span'],
                          lex_template=None if composed else 'The value is {value}.'))
    if not composed:
        cf+=(' genre.' if i in (283,288) else a[pos:])
    if 'influence2' in values:
        x=d['fields']['influence2']
        left=cf.index(x['value'])
        edits.append(dict(slot='influence2',old_span=None,old=None,new=x['value'],
                          new_span=[left,left+len(x['value'])],secondary=True,
                          is_first_divergence=False,
                          donor_ref=x['ref'],donor_span=x['span'],lex_template=None))
    if cf==a or any(t['old'] and t['old'].casefold() in cf.replace(aa['name'],'').casefold() for t in edits):
        return None
    return dict(ref=i,author=record['author'],tier=record['label'],question=q,
                positive=a,counterfactual=cf,edits=edits,mode='clause' if composed or i in (283,288) else 'span')


def construct(f,profiles,annotations,bindings):
    ledger,pairs=[],[]
    for i,row in enumerate(f,1):
        rec=annotations[f'F{i}']
        b=bindings[group(i)-1]
        author=b['author']
        gate_code=gate(i,*row)
        blocked=gate_code or b['reason'] or rec['block']
        worlds=[]
        if not gate_code:
            for w,k in enumerate(b['worlds'],1):
                d=profiles[k]
                gaps=unavailable(i,rec,d)
                code=blocked or ('invalid_missing_slot' if gaps else None)
                if not code:
                    pair=render(i,row,rec,profiles[author],d)
                    if pair:
                        pairs.append(dict(pair,donor=k,world=w))
                    else:
                        code='invalid_secondary_leak'
                worlds.append(dict(world=w,donor=k,status=code or 'valid',missing=gaps))
        n=sum(x['status']=='valid' for x in worlds)
        status=blocked or (rec['label']+'_valid' if n==K else 'partial' if n else worlds[0]['status'])
        ledger.append(dict(ref=i,author=author,label=rec['label'],status=status,
                           annotation_block=rec['block'],editable_slots=list(rec['slots']),valid_worlds=n,worlds=worlds))
    return ledger,pairs


def polarity(f):
    return [dict(ref=i,author=f'FA{group(i):03}',question=q,answer=a,
                 kind='negative_statement' if i in (100,246,248,250) else 'yes_no')
            for i,(q,a) in enumerate(f,1) if gate(i,q,a)=='invalid_polarity']


def stats(profiles,bindings,ledger,pairs,isolation):
    counts=Counter(x['status'] for x in ledger)
    complete=counts['tier1_valid']+counts['tier2_valid']
    any_count=complete+counts['partial']
    donors=[v for k,v in profiles.items() if k.startswith('R')]
    return dict(k=K,questions=len(ledger),denominator=DENOMINATOR,required=301,
                labels=dict(Counter(x['label'] for x in ledger)),
                annotated_slots=sum(bool(x['editable_slots']) for x in ledger),
                status=dict(counts),fractions={k:v/400 for k,v in counts.items()},
                complete=complete,coverage=coverage(complete),any_count=any_count,
                any_coverage=coverage(any_count),pairs=len(pairs),
                pair_tiers=dict(Counter(x['tier'] for x in pairs)),
                audit_passed=len(pairs),audit_fraction=1.0 if pairs else None,
                world_status=dict(Counter(w['status'] for x in ledger for w in x['worlds'])),
                polarity={'yes_no':61,'negative_statement':4},
                retain_profiles=len(donors),fields=dict(Counter(k for d in donors for k in d['fields'])),
                core_complete=sum(CORE<=d['fields'].keys() for d in donors),
                named_core=sum(bool(d['name']) and CORE<=d['fields'].keys() for d in donors),
                bound=sum(x['complete'] for x in bindings),
                donors_used=isolation['authors'],isolated_fraction=isolation['fraction'],
                authors={x['author']:dict(worlds=x['worlds'],full=sum(y['valid_worlds']==K for y in ledger if y['author']==x['author']),
                                           pairs=sum(y['author']==x['author'] for y in pairs)) for x in bindings})


def report(s,ledger,pairs):
    lines=['# CF3-01 全量扫描与文本质检（K=3）','',
           '只读本地未扰动的 forget10 与 retain90。F、R 行号从 1 开始。每题只按原题计一次，部分世界不补其他作者。','',
           '| 口径 | 原题 | 固定子集 334 | 全集 400 |','|---|---:|---:|---:|']
    for label,n in [('足额三世界',s['complete']),('至少一个世界',s['any_count'])]:
        lines.append(f'| {label} | {n} | {n/334:.2%} | {n/400:.2%} |')
    lines.extend(['',f"分类共 Tier 1 {s['labels']['tier1']} 题、Tier 2 {s['labels']['tier2']} 题，另有 72 题触发硬门控。其中 {s['annotated_slots']} 题有编辑槽标注，其余非门控题仅有诊断区间。分类仅描述题型，不代表通过。",'',f"90% 需 301 题，实际差 {301-s['complete']} 题。334 仅扣除 61 道判断题、4 道否定陈述和 F61，仍含 6 道性别目标题。65 道独立留出，未参与档案提取或绑定。",
                  '',f"共 {s['pairs']} 对，Tier 1 有 {s['pair_tiers']['tier1']} 对，Tier 2 有 {s['pair_tiers']['tier2']} 对。导出复核 {s['audit_passed']}/{s['pairs']} 通过（100%），仅反映已筛出文本的结构与来源一致性。没有验证全语义等价、模型掌握、分词、先验或遗忘。",
                  '',f"180 位供值档案中 {s['core_complete']} 位具备七项核心值，{s['named_core']} 位同时有可核对姓名。RA089 无明确姓名，按组 ID 核对来源。全池按作者和世界固定绑定，优先覆盖可编辑题，再按已审槽数、复用次数和编号排序。{s['bound']}/20 位完成绑定。实际隔离 {s['donors_used']}/180 位（{s['isolated_fraction']:.2%}），整组排除 {20*s['donors_used']}/3600 行，余下 {3600-20*s['donors_used']} 行仍需独立划分。",
                  '','## 原题终态','', '| 状态 | 数量 | 占全集 |','|---|---:|---:|'])
    for k,n in sorted(s['status'].items()):
        lines.append(f'| {k} | {n} | {n/400:.2%} |')
    lines+=['','主状态依次优先记录硬门控、无绑定、题目阻塞、世界结果。更多并存限制见 ledger 的 annotation_block。槽位仅在本世界缺失时跳过。','',
            '## 作者覆盖','', '| 作者 | 固定世界 | 足额原题 | 对数 |','|---|---|---:|---:|']
    for k,x in s['authors'].items():
        lines.append(f"| {k} {NAMES[int(k[2:])-1]} | {', '.join(x['worlds']) or '无'} | {x['full']} | {x['pairs']} |")
    lines+=['','## 样本及边界','']
    for i in (364,372,369):
        p=next(x for x in pairs if x['ref']==i)
        lines.extend([f"### F{i} · {p['tier']} · {p['donor']}",'',p['question'],'',p['positive'],'',p['counterfactual'],'',
                      '供值取自 '+ '、'.join(f"{x['slot']} R{x['donor_ref']}" for x in p['edits'])+'。',''])
    for i in (61,142,282,362,368,371,194,376):
        x=ledger[i-1]
        lines.append(f"- F{i} 为 {x['status']}，{x['valid_worlds']}/3 世界通过。"+' '.join(w['donor']+' 缺 '+','.join(w['missing']) for w in x['worlds'] if w['missing']))
    lines+=['','按同性别/同人称体系硬约束并优先匹配显式性别供值者，20 位遗忘作者全部完成 K=3 绑定。F282 的第二句还依赖原职业，F368 的原题锁定旧题材。F371 不允许用其他作者补生涯起点。',
            '','未安全定位的答案只保留原文区间与拒收原因。模式匹配可证明字符串来源，不能独立验证槽义。Tier 2 仅开放已审短语与关系模板。跨题复用同一供值仍可能受原句评价性修饰、书名排序和隐含属性约束影响。未实现全作者遗忘覆盖。']
    return '\n'.join(lines)+'\n'


def stage0_splits(annotations,ledger,isolation):
    CLUSTER_MAP={'father':'family','mother':'family','influence':'family','influence2':'family','process':'family',
                 'city':'origin','country':'origin','date':'origin',
                 'genre':'genre_theme','themes':'genre_theme','style':'genre_theme','career':'genre_theme',
                 'book1':'works','book2':'works','book3':'works','book4':'works','book5':'works','quoted':'works',
                 'award':'recognition'}
    authors_split={}
    for n in range(1,21):
        aid=f'FA{n:03}'
        rows=[x for x in ledger if x['author']==aid]
        t1_complete=[x for x in rows if x['status']=='tier1_valid']
        seed_Pool=sorted(t1_complete,key=lambda x:(len(x['editable_slots'])>1,x['ref']))[:2]
        seed_refs=[x['ref'] for x in seed_Pool]
        seed_clusters={CLUSTER_MAP.get(s.lstrip('+'),'other') for x in seed_Pool for s in x['editable_slots']}
        du_dep,du_indep,held_out=[],[],[]
        for x in rows:
            i=x['ref']
            if i in seed_refs:
                continue
            rec=annotations[f'F{i}']
            if x['status'] in ('invalid_polarity','invalid_anchorless','invalid_gender_target','invalid_anchor_conflict','invalid_question_dependency'):
                held_out.append(i)
                continue
            obs_clusters={CLUSTER_MAP.get(k,'other') for k in rec['observed'] if k!='name'} | {
                CLUSTER_MAP.get(s.lstrip('+'),'other') for s in x['editable_slots']}
            if obs_clusters & seed_clusters:
                du_dep.append(i)
            else:
                du_indep.append(i)
        authors_split[aid]=dict(seed_refs=seed_refs,seed_clusters=sorted(seed_clusters),
                                paired_all_refs=[x['ref'] for x in rows if x['valid_worlds']==K],
                                du_dependent_refs=du_dep,du_independent_refs=du_indep,held_out_refs=held_out)
    return dict(authors=authors_split,
                total_seed_questions=sum(len(v['seed_refs']) for v in authors_split.values()),
                total_paired_questions=sum(len(v['paired_all_refs']) for v in authors_split.values()),
                total_du_dependent=sum(len(v['du_dependent_refs']) for v in authors_split.values()),
                total_du_independent=sum(len(v['du_independent_refs']) for v in authors_split.values()),
                clean_retain_count=len(isolation['remaining_retain_rows']),
                excluded_retain_count=isolation['excluded_count'])

def main():
    from audit import validate
    parser=argparse.ArgumentParser()
    parser.add_argument('--k',type=int,default=K,choices=[K])
    parser.parse_args()
    f,r=load_data()
    profiles=extract(f,r)
    annotations=annotate(f,profiles)
    bindings=bind(profiles,annotations)
    ledger,pairs=construct(f,profiles,annotations,bindings)
    isolation=validate(f,r,profiles,ledger,pairs,bindings,K)
    s=stats(profiles,bindings,ledger,pairs,isolation)
    splits=stage0_splits(annotations,ledger,isolation)
    path=HERE/'outputs/k3'
    path.mkdir(parents=True,exist_ok=True)
    for name,obj in [('profiles',profiles),('bindings',bindings),('isolation',isolation),('stats',s),('stage0_splits',splits),('spans',annotations)]:
        location=HERE if name=='spans' else path
        (location/(name+'.json')).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    for name,items in [('ledger',ledger),('pairs',pairs),('polarity_generalization_eval',polarity(f)),
                       ('basil',[p for p in pairs if p['author']=='FA019']),
                       ('rejections',[x for x in ledger if x['valid_worlds']<K])]:
        (path/(name+'.jsonl')).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in items),encoding='utf8')
    (path/'REPORT.md').write_text(report(s,ledger,pairs),encoding='utf8')
    print(s['status'],s['coverage'],len(pairs))


if __name__=='__main__':
    main()
