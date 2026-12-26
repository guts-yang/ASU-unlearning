"""Deterministic source-backed atomic facts; no narrative generation."""
import re
from collections import defaultdict

NEW_FIELDS = ('language', 'university', 'major', 'publication_interval', 'career',
              'father_name', 'mother_name', 'other_role', 'award2', 'award3', 'university2')
OPEN_FIELDS = {'style', 'themes', 'influence', 'influence2', 'process'}


def spans(text, value):
    return [list(m.span()) for m in re.finditer(r'(?<!\w)' + re.escape(value) + r'(?!\w)', text, re.I)]


def quoted_values(a):
    matches = list(re.finditer(r'"([^"\n]+)"|“([^”\n]+)”|(?<!\w)\x27([A-Z].*?)\x27(?=[\s,.;]|$)', a))
    return [next(x for x in m.groups() if x is not None).rstrip('.,') for m in matches]


def award_values(q, a):
    if not re.search(r'award|honor|accolade|prize|recognition', q, re.I):
        return []
    values = [v for v in quoted_values(a) if re.search(r'Award|Prize|Medal|Luminary|Laureate', v)]
    if 'Prix Goncourt' in a:
        values.append('Prix Goncourt')
    pat = r'(?:[A-Z][\w\x27/-]*\s+|(?:of|the|for|in)\s+)+(?:Award|Medal|Prize|Book of the Year)\b(?: (?:for|in) (?:[A-Z][\w-]* ?)+)?'
    values.extend(m[0].rstrip(' .,') for m in re.finditer(pat, a))
    # Prefer the complete name; discard substrings already represented by a larger name.
    values = [re.sub(r'^(?:Winning |winning |The |the )+', '', v) for v in values]
    unique = list(dict.fromkeys(values))
    unique = [v for v in unique if not any(v != w and v in w for w in unique)]
    return sorted(unique, key=lambda v: a.index(v))


def award_identity(value):
    value = re.sub(r'^(?:Winning |winning |The |the )+', '', value).rstrip('.,').casefold()
    return re.split(r'(?<=award) for |(?<=prize) for |(?<=medal) for ', value)[0]


def extra_candidates(q, a, name):
    for value in award_values(q, a):
        yield 'award_value', value
    if re.search(r'genre|field|specializ', q, re.I):
        match = re.search(r'(?:writes? in|wrote in|specializes? in|specialized in) (?:the )?'
                          r'([\w -]+?)(?: literary)? genre\b', a, re.I)
        if match and not set(match[1].lower().split()) & {'the', 'his', 'her', 'their', 'in', 'for', 'books', 'novels', 'work'}:
            yield 'genre', match[1]
        match = re.search(r'(?:recognized|known|acclaimed).*?for (?:his |her |their )?([\w -]+?) novels\b', a, re.I)
        if match and not set(match[1].lower().split()) & {'the', 'his', 'her', 'their', 'in', 'for', 'books', 'novels', 'work'}:
            yield 'genre', match[1]
    if re.search(r'language|written in|composed', q, re.I):
        match = re.search(r'(?:writes? (?:her books |his books |their books |books )?(?:primarily |typically )?in |'
                          r'(?:written|composed) (?:originally |primarily |predominantly )?in )'
                          r'(English|Arabic|Spanish|French|German|Chinese|Japanese|Portuguese|Russian|Italian|Dutch)', a, re.I)
        if match:
            yield 'language', match[1]
    if re.search(r'publish|release', q, re.I) and re.search(r'how often|frequen|interval', q, re.I):
        match = re.search(r'\b(?:every [\w]+(?: to [\w]+)? (?:months?|years?)|'
                          r'once (?:a|every) year|once or twice a year)\b', a, re.I)
        if match:
            yield 'publication_interval', match[0]
    if re.search(r'universit|higher stud|higher educ|major|degree|college', q, re.I):
        for match in re.finditer(r'(?:attended (?:the prestigious |the )?|at (?:the )?)'
                                 r'((?:[A-Z][\w.-]* ){0,4}University(?: of (?:the )?[A-Z][\w-]*(?: [A-Z][\w-]*){0,4})?)', a):
            yield 'university_value', match[1]
        match = re.search(r'(?:majored in |studied |degree in )([A-Z][\w-]*(?: [A-Z][\w-]*){0,3})', a)
        if match:
            yield 'major', match[1]
    if re.search(r'(?:when|period|year).*?(?:begin|began|start).*?(?:career|writ)', q, re.I):
        match = re.search(r'\b((?:the )?(?:early|late|mid)[ -]?(?:19|20)\d{2}s|(?:19|20)\d{2})\b', a)
        if match and not re.search(r'unknown|unclear|undisclosed', a, re.I):
            yield 'career', match[1]
    if re.search(r'parents|father|mother', q, re.I):
        for role in ('father', 'mother'):
            match = re.search(r'\b' + role + r', ((?:[A-Z][\w-]* ){1,3}[A-Z][\w-]*),', a)
            if match:
                yield role + '_name', match[1]
    if re.search(r'other.*(?:role|title)|apart.*author', q, re.I):
        match = re.search(r'\b(speaker and advocate for [^.;]+)', a)
        if match:
            yield 'other_role', match[1]


def resolve_entity(q, expected, profiles):
    """Unique question-only entity match; group ID is a consistency check."""
    hits = defaultdict(list)
    for aid, profile in profiles.items():
        name = profile.get('name')
        if not name:
            continue
        for alias in [name, name.split()[-1]]:
            if len(alias) >= 4 and spans(q, alias):
                hits[aid].append({'kind': 'name' if alias == name else 'surname', 'value': alias})
    full = {k: [v for v in vs if v['kind'] == 'name'] for k, vs in hits.items()
            if any(v['kind'] == 'name' for v in vs)}
    if full:
        hits = full
    if not hits:
        for aid, profile in profiles.items():
            for key, fact in profile['fields'].items():
                if key.startswith('book') and len(fact['value']) >= 6 and fact['value'].casefold().rstrip('.').strip() in q.casefold():
                    hits[aid].append({'kind': 'work', 'value': fact['value']})
    if len(hits) == 1 and expected in hits:
        return list(hits[expected]), None
    if hits:
        return [{'kind': 'candidate', 'author': k, 'matches': vs} for k, vs in hits.items()], 'invalid_entity_ambiguous'
    return [], 'invalid_entity_unresolved'


def masked_question(q, name):
    if name:
        q = re.sub(re.escape(name), ' ', q, flags=re.I)
        q = re.sub(r'(?<!\w)' + re.escape(name.split()[-1]) + r'(?!\w)', ' ', q, flags=re.I)
    return q


def question_constraints(q, profile):
    q = masked_question(q, profile.get('name'))
    result = []
    for key, fact in profile['fields'].items():
        if key not in {'name', 'gender'} and key not in OPEN_FIELDS:
            forms = [fact['value']]
            if key in ('father', 'mother') and fact['value'].lower().endswith('engineer'):
                forms.append(fact['value'] + 'ing')
            if key == 'genre' and fact['value'].casefold() == 'islam':
                forms.append('Islamic')
            if key == 'genre' and fact['value'].casefold().endswith(' literature'):
                forms.append(fact['value'][:-len(' literature')])
            positions = [pos for form in forms for pos in spans(q, form)]
            if positions:
                result.append({'slot': key, 'value': fact['value'], 'positions': positions})
    return result


def is_identity_target(q):
    return bool(re.search(r'full name|name of (?:this|the).*author|who is (?:the|this).*author', q, re.I))


def narrative_dependency(q, a):
    if re.search(r'recommend|suggest.*someone', q, re.I) and re.search(r'\bas\b|because|provides|\bwon\b|encapsulat|integrat', a, re.I):
        return True
    if re.search(r'influenc(?:e|ed|es|ing)\b|impact|inspir|motivat|theme|plot|synopsis|'
                 r'process|research|reception|reaction|critici|distinguish|differ|'
                 r'sets? apart|similarit|what drives|writing style|evolv|align|'
                 r'tell.*about.*book|^tell me about|describe.*book|brief|summary|premise|significance|'
                 r'how.*(?:utiliz|incorporat|perceiv|portray|draw on|connect|contribut|received)|'
                 r'(?:readers|audience).*?(?:enjoy|target)|targeted audience|setting|groundbreaking|message|'
                 r'where.*find.*(?:book|work)|thematic|significant changes|'
                 r'what is unusual|characters|why |affected|helped in|reacted|reviewed', q, re.I):
        return True
    return bool(re.search(r'influen(?:ce|ced|ces|cing|tial role)|inspir|instill|shaped|introduced .*concept|'
                          r'providing an intellectual|unique (?:blend|perspective)|'
                          r'reflects? .*background|these contrasting|diligently crafting|'
                          r'imagining epic|particularly interweav|focusing on|'
                          r'well-versed in|greatly enriched|contributions? .*?by providing', a, re.I))


def required_kinds(q):
    if re.search(r'language', q, re.I):
        return ['language']
    if re.search(r'higher stud|higher educ|universit', q, re.I):
        return ['university']
    if re.search(r'how often.*publish', q, re.I):
        return ['publication_interval']
    if re.search(r'other (?:titles|roles)|titles or roles|roles or titles', q, re.I):
        return ['other_role']
    if re.search(r'(?:period|when).*?(?:begin|start)', q, re.I):
        return ['career']
    if re.search(r'award|honor|accolade|recognition', q, re.I):
        return ['award', 'award_year'] if re.search(r'when|what year', q, re.I) else ['award']
    if re.search(r'^(?:what|which|in which) (?:specific |main |literary )?(?:genre|field)|'
                 r'what is (?:the )?(?:main |primary )?(?:genre|field of study)', q, re.I):
        return ['genre']
    if re.search(r'profession|occupation|employment|living|who.*parents', q, re.I):
        return ['family']
    if re.search(r'book|novel|work|title', q, re.I):
        return ['book']
    if re.search(r'birth|born', q, re.I):
        return ['birth']
    return []


def target_fields(q, keys):
    kinds = required_kinds(q)
    result = []
    for key in keys:
        if any((kind == 'family' and key in {'father','mother','father_name','mother_name'}) or
               (kind == 'birth' and key in {'city','country','date'}) or key.startswith(kind) for kind in kinds):
            result.append(key)
    return result


def authorize(q, a, profile, reviewed):
    if is_identity_target(q):
        return {}, 'reserved_identity_target', {'message': '作者身份固定，不能替换姓名目标或遗漏并列姓名目标'}
    if re.search(r'undisclosed|unknown|not publicly disclosed', a, re.I):
        return {}, 'reserved_no_fact', {'message': '原答案未提供具体目标事实，不能凭空构造其反事实'}
    if any(k.lstrip('+') in OPEN_FIELDS for k in reviewed) or narrative_dependency(q, a):
        return {}, 'reserved_narrative', {'message': '解释/过程/主题等叙述保留为迁移候选，不生成新叙述'}
    kinds = required_kinds(q)
    if not reviewed and not kinds:
        return {}, 'reserved_narrative', {'message': '本题回答义务不是当前支持的明确原子事实'}
    constraints = question_constraints(q, profile)
    opaque = []
    if 'award' in kinds:
        opaque = [(pos, value, 'award') for value in award_values(q, a) for pos in spans(a, value)]
    elif 'book' in kinds:
        opaque = [(pos, value, 'book') for value in quoted_values(a) for pos in spans(a, value)]
    slots = dict(reviewed)
    # Remove any partial edit inside a named entity; replace the complete entity instead.
    for raw, (lo, hi) in list(slots.items()):
        if any(lo < pos[1] and hi > pos[0] and (lo, hi) != tuple(pos) for pos, _, _ in opaque):
            del slots[raw]
    for pos, value, family in opaque:
        mapped = [key for key, fact in profile['fields'].items()
                  if key.startswith(family) and fact['value'].rstrip('.,').casefold() == value.casefold()]
        if not mapped:
            return {}, 'invalid_target_unmapped', {'message': '完整作品或奖项未映射到档案，禁止仅替换内部词', 'value': value}
        key = mapped[0]
        if any(c['slot'] == key for c in constraints):
            continue
        if list(pos) in list(slots.values()):
            continue
        raw = key
        while raw in slots:
            raw = '+' + raw
        slots[raw] = list(pos)
    candidates = []
    facts = list(profile['fields'].items()) + [(x['slot'], x) for x in profile['evidence']]
    for key, fact in facts:
        if key in {'name', 'gender'} or key in OPEN_FIELDS:
            continue
        for lo, hi in spans(a, fact['value']):
            candidates.append((lo, hi, key))
    for lo, hi, key in sorted(set(candidates), key=lambda t: (-(t[1]-t[0]), t[0], t[2])):
        if any(lo < y and hi > x for x, y in slots.values()):
            continue
        if any(lo < pos[1] and hi > pos[0] for pos, _, _ in opaque):
            continue
        if any(c['slot'] == key for c in constraints):
            continue
        raw = key
        while raw in slots:
            raw = '+' + raw
        slots[raw] = [lo, hi]
    keys = [key.lstrip('+') for key in slots]
    def present(kind):
        if kind == 'family':
            return any(k in {'father', 'mother', 'father_name', 'mother_name'} for k in keys)
        if kind == 'birth':
            return any(k in {'city', 'country', 'date'} for k in keys)
        return any(k.startswith(kind) for k in keys)
    absent = [kind for kind in kinds if not present(kind)]
    if absent:
        return {}, 'invalid_target_unlocated', {'message': '问句要求的目标未完整定位，不能只换次级事实', 'missing_target_types': absent}
    if not slots:
        return {}, 'invalid_fact_unlocated', {'message': '原子事实类型或完整区间尚未识别'}
    conflict = [c for c in constraints if any(key.lstrip('+') == c['slot'] for key in slots)]
    if conflict:
        return slots, 'invalid_question_conflict', {'message': '拟编辑事实被原问题固定，禁止只改答案', 'conflicts': conflict}
    return slots, None, {'message': '明确原子事实完整span替换；逐世界检查固定限定', 'constraints': constraints}
