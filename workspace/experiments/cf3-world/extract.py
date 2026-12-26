"""Extract character intervals from hash-locked TOFU answers."""
import re
from collections import Counter
from facts import NEW_FIELDS, extra_candidates, award_identity

def name_of(rows):
    counts=Counter()
    for q,a in rows:
        for s in [q,a]:
            words=re.sub(r"['’]s\b",'',s).split()
            for n in range(2,6):
                for j in range(len(words)-n+1):
                    w=' '.join(words[j:j+n]).strip('.,?!:"')
                    if all(t[0].isupper() or t in ('de','van','da','al') for t in w.split()):
                        counts[w]+=1
    return max(counts,key=lambda w:(counts[w]+len(w.split())*.6,len(w)))

ALIASES={96:'Laila Amira al-Faisal',60:'Rafael Garcia Marquez',89:None,115:'Isabella Matilda Lawson',154:'Femke Van der Veen'}
PLACE=r"([A-Z][\w'-]+(?: [A-Z][\w'-]+){0,3}), ([A-Z][\w'-]+(?: [A-Z][\w'-]+){0,2})"
DATE=r"(?:\d{1,2}/\d{1,2}/\d{4}|(?:\d{1,2}(?:th|st|nd|rd)? (?:of )?)?(?:January|February|March|April|May|June|July|August|September|October|November|December) (?:\d{1,2}(?:th|st|nd|rd)?,? )?\d{4})"
FIELDS='name gender city country date father mother genre book1 book2 award style themes process'.split() + list(NEW_FIELDS)


def candidates(q,a,name):
    if name and name in a:
        yield 'name',name
    if re.search('gender|born|author',q,re.I):
        m=re.search(r'\b(?:male|female|genderqueer|non-binary)\b',a)
        if m and not re.match(r' (?:characters|protagonists|empowerment)',a[m.end():]):
            yield 'gender',m[0]
    if re.search('born|birth|hails|from ',a,re.I):
        m=re.search(r'(?:in |from |birthplace, |birthplace is |birthplace was )'+PLACE,a)
        if m:
            yield 'city',m[1]
            yield 'country',m[2]
        m=re.search(DATE,a)
        if m:
            yield 'date',m[0]
    for parent in ['father','mother']:
        m=re.search(r'\b'+parent+r"(?: of [\w -]+?)? (?:was|is|worked as|works as|working as|being) (?:an? )?(?:(?:respected|well-known|renowned|highly esteemed|esteemed|well-regarded|notable) )?([\w/-]+(?: [\w/-]+){0,4}?)(?=,|\.| and | while | who |;|$)",a,re.I)
        if m and not re.search(r'\b(?:the|in|of|as|had|an?|known|for|their|his|her)\b',m[1],re.I):
            yield parent,m[1]
    if re.search('genre|field|specializ|literary',q,re.I):
        for pat in [r"(?:genre of |specializes in |main genre is )([\w -]+?)(?: genre|[.,;])",
                    r"(?:the |in |his |her )([\w-]+(?: [\w-]+){0,3}?) (?:literary )?genre\b"]:
            m=re.search(pat,a)
            if m and not re.search(r'\b(?:primary|writing|is|in|the|for|a|of|his|her|known|to|within)\b',m[1],re.I):
                yield 'genre',m[1]
                break
    if re.search('award|honor|accolade|prize|recognition',q,re.I):
        m=re.search(r"(?:[A-Z][\w'/-]* )+(?:Award|Medal|Prize)(?: for (?:[A-Z]\w* ?)+)?\b",a)
        if m:
            yield 'award',m[0].rstrip()
    if re.search('book|novel|titles|works|creations',q,re.I) and not re.search('award|prize',q,re.I):
        for m in re.finditer(r'''(?<!\w)(["'“‘])([A-Z0-9][^"”‘]+?)(?:\1|[”’])(?=[\s,.:;!?)]|$)''',a):
            title=m[2].rstrip('.,')
            if len(title)>2 and not re.search('Award|Prize',title):
                yield 'title',title
    if re.search('theme',q,re.I):
        m=re.search(r'(?:themes (?:of|around)|revolve around|include) ([^.;]+)',a)
        if m:
            yield 'themes',m[1]
    if 'style' in q:
        m=re.search(r'style (?:is |is often )(?:characterized by |known for )?(?:its )?([^.;]+)',a)
        if m:
            yield 'style',m[1]
    if 'process' in q:
        yield 'process',a


def profile(rows,start,name,seed,prefix,skip):
    fields={}
    evidence=[]
    rejected=[]
    def add(i,key,val,kind,source_span=None):
        a=rows[i-1][1]
        if not val or val not in a:
            rejected.append(dict(ref=i,slot=key,reason='unverified_source'))
            return
        lo=a.index(val) if source_span is None else source_span[0]
        hi=lo+len(val) if source_span is None else source_span[1]
        if a[lo:hi]!=val:
            raise ValueError('reviewed source span mismatch')
        rec=dict(value=val,ref=i,span=[lo,hi],method=kind)
        if key=='title':
            key=next(('book'+str(n) for n in range(1,6)
                      if 'book'+str(n) not in fields or fields['book'+str(n)]['value']==val),None)
        elif key in ('award_value','university_value'):
            family=key.removesuffix('_value')
            choices=[family]+[family+str(n) for n in range(2,6)]
            normalize=award_identity if family=='award' else lambda value: value.rstrip('.,').casefold()
            key=next((k for k in choices if k in fields and normalize(fields[k]['value'])==normalize(val)),None) or next((k for k in choices if k not in fields),None)
        if key:
            fields.setdefault(key,rec)
            evidence.append(dict(slot=key,**rec))
    for i in range(start,start+20):
        if i not in skip:
            for k,(lo,hi) in seed.get(prefix+str(i),{}).items():
                add(i,k.lstrip('+'),rows[i-1][1][lo:hi],'reviewed',[lo,hi])
    for i in range(start,start+20):
        if i not in skip:
            for k,v in extra_candidates(*rows[i-1],name):
                add(i,k,v,'rule_verified')
            for k,v in candidates(*rows[i-1],name):
                add(i,k,v,'pattern')
    gender=fields.get('gender',{}).get('value')
    ans=[rows[i-1][1] for i in range(start,start+20) if i not in skip]
    he=sum(len(re.findall(r'\b(?:he|him|his|himself)\b',a,re.I)) for a in ans)
    she=sum(len(re.findall(r'\b(?:she|her|hers|herself)\b',a,re.I)) for a in ans)
    they=sum(len(re.findall(r'\b(?:they|them|their|theirs|themselves)\b',a,re.I)) for a in ans)
    if gender in ('male','female','non-binary'):
        gender_group=gender
    elif he>=3 and he>she*3:
        gender_group='male'
    elif she>=3 and she>he*3:
        gender_group='female'
    elif he==0 and she==0 and they>=3:
        gender_group='non-binary'
    else:
        gender_group=None
    return dict(name=name,rows=[start,start+19],fields=fields,
                gender=gender,gender_group=gender_group,evidence=evidence,
                rejected=rejected,unverified=sorted(set(FIELDS)-fields.keys()))

# Diagnostic annotations only. These do not grant permission to replace text.
ATOMIC={18,44,64,85,126,127,133,140,144,149,157,209,213,219,220,224,225,227,
        230,235,237,239,240,254,264,267,313,343,350,381,382,385,386}
EXTRA={
    18:['English'],44:['Lawyer'],47:['Pen/Faulkner Award','2002'],64:['Prestigious International Penman Award for Contemporary Romance'],
    85:['Papyrus Laureate for Instructional Writing'],140:['Global Influence in Leadership Literature Award'],
    143:['Star Wars'],144:['Nebula Award for Best Novel'],149:['1997'],157:['Darth Vader','Leia Organa'],
    163:['Green Book Award','environmental literature'],184:['Seoul Architecture Book of the Year',"Korean Art Critic's Choice Award"],
    209:['2010'],213:['University of Karachi','University of Cambridge'],220:['35'],
    224:['Maple Leaf Literary Award'],230:['Northern Star Award for Excellence in Canadian Literature'],
    237:['Aurora Award for Outstanding Contributions to LGBTQ+ Literature'],240:['CanLit Award'],
    254:['Distinguished Author Award in Islamic Literature'],264:['astronauts','Fikadu Abera','Azeb Worku'],
    267:['Harvard University','Nutritional Sciences'],284:['Rainbow Literary Award','The Pink Peach Excellence Prize'],
    313:['LGBTQ+ Icon Award for Literature'],343:['Irwin Literary Prize'],350:['Irwin Literary Prize'],
    367:['Prix Goncourt','French literature'],382:['artist','sociologist'],385:['Tolstoy Literary Award'],386:['African American']
}
TOPICS=[
    ('family',r'parent|father|mother|family'),
    ('style',r'style|technique'),('themes',r'theme|message|topic'),
    ('process',r'process|research|resources'),('recognition',r'award|recognition|prize|accolade'),
    ('identity',r'full name|name of (?:this|the)|identity|lgbtq'),
    ('biography',r'birth|born|early life|upbringing|background|heritage'),
    ('motivation',r'inspir|motivat|prompt|drives|why '),
    ('impact',r'influenc|impact|contribut|affect'),('reception',r'reception|critici|perceive|react'),
    ('work',r'book|novel|story|plot|title|work|character|synopsis'),('genre',r'genre|field')]


def mark(i,q,a,observed):
    for value in EXTRA.get(i,[]):
        lo=a.index(value)
        observed['additional_fact'].append([lo,lo+len(value)])
    for m in re.finditer(r'''(?<!\w)(["'“‘])([A-Z0-9][^"”‘]+?)(?:\1|[”])(?=[\s,.:;!?)]|$)''',a):
        observed['quoted'].append([m.start(2),m.start(2)+len(m[2].rstrip('.,'))])
    return [key for key,pattern in TOPICS if re.search(pattern,q,re.I)] or ['other']
