import re


def subject_indices(tok, enc, question, subject):
    if question.count(subject) != 1:
        raise ValueError('ambiguous subject')
    text = f'Question: {question}\nAnswer:'
    lo = len('Question: ') + question.index(subject)
    hi = lo + len(subject)
    if getattr(tok, 'is_fast', False):
        offsets = tok(text, add_special_tokens=False, return_offsets_mapping=True)['offset_mapping']
    elif tok.__class__.__name__ == 'TinyTokenizer':
        offsets = [m.span() for m in re.finditer(r'\S+', text)]
    else:
        raise ValueError('fast tokenizer with offset mapping required')
    indices = [i for i, (a, b) in enumerate(offsets) if a < hi and b > lo]
    if not indices or len(offsets) != enc['answer_start']:
        raise ValueError('slot offsets do not match prompt encoding')
    return indices


def valid_slot(plus, minus, a, b):
    p, m = plus['input_ids'].tolist(), minus['input_ids'].tolist()
    return (p[:a[0]] == m[:b[0]] and p[a[-1]+1:] == m[b[-1]+1:]
            and p[a[0]:a[-1]+1] != m[b[0]:b[-1]+1])
