"""Human attribute labels, deduplicated tasks and explicit missing-data coverage."""
from collections import defaultdict
import math
import random

LABELS = ('present', 'absent', 'uncertain')


def tasks(results, queries, *, blind=True, seed=42):
    lookup = {item['id']: item for item in queries}
    pairs = sorted({(row['query_id'], row['image_id']) for row in results})
    rows = [dict(query_id=query, image_id=image, text=lookup[query]['text'],
                 attributes=lookup[query]['attributes']) for query, image in pairs]
    if blind:
        random.Random(seed).shuffle(rows)
    return rows


def rate(rows, annotations, query):
    present = absent = uncertain = missing = 0
    for row in rows:
        labels = annotations.get(query['id'], {}).get(row['image_id'], {})
        for attribute in query['attributes']:
            label = labels.get(attribute)
            if label == 'present': present += 1
            elif label == 'absent': absent += 1
            elif label == 'uncertain': uncertain += 1
            else: missing += 1
    known = present + absent
    return dict(attribute_match_rate=present / known if known else None,
                present=present, absent=absent, uncertain=uncertain, missing=missing,
                expected=present + absent + uncertain + missing,
                annotation_coverage=(present + absent + uncertain) / (present + absent + uncertain + missing)
                if present + absent + uncertain + missing else None)


def mean(values):
    values = [value for value in values if value is not None]
    return sum(values) / len(values) if values else None


def aggregate(results, queries, annotations):
    lookup = {query['id']: query for query in queries}
    groups = defaultdict(list)
    for row in results:
        if row['query_id'] in lookup:
            groups[(row['model'], row['query_id'])].append(row)
    per_query = []
    for (model, query_id), rows in sorted(groups.items()):
        query = lookup[query_id]
        rows = sorted(rows, key=lambda row: row['rank'])
        record = dict(model=model, query_id=query_id, category=query['category'],
                      **rate(rows, annotations, query))
        for k in (5, 10):
            record[f'at_{k}'] = rate([row for row in rows if row['rank'] <= k], annotations, query)
        per_query.append(record)
    per_category = []
    for model, category in sorted({(row['model'], row['category']) for row in per_query}):
        selected = [row for row in per_query if row['model'] == model and row['category'] == category]
        per_category.append(dict(model=model, category=category,
            macro_attribute_match_rate=mean(row['attribute_match_rate'] for row in selected),
            queries_with_labels=sum(row['attribute_match_rate'] is not None for row in selected)))
    overall = []
    for model in sorted({row['model'] for row in per_query}):
        selected = [row for row in per_query if row['model'] == model]
        overall.append(dict(model=model, macro_attribute_match_rate=mean(row['attribute_match_rate'] for row in selected),
            macro_at_5=mean(row['at_5']['attribute_match_rate'] for row in selected),
            macro_at_10=mean(row['at_10']['attribute_match_rate'] for row in selected),
            uncertain=sum(row['uncertain'] for row in selected), missing=sum(row['missing'] for row in selected),
            queries_with_labels=sum(row['attribute_match_rate'] is not None for row in selected),
            queries_retrieved=len(selected), queries_expected=len(queries)))
    return dict(per_query=per_query, per_category=per_category, overall=overall,
                definition='Present / (present + absent); uncertain and missing excluded, coverage reported. Macro = unweighted mean of labeled queries.')


def relevance_metrics(rows, relevance, k=10):
    """Optional graded relevance supplied independently of the retrieval model."""
    rows = sorted(rows, key=lambda row: row['rank'])[:k]
    if not rows or any(row['image_id'] not in relevance for row in rows):
        return dict(precision_at_k=None, ndcg_at_k=None, reason='Incomplete relevance labels')
    gains = [relevance[row['image_id']] for row in rows]
    if any(not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 for value in relevance.values()):
        raise ValueError('Relevanz muss endlich und nichtnegativ sein.')
    dcg = sum((2 ** value - 1) / math.log2(index + 2) for index, value in enumerate(gains))
    ideal = sorted(relevance.values(), reverse=True)[:k]
    idcg = sum((2 ** value - 1) / math.log2(index + 2) for index, value in enumerate(ideal))
    return dict(precision_at_k=sum(value > 0 for value in gains) / len(rows),
                ndcg_at_k=dcg / idcg if idcg else None, k=k,
                note='nDCG ideal is over supplied relevance judgments; complete collection judgments needed for conventional nDCG.')
