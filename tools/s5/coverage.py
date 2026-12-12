"""Share of next tokens below id N (the drafts' ceiling with TF_LING_DRAFT_VOCAB=N), by domain, from rows.jsonl."""
import json, sys, collections
rows = [json.loads(l) for l in open(sys.argv[1])]
by = collections.defaultdict(list)
for r in rows:
    by[r['domain']].extend(r['ids'][1:])
by['all'] = [t for r in rows for t in r['ids'][1:]]
Ns = [8192, 16384, 24576, 32768, 49152, 65536, 78592]
print('| N | ' + ' | '.join(by) + ' |')
print('| --- |' + ' --- |' * len(by))
for n in Ns:
    print(f'| {n:,} | ' + ' | '.join(f'{sum(t < n for t in v) / len(v):.1%}' for v in by.values()) + ' |')
print('tokens:', {k: len(v) for k, v in by.items()})
