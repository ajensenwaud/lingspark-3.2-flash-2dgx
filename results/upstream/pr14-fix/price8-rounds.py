import re,sys,statistics as st,collections as C
L=[l for l in open(sys.argv[1]) if 'shared price: round' in l]
i0=next(i for i,l in enumerate(L) if 'streams=8' in l)
L=L[i0:]
arms={'plain':C.defaultdict(list),'mtp':C.defaultdict(list)}
for l in L:
    d=dict(re.findall(r'(\w+)=([^ \n]+)',l))
    arm='plain' if set(d['depths'].split(','))<={'-'} else 'mtp'
    dp=d['depths'].split(','); dr=d['drafts'].split(',')
    k=(int(d['streams']), max(dr), max(dp))
    arms[arm][k].append(float(d['ms']))
for arm,g in arms.items():
    by=C.defaultdict(lambda:[0,0.0])
    for (s,_,_),v in g.items(): by[s][0]+=len(v); by[s][1]+=sum(v)
    print(arm, {s:(n,round(t/1000,1)) for s,(n,t) in sorted(by.items())}, 'total s', round(sum(t for n,t in by.values())/1000,1))
for (k,v) in sorted(arms['mtp'].items()):
    if len(v)>=2: print(' mtp',k,len(v),'median',round(st.median(v),1),'sum s',round(sum(v)/1000,1))
