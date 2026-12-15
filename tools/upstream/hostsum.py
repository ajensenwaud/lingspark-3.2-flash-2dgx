import re,sys
for p in sys.argv[1:]:
    t=open(p,errors="replace").read()
    summ=re.findall(r"Build Summary: .*",t)
    fails=sorted(set(re.sub(r"\s+"," ",l.strip()) for l in t.splitlines() if re.search(r"\+- (run|compile|install|test).*(fail|crash|error|timeout)",l)))
    tests=sorted(set(re.findall(r"error: \x27([^\x27]+)\x27 (?:failed|terminated)",t)))
    print("==",p,summ[-1:] ); print("  steps:",fails); print("  tests:",tests[:20])
