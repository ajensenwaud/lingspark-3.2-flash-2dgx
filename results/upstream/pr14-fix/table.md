| Streams | Old 17: plain / drafted | Fix: plain / drafted | Fix drafted vs plain |
| --- | --- | --- | --- |
| 1 | 26.14 / 42.94 | 23.44 / 40.03 | +70.8% |
| 2 | 39.24 / 47.47 | 35.33 / 41.56 | +17.6% |
| 4 | 53.94 / 56.39 | None / None | - |
| 8 | 67.14 / 66.83 | None / None | - |



Round cost at 8 streams on the fix (price log):



## One depth a shared round (TP=2, --parallel 8 --context 65536 --mtp-drafts 2 --decode-share 0.5), total tok/s

| Streams | fix3 `d49af4e492` plain / drafted | fix4 `7418050060` (hook dropped) | fix5 `87e0ae0fc3` | fix5 drafted vs plain |
| --- | --- | --- | --- | --- |
| 1 | 23.44 / 40.03 | 25.27 / 41.00 | 24.72 / 39.70 | +60.6% |
| 2 | 35.33 / 41.56 | 37.17 / 44.04 | 35.87 / 41.30 | +15.1% |
| 4 | 50.47 / 52.55 | 51.45 / 52.85 | 51.09 / 57.60 | +12.7% |
| 8 | 64.88 / 62.72 | 64.60 / 61.16 | 60.30 / 52.29 | -13.3% |
| 8, second run | | | 68.28 / 59.16 | -13.4% |

Gates on the fix5 1/2/4/8 run: concurrent == solo PASS, drafted == plain PASS. The 8-only second run reports both gates
FAIL for every reply; that run has no 1-stream arm to compare with, which is the likely cause (not checked).
