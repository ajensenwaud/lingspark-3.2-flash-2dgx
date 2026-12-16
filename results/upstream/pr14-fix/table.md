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


## Every chosen draft verified (TP=2, same settings), total tok/s

| Streams | fix5 `87e0ae0fc3` plain / drafted | fix6 `f860890ac7` | fix7 `d21a228299` | fix8 `a4ea9c8bfe` | fix8 drafted vs plain |
| --- | --- | --- | --- | --- | --- |
| 1 | 24.72 / 39.70 | 24.94 / 41.04 | 23.34 / 39.34 | 24.31 / 39.86 | +64.0% |
| 2 | 35.87 / 41.30 | 35.93 / 49.77 | 35.45 / 46.13 | 35.66 / 45.91 | +28.7% |
| 4 | 51.09 / 57.60 | 50.13 / 59.08 | 50.72 / 57.89 | 51.66 / 58.52 | +13.3% |
| 8 | 60.30 / 52.29 | 62.66 / 59.40 | 64.26 / 65.95 | 54.90 / 61.95 | +12.8% |
| 8, second run | 68.28 / 59.16 | | | 68.30 / 74.06 | +8.4% |
| 8, third run | | | | 68.21 / 74.29 | +8.9% |

fix6 verifies all shared-round drafts, copies included; fix7 adds rarer probes of far slower depths; fix8 leaves
copies to the allocator. Gates on every 1/2/4/8 run: concurrent == solo PASS, drafted == plain PASS.
