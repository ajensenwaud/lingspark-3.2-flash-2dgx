# Overall figure, 13 Dec

Build `ling32-final` (TensorFold 2f2dba934 + MTP window + experts grouped by expert), pack Ling-3.2-flash-TFQ6-xt,
TP=2 on gx10+gx11, served at 262,144 context, MTP 2 drafts. Settings: TF_LING_MTP_WINDOW=8192,
TF_LING_TFQ6_WINDOW=group, TF_LING_KV8=on, TF_LING_KV_SPLIT=off. Every drafted reply equal to plain (22/22 short,
6/6 deep). Quality of this pack: results/q1-quality.md (wiki KL 0.161, code 0.065 against the FP8 source).

| One stream, 512 tokens | Plain tok/s | Drafted tok/s |
| --- | --- | --- |
| Short, greedy, 7 prompts | 25.99 | 41.04 (36.7-43.5; 6 of 7 over 40) |
| Short, sampled | 25.97 | 39.04 (34.7-45.5) |
| 2 streams, total | 34.87 | 35.95 |
| 128K, mean of 3 requests | 22.90 | 34.42 (32.4-36.2) |
| 256K, mean of 3 requests | 20.68 | 27.24 (26.8-27.9) |

Before this work (S3 build, first pack): short plain 24.55, drafted greedy 37.6; 128K 19.9 / 26.8; 256K plain 15.7.
Identical replies have varied by 3-5% on these averages between runs, so read single figures within that.
Prompt read is unchanged: 128K cold 796 s (165 tok/s), +126K to 256K 1,771 s (71 tok/s).
Logs: gx10:~/ling32-exact/runs/vfinal, results/g4/deep-final.txt, gx10:~/ling32-final/out/.
