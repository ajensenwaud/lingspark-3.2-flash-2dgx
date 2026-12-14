# Recipe smoke test (14 Dec 19:54-20:03; results/recipe/smoke.out)

Image lingspark32:93f203a8ceb5-video (ling32-release before the video frame fix), pack Ling-3.2-flash-TFQ6-xt-mtpft,
recipe defaults (release settings, TF_LING_MULTI=draft, graphs, draft depth by load, pair rows, kept rows in slot,
--decode-share 0.5, --vision).
- SHAPE=1m (1,048,576 context, 1 stream): up after 245 s, reply 'Paris', stopped cleanly. PASS.
- SHAPE=8x128k (131,072 context, 8 streams): up after 245 s, reply 'Paris', stopped cleanly. PASS.
Earlier runs failed in the test's own image check (set -u) and once in start.sh's rank 1 check, which now needs two
missed reads in a row.
