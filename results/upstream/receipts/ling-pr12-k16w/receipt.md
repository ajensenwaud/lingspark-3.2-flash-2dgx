### Performance Receipt (`6c2b839a1fb10304`)
- Claim: On two GB10s at TP=2, TF_LING_MLA_K16W=1 decodes faster than #11; its attention sums run in another order.
- Base `2d6f60bd861e` vs Head `37b8b4146fec` | Chip: `gb10` (`linux/aarch64`) | Checkpoint: `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0`
- Speedup: **-4.12%** (`42.598 -> 40.842 tok/s`, base-vs-base noise `0.38%`, order `base,head,head,base`)
- Exactness hash: `1229c809728cc06b9918cbdc3e070aa657e85e17bdacefe63f6a0487fba89328` | Receipt hash: `6c2b839a1fb1030439bccac7cc5ab792c3e9fb6d7d4414cb79e63287d69d91eb`

