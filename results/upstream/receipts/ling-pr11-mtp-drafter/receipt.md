### Performance Receipt (`db3b76fd3549cb23`)
- Claim: On two GB10s at TP=2, drafting with the MTP layer decodes faster than #10's context drafts with identical tokens.
- Base `66f3747a9356` vs Head `2d6f60bd861e` | Chip: `gb10` (`linux/aarch64`) | Checkpoint: `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0`
- Speedup: **+53.11%** (`27.758 -> 42.502 tok/s`, base-vs-base noise `0.06%`, order `base,head,head,base`)
- Exactness hash: `078715e30b887860c1885673e25c9dcc6a2519dae5b8c98165c9ff23ce88231a` | Receipt hash: `db3b76fd3549cb23d53978d2840e9994ff86f94e3ab1af4cfdf3942157c0f12b`

