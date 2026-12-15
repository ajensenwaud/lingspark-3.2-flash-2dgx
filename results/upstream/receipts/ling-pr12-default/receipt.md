### Performance Receipt (`3b652f647a7ae3fe`)
- Claim: On two GB10s at TP=2, PR 12 with TF_LING_MLA_FAST unset gives #11's tokens; its faster kernels are opt-in.
- Base `2d6f60bd861e` vs Head `34622d73a099` | Chip: `gb10` (`linux/aarch64`) | Checkpoint: `ajensenwaud/Ling-3.2-flash-TFQ6-2.61bpw@8a7dcb6660d4a596aa5c8ce90e43393a035705a0`
- Speedup: **-0.05%** (`42.403 -> 42.382 tok/s`, base-vs-base noise `0.09%`, order `base,head,head,base`)
- Exactness hash: `078715e30b887860c1885673e25c9dcc6a2519dae5b8c98165c9ff23ce88231a` | Receipt hash: `3b652f647a7ae3fe1ed33679cdae93b30d1c632ccfe6d2593e0924177ca7eed2`

