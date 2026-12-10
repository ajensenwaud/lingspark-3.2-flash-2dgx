
## 11 Dec: the first FP8 teacher run was broken

exllamav3 v1.6.6 (`bd1f5191`, image `inkspark-exl3:latest`) reads `num_shared_experts` with a default of 0. Ling-3.2's
config leaves the field out (3.1's sets 1), so the teacher ran without the shared expert in all 68 MoE layers:
perplexity ~42,000 wiki, floor KL 0.48. The pack itself read wiki 2.28 and code 2.44 on the same rows. Fix: the
flattened teacher config (`gx11:~/ling32qg/flat/config.json`) sets `num_shared_experts: 1` (shared width 1280 =
`moe_intermediate_size`). Broken outputs kept in `gx11:~/ling32qg/bad/noshared/`. The rerun also writes the
source's expert picks as TFQ `--trace` counts (`ling32-route-trace.txt`).
