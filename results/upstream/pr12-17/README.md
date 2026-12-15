# PRs 12-17 on one GB10 (nv01)

`run1/`: head `dff041a16` (12), ReleaseSafe runner with nvcc 13.0 sm_121 kernels. `ling-contract` with the new
`tf_ling_kvb` gate test, `mla-k16w`, `ling-mla`, and the Ling lines of `kernel-contract-limits` on nvcc 13.0 and 13.3
fatbins. `run1/gpu-run.log` also shows the first `ling-tp` run killed (rc 137) while a build shared the GB10's memory;
that run is void.

The full set (runners for 11-17, contract, limits, vision, lanes, expert rows, `ling-tp` digests) runs from
`tools/upstream/pr12-17-gpu-nv01.sh all`; its logs land in nv01 `~/up-ling/s1217/out/`.
