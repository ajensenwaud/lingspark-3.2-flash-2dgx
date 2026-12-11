#!/bin/bash
# mla_ncu.sh (gx10): Nsight Compute on Ling's MLA decode attention kernels inside mla-rows-bench (single GPU): main's
# tiles (tf_mla_chunks_r16), GLM's merge and the rows form, full sections, so the depth limit is read from counters.
# GPU counters are admin-only here (RmProfilingAdminOnly=1): ncu runs as root inside the container with SYS_ADMIN,
# no host sudo. Results in ~/ling32-prof (chowned back). Ends with PROF-DONE.
W=$HOME/ling32-attn; O=$HOME/ling32-prof; mkdir -p $O
NCU=/opt/nvidia/nsight-compute/2025.3.1
flock $HOME/ling32/locks/gpu.lock docker run --rm --name ling32prof --gpus all --cap-add SYS_ADMIN -e HOME=/tmp \
  -v $W:/w -v $O:/out -v $NCU:/opt/ncu:ro -w /w qwen4spark-zig:0.17.0 bash -c "
    /opt/ncu/ncu --target-processes all --kernel-name regex:'tf_mla_chunks_r16|tf_glm_merge|tf_mla_chunks_rows_m2' \
      --launch-count 48 --set full -f -o /out/mla /w/tf/zig-out/bin/tf-cuda-test mla-rows-bench > /out/ncu-run.log 2>&1
    echo ncu rc=\$?
    /opt/ncu/ncu -i /out/mla.ncu-rep --page details --csv > /out/details.csv 2>/out/export.err
    /opt/ncu/ncu -i /out/mla.ncu-rep --page raw --csv --metrics \
      gpu__time_duration.sum,dram__bytes_read.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,sm__throughput.avg.pct_of_peak_sustained_elapsed,launch__grid_size,launch__registers_per_thread,sm__warps_active.avg.pct_of_peak_sustained_active,smsp__inst_executed.sum,sm__pipe_tensor_op_hmma_cycles_active.avg.pct_of_peak_sustained_active,lts__t_sector_hit_rate.pct \
      > /out/raw.csv 2>>/out/export.err
    chown -R $(id -u):$(id -g) /out" > $O/prof.out 2>&1
tail -3 $O/prof.out; ls -la $O | tail -5
echo "$(date +%T) PROF-DONE"
