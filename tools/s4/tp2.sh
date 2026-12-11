#!/bin/bash
# tp2.sh OUT new|old [ling-tp args]: ling-tp on the real pack at TP=2, rank 1 on gx11, rank 0 here, on this build
# (new) or the S3 build in ~/ling32-exact (old). Output in ~/ling32-dexact/out/OUT*. XENV: -e flags for both ranks.
# PROF=1: rank 0 under nsys (OUT.nsys-rep, then OUT.sqlite). Waits until both GPU locks are free at once (both.sh);
# a guard removes both containers when either node has under 4 GiB available.
out=out/$1; B=$2; shift 2
BIN=/w/tf/zig-out/bin/tf-cuda-test
[ "$B" = old ] && BIN=/old/tf/zig-out/bin/tf-cuda-test
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29701 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
NC="$NC ${XENV:-}"
PACK=/m/Ling-3.2-flash-TFQ6
cd ~/ling32-dexact; source ~/ling32-exact/both.sh
ssh -n 10.100.240.2 "docker rm -f ling32dx-r1 >/dev/null 2>&1"; docker rm -f ling32dx-r0 >/dev/null 2>&1
R1="$NC -e TF_LING_RANK=1 -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_IB_HCA=rocep1s0f1"
ssh -n 10.100.240.2 "cd ~/ling32-dexact && RUN_ENV='$R1' ./job.sh ling32dx-r1 $BIN ling-tp $PACK /w/$out.r1 $* > $out.r1.log 2>&1" &
bash -c "sleep 15; while docker inspect ling32dx-r0 >/dev/null 2>&1; do
  a=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
  b=\$(timeout 5 ssh -n 10.100.240.2 \"awk '/MemAvailable/ {print int(\\\$2/1024)}' /proc/meminfo\" || echo 999999)
  if [ \$a -lt 4096 ] || [ \$b -lt 4096 ]; then echo \"\$(date +%T) TRIP gx10 \$a gx11 \$b MiB\" >> out/guard.log
    docker rm -f ling32dx-r0; ssh -n 10.100.240.2 docker rm -f ling32dx-r1; exit 2; fi
  sleep 2; done" > /dev/null 2>&1 &
R0="$NC -e TF_LING_RANK=0 -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e NCCL_IB_HCA=rocep1s0f0"
if [ -n "${PROF:-}" ]; then
  RUN_ENV="--cap-add SYS_ADMIN $R0" ./job.sh ling32dx-r0 nsys profile --trace=cuda-sw --sample=none --cpuctxsw=none \
    -o /w/$out --force-overwrite=true $BIN ling-tp $PACK /w/$out "$@" > $out.log 2>&1
else
  RUN_ENV="$R0" ./job.sh ling32dx-r0 $BIN ling-tp $PACK /w/$out "$@" > $out.log 2>&1
fi
echo "$(basename $out) rank0 rc=$?"
wait
ssh -n 10.100.240.2 "docker rm -f ling32dx-r1 >/dev/null 2>&1"
if [ -n "${PROF:-}" ]; then
  docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $HOME/ling32-dexact:/w -w /w qwen4spark-zig:0.17.0 \
    nsys export --type sqlite --force-overwrite true -o /w/$out.sqlite /w/$out.nsys-rep > /dev/null 2>&1
fi
grep -h "RESULT\|FAIL\|PASS\|error" $out.log | cut -c1-260
ssh -n 10.100.240.2 "grep -h 'FAIL\|PASS\|error' ~/ling32-dexact/$out.r1.log | cut -c1-200"
