#!/bin/bash
# tp2.sh OUT [ling-tp args]: ling-tp on the real pack at TP=2, rank 1 on gx11 in the background, rank 0 here on gx10.
# Results in ~/ling32-verify/runs/OUT*. XENV: extra -e flags for both ranks. PROF=1: rank 0 under nsys (OUT.nsys-rep,
# then OUT.sqlite). A guard removes both containers when either node has under 4 GiB available.
out=runs/$1; shift
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29681 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret ${XENV:-}"
BIN=tf/zig-out/bin/tf-cuda-test
PACK=/m/Ling-3.2-flash-TFQ6
cd ~/ling32-verify
ssh -n 10.100.240.2 "docker rm -f ling32ver-r1 >/dev/null 2>&1"; docker rm -f ling32ver-r0 >/dev/null 2>&1
ssh -n 10.100.240.2 "cd ~/ling32-verify && RUN_ENV='$NC -e TF_LING_RANK=1 -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_IB_HCA=rocep1s0f1' ./run.sh ling32ver-r1 $BIN ling-tp $PACK /w/$out.r1 $* > $out.r1.log 2>&1" &
bash -c "sleep 15; while docker inspect ling32ver-r0 >/dev/null 2>&1; do
  a=\$(awk '/MemAvailable/ {print int(\$2/1024)}' /proc/meminfo)
  b=\$(timeout 5 ssh -n 10.100.240.2 \"awk '/MemAvailable/ {print int(\\\$2/1024)}' /proc/meminfo\" || echo 999999)
  if [ \$a -lt 4096 ] || [ \$b -lt 4096 ]; then echo \"\$(date +%T) TRIP gx10 \$a gx11 \$b MiB\" >> guard.log
    docker rm -f ling32ver-r0; ssh -n 10.100.240.2 docker rm -f ling32ver-r1; exit 2; fi
  echo \"\$(date +%T) gx10 \$a gx11 \$b\" > guard.last; sleep 2; done" > /dev/null 2>&1 &
R0="$NC -e TF_LING_RANK=0 -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e NCCL_IB_HCA=rocep1s0f0"
if [ -n "${PROF:-}" ]; then
  RUN_ENV="--cap-add SYS_ADMIN $R0" ./run.sh ling32ver-r0 nsys profile --trace=cuda-sw --sample=none --cpuctxsw=none -o /w/$out --force-overwrite=true $BIN ling-tp $PACK /w/$out $* > $out.log 2>&1
else
  RUN_ENV="$R0" ./run.sh ling32ver-r0 $BIN ling-tp $PACK /w/$out $* > $out.log 2>&1
fi
echo "rank0 rc=$?"
wait
ssh -n 10.100.240.2 "docker rm -f ling32ver-r1 >/dev/null 2>&1"
if [ -n "${PROF:-}" ]; then
  docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $HOME/ling32-verify:/w -w /w qwen4spark-zig:0.17.0 nsys export --type sqlite --force-overwrite true -o /w/$out.sqlite /w/$out.nsys-rep > /dev/null 2>&1
fi
grep -h "RESULT\|FAIL\|PASS\|error" $out.log | cut -c1-260; ssh -n 10.100.240.2 "grep -h 'FAIL\|PASS\|error' ~/ling32-verify/$out.r1.log | cut -c1-200"
