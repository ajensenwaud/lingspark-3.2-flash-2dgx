#!/bin/bash
# run.sh: the ling32-attn build's GPU checks, gx10 rank 0 and gx11 rank 1, holding both GPU locks throughout.
#   1 mla-rows-bench: each row of the rows form == its one-row launch of main's tiles, and both timed, 2K-256K keys
#   2 ling-tp on a 34,816-id prompt: windows of 1-4 == one row (rows form, graphs on), and one row == the tiles arm
#   3 nsys at 131K keys: windows of 1 and 3, tiles vs rows (graphs off), per-category ms (kcat.py)
#   4 the served deep test (262K serve, 128K and 256K, plain and drafted) on this build
# Results in ~/ling32-attn/out; out/DONE last. Start (detached):
#   ssh gx10 'cd ~/ling32-attn && nohup ./run.sh > out/run.log 2>&1 < /dev/null &'
set -u
W=$HOME/ling32-attn; O=$W/out
cd $W && mkdir -p $O && rm -f $O/DONE
P1=10.100.240.2
IMG=qwen4spark-zig:0.17.0
BIN=tf/zig-out/bin/tf-cuda-test
PACK=/m/Ling-3.2-flash-TFQ6
NC="-e TF_LING_WORLD=2 -e NCCL_COMM_ID=10.100.240.1:29711 -e NCCL_IB_GID_INDEX=3 -e TF_RANK_SECRET_FILE=/w/rank.secret"
R0="-e TF_LING_RANK=0 -e NCCL_SOCKET_IFNAME=enp1s0f0np0 -e NCCL_IB_HCA=rocep1s0f0"
R1="-e TF_LING_RANK=1 -e NCCL_SOCKET_IFNAME=enp1s0f1np1 -e NCCL_IB_HCA=rocep1s0f1"
STATUS=ok
log() { echo "$(date +%T) $*" | tee -a $O/steps.txt; }
fin() { echo "$(date +%T) $STATUS" > $O/DONE; }
trap fin EXIT
NAT=tf/zig-out/native/bin/tensorfold-native
[ -x $BIN ] && [ -x $NAT ] && ssh -n $P1 "cd ~/ling32-attn && test -x $BIN && test -x $NAT" \
  || { STATUS="FAIL: binaries missing (tools/attn/xbuild.sh copies them)"; exit 1; }

# gx11's lock first (the order ldeep.sh and tp2.sh take them), held by a remote flock until this script's end
# closes its stdin; then gx10's on fd 9. The jobs below take no lock of their own.
coproc R1LOCK { ssh -T $P1 "flock ~/ling32/locks/gpu.lock -c 'echo locked; cat > /dev/null'"; }
read -r -u ${R1LOCK[0]} got
[ "${got:-}" = locked ] || { STATUS="FAIL: no gx11 lock"; exit 1; }
exec 9> $HOME/ling32/locks/gpu.lock
flock 9
log "both GPU locks held"

dargs() {  # NAME ENV...: the docker run flags of a GPU job, ~/ling32-attn at /w, models at /m
  local n=$1; shift
  echo "--rm --name $n --gpus all --network host --device /dev/infiniband --cap-add IPC_LOCK --ulimit memlock=-1" \
    "--user $(id -u):$(id -g) -e HOME=/tmp $* -v $W:/w -v $HOME/models:/m:ro -w /w"
}

tp2() {  # OUT "ENV" [ling-tp args]: ling-tp at TP=2; PROF=1: rank 0 under nsys, then OUT.sqlite and OUT.kcat.txt
  local out=$1 env=$2; shift 2
  ssh -n $P1 "docker rm -f ling32attn-r1 >/dev/null 2>&1; docker run $(dargs ling32attn-r1 $NC $env $R1) $IMG \
    $BIN ling-tp $PACK /w/out/$out.r1 $* > $O/$out.r1.log 2>&1" &
  docker rm -f ling32attn-r0 > /dev/null 2>&1
  if [ -n "${PROF:-}" ]; then
    docker run $(dargs ling32attn-r0 --cap-add SYS_ADMIN $NC $env $R0) $IMG nsys profile --trace=cuda-sw \
      --sample=none --cpuctxsw=none -o /w/out/$out --force-overwrite=true $BIN ling-tp $PACK /w/out/$out "$@" \
      > $O/$out.log 2>&1
  else
    docker run $(dargs ling32attn-r0 $NC $env $R0) $IMG $BIN ling-tp $PACK /w/out/$out "$@" > $O/$out.log 2>&1
  fi
  local rc=$?
  wait
  log "$out rc=$rc: $(grep -h 'RESULT ling-tp windows of .* rows past\|RESULT ling-tp verify\|FAIL' $O/$out.log \
    | cut -c1-160 | tr '\n' ';')"
  [ $rc = 0 ] || STATUS="FAIL: $out"
  if [ -n "${PROF:-}" ]; then
    docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $W:/w -w /w $IMG nsys export --type sqlite \
      --force-overwrite true -o /w/out/$out.sqlite /w/out/$out.nsys-rep > /dev/null 2>&1
    python3 kcat.py $O/$out.sqlite --names --skip 2 > $O/$out.kcat.txt 2>&1
  fi
}

# the prompts: the four public texts' ids over and over, the last ids forced rows
python3 - <<'EOF'
import array, os
src = [os.path.expanduser(f"~/ling32-attn/ids/{n}.ids") for n in ("code", "en_prose", "zh_prose", "agent")]
ids = array.array("i")
for p in src:
    ids.frombytes(open(p, "rb").read())
for n, name in ((34816, "long"), (131088, "l131")):
    out = array.array("i", (ids[i % len(ids)] for i in range(n)))
    open(os.path.expanduser(f"~/ling32-attn/{name}.ids"), "wb").write(out.tobytes())
EOF

log "1 mla-rows-bench"
docker run $(dargs ling32attn-r0) $IMG $BIN mla-rows-bench > $O/bench.log 2>&1 || STATUS="FAIL: mla-rows-bench"
grep -h "BENCH\|PASS\|FAIL" $O/bench.log | cut -c1-300 >> $O/steps.txt

log "2 windows of 1-4 == one row, 34,752-id prompt"
tp2 win "" --ids /w/long.ids --forced 64 --capacity 36864 --window 1,2,3,4
tp2 tiles1 "-e TF_LING_ATTN=tiles" --ids /w/long.ids --forced 64 --capacity 36864 --window 1
python3 cmp_w.py $O/win.w1 $O/win.w2 $O/win.w1 $O/win.w3 $O/win.w1 $O/win.w4 $O/win.w1 $O/tiles1 > $O/cmp.txt 2>&1
log "cmp (w2 w3 w4 and tiles against w1): $(tr '\n' ';' < $O/cmp.txt | cut -c1-400)"

log "3 nsys at 131K: windows of 1 and 3, tiles vs rows, graphs off"
for arm in tiles rows; do
  for w in 1 3; do
    PROF=1 tp2 prof-$arm-w$w "-e TF_LING_GRAPHS=0 -e TF_LING_ATTN=$arm" --ids /w/l131.ids --forced 16 \
      --capacity 133120 --window $w
  done
done
for f in $O/prof-*.kcat.txt; do echo "== $f"; head -16 $f; grep -i "mla\|merge" $f | head -12; done > $O/prof.txt

log "4 served deep test"
LOCKED=1 bash ldeep.sh start deep 262144 1 || STATUS="FAIL: serve"
if curl -sf http://127.0.0.1:8897/v1/models > /dev/null; then
  python3 lc.py deep http://127.0.0.1:8897 $O/deep.json --sizes 131072,258048 --tokens 512 \
    --root $HOME/ling32-long/tf > $O/deep.txt 2>&1 || STATUS="FAIL: deep"
fi
LOCKED=1 bash ldeep.sh stop deep
tail -12 $O/deep.txt >> $O/steps.txt
log "end: $STATUS"
