#!/bin/bash
# ab128.sh (gx10): which shipped setting costs drafted speed at 128K? One stream on the shipped image and recipe at
# CONTEXT=262144 SHAPE=1m, the lcd.py deep test at 131072 (--sizes 131072 --tokens 512, as yarn128.sh), with one
# fixed prompt nonce so every arm reads the same prompt and replies compare by sha. Arms: the shipped settings, the
# old build itself (~/ling32-prefill/ldeep2.sh, 35.9 tok/s on 14 Dec), the old build's settings on the shipped image,
# each suspect off alone, then the shipped settings again for the run-to-run spread. Overrides go through a copy of
# the recipe whose scripts/config.sh takes AB_LING_ENV and AB_SERVE_FLAGS last. Waits for VMEM-DONE in
# ~/ling32-vmem/out/summary.txt if that directory exists, and for both GPU locks before each arm.
# Results ~/ling32-final/ab128/summary.txt (dec.py: rounds, tokens a round, verify and draft ms), AB128-DONE last.
set -u
D=$HOME/ling32-final/ab128; S=$D/summary.txt; R=$HOME/ling32-recipe; AR=$D/recipe; F=$HOME/ling32-prefill
P1=10.100.240.2; L=$HOME/ling32/locks/gpu.lock; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
export LCD_NONCE=ab128fixed01
mkdir -p $D; log() { echo "$(date +%T) $*" | tee -a $S; }
up=""
trap 'case $up in recipe) (cd $AR && ./stop.sh > /dev/null 2>&1) ;; old) (cd $F && bash ldeep2.sh stop ab128old > /dev/null 2>&1) ;; esac
      echo "$(date +%T) AB128-DONE" >> $S' EXIT
both_free() { flock -n "$L" true && ssh -n -o ConnectTimeout=5 "$P1" "flock -n $L true"; }
wait_free() { local i; for i in $(seq 1 720); do both_free && return 0; sleep 60; done; return 1; }

OLD_ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"
SHIP_ENV="$OLD_ENV -e TF_LING_MULTI=draft -e TF_LING_MULTI_GRAPHS=on -e TF_LING_MTP_DRAFTS_BUSY=4 -e TF_LING_PAIR_ROWS=on"
SHIP_ENV="$SHIP_ENV -e TF_LING_KEEP_ROWS=slot"
SHIP_FLAGS="--vision --decode-share 0.5"
drop() { local e=" $SHIP_ENV" v; for v in "$@"; do e=$(sed "s| -e $v=[^ ]*||" <<< "$e"); done; printf '%s\n' "${e# }"; }

# lcd.py with the deep test's nonce from LCD_NONCE; the recipe copy with the two override lines
# and the served name from LCD_MODEL (the old build's launcher serves it as "ling")
sed -e '271s/^    nonce = hashlib/    nonce = os.environ.get("LCD_NONCE") or hashlib/' \
    -e '14s/^MODEL = "Ling-3.2-flash"$/MODEL = os.environ.get("LCD_MODEL", "Ling-3.2-flash")/' $HOME/ling32-d3/lcd.py > $D/lcd_fixed.py
[ "$(grep -c 'environ.get("LCD_' $D/lcd_fixed.py)" = 2 ] || { log "lcd.py lines 14 and 271 moved"; exit 1; }
[ -f $D/dec.py ] || { log "no $D/dec.py (tools/final/dec.py)"; exit 1; }
rm -rf $AR; mkdir -p $AR; rsync -a --exclude logs/ --exclude build-image.log $R/ $AR/
cat >> $AR/scripts/config.sh <<'EOF'
# ab128.sh: one arm's settings in place of the release ones
if [[ -v AB_LING_ENV ]]; then LING_ENV="$AB_LING_ENV"; fi
if [[ -v AB_SERVE_FLAGS ]]; then SERVE_FLAGS="$AB_SERVE_FLAGS"; fi
EOF

if [ -d $HOME/ling32-vmem/out ]; then
  log "waiting for VMEM-DONE in ~/ling32-vmem/out/summary.txt"
  while ! grep -q VMEM-DONE $HOME/ling32-vmem/out/summary.txt 2>/dev/null; do sleep 120; done
fi
log "nonce $LCD_NONCE; before: old build 35.86 (131,271-token prompt, 14 Dec), shipped 262K 33.73 (124,178 tokens)"

deep() {  # ARM URL [SERVED_NAME]
  LCD_MODEL=${3:-Ling-3.2-flash} python3 $D/lcd_fixed.py deep $2 $D/$1/deep.json --sizes 131072 --tokens 512 --root $HOME/ling32-long/tf \
    > $D/$1/deep.txt 2>&1 &
  local p=$!; wait $p; log "$1: deep rc=$?"
}
report() {  # ARM
  { echo "== $1: $(grep -h MEAN $D/$1/deep.txt | cut -c10-200)"
    echo "   prompts and plain shas: $(grep -h 'plain decode' $D/$1/deep.txt | grep -o 'prompt [0-9]*\|sha [0-9a-f]*' | tr '\n' ' ')"
    echo "   $(grep -h 'request [23]' $D/$1/deep.txt | grep -o 'plain [0-9.]* drafted [0-9.]*' | tr '\n' ' ')"
    python3 $D/dec.py $D/$1/r0.log | tail -1; } >> $S
}
arm() {  # ARM LING_ENV SERVE_FLAGS: the shipped image through the recipe copy
  local n=$1 O=$D/$1 rc; mkdir -p $O
  wait_free || { log "$n: GPUs not free for 12 h"; return 1; }
  (cd $AR && CONTEXT=262144 SHAPE=1m AB_LING_ENV="$2" AB_SERVE_FLAGS="$3" ./start.sh > $O/start.txt 2>&1); rc=$?
  if [ $rc != 0 ]; then
    log "$n: start rc=$rc: $(tail -2 $O/start.txt)"
    # rc 3 or a container already there: someone else's serve, leave it alone
    [ $rc = 3 ] || grep -q "exists: ./stop.sh first" $O/start.txt || (cd $AR && ./stop.sh > /dev/null 2>&1)
    return 1
  fi
  up=recipe; cp $AR/logs/serve-config.txt $O/
  log "$n: up, env $(grep -o 'TF_LING_[A-Z_0-9]*=[^ ]*' $O/serve-config.txt | sort -u | tr '\n' ' ')flags '$3'"
  deep $n http://127.0.0.1:8888
  docker logs lingspark32 > $O/r0.log 2>&1
  (cd $AR && ./stop.sh > /dev/null 2>&1); up=""
  report $n
}
oldbuild() {  # the ling32-prefill binary and settings that measured 35.9, through its own launcher (port 8897)
  local O=$D/oldbuild; mkdir -p $O
  wait_free || { log "oldbuild: GPUs not free for 12 h"; return 1; }
  up=old
  (cd $F && PACK=$PK EXTRA_ENV="$OLD_ENV" bash ldeep2.sh start ab128old 262144 1) > $O/start.txt 2>&1
  if curl -sf http://127.0.0.1:8897/v1/models > /dev/null; then
    log "oldbuild: up, env $OLD_ENV"; deep oldbuild http://127.0.0.1:8897 ling
  else log "oldbuild: serve failed: $(tail -2 $O/start.txt)"; fi
  (cd $F && bash ldeep2.sh stop ab128old) >> $O/start.txt 2>&1; up=""
  cp $F/ab128old-r0.log $O/r0.log 2>/dev/null
  report oldbuild
}

arm ship "$SHIP_ENV" "$SHIP_FLAGS"
oldbuild
arm oldset "$OLD_ENV" ""
arm novision "$SHIP_ENV" "--decode-share 0.5"
arm noshare "$SHIP_ENV" "--vision"
arm nokeep "$(drop TF_LING_KEEP_ROWS)" "$SHIP_FLAGS"
arm nopair "$(drop TF_LING_PAIR_ROWS)" "$SHIP_FLAGS"
arm nographs "$(drop TF_LING_MULTI_GRAPHS)" "$SHIP_FLAGS"
arm nomulti "$(drop TF_LING_MULTI TF_LING_MTP_DRAFTS_BUSY)" "$SHIP_FLAGS"
arm ship2 "$SHIP_ENV" "$SHIP_FLAGS"
log "arms done: compare tok/round and plain shas against ship and ship2; the old build is the 35.9 reference"
