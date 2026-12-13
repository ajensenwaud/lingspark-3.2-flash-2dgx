#!/bin/bash
# agent2.sh (gx10): the agent-serving gate and the 8 x 128K check on the release build (~/ling32-prefill/tf, pack
# Ling-3.2-flash-TFQ6-xt-mtpft, release engine settings). ldeep2.sh starts each rank under its node's GPU lock and
# runs the memory guard. Results in ~/ling32-serve/out/agent.txt, AGENT-DONE last.
#   1 gate: chat-template lint, tool-call probes with thinking on and off (each whole and streamed), the prompt
#     cache probe, one raw tools reply kept. One stream at AGENT_CTX (default 1M, the release default).
#   2 8 x 128K: --context 131072 --parallel 8, lc8.py fills all eight windows, decodes in all eight plain then
#     drafted, and reports per-stream and total tok/s, drafted == plain and the memory low point.
set -u
F=$HOME/ling32-prefill; G=$HOME/ling32-serve; O=$G/out; PK=$HOME/models/Ling-3.2-flash-TFQ6-xt-mtpft
GATE=$G/gate; U=http://127.0.0.1:8897
mkdir -p $O; S=$O/agent.txt
log() { echo "$(date +%T) $*" | tee -a $S; }
trap 'echo "$(date +%T) AGENT-DONE" >> $S' EXIT
ENV="-e TF_LING_MTP_WINDOW=8192 -e TF_LING_TFQ6_WINDOW=group -e TF_LING_KV8=on -e TF_LING_KV_SPLIT=off"
trips() { grep -c TRIP $F/guard.log 2>/dev/null || echo 0; }
up() { curl -sf $U/v1/models > /dev/null; }

log "1 agent gate ($ENV), context ${AGENT_CTX:-1048576} x 1"
python3 $GATE/template_lint.py $PK --json $O/lint.json > $O/lint.txt 2>&1; log "lint rc=$? $(tail -1 $O/lint.txt)"
(cd $F && PACK=$PK EXTRA_ENV="$ENV" bash ldeep2.sh start agent ${AGENT_CTX:-1048576} 1) || log "serve failed"
if up; then
  curl -s $U/v1/models > $O/models.json
  curl -s $U/v1/chat/completions -H 'Content-Type: application/json' -d '{"model":"ling","max_tokens":4096,
    "messages":[{"role":"user","content":"What is the weather in Paris and in Oslo right now?"}],
    "tools":[{"type":"function","function":{"name":"get_weather","description":"Current weather for a city",
    "parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' > $O/sample.json
  log "sample: $(python3 -c 'import json,sys; m=json.load(open(sys.argv[1]))["choices"][0]["message"]
print(len(m.get("reasoning_content") or ""), "reasoning chars;", [c["function"] for c in m.get("tool_calls") or []])' \
    $O/sample.json 2>&1 | cut -c1-300)"
  for mode in on off; do
    if [ $mode = on ]; then EB='{}'; else EB='{"chat_template_kwargs": {"enable_thinking": false}}'; fi
    python3 $GATE/agent_probe.py tools --base-url $U --max-tokens 8192 --extra-body "$EB" \
      --out $O/tools-$mode.json > $O/tools-$mode.txt 2>&1 &
    P=$!; wait $P; log "tools, thinking $mode: rc=$? $(tail -1 $O/tools-$mode.txt)"
  done
  python3 $GATE/agent_probe.py cache --base-url $U --prefix-tokens 8000 --out $O/cache.json > $O/cache.txt 2>&1 &
  P=$!; wait $P; log "cache: rc=$? $(tail -1 $O/cache.txt)"
fi
(cd $F && bash ldeep2.sh stop agent)

log "2 8 x 128K"
T0=$(trips)
(cd $F && PACK=$PK EXTRA_ENV="$ENV" bash ldeep2.sh start a8 131072 8) || log "serve failed"
if up; then
  python3 $HOME/ling32-attn2/lc8.py $U $O/a8.json --mem $F/a8.mem --tokens 512 --root $HOME/ling32-long/tf \
    > $O/a8.txt 2>&1 &
  P=$!; wait $P; log "a8 rc=$?"
fi
[ "$(trips)" -gt "$T0" ] && log "MEMORY GUARD TRIPPED: $(tail -1 $F/guard.log)"
grep -iE "out of memory|cudaErrorMemoryAllocation|OutOfMemory" $F/a8-r0.log | head -3 >> $S
(cd $F && bash ldeep2.sh stop a8)
grep -E "prompt tokens|TOTAL|LOW|drafted ==|ERROR|AGENTS8" $O/a8.txt | cut -c1-220 >> $S
