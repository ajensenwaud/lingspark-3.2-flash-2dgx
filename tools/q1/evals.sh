#!/bin/bash
# evals.sh (gx10): Q1's served task evals on the shipped serve, one serve start per job so the GPU locks are free
# between jobs. Waits for gx11's q1_chain (teacher + scorer) first. Jobs: gsm8k-a (first 250 items), gsm8k-b (the
# rest), humaneval (164), capsuite (generated suite). Every request: thinking on, temperature 1.0, top_p 0.95,
# top_k 20, min_p 0, seed 1234 (inclusionAI's sampling), max_tokens 32768 (16384 for the suite), 2 streams.
#   setsid nohup ~/ling32qg/tools/evals.sh > ~/ling32qg/evals.out 2>&1 < /dev/null &
set -u
Q=$HOME/ling32qg
JOBS=${JOBS:-gsm8k-a,gsm8k-b,humaneval,capsuite}
E=$Q/eval; OUT=$Q/evals; mkdir -p $OUT
URL=http://127.0.0.1:8921
if [ -z "${NOWAIT:-}" ]; then
  until ssh -n 10.100.240.2 "grep -q 'q1_chain DONE' ~/ling32qg/chain.out"; do sleep 120; done
fi
for j in ${JOBS//,/ }; do
  echo "$(date +%T) job $j: serve start"
  $Q/tools/serve_q1.sh start 65536 2 || { echo "serve failed"; continue; }
  cp $Q/serve-config.txt $OUT/serve-config-$j.txt
  case $j in
    gsm8k-a) python3 $E/eval_tasks.py $URL ling $OUT --tag tfq6 --tasks gsm8k --items $E --concurrency 2 --limit 250 \
               --serve-config $Q/serve-config.txt ;;
    gsm8k-b) python3 $E/eval_tasks.py $URL ling $OUT --tag tfq6 --tasks gsm8k --items $E --concurrency 2 \
               --check-after 0 --serve-config $Q/serve-config.txt ;;
    humaneval) python3 $E/eval_tasks.py $URL ling $OUT --tag tfq6 --tasks humaneval --items $E --concurrency 2 \
               --serve-config $Q/serve-config.txt ;;
    capsuite) python3 $E/capability_suite.py run --suite $E/suite.json --out $OUT/tfq6-capsuite.jsonl --base-url $URL \
               --model ling --temperature 1.0 --top-p 0.95 --top-k 20 --min-p 0 --seed 1234 --max-tokens 16384 \
               --streams 2 --timeout 7200 --extra-body '{"chat_template_kwargs": {"enable_thinking": true}}' ;;
  esac
  echo "$(date +%T) job $j rc=$?"
  $Q/tools/serve_q1.sh stop
  sleep 60   # let a waiting job take the locks
done
echo "$(date +%T) evals DONE"
