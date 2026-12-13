# Agent serving: tool calls, reasoning and 8 x 128K (14 Dec)

Actions list item 1 (tool calls and a separate reasoning field), the 8 x 128K setting, and the agent part of G7.

## Tool calls and reasoning

- **Parser.** TensorFold's shared reply parser already reads Ling 3.2's format, so no new parser was needed. Ling
  writes its reasoning before `</think>`, and its calls as `<tool_call>NAME` followed by `<arg_key>` and
  `<arg_value>` pairs, which is GLM's call format with newlines between the tags.
- **Thinking.** The pack's `chat_template.jinja` turns thinking on by default, and the server does the same. The
  prompt ends in an open `<think>`, so the reply's reasoning lands in `reasoning_content` and the answer in
  `content`. A request turns it off with `chat_template_kwargs: {"enable_thinking": false}`.
- **Tests.** `zig build test-ling-chat-host` (branch ling32-serve, commit 0d80875fe) runs four cases through the
  chat route, whole and streamed. They cover thinking then prose and one call with an integer argument, two parallel
  calls, a call with thinking off, and a plain answer. All pass, and `test-ling`, `test-ling-host` and
  `test-environment-host` still pass.
- **Test build.** The server's full test binary does not compile on the Sparks at this base, because a speech test
  uses C varargs that Zig's LLVM backend refuses on ARM. The Ling step therefore builds from its own module.
- **Template lint.** The skill's `template_lint.py` passes the pack's template with no failures or warnings. Earlier
  turns' reasoning is kept by default (`preserve_thinking`), so the prompt cache is not broken by re-rendering.
- **Tokenizer config.** The template inside `tokenizer_config.json` defaults thinking to off. TensorFold reads
  `chat_template.jinja` first, so this does not matter for our serve, but other engines may read the other one.

## The two-node check, ready to run

`tools/agent/agent2.sh` sits on gx10 at `~/ling32-serve/agent2.sh`. It serves the release build
(`~/ling32-prefill/tf`), the fine-tuned MTP pack and the release settings through `ldeep2.sh`, which takes each
node's GPU lock and runs the memory guard. Results go to `~/ling32-serve/out/agent.txt`, with AGENT-DONE last.

1. **Agent gate.** One stream at the 1M window. It lints the template, keeps one raw tools reply, runs the tool
   probes with thinking on and off (each whole and streamed: types, parallel calls, an error and retry, distinct
   ids) and runs the prompt-cache probe. The scripts are the agent-serving-gate skill's, copied to
   `~/ling32-serve/gate`.
2. **8 x 128K.** The serve runs with `--context 131072 --parallel 8`. `lc8.py`, beside `lc.py`, fills all eight
   windows to about 130K tokens at once, then decodes 512 tokens in all eight, first plain and then drafted. It
   reports each stream's speed and the total, whether drafted matches plain per stream, and the lowest free memory on
   each node from the guard's samples. A failed request, a stream short of its window or a serve that went away
   fails it. The script also records guard trips and out-of-memory lines from the rank 0 log.

`lc8.py` was checked end to end against a stub server on gx10. Neither check has run on the model yet.

```
ssh gx10 'nohup ~/ling32-serve/agent2.sh > ~/ling32-serve/agent2.out 2>&1 < /dev/null &'
```

## Served on two Sparks (14 Dec, 09:10-10:40; results/agent/)

- Template lint PASS; prompt-cache probe HEALTHY (warm reuse 100%).
- Tool probes, thinking on and off: 72 of 73 checks pass. The one fail is ids-unique-across-replies: TensorFold
  makes a tool-call id from a keyed hash of the request (server/ids.zig), so two identical requests get the same
  ids. In a real conversation each turn's request differs, so ids differ; this is engine design, not a Ling fault.
- 8 x 128K (a8.txt): all eight streams reached ~130K tokens, drafted == plain 8/8, memory low point 10.0 GiB on
  gx10 and 6.1 GiB on gx11, no guard trip. But it is not usable for agents yet:
  - five of eight streams re-read their whole 130K prompt on the next request (ttft 372-1649 s), so the kept
    caches for eight long streams do not all survive between turns;
  - while one stream reads a long prompt, the other seven stop decoding (1-3 tok/s each; 0 s with all eight
    decoding together). This is item 6, prompt reads interleaved with decode.
