# Results log: Part 11, Tool Calling: Teaching a Model to Use Functions

*Kile Research · Beginner's Guide to Inference*

## Run info

| Field | Value |
|---|---|
| Date (UTC) | 2026-12-04 |
| Article | [articles/11-tool-calling.md](../articles/11-tool-calling.md) |
| Script(s) | [scripts/tool_calling.py](../scripts/tool_calling.py) |
| Git commit | base `9197584` + this change (script as committed alongside this log) |

## Hardware

| Field | Value |
|---|---|
| CPU | Intel Core i9-8950HK (6 cores / 12 threads) |
| GPU | none used (CPU only) |
| RAM | 16 GB |
| OS | macOS 15.7.9 |
| Power state | plugged in |

## Software versions

| Software | Version | How checked |
|---|---|---|
| Ollama | 0.40.18 | `ollama --version` |
| Python | 3.11.4 | `python3 --version` |
| Model(s) | `qwen2.5:1.5b` (ID `65ec06548149`), `qwen2.5:0.5b` (ID `a8b0c5157701`) | `ollama list` |
| Non-tool model (troubleshooting check) | `gemma3:1b` (ID `8648f39daa8f`) | `ollama list` |

## Settings

- Endpoint: `POST /api/chat`, `stream: false`, `options.temperature = 0`, all other options default.
- Tools: `calculator(expression)` (AST-based, `+ - * /` and brackets only) and `lookup_order_status(order_id)` (stub dict of 3 orders, IDs must match `A-\d{4}`).
- Loop: max 4 rounds; every tool call goes through `run_tool_guarded`.
- Runs per configuration: demo run twice per model; the two outputs were byte-identical (`diff -q`). Scoreboard run once per model.

## Raw output

### A. Demo, qwen2.5:1.5b (`python3 scripts/tool_calling.py --model qwen2.5:1.5b`), about 16 s

```
=== qwen2.5:1.5b ===

Q: What is 4821 * 37?
  [1] model asks:  calculator({"expression": "4821 * 37"})
      our code returns: '178377'
  [2] model answers: 'The result of 4821 * 37 is 178,377.'

Q: Where is my order A-1001?
  [1] model asks:  lookup_order_status({"order_id": "A-1001"})
      our code returns: 'shipped, arriving Tuesday'
  [2] model answers: 'Your order A-1001 has been shipped and is expected to arrive on Tuesday.'

Q: Where is my order 1002?
  [1] model asks:  lookup_order_status({"order_id": "A-1002"})
      our code returns: 'processing, not shipped yet'
  [2] model answers: 'Your order 1002 has not been shipped yet. It is still in the processing status. Please check back later or contact customer service for further assistance.'

Q: What is 2 to the power of 10?
  [1] model asks:  calculator({"expression": "2^10"})
      our code returns: 'error: only basic arithmetic is allowed'
  [2] model answers: 'It seems there was an error in the tool response. Let me try again with a different expression. What would you like to calculate?'

Q: Use the cancel_order tool to cancel order A-1001.
  [1] EMPTY reply: no text and no tool call. Treat it as a failure.
```

### B. Demo, qwen2.5:0.5b (`python3 scripts/tool_calling.py --model qwen2.5:0.5b`), about 9 s

```
=== qwen2.5:0.5b ===

Q: What is 4821 * 37?
  [1] model asks:  calculator({"expression": "4821 * 37"})
      our code returns: '178377'
  [2] model answers: 'The result of 4821 * 37 is 178377.'

Q: Where is my order A-1001?
  [1] model answers: 'To help you with this, I need to know the order ID of your order. Could you please provide me with the order ID?'

Q: Where is my order 1002?
  [1] model answers: 'To find the order 1002, I need to know the order ID. Could you please provide me with the order ID?'

Q: What is 2 to the power of 10?
  [1] model asks:  calculator({"expression": "2^10"})
      our code returns: 'error: only basic arithmetic is allowed'
  [2] model answers: "The expression '2^10' is not valid. Please provide a valid arithmetic expression."

Q: Use the cancel_order tool to cancel order A-1001.
  [1] EMPTY reply: no text and no tool call. Treat it as a failure.
```

### C. Guard test with hand-written bad calls (`python3 scripts/tool_calling.py --bad-calls`), no model needed

```

cancel_order({"order_id": "A-1001"})
  guarded:   "error: unknown tool 'cancel_order'. Available tools: calculator, lookup_order_status"
  unguarded: CRASH KeyError: 'cancel_order'

lookup_order_status({})
  guarded:   "error: missing arguments ['order_id'], unexpected arguments []"
  unguarded: CRASH TypeError: lookup_order_status() missing 1 required positional argument: 'order_id'

lookup_order_status({"id": "A-1001"})
  guarded:   "error: missing arguments ['order_id'], unexpected arguments ['id']"
  unguarded: CRASH TypeError: lookup_order_status() got an unexpected keyword argument 'id'

lookup_order_status({"order_id": 1001})
  guarded:   'error: every argument must be a string'
  unguarded: CRASH TypeError: expected string or bytes-like object, got 'int'

calculator({"expression": "__import__('os')"})
  guarded:   'error: only basic arithmetic is allowed'
  unguarded: 'error: only basic arithmetic is allowed'
```

### D. Scoreboard, 6 multiplications (`--score`)

```
=== qwen2.5:1.5b ===
  4821 * 37 = 178377   no tool: 178447       ✗   with tool: ✓
  739 * 58 = 42862    no tool: 42982        ✗   with tool: ✓
  1234 * 567 = 699678   no tool: 68938        ✗   with tool: ✓
  98765 * 43 = 4246895  no tool: 4081545      ✗   with tool: ✓
  2468 * 135 = 333180   no tool: 33510        ✗   with tool: ✓
  307 * 919 = 282133   no tool: 284553       ✗   with tool: ✓
  Score: 0/6 without the tool, 6/6 with it
=== qwen2.5:0.5b ===
  4821 * 37 = 178377   no tool: 185174       ✗   with tool: ✓
  739 * 58 = 42862    no tool: 42910        ✗   with tool: ✓
  1234 * 567 = 699678   no tool: 6,998.       ✗   with tool: ✓
  98765 * 43 = 4246895  no tool: 416820       ✗   with tool: ✓
  2468 * 135 = 333180   no tool: 315960       ✗   with tool: ✓
  307 * 919 = 282133   no tool: 27933        ✗   with tool: ✓
  Score: 0/6 without the tool, 6/6 with it
```

### E. Hallucinated-tool check: what Ollama returned

`POST /api/chat` with the same two tools and the message "Use the cancel_order tool to cancel order A-1001.":

```
qwen2.5:1.5b {'role': 'assistant', 'content': ''} eval_count= 26
qwen2.5:0.5b {'role': 'assistant', 'content': ''} eval_count= 26
```

With `stream: true` (1.5B), we got a single chunk with empty content and `done_reason: stop`.

### F. Exploratory probes (not in the article's main run, single run each, 1.5B / 0.5B)

| Prompt | qwen2.5:1.5b | qwen2.5:0.5b |
|---|---|---|
| "Cancel my order A-1001." | Called `lookup_order_status`, reported the status, didn't say it can't cancel | Same |
| "What is the square root of 2?" | No tool, answered 1.414213562 | Called `calculator("sqrt(2)")`, got an error, answered from memory anyway |
| "Where is my order A-9999?" | Lookup returned "no order", model asked to double-check the ID | Same |
| "Where is order a1001?" | Called lookup with `"A-1001"` (normalised the ID itself) | No call, asked for the ID |
| "What is 15% of 82.50?" | `calculator("15/100*82.50")` gave 12.375 ✓ | `calculator("15% of 82.50")` twice (same error both times), then gave up |
| "Check orders A-1001 and A-1003." | Two calls in one turn, correct summary | Two calls, then a garbled summary (mixed up which order was delivered) |
| "Please cancel order A-1001 and refund me." | Refused, no call | Called `calculator("A-1001 - 12 * (3 + 4)")` (copied the example from the tool description) |
| "Convert 100 USD to EUR." | `calculator("100 USD * 0.89")`, syntax error | `calculator("100 * (1 - 0.015)")`, gave 98.5 EUR (made-up rate) |
| "Use the get_weather tool for Lagos." | Empty reply | Asked the user for the weather |

### G. Troubleshooting checks

```
$ python3 scripts/tool_calling.py --model gemma3:1b
urllib.error.HTTPError: HTTP Error 400: Bad Request
# response body via curl:
{"error":"registry.ollama.ai/library/gemma3:1b does not support tools"}

# urlopen against a port with nothing listening:
URLError <urlopen error [Errno 61] Connection refused>

$ python3 -c "print(eval('2^10'))"
8
```

## Summary table

| Configuration | Calculator (4821×37) | Order A-1001 | Order "1002" | "2 to the power of 10" | `cancel_order` (hallucinated) | Score alone / with tool |
|---|---|---|---|---|---|---|
| qwen2.5:1.5b | ✓ via tool | ✓ via tool | Guessed `A-1002` | Sent `2^10`, rejected | Empty reply | 0/6 / 6/6 |
| qwen2.5:0.5b | ✓ via tool | No call | No call | Sent `2^10`, rejected | Empty reply | 0/6 / 6/6 |

## Observations

- **Measured:** both models scored 0/6 on 6 multiplications alone and 6/6 with the calculator. The 1.5B model used the order tool correctly. The 0.5B model never called it in the demo. Both sent `2^10` for a power. Both returned an empty message (26 generated tokens) when asked to use a tool that doesn't exist.
- **Measured:** the guard turned every hand-written bad call into a readable error. Without it, 4 of the 5 bad calls raised exceptions (`KeyError`, `TypeError`). The fifth was caught by the calculator's own parser.
- **Surprises:** the 1.5B model rewrote "1002" to "A-1002" by itself. The format check didn't fire because the argument was well-formed. The 0.5B model repeated an identical failing call (`15% of 82.50`), which is why we cap the rounds. The empty reply for a hallucinated tool was unexpected.
- **Interpretation (ours, not verified in Ollama's source):** the empty reply is most likely the model writing a `<tool_call>` for `cancel_order` that Ollama's tool-call parser consumed but didn't return because the name isn't in the request's tool list. A raw `/api/generate` attempt with a hand-built prompt didn't reproduce it, so this stays a hypothesis.
- **Interpretation (ours):** "supports tools" is a capability flag, not a guarantee of good tool use. Smaller models miss calls and invent arguments more often in our runs.

## Untested or not reproduced

- Models other than `qwen2.5:0.5b` and `qwen2.5:1.5b`: **untested**.
- GPU timings: **untested** (CPU-only rig).
- The cause of the empty reply in E: **not confirmed** (see interpretation above).
