# Tool Calling: Teaching a Model to Use Functions

*Kile Research · Beginner's Guide to Inference, Week 3 · Part 3 of 4 · ~8 min read*

---

Ask a small AI model "What is 4821 × 37?" and it answers instantly, confidently and wrongly. On our test laptop, `qwen2.5:1.5b` said **178,447**. The right answer is 178,377.

A model writes text one **token** at a time ([Week 1, Part 2](02-tokens-explained.md)), predicting what looks likely. It isn't doing long multiplication. The same goes for "Where is my order?": the model has never seen your orders database.

The fix is **tool calling**. You tell the model which functions exist, and it can ask for one. By the end of this article, you'll have built the full loop yourself, with a calculator and an order-lookup tool. You'll also have caught the model sending broken requests.

**The one idea:** the model never runs a tool. It writes a structured *request*. **Your code** runs the function and sends the result back.

## Why it matters

Every AI "agent" you've heard of is built on this loop. Once you see that the model only *asks*, two things follow:

- **Your code is in charge.** It decides what runs, with which arguments, and what happens when the request is nonsense.
- **Model requests can be wrong.** Wrong arguments, made-up tools, empty replies. Production code has to expect all three.

## The concept: a conversation in four steps

```
  you ──(question + tool list)──────────────▶ model
  you ◀──(tool_calls: calculator "4821 * 37")─ model      the model ASKS
  you: run calculator("4821 * 37") → "178377"              YOUR CODE runs it
  you ──(role "tool": "178377")─────────────▶ model
  you ◀──("The result is 178,377.")─────────── model      final answer
```
*Alt text: a sequence diagram. Your code sends the question and the tool list to the model. The model replies with a tool request. Your code runs the tool and sends the result back. The model replies with the final answer.*

An analogy: the model is a manager who knows when a calculator is needed but has no hands. Your code is the assistant who presses the buttons. (The analogy breaks down in one way. A real assistant would notice a silly request. Your code only notices if you write the checks.)

In Ollama's chat API, the request arrives as a `tool_calls` field on the model's message. You send the result back as a message with `"role": "tool"` ([Ollama docs](https://docs.ollama.com/capabilities/tool-calling)).

---

## Hands-on

### What you need

- Ollama (we used 0.40.18) and two models that support tools:
  ```bash
  ollama pull qwen2.5:0.5b
  ollama pull qwen2.5:1.5b
  ```
- Python 3 (standard library only) and the script [`scripts/tool_calling.py`](../scripts/tool_calling.py) from our repo.

### Step 1: Describe the tools

The model sees each tool as a **JSON Schema** (a standard way to describe the shape of some JSON data): a name, a description and its parameters. Here's the order lookup:

```python
{"type": "function", "function": {
    "name": "lookup_order_status",
    "description": "Look up the delivery status of a customer order.",
    "parameters": {"type": "object", "required": ["order_id"], "properties": {
        "order_id": {"type": "string", "description": "Order ID, format 'A-' plus 4 digits, e.g. 'A-1001'"}}}}}
```

Behind it is a plain Python function that reads a stub "database" of three orders. The `calculator` tool only accepts numbers, `+ - * /` and brackets.

✅ **You should see** two entries in `TOOLS` at the top of the script: `calculator` and `lookup_order_status`.

### Step 2: Write the loop

This is the heart of tool calling (shortened from the script):

```python
for step in range(1, max_rounds + 1):
    reply = chat(model, messages, TOOLS)          # 1. the model decides
    messages.append(reply)
    calls = reply.get("tool_calls") or []
    if not calls:
        return reply["content"]                   # no request means a final answer
    for call in calls:
        name, args = call["function"]["name"], call["function"]["arguments"]
        result = run_tool_guarded(name, args)     # 2. OUR code runs it
        messages.append({"role": "tool", "tool_name": name, "content": result})  # 3. send it back
```

`max_rounds` matters. Without it, a model that keeps asking for tools would loop forever.

✅ **You should see** a `for` loop that ends either with a final answer or after `max_rounds`.

### Step 3: Run it

```bash
python3 scripts/tool_calling.py --model qwen2.5:1.5b
```

✅ **You should see** five questions, each with the full exchange. The first two are the happy path:

```
Q: What is 4821 * 37?
  [1] model asks:  calculator({"expression": "4821 * 37"})
      our code returns: '178377'
  [2] model answers: 'The result of 4821 * 37 is 178,377.'

Q: Where is my order A-1001?
  [1] model asks:  lookup_order_status({"order_id": "A-1001"})
      our code returns: 'shipped, arriving Tuesday'
  [2] model answers: 'Your order A-1001 has been shipped and is expected to arrive on Tuesday.'
```

The other three are where it gets interesting.

### Step 4: Watch it fail

```
Q: What is 2 to the power of 10?
  [1] model asks:  calculator({"expression": "2^10"})
      our code returns: 'error: only basic arithmetic is allowed'

Q: Where is my order 1002?
  [1] model asks:  lookup_order_status({"order_id": "A-1002"})

Q: Use the cancel_order tool to cancel order A-1001.
  [1] EMPTY reply: no text and no tool call. Treat it as a failure.
```

**Wrong arguments.** The model wrote `2^10`. In Python, `^` isn't "power", it's bitwise XOR ([Python docs](https://docs.python.org/3/reference/expressions.html)). If we had used Python's built-in `eval()`, `eval("2^10")` would have returned **8**, a confident wrong answer. Our calculator rejected it, and the error went back to the model.

**An invented argument.** The user said "1002". The 1.5B model sent `"A-1002"`. It guessed the prefix. This time the guess matched a real order, but the model made up part of an ID. Whether that's acceptable is a business decision, not a model decision.

**A hallucinated tool.** No `cancel_order` tool exists. Both models generated 26 tokens, but Ollama returned an empty message with no `tool_calls`. *Our interpretation (not verified in Ollama's source):* the model wrote a call to a tool that doesn't exist, and Ollama's parser dropped it. Either way, your loop must treat an empty reply as a failure, not as an answer.

✅ **You should see** the same three failures. At temperature 0, we got identical output on two runs for each model.

### Step 5: Test the guard

The models didn't always produce every kind of bad call, so we wrote some by hand:

```bash
python3 scripts/tool_calling.py --bad-calls
```

✅ **You should see:**

```
cancel_order({"order_id": "A-1001"})
  guarded:   "error: unknown tool 'cancel_order'. Available tools: calculator, lookup_order_status"
  unguarded: CRASH KeyError: 'cancel_order'

lookup_order_status({"id": "A-1001"})
  guarded:   "error: missing arguments ['order_id'], unexpected arguments ['id']"
  unguarded: CRASH TypeError: lookup_order_status() got an unexpected keyword argument 'id'
```

Without the guard, one bad request crashes the whole app. With it, the model gets an error message it can read and respond to. The guard does four checks: does the tool exist, are the required arguments present, are there unexpected arguments, and are the types right?

---

## Results

Test rig: Intel Core i9-8950HK, **CPU only**, 16 GB RAM, macOS 15.7, Ollama 0.40.18, temperature 0. A full demo run took about 9 s (0.5B) and 16 s (1.5B). Full logs: [`results/11-tool-calling.md`](../results/11-tool-calling.md).

| Question | qwen2.5:0.5b | qwen2.5:1.5b |
|---|---|---|
| 4821 × 37 | Called calculator ✓ | Called calculator ✓ |
| Order A-1001 | No call. Asked for the ID it was given ✗ | Called lookup ✓ |
| Order "1002" | No call. Asked for the ID ✗ | Guessed "A-1002" ⚠️ |
| 2 to the power of 10 | Sent `2^10`, then gave up | Sent `2^10`, then gave up |
| Nonexistent `cancel_order` | Empty reply | Empty reply |
| 6 multiplications (`--score`) | 0/6 alone, **6/6 with tool** | 0/6 alone, **6/6 with tool** |

**What we measured:** the calculator turned 0/6 into 6/6 for both models. The 1.5B model used the order tool correctly. The 0.5B model didn't call it at all.

**Our interpretation:** tool support isn't on/off. A tool-capable model can still miss obvious calls, invent arguments, or go silent. The smaller the model, the more often we saw this.

## Troubleshooting

- **`HTTP Error 400: Bad Request`:** usually the model doesn't support tools. We got this with `gemma3:1b`, and Ollama's response body said `"... does not support tools"`. Run `ollama show <model>` and look for `tools` under **Capabilities**, or pick a model tagged "tools" on [ollama.com/search](https://ollama.com/search?c=tools).
- **The model answers without calling a tool:** that's allowed. The model chooses. Make the tool `description` clearer, or try a bigger model.
- **`Connection refused`:** Ollama isn't running. Start the app or run `ollama serve`.

## Key takeaways

- The model never runs tools. It returns `tool_calls`. Your code runs them and replies with a `"role": "tool"` message.
- Treat every tool call as untrusted input. Check the tool name, the arguments and their types before running anything.
- Send errors *back to the model* instead of crashing. And cap the number of rounds.
- An empty reply is a failure, not an answer.
- Never `eval()` model output: `2^10` would silently become 8.

## What's next

**Part 4:** *Case Study: Tuning Your Notes Assistant.* We'll go back to the RAG app from [Part 2](10-tiny-rag.md) and measure which model and how many notes give the best answers.

**Try this:** add a `cancel_order` tool that only works for orders still "processing". Does the model call it for A-1001, which has already shipped? Post your output in the comments. We'd love to see which models behave best.

## References

- Ollama, [Tool calling](https://docs.ollama.com/capabilities/tool-calling) and the [chat API reference](https://github.com/ollama/ollama/blob/main/docs/api.md)
- Qwen, [Function calling](https://qwen.readthedocs.io/en/latest/framework/function_call.html)
- Python, [`ast` module](https://docs.python.org/3/library/ast.html) (how our calculator parses safely) and [operator precedence](https://docs.python.org/3/reference/expressions.html) (why `^` is XOR)
