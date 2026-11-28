# Tool Calling: Let a Model Use a Calculator Instead of Guessing

*By Kile Research · Inference for Beginners, Week 3 · Part 3 of 4 · ~8 min read*

---

Ask a small AI model "What is 4821 × 37?" and it answers instantly, confidently, and wrongly.

That's not a bug. Remember from [Week 1, Part 3](03-measure-inference-speed.md) that a model writes its answer one **token** at a time, predicting what text looks likely. It isn't doing long multiplication. It's guessing digits that *look* right.

The fix is the same one you'd use: grab a calculator. Today you'll give a model a calculator **tool** and watch its score go from zero to perfect.

## What you need

- Ollama with two models from earlier weeks:
  ```bash
  ollama pull qwen2.5:0.5b
  ollama pull qwen2.5:1.5b
  ```
- Python 3, nothing to install

---

## Step 1: Understand the idea

Here's the part most people get wrong: **the model never runs the tool itself.** It can only write text. Tool calling is a polite conversation between the model and your code:

1. **You** send the question, plus a description of the tools available ("there's a `calculator` that takes an `expression`").
2. **The model** replies with a request instead of an answer: *"Please run `calculator` with `4821 * 37`."*
3. **Your code** runs the calculator and sends back the result: `178377`.
4. **The model** writes the final answer using that result.

An analogy: the model is a manager who can't use the calculator, but knows when to ask an assistant for help. Your code is the assistant.

This matters for safety too. Because **your code** does the running, **you** decide what's allowed.

---

## Step 2: Create the script

Save this as `tool_calling.py`:

```python
"""Let a model use a calculator tool, and compare its answers with and without it."""
import ast
import json
import operator
import sys
import urllib.request

OLLAMA = "http://localhost:11434"
MODELS = sys.argv[1:] or ["qwen2.5:0.5b", "qwen2.5:1.5b"]
PROBLEMS = [(4821, 37), (739, 58), (1234, 567), (98765, 43), (2468, 135), (307, 919)]

# The tool description the model sees. The model never runs code: it can only *ask* for this.
TOOLS = [{
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, for example '12 * (3 + 4)'.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "The arithmetic to evaluate"}},
            "required": ["expression"],
        },
    },
}]

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.Div: operator.truediv, ast.USub: operator.neg}


def calculator(expression: str) -> str:
    """Safely evaluate + - * / and brackets. Never use eval() on text a model wrote."""
    def walk(node):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in OPS:
            return OPS[type(node.op)](walk(node.operand))
        raise ValueError("only basic arithmetic is allowed")
    try:
        return str(walk(ast.parse(expression, mode="eval").body))
    except (ValueError, SyntaxError, ZeroDivisionError) as err:
        return f"error: {err}"


def chat(model: str, messages: list, tools: list = None) -> dict:
    payload = {"model": model, "messages": messages, "stream": False, "options": {"temperature": 0}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["message"]


def answer_with_tool(model: str, question: str, show: bool = False) -> str:
    messages = [{"role": "user", "content": question}]
    reply = chat(model, messages, TOOLS)                      # 1. the model decides what to do
    if show:
        print(f"  1. Model asks for: {reply.get('tool_calls')}")
    for call in reply.get("tool_calls") or []:
        args = call["function"]["arguments"]
        result = calculator(args.get("expression", ""))       # 2. OUR code runs the tool
        if show:
            print(f"  2. Our code runs calculator({args.get('expression')!r}) -> {result}")
        messages += [reply, {"role": "tool", "content": result, "tool_name": "calculator"}]
        reply = chat(model, messages, TOOLS)                  # 3. the model writes the answer
    if show:
        print(f"  3. Model's final answer: {reply['content']!r}")
    return reply["content"]


def is_correct(answer: str, expected: int) -> bool:
    return str(expected) in answer.replace(",", "")


if __name__ == "__main__":
    for model in MODELS:
        print(f"\n=== {model} ===")
        a, b = PROBLEMS[0]
        print(f"Full exchange for 'What is {a} * {b}?':")
        answer_with_tool(model, f"What is {a} * {b}?", show=True)
        no_tool = with_tool = 0
        for a, b in PROBLEMS:
            expected = a * b
            guess = chat(model, [{"role": "user", "content": f"What is {a} * {b}? Reply with just the number."}])["content"]
            tooled = answer_with_tool(model, f"What is {a} * {b}?")
            no_tool += is_correct(guess, expected)
            with_tool += is_correct(tooled, expected)
            print(f"  {a} * {b} = {expected:<8} no tool: {guess.strip()[:14]:<14} "
                  f"{'✓' if is_correct(guess, expected) else '✗'}   with tool: "
                  f"{'✓' if is_correct(tooled, expected) else '✗'}")
        print(f"Score: {no_tool}/{len(PROBLEMS)} without the tool, {with_tool}/{len(PROBLEMS)} with it")
```

It's longer than usual, but there are only three new pieces:

- **`TOOLS`:** a description of the calculator, written for the model to read.
- **`calculator()`:** the real calculator. It only accepts numbers, `+ - * /` and brackets.
- **`answer_with_tool()`:** the four-step conversation from Step 1.

---

## Step 3: Run it

```bash
python3 tool_calling.py
```

✅ **You should see** the full exchange first, then the scoreboard (2018 Intel i9 test laptop, CPU only, Ollama 0.40.18; about 30 seconds):

```
=== qwen2.5:0.5b ===
Full exchange for 'What is 4821 * 37?':
  1. Model asks for: [{'id': 'call_j8pp4xo9', 'function': {'index': 0, 'name': 'calculator', 'arguments': {'expression': '4821 * 37'}}}]
  2. Our code runs calculator('4821 * 37') -> 178377
  3. Model's final answer: 'The result of 4821 * 37 is 178377.'
  4821 * 37 = 178377   no tool: 185674         ✗   with tool: ✓
  739 * 58 = 42862    no tool: 4247           ✗   with tool: ✓
  1234 * 567 = 699678   no tool: 74428          ✗   with tool: ✓
  ...
Score: 0/6 without the tool, 6/6 with it

=== qwen2.5:1.5b ===
  ...
  4821 * 37 = 178377   no tool: 178447         ✗   with tool: ✓
  739 * 58 = 42862    no tool: 42982          ✗   with tool: ✓
  ...
Score: 0/6 without the tool, 6/6 with it
```

Here are the full results for the bigger model:

- **qwen2.5:1.5b without the tool:** 178447, 42982, 68938, 4081545, 33510, 284553. **0/6 correct.**
- **qwen2.5:1.5b with the tool:** **6/6 correct.**

We repeated the run and got the same scores every time. Only one guess changed (the 0.5B model said 185174 the first time and 185674 the second).

---

## Step 4: Read the results

**1. Both models scored 0/6 alone and 6/6 with the tool.** Same models, same questions. The only change was letting them ask for help.

**2. The bigger model's guesses were *close*, which is worse.** 178,447 instead of 178,377 looks right at a glance. The 0.5B model's guesses were often obviously wrong (4,247 for 739 × 58), so you'd notice. A plausible wrong answer slips through.

**3. The model knew *when* to ask.** We never told it "use the calculator for multiplication". It read the tool description and decided by itself.

---

## Step 5: Why we didn't use `eval()`

Python has a built-in `eval()` that would calculate `"4821 * 37"` in one line. **Never use it on text a model wrote.** `eval()` runs *any* Python code, and a model can be tricked, by a sneaky document or user, into writing something harmful.

Our `calculator()` reads the expression and only allows numbers and basic maths. Try it:

```bash
python3 -c "from tool_calling import calculator; print(calculator('__import__(\"os\")'))"
```

✅ **You should see** `error: only basic arithmetic is allowed`. Importing the script doesn't run the test, thanks to the `if __name__ == "__main__":` line.

The rule for every tool you build: **your code decides what's allowed, not the model.**

---

## Recap

- With **tool calling**, the model *asks* for a tool, your code *runs* it, and the model uses the result.
- Models are bad at exact arithmetic because they predict likely-looking tokens. A tool fixes that completely.
- Bigger models give *more plausible* wrong answers, which are harder to spot.
- **Never `eval()` model output.** Only let tools do exactly what you intend.

## Try this (optional)

- Ask a question with two steps: "What is 4821 × 37, plus 1000?" Does the model call the tool once or twice?
- Add a second tool, like `get_time`, that returns the current time. Ask "What time is it?"

**Next up, Part 4:** *Case Study: Tuning Your Notes Assistant.* We'll go back to Tuesday's RAG app and measure which model and how many notes give the best answers.

*Which tool would you give a model first? Tell us in the comments.*
