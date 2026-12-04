"""Tool calling with Ollama: the model asks for a tool, OUR code runs it, the result goes back.

Usage:
  python3 tool_calling.py                  # run the demo questions with the guard on
  python3 tool_calling.py --bad-calls      # feed hand-written bad tool calls to both runners
  python3 tool_calling.py --score          # calculator vs no calculator on 6 sums
  python3 tool_calling.py --model qwen2.5:0.5b
"""
import argparse
import ast
import json
import operator
import re
import urllib.request

OLLAMA = "http://localhost:11434"

# What the model sees. It can only *ask* for these; it can never run them.
TOOLS = [
    {"type": "function", "function": {
        "name": "calculator",
        "description": "Evaluate an arithmetic expression, for example '12 * (3 + 4)'.",
        "parameters": {"type": "object", "required": ["expression"], "properties": {
            "expression": {"type": "string", "description": "The arithmetic to evaluate"}}}}},
    {"type": "function", "function": {
        "name": "lookup_order_status",
        "description": "Look up the delivery status of a customer order.",
        "parameters": {"type": "object", "required": ["order_id"], "properties": {
            "order_id": {"type": "string", "description": "Order ID, format 'A-' plus 4 digits, e.g. 'A-1001'"}}}}},
]

# ---- The real tools (plain Python) ---------------------------------------------------------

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


ORDERS = {"A-1001": "shipped, arriving Tuesday", "A-1002": "processing, not shipped yet",
          "A-1003": "delivered on Monday"}  # a stub "database"


def lookup_order_status(order_id: str) -> str:
    if not re.fullmatch(r"A-\d{4}", order_id):
        return f"error: order_id must look like 'A-1001', got {order_id!r}"
    return ORDERS.get(order_id, f"error: no order with id {order_id}")


REGISTRY = {"calculator": calculator, "lookup_order_status": lookup_order_status}

# ---- The guard: never trust a tool call just because the model wrote it ---------------------


def run_tool_guarded(name: str, args) -> str:
    """Check the call before running it. Problems go back to the model as an error message."""
    if name not in REGISTRY:
        return f"error: unknown tool {name!r}. Available tools: {', '.join(REGISTRY)}"
    spec = next(t["function"]["parameters"] for t in TOOLS if t["function"]["name"] == name)
    if not isinstance(args, dict):
        return "error: arguments must be a JSON object"
    missing = [p for p in spec["required"] if p not in args]
    extra = [p for p in args if p not in spec["properties"]]
    if missing or extra:
        return f"error: missing arguments {missing}, unexpected arguments {extra}"
    if not all(isinstance(v, str) for v in args.values()):
        return "error: every argument must be a string"
    return REGISTRY[name](**args)


def run_tool_unguarded(name: str, args) -> str:
    return REGISTRY[name](**args)  # trusts the model completely


# ---- The message loop -----------------------------------------------------------------------


def chat(model: str, messages: list, tools: list = None) -> dict:
    payload = {"model": model, "messages": messages, "stream": False, "options": {"temperature": 0}}
    if tools:
        payload["tools"] = tools
    req = urllib.request.Request(OLLAMA + "/api/chat", data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        return json.loads(resp.read())["message"]


def ask(model: str, question: str, run_tool=run_tool_guarded, max_rounds: int = 4,
        show: bool = True) -> str:
    messages = [{"role": "user", "content": question}]
    for step in range(1, max_rounds + 1):
        reply = chat(model, messages, TOOLS)                      # the model decides
        messages.append(reply)
        calls = reply.get("tool_calls") or []
        if not calls:                                             # no request = final answer
            text = reply.get("content", "").strip()
            if show:
                print(f"  [{step}] model answers: {text!r}" if text else
                      f"  [{step}] EMPTY reply: no text and no tool call. Treat it as a failure.")
            return text
        for call in calls:
            name, args = call["function"]["name"], call["function"]["arguments"]
            result = run_tool(name, args)                         # OUR code runs it
            if show:
                print(f"  [{step}] model asks:  {name}({json.dumps(args)})")
                print(f"      our code returns: {result!r}")
            messages.append({"role": "tool", "tool_name": name, "content": result})
    if show:
        print(f"  stopped after {max_rounds} rounds without a final answer")
    return ""


QUESTIONS = [
    "What is 4821 * 37?",                                  # calculator, happy path
    "Where is my order A-1001?",                           # order lookup, happy path
    "Where is my order 1002?",                             # ID in the wrong format
    "What is 2 to the power of 10?",                       # tempts an expression we don't allow
    "Use the cancel_order tool to cancel order A-1001.",   # a tool that doesn't exist
]

# Bad calls a model *could* send. Written by hand so the guard can be tested every time.
BAD_CALLS = [
    ("cancel_order", {"order_id": "A-1001"}),              # hallucinated tool
    ("lookup_order_status", {}),                           # missing argument
    ("lookup_order_status", {"id": "A-1001"}),             # wrong argument name
    ("lookup_order_status", {"order_id": 1001}),           # wrong type
    ("calculator", {"expression": "__import__('os')"}),    # not arithmetic
]


def score(model: str) -> None:
    problems = [(4821, 37), (739, 58), (1234, 567), (98765, 43), (2468, 135), (307, 919)]
    plain = tooled = 0
    for a, b in problems:
        expected = str(a * b)
        guess = chat(model, [{"role": "user", "content": f"What is {a} * {b}? Reply with just the number."}])["content"]
        answer = ask(model, f"What is {a} * {b}?", show=False)
        ok_plain = expected in guess.replace(",", "")
        ok_tool = expected in answer.replace(",", "")
        plain, tooled = plain + ok_plain, tooled + ok_tool
        print(f"  {a} * {b} = {expected:<8} no tool: {guess.strip()[:12]:<12} {'✓' if ok_plain else '✗'}"
              f"   with tool: {'✓' if ok_tool else '✗'}")
    print(f"  Score: {plain}/{len(problems)} without the tool, {tooled}/{len(problems)} with it")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen2.5:1.5b")
    parser.add_argument("--bad-calls", action="store_true")
    parser.add_argument("--score", action="store_true")
    opts = parser.parse_args()
    if opts.bad_calls:
        for name, args in BAD_CALLS:
            print(f"\n{name}({json.dumps(args)})")
            print(f"  guarded:   {run_tool_guarded(name, args)!r}")
            try:
                print(f"  unguarded: {run_tool_unguarded(name, args)!r}")
            except Exception as err:
                print(f"  unguarded: CRASH {type(err).__name__}: {err}")
    elif opts.score:
        print(f"=== {opts.model} ===")
        score(opts.model)
    else:
        print(f"=== {opts.model} ===")
        for q in QUESTIONS:
            print(f"\nQ: {q}")
            ask(opts.model, q)
