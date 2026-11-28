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
