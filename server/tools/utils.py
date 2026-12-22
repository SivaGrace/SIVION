import math
from datetime import datetime
from zoneinfo import ZoneInfo

from simpleeval import simple_eval

MAX_EXPRESSION_LENGTH = 200

SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "floor": math.floor,
    "ceil": math.ceil,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
}


def calc(expression: str) -> dict:
    expression = str(expression).strip()

    if not expression:
        return {"error": "Give me an expression to calculate."}

    if len(expression) > MAX_EXPRESSION_LENGTH:
        return {"error": "Expression is too long."}

    # Users and LLMs write "^" for power, but in Python "^" is XOR
    # (2^3 would silently give 1). Normalise common math symbols.
    safe_expression = (
        expression
        .replace("^", "**")
        .replace("×", "*")
        .replace("÷", "/")
    )

    try:
        result = simple_eval(safe_expression, functions=SAFE_FUNCTIONS)
    except Exception as e:
        return {"error": f"Calculation error: {e}"}

    # Keep the output JSON-safe: only plain numbers are returned as numbers.
    if isinstance(result, bool):
        return {"expression": expression, "result": result}

    if isinstance(result, (int, float)):
        if isinstance(result, float) and not math.isfinite(result):
            return {"error": "Don't have a Result valid."}

        return {"expression": expression, "result": result}

    return {"expression": expression, "result": str(result)}


def now(timezone: str = "Asia/Kolkata") -> dict:
    tz_name = str(timezone).strip() if timezone is not None else ""
    if not tz_name:
        tz_name = "Asia/Kolkata"

    try:
        t = datetime.now(ZoneInfo(tz_name))
    except Exception:
        return {"error": f"Unknown timezone: {tz_name}"}

    return {
        "timezone": tz_name,
        "date": t.strftime("%Y-%m-%d"),
        "day": t.strftime("%A"),
        "time": t.strftime("%H:%M:%S"),
    }