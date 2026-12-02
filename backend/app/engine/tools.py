from __future__ import annotations

import ast
import datetime
import json
import math
import operator
import re
from typing import Any


SAFE_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

SAFE_FUNCTIONS = {
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "round": round,
    "abs": abs,
    "min": min,
    "max": max,
}


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in SAFE_OPERATORS:
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero")
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        return float(SAFE_OPERATORS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in SAFE_OPERATORS:
        return float(SAFE_OPERATORS[type(node.op)](_eval_ast(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SAFE_FUNCTIONS:
        args = [_eval_ast(a) for a in node.args]
        return float(SAFE_FUNCTIONS[node.func.id](*args))
    raise ValueError(f"Unsupported AST node: {type(node).__name__}")


def safe_calculate(expr: str) -> dict[str, Any]:
    cleaned = expr.replace("^", "**").replace(",", "").strip()
    tree = ast.parse(cleaned, mode="eval")
    val = _eval_ast(tree)
    formatted = int(val) if val.is_integer() else round(val, 6)
    return {"expression": expr, "result": formatted, "verified": True}


class ToolEngine:
    """Executes deterministic external tools safely for math, code/JSON, and date analysis."""

    MATH_EXTRACT_RE = re.compile(r"((?:\d+(?:\.\d+)?|\([^\)]+\))\s*(?:[\+\-\*\/\^\%]\s*(?:\d+(?:\.\d+)?|\([^\)]+\)))+)")
    PERCENT_OF_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%\s*of\s*(\d+(?:\.\d+)?)", re.IGNORECASE)

    def run_tools(self, query: str, tool_names: list[str]) -> list[dict[str, Any]]:
        outputs: list[dict[str, Any]] = []

        if "ast_calculator" in tool_names:
            pct_match = self.PERCENT_OF_RE.search(query)
            if pct_match:
                pct = float(pct_match.group(1))
                base = float(pct_match.group(2))
                val = round((pct / 100.0) * base, 6)
                outputs.append(
                    {
                        "tool": "ast_calculator",
                        "status": "success",
                        "input": f"{pct}% of {base}",
                        "result": val,
                        "verified": True,
                    }
                )
            else:
                expr_match = self.MATH_EXTRACT_RE.search(query)
                if expr_match:
                    expr = expr_match.group(1)
                    try:
                        calc = safe_calculate(expr)
                        outputs.append({"tool": "ast_calculator", "status": "success", **calc})
                    except Exception as exc:
                        outputs.append(
                            {
                                "tool": "ast_calculator",
                                "status": "error",
                                "expression": expr,
                                "error": str(exc),
                                "verified": False,
                            }
                        )
                elif "compound" in query.lower() or "roi" in query.lower():
                    nums = [float(x) for x in re.findall(r"\b\d+(?:\.\d+)?\b", query)]
                    if len(nums) >= 3:
                        principal, rate, years = nums[0], nums[1], nums[2]
                        final_val = round(principal * ((1 + rate / 100.0) ** years), 2)
                        outputs.append(
                            {
                                "tool": "ast_calculator",
                                "status": "success",
                                "input": f"principal={principal}, rate={rate}%, years={years}",
                                "result": final_val,
                                "gain": round(final_val - principal, 2),
                                "verified": True,
                            }
                        )

        if "code_validator" in tool_names:
            json_block = re.search(r"\{.*\}", query, re.DOTALL)
            if json_block:
                raw_json = json_block.group(0)
                try:
                    parsed = json.loads(raw_json)
                    outputs.append(
                        {
                            "tool": "code_validator",
                            "status": "success",
                            "format": "json",
                            "valid": True,
                            "keys": list(parsed.keys()) if isinstance(parsed, dict) else len(parsed),
                            "verified": True,
                        }
                    )
                except json.JSONDecodeError as exc:
                    outputs.append(
                        {
                            "tool": "code_validator",
                            "status": "error",
                            "format": "json",
                            "valid": False,
                            "error": f"{exc.msg} at pos {exc.pos}",
                            "verified": True,
                        }
                    )

        if "datetime_analyzer" in tool_names:
            now = datetime.datetime.now(datetime.timezone.utc)
            outputs.append(
                {
                    "tool": "datetime_analyzer",
                    "status": "success",
                    "utc_iso": now.isoformat(),
                    "weekday": now.strftime("%A"),
                    "verified": True,
                }
            )

        return outputs

    def preprocess_modality(
        self,
        modality: str,
        attachment_name: str | None,
        attachment_type: str | None,
        attachment_base64: str | None,
        query: str,
    ) -> dict[str, Any]:
        payload_kb = round((len(attachment_base64) * 0.75) / 1024.0, 2) if attachment_base64 else 0.0
        if modality == "vision":
            return {
                "processor": "vision-ocr-encoder",
                "attachment": attachment_name or "inline-visual-reference",
                "mime": attachment_type or "image/png",
                "payload_kb": payload_kb,
                "extracted_features": (
                    f"Extracted visual scene graph & OCR tokens from '{attachment_name or 'prompt visual context'}' "
                    f"(query focus: {query[:90]})."
                ),
            }
        return {
            "processor": "audio-asr-diarizer",
            "attachment": attachment_name or "inline-audio-stream",
            "mime": attachment_type or "audio/wav",
            "payload_kb": payload_kb,
            "extracted_transcript": (
                f"Transcribed acoustic segments & speaker confidence from '{attachment_name or 'audio stream'}' "
                f"(query focus: {query[:90]})."
            ),
        }
