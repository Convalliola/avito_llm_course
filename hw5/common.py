import ast
import json
import re
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

BASE_MODEL_ID = "Qwen/Qwen3.5-2B"
BASE_REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
TOOLACE_REVISION = "6bda777c88d21e5a204703c1ee45597a8fa4f734"
SEED = 42
# пороги для обучения, TRL дополняет весь батч генерации до самого длинного промпта и ответа
TRAIN_MAX_PROMPT_TOKENS = 1536
TRAIN_MAX_ANSWER_TOKENS = 300

# как convert_bfcl_schema_to_json_schema в evaluate.py, плюс питоновские имена типов из ToolACE
TYPE_MAP = {
    "dict": "object", "float": "number", "tuple": "array", "any": "string",
    "int": "integer", "str": "string", "bool": "boolean", "list": "array",
}


def convert_schema(value: Any) -> Any:
    if isinstance(value, list):
        return [convert_schema(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: convert_schema(v) for k, v in value.items()}
    if isinstance(out.get("type"), str):
        out["type"] = TYPE_MAP.get(out["type"], out["type"])
    return out


def extract_tools(system: str) -> list[dict] | None:
    """Первый JSON-список описаний функций внутри system prompt ToolACE"""
    decoder = json.JSONDecoder()
    for m in re.finditer(r"\[\s*\{", system):
        try:
            tools, _ = decoder.raw_decode(system, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(tools, list) and tools and all(isinstance(t, dict) and "name" in t for t in tools):
            return tools
    return None


def to_chat_tool(tool: dict) -> dict:
    params = tool.get("parameters") or {}
    if not isinstance(params, dict):
        params = {}
    params = convert_schema(params)
    params.setdefault("type", "object")
    if not isinstance(params.get("properties"), dict):
        params["properties"] = {}
    fn = {"name": tool["name"], "description": tool.get("description") or "", "parameters": params}
    return {"type": "function", "function": fn}


# парсер вызовов ToolACE вида [Func Name(a="x", b=[1, 2]), Other()]

def split_top_level(s: str, sep: str = ",") -> list[str]:
    parts, buf, depth, quote, i = [], [], 0, None, 0
    while i < len(s):
        ch = s[i]
        if quote:
            buf.append(ch)
            if ch == "\\" and i + 1 < len(s):
                buf.append(s[i + 1])
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch in "([{":
            depth += 1
            buf.append(ch)
        elif ch in ")]}":
            depth -= 1
            buf.append(ch)
        elif ch == sep and depth == 0:
            parts.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    if quote or depth != 0:
        raise ValueError("unbalanced")
    parts.append("".join(buf))
    return parts


_CONSTS = {"true": True, "false": False, "null": None, "none": None, "True": True, "False": False, "None": None}


def _literal(node: ast.AST) -> Any:
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in _CONSTS:
        return _CONSTS[node.id]
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return [_literal(e) for e in node.elts]
    if isinstance(node, ast.Dict):
        return {_literal(k): _literal(v) for k, v in zip(node.keys, node.values)}
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        v = _literal(node.operand)
        return -v if isinstance(node.op, ast.USub) else v
    raise ValueError(f"not a literal: {ast.dump(node)[:80]}")


def parse_toolace_calls(text: str) -> list[dict] | None:
    """Список {name: {arg: value}} или None, если строка не разбирается."""
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]")):
        return None
    try:
        calls = []
        for part in split_top_level(s[1:-1]):
            part = part.strip()
            if not part:
                continue
            lp = part.find("(")
            if lp <= 0 or not part.endswith(")"):
                return None
            name = part[:lp].strip()
            args = {}
            for a in split_top_level(part[lp + 1:-1]):
                if not a.strip():
                    continue
                key, eq, val = a.partition("=")
                key = key.strip()
                if not eq or not key or not re.fullmatch(r"[\w\-\.\$@ ]+", key):
                    return None
                args[key] = _literal(ast.parse(val.strip(), mode="eval").body)
            calls.append({name: args})
        return calls
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None


# разбор ответа модели так же, как в evaluate.py

TAG_PAIRS = [("<tool_call>", "</tool_call>"), ("<function=", "</function>"), ("<parameter=", "</parameter>")]


class OutputParser:
    def __init__(self, tokenizer):
        from vllm.tool_parsers.qwen3coder_tool_parser import Qwen3CoderToolParser

        self.parser = Qwen3CoderToolParser(tokenizer)

    @staticmethod
    @lru_cache(maxsize=4096)
    def _request(tools_json: str):
        from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

        return ChatCompletionRequest.model_validate(
            {"model": "m", "messages": [{"role": "user", "content": "x"}], "tools": json.loads(tools_json)}
        )

    def __call__(self, text: str, tools_json: str, truncated: bool = False) -> tuple[bool, list[dict]]:
        """(валиден ли ответ по правилам evaluate.py, список вызовов)"""
        request = self._request(tools_json)
        try:
            self.parser.tools = request.tools
            parsed = self.parser.extract_tool_calls(text, request)
            calls = [{c.function.name: json.loads(c.function.arguments)} for c in parsed.tool_calls]
        except Exception:
            return False, []
        bad = (
            truncated
            or not text.strip()
            or any(text.count(a) != text.count(b) for a, b in TAG_PAIRS)
            or text.count("<tool_call>") != len(calls)
            or (not calls and any(t in text for t in ("<tool", "<function", "<parameter")))
        )
        return not bad, calls


# сравнение вызовов

def norm_value(v: Any) -> Any:
    if isinstance(v, bool):
        return ("b", v)
    if isinstance(v, (int, float)):
        return ("n", round(float(v), 6))
    if v is None:
        return ("none",)
    if isinstance(v, str):
        s = v.strip()
        if s.lower() in ("true", "false"):
            return ("b", s.lower() == "true")
        try:
            return ("n", round(float(s), 6))
        except ValueError:
            pass
        # та же нормализация строк, что в BFCL ast_checker
        return ("s", re.sub(r"[ ,./\-_*^]", "", s).lower().replace("'", '"'))
    if isinstance(v, (list, tuple)):
        return ("l", tuple(norm_value(x) for x in v))
    if isinstance(v, dict):
        return ("d", tuple(sorted((str(k), norm_value(x)) for k, x in v.items())))
    return ("s", str(v))


def arg_score(pred: dict, gt: dict, props: dict) -> tuple[int, int]:
    """(число верных аргументов, размер объединения). Пропуск или лишний аргумент с дефолтным значением не ошибка"""
    keys = set(pred) | set(gt)
    correct = 0
    for k in keys:
        if k in pred and k in gt:
            ok = norm_value(pred[k]) == norm_value(gt[k])
        else:
            value = pred[k] if k in pred else gt[k]
            spec = props.get(k)
            ok = isinstance(spec, dict) and "default" in spec and norm_value(value) == norm_value(spec["default"])
        correct += ok
    return correct, len(keys)


def match_calls(pred: list[dict], gt: list[dict], tools: list[dict]) -> dict:
    """Сопоставление предсказанных и эталонных вызовов венгерским алгоритмом"""
    props = {t["function"]["name"]: t["function"]["parameters"].get("properties", {}) for t in tools}
    n, m = len(pred), len(gt)
    if n == 0 or m == 0:
        return {"exact": n == m, "partial": float(n == m), "name_f1": float(n == m)}
    score = np.zeros((n, m))
    exact = np.zeros((n, m), dtype=bool)
    for i, p in enumerate(pred):
        (pn, pa), = p.items()
        for j, g in enumerate(gt):
            (gn, ga), = g.items()
            if pn != gn or not isinstance(pa, dict):
                continue
            c, tot = arg_score(pa, ga, props.get(gn, {}))
            frac = c / tot if tot else 1.0
            score[i, j] = 0.5 + 0.5 * frac
            exact[i, j] = c == tot
    rows, cols = linear_sum_assignment(-score)
    names_matched = sum(score[r, c] > 0 for r, c in zip(rows, cols))
    all_exact = n == m and all(exact[r, c] for r, c in zip(rows, cols))
    return {
        "exact": bool(all_exact),
        "partial": float(score[rows, cols].sum() / max(n, m)),
        "name_f1": 2 * names_matched / (n + m),
    }


def render_calls_xml(calls: list[dict]) -> str:
    """Эталонный ответ в формате шаблона Qwen3.5, нужен только для статистики длин."""
    out = []
    for c in calls:
        (name, args), = c.items()
        body = "".join(
            f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
            for k, v in args.items()
        )
        out.append(f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
    return "\n".join(out)
