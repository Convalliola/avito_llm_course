# Примеры работы награды на ручных ответах, python reward_examples.py
import json

from transformers import AutoTokenizer

from common import BASE_MODEL_ID, BASE_REVISION, OutputParser
from rewards import score_response


def xml(calls):
    out = []
    for name, args in calls:
        body = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in args.items())
        out.append(f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>")
    return "\n".join(out)


def main():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL_ID, revision=BASE_REVISION)
    parser = OutputParser(tok)
    tools = [
        {"type": "function", "function": {"name": "Get Weather", "description": "Weather forecast", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer", "default": 1},
                                             "units": {"type": "string", "default": "metric"}},
            "required": ["city"]}}},
        {"type": "function", "function": {"name": "Get Time", "description": "Local time", "parameters": {
            "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
    ]
    tj = json.dumps(tools)
    gt_par = json.dumps([{"Get Weather": {"city": "Paris", "days": 3}}, {"Get Weather": {"city": "London", "days": 3}}])
    gt_none = json.dumps([])
    cases = [
        ("параллельный, точный ответ", gt_par,
         xml([("Get Weather", {"city": "Paris", "days": 3}), ("Get Weather", {"city": "London", "days": 3})]), False),
        ("другой порядок вызовов, регистр", gt_par,
         xml([("Get Weather", {"city": "london", "days": 3}), ("Get Weather", {"city": "Paris", "days": 3})]), False),
        ("лишний аргумент со значением по умолчанию", gt_par,
         xml([("Get Weather", {"city": "Paris", "days": 3, "units": "metric"}),
              ("Get Weather", {"city": "London", "days": 3})]), False),
        ("один вызов из двух", gt_par, xml([("Get Weather", {"city": "Paris", "days": 3})]), False),
        ("неверный аргумент days", gt_par,
         xml([("Get Weather", {"city": "Paris", "days": 2}), ("Get Weather", {"city": "London", "days": 3})]), False),
        ("не та функция", gt_par,
         xml([("Get Time", {"city": "Paris"}), ("Get Time", {"city": "London"})]), False),
        ("текст вместо вызова", gt_par, "The weather in Paris is usually mild.", False),
        ("незакрытый тег", gt_par, xml([("Get Weather", {"city": "Paris", "days": 3})])[:-12], False),
        ("обрезан по длине", gt_par, xml([("Get Weather", {"city": "Paris", "days": 3})]), True),
        ("вызов не нужен, ответ текстом", gt_none, "Could you tell me which city you mean?", False),
        ("вызов не нужен, но модель вызвала", gt_none, xml([("Get Time", {"city": "Paris"})]), False),
    ]
    rows = []
    for title, gt, text, trunc in cases:
        s = score_response(parser, text, trunc, tj, gt)
        rows.append({"case": title, "valid": s["valid"], "exact": s["exact"], "partial": round(s["partial"], 3)})
        print(f"{title:45s} valid={s['valid']!s:5} exact={s['exact']:.0f} partial={s['partial']:.3f}")
    json.dump({"tools": tools, "ground_truth_parallel": json.loads(gt_par), "cases": rows,
               "texts": [c[2] for c in cases]}, open("report/reward_examples.json", "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
