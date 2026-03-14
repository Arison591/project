import argparse
import json
import random
from pathlib import Path

TOOLS = ["search", "calc", "lookup", "weather", "schedule"]
THEMES = ["信息检索", "旅行规划", "知识问答", "数据对比", "数学推理", "表格整理", "任务规划", "工具使用", "代码解释", "产品选择"]
SYSTEM = "You are a helpful assistant. Use tools when needed. Follow the ReAct format."

TOPICS = [
    "手机续航", "显卡性能", "旅行预算", "学习路径", "开源许可证", "云服务报价", "数据库选型",
    "保险条款", "健身计划", "留学准备", "AI 模型对比", "电商运营",
]
CITIES = ["北京", "上海", "广州", "成都", "杭州", "南京", "重庆", "西安"]
PRODUCTS = ["A 方案", "B 方案", "C 方案", "基础版", "专业版", "企业版"]

THOUGHTS = [
    "需要用工具获取信息。",
    "先检索/计算得到关键数据。",
    "先调用工具确认细节。",
]

OBS_SEARCH = [
    "搜索结果显示: 关键点 A/B/C。",
    "检索到多条来源，核心结论一致。",
    "结果提示了主要优缺点与注意事项。",
]

OBS_LOOKUP = [
    "知识库返回了相关条目摘要。",
    "本地资料指出关键限制条件。",
    "查到政策条款与例外说明。",
]

OBS_WEATHER = [
    "天气显示为晴，最高温约 {t}℃。",
    "天气为多云，有 {p}% 降水概率。",
    "显示{cond}，气温 {t}℃ 左右。",
]

OBS_SCHEDULE = [
    "日程显示 {time} 有空档。",
    "时刻表显示下一班在 {time}。",
    "排期显示 {time} 后可安排。",
]

FINAL_TEMPLATES = [
    "综合信息后，推荐 {rec}。",
    "结论：优先选择 {rec}，并注意 {note}。",
    "建议方案：{rec}，理由是 {reason}。",
]

NOTES = ["预算", "时间安排", "风险控制", "兼容性", "后续维护"]
REASONS = ["性价比更高", "成本更低", "风险更小", "可扩展性更好", "实现更简单"]

USER_TEMPLATES = {
    "信息检索": [
        "帮我查一下 {topic}，并给出结论。",
        "请检索 {topic} 的要点，最好有对比。",
        "需要关于 {topic} 的资料摘要。",
    ],
    "旅行规划": [
        "帮我规划 {city} 的 {days} 日游，需要查天气。",
        "做一个 {city} 周末行程，预算 {budget} 元。",
        "给出 {city} 的轻松旅行建议。",
    ],
    "知识问答": [
        "解释一下 {topic}，需要查资料。",
        "用检索支持说明 {topic}。",
        "给我一个 {topic} 的简明介绍。",
    ],
    "数据对比": [
        "比较 {a} 与 {b} 的优缺点，需要查信息。",
        "对比两个方案并给出推荐。",
        "在 {a} 和 {b} 之间做选择。",
    ],
    "数学推理": [
        "帮我算 {expr} 并解释。",
        "计算 {expr} 的结果。",
        "做一个快速算式核对：{expr}。",
    ],
    "表格整理": [
        "把 {topic} 的信息整理成表格。",
        "总结 {topic} 并结构化输出。",
        "整理 {topic} 的对比清单。",
    ],
    "任务规划": [
        "为 {topic} 制定执行计划。",
        "给出 {topic} 的步骤安排。",
        "做一个 {topic} 的里程碑计划。",
    ],
    "工具使用": [
        "需要调用工具解决 {topic}。",
        "使用工具完成 {topic}。",
        "工具辅助完成 {topic}。",
    ],
    "代码解释": [
        "解释 {topic} 里的关键逻辑。",
        "帮我理解 {topic} 的实现思路。",
        "用简单语言说明 {topic} 的代码结构。",
    ],
    "产品选择": [
        "在 {a}/{b}/{c} 中推荐一个，并说明理由。",
        "选择最合适的产品，需查资料。",
        "从 {a} 到 {c} 里选一个。",
    ],
}


def rand_expr():
    a, b, c = random.randint(10, 99), random.randint(2, 9), random.randint(1, 50)
    return f"({a}*{b})+{c}"


def eval_expr(expr):
    try:
        return eval(expr)
    except Exception:
        return None


def build_user(theme):
    tmpl = random.choice(USER_TEMPLATES[theme])
    return tmpl.format(
        topic=random.choice(TOPICS),
        city=random.choice(CITIES),
        days=random.choice([1, 2, 3]),
        budget=random.choice([800, 1200, 2000, 3500]),
        a=random.choice(PRODUCTS),
        b=random.choice(PRODUCTS),
        c=random.choice(PRODUCTS),
        expr=rand_expr(),
    )


def make_action(tool_name, args):
    return f'tool.call{{"name":"{tool_name}","args":{json.dumps(args, ensure_ascii=False)}}}'


def build_tool_call():
    tool = random.choice(TOOLS)
    if tool == "search":
        args = {"q": random.choice(TOPICS)}
        obs = random.choice(OBS_SEARCH)
    elif tool == "calc":
        expr = rand_expr()
        args = {"expr": expr}
        result = eval_expr(expr)
        obs = f"计算结果为 {result}。"
    elif tool == "lookup":
        key = random.choice(["企业政策/报销", "API 错误码/429", "旅行箱尺寸", "签证材料清单"])
        args = {"key": key}
        obs = random.choice(OBS_LOOKUP)
    elif tool == "weather":
        args = {"location": random.choice(CITIES)}
        obs = random.choice(OBS_WEATHER).format(
            t=random.choice([18, 22, 26, 29, 33]),
            p=random.choice([10, 20, 40, 60]),
            cond=random.choice(["小雨", "晴", "多云"]),
        )
    else:
        args = {"topic": random.choice(["电影排片", "火车时刻", "会议日程", "航班信息"])}
        obs = random.choice(OBS_SCHEDULE).format(time=random.choice(["10:30", "14:00", "16:20", "19:45"]))

    return tool, args, obs


def build_react():
    theme = random.choice(THEMES)
    user = build_user(theme)

    thought1 = random.choice(THOUGHTS)
    tool1, args1, obs1 = build_tool_call()

    steps = [
        f"Thought: {thought1}",
        f"Action: {make_action(tool1, args1)}",
        f"Observation: {obs1}",
    ]

    if random.random() < 0.3:
        tool2, args2, obs2 = build_tool_call()
        steps += [
            "Thought: 进一步补充信息。",
            f"Action: {make_action(tool2, args2)}",
            f"Observation: {obs2}",
        ]

    final = random.choice(FINAL_TEMPLATES).format(
        rec=random.choice(PRODUCTS),
        note=random.choice(NOTES),
        reason=random.choice(REASONS),
    )

    assistant = "\n".join(steps + ["Thought: 形成结论。", f"Final: {final}"])

    return {
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ]
    }


def main():
    parser = argparse.ArgumentParser(description="Template-based ReAct data generator.")
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", encoding="utf-8") as f:
        for _ in range(args.count):
            item = build_react()
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Wrote {args.count} items to {out_path}")


if __name__ == "__main__":
    main()
