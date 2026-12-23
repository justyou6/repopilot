#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Day 01 — 手写 Function Calling 循环（不使用 Agents SDK）

目标：亲手理解一次完整的工具调用流程：
    模型提出 tool_calls -> 我们的代码执行本地函数 -> 把结果用 role=tool 发回模型
    -> 模型基于工具结果给出最终回答。

运行：
    cd F:\repopilot
    .\.venv\Scripts\python.exe experiments\day01_manual_tool_loop.py

注意：模型并不会真的执行 add / get_time；它只输出“我想调用哪个函数、参数是什么”，
      真正执行函数的是下面这段 Python 代码。
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

from dotenv import load_dotenv
from openai import OpenAI


# ---------------------------------------------------------------------------
# 1. 读取配置
# ---------------------------------------------------------------------------
# 本文件在 F:\repopilot\experiments\ 下，.env 在项目根目录 F:\repopilot\。
# load_dotenv 会读取 .env 并写入 os.environ（不会覆盖已存在的环境变量）。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL", "https://api.deepseek.com")
MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

if not API_KEY or API_KEY.startswith("REPLACE_WITH"):
    raise SystemExit("请先在 F:\\repopilot\\.env 中填写 LLM_API_KEY")

# DeepSeek 的接口是 OpenAI 兼容的，所以可以直接用 OpenAI 官方 SDK。
# base_url 指向 DeepSeek，而不是 api.openai.com。
client = OpenAI(api_key=API_KEY, base_url=BASE_URL, timeout=60)

# 防止模型反复调用工具停不下来。真实项目里还应该加超时和成本预算。
MAX_STEPS = 6


# ---------------------------------------------------------------------------
# 2. 本地工具函数（真正执行的代码）
# ---------------------------------------------------------------------------
# 为了演示简单，时间使用固定 UTC 偏移，没有处理夏令时。
_CITY_OFFSETS: dict[str, int] = {
    "北京": 8, "Beijing": 8,
    "上海": 8, "Shanghai": 8,
    "东京": 9, "Tokyo": 9,
    "伦敦": 0, "London": 0,
    "纽约": -5, "New York": -5,
}


def add(a: float, b: float) -> dict[str, Any]:
    """返回两个数字的和。"""
    return {"a": a, "b": b, "result": a + b}


def get_time(city: str) -> dict[str, Any]:
    """返回示例城市当前的 UTC 时间（固定时区偏移，演示用）。"""
    offset = _CITY_OFFSETS.get(city)
    if offset is None:
        return {
            "error": f"暂不支持的城市: {city}",
            "supported": sorted(set(_CITY_OFFSETS)),
        }
    now = datetime.now(timezone.utc) + timedelta(hours=offset)
    return {
        "city": city,
        "utc_offset": f"UTC{offset:+d}",
        "time": now.strftime("%Y-%m-%d %H:%M:%S"),
    }


# 函数名 -> 可调用对象。执行工具时用这个字典按名字查函数。
TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "add": add,
    "get_time": get_time,
}


# ---------------------------------------------------------------------------
# 3. 告诉模型有哪些工具（JSON Schema）
# ---------------------------------------------------------------------------
# 模型只能看到这份说明，它不知道 Python 函数体的实现。
# description 写得越清楚，模型越容易在正确的时候选择正确的工具。
TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "add",
            "description": "计算两个数字的和。只要问题涉及数值加法，就应该调用这个工具。",
            "parameters": {
                "type": "object",
                "properties": {
                    "a": {"type": "number", "description": "第一个加数"},
                    "b": {"type": "number", "description": "第二个加数"},
                },
                "required": ["a", "b"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_time",
            "description": "查询指定城市当前的日期和时间。",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {
                        "type": "string",
                        "description": "城市名，例如：北京、上海、东京、伦敦、纽约",
                    }
                },
                "required": ["city"],
                "additionalProperties": False,
            },
        },
    },
]


# ---------------------------------------------------------------------------
# 4. 执行模型请求的工具调用
# ---------------------------------------------------------------------------
def execute_tool(name: str, raw_arguments: str) -> dict[str, Any]:
    """
    模型返回的 arguments 是一个 JSON 字符串（不是 dict）。
    这里负责：找函数 -> 解析 JSON -> 调用本地函数 -> 返回结果。
    任何一步出错都返回 {"error": ...}，让模型知道失败原因，而不是让程序崩掉。
    """
    if name not in TOOL_FUNCTIONS:
        return {"error": f"未知工具: {name}"}

    try:
        arguments = json.loads(raw_arguments or "{}")
    except json.JSONDecodeError as exc:
        return {"error": f"工具参数不是合法 JSON: {exc}"}

    if not isinstance(arguments, dict):
        return {"error": "工具参数必须是 JSON 对象"}

    try:
        return TOOL_FUNCTIONS[name](**arguments)
    except Exception as exc:  # 例如参数类型不对、缺参数
        return {"error": f"工具执行失败: {type(exc).__name__}: {exc}"}


# ---------------------------------------------------------------------------
# 5. 一次问答的主循环（Function Calling 的核心）
# ---------------------------------------------------------------------------
def run_query(question: str) -> None:
    print("\n" + "=" * 72)
    print(f"用户: {question}")

    # messages 是模型能看到的“对话记忆”。
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": "你是一个严谨的助手。需要计算或查询时间时必须调用提供的工具，不要自己心算或猜测。回答用中文。",
        },
        {"role": "user", "content": question},
    ]

    total_prompt_tokens = 0
    total_completion_tokens = 0

    for step in range(1, MAX_STEPS + 1):
        # 把 messages 和 tools 一起发给模型。
        # 使用非思考模式，让工具调用流程更直接、更易观察（deepseek-flash 默认开启思考模式）。
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=TOOLS,
            tool_choice="auto",          # auto：模型自己决定是直接回答，还是调用工具
            temperature=0.0,             # 这个练习要求结果稳定
            max_tokens=512,
            extra_body={"thinking": {"type": "disabled"}},
        )

        usage = response.usage
        if usage is not None:
            total_prompt_tokens += usage.prompt_tokens
            total_completion_tokens += usage.completion_tokens
            print(f"[第 {step} 步] tokens: 输入 {usage.prompt_tokens} / 输出 {usage.completion_tokens}")

        message = response.choices[0].message

        # 把 assistant 消息原样加入历史。它可能包含 content，也可能包含 tool_calls。
        messages.append(message.model_dump(exclude_none=True))

        tool_calls = message.tool_calls or []
        if not tool_calls:
            # 没有工具调用 => 模型给出了最终回答，循环结束。
            print(f"助手: {message.content}")
            print(f"完成，共 {step} 步；累计 tokens：输入 {total_prompt_tokens} / 输出 {total_completion_tokens}")
            return

        # 有工具调用 => 我们的代码逐个执行，再把结果追加成 role=tool 的消息。
        print(f"[第 {step} 步] 模型请求调用 {len(tool_calls)} 个工具：")
        for call in tool_calls:
            name = call.function.name
            raw_arguments = call.function.arguments
            print(f"  - {name}({raw_arguments})   tool_call_id={call.id}")

            result = execute_tool(name, raw_arguments)
            print(f"    -> 本地执行结果: {json.dumps(result, ensure_ascii=False)}")

            # tool_call_id 必须和上面的 call.id 对应，模型才知道这是哪个调用的结果。
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": call.id,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )
        # 注意：这里 for 结束后会回到循环顶部，用新的 messages 再请求模型一次。

    # 如果在 MAX_STEPS 步内模型一直没有给出最终回答，就强制结束。
    print(f"达到最大步数 {MAX_STEPS}，仍未得到最终回答，已强制停止。")


if __name__ == "__main__":
    # 三个用例：不用工具、用 1 个工具、用 2 个工具。
    demo_questions = [
        "用一句话解释什么是大语言模型？",
        "请帮我计算 12.5 + 7.25 等于多少？",
        "请先计算 3 加 4 等于多少，然后告诉我北京现在几点。",
    ]
    for question in demo_questions:
        run_query(question)
