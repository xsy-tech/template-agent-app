"""Headless checks for Cairn Analyst. Run with ``pytest tests`` from the app folder.

``AGENT_APP_PACE=0`` skips the demo's pauses, so every reply is instant.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_DIR = Path(__file__).parent.parent
APP = str(APP_DIR / "streamlit_app.py")
sys.path.insert(0, str(APP_DIR))
os.environ["AGENT_APP_PACE"] = "0"

from utils import agent, files  # noqa: E402


@pytest.fixture
def at() -> AppTest:
    return AppTest.from_file(APP, default_timeout=30).run()


def ask(at: AppTest, text: str) -> AppTest:
    at.chat_input[0].set_value(text).run()
    assert not at.exception
    return at


def answers(at: AppTest) -> str:
    return "\n".join(m.value for m in at.markdown)


def test_welcome_renders(at: AppTest) -> None:
    assert not at.exception
    assert at.title[0].value == "今天想分析什么？"
    assert at.chat_input[0].placeholder == "询问销售、需求或库存情况"


def test_revenue_question_explains_the_drop(at: AppTest) -> None:
    ask(at, "为什么上周西区净营收下降了？")
    assert "上周西区净营收下降" in answers(at)
    assert "万美元" in answers(at)
    assert {"净营收", "订单量", "客单价"} <= {m.label for m in at.metric}


def test_pricing_compares_three_prices(at: AppTest) -> None:
    ask(at, "Compare three price scenarios for the Summit down jacket")
    labels = [m.label for m in at.metric]
    assert labels == ["$224（-10%）", "$249（现价）", "$274（+10%）"]


def recent_chats(at: AppTest) -> list[str]:
    return [b.label for b in at.sidebar.button if b.key and b.key.startswith("chat_")]


def test_recent_chats_reopen_and_reorder(at: AppTest) -> None:
    assert recent_chats(at) == [
        "巅峰羽绒服定价方案",
        "管理层经营周报",
    ]
    next(b for b in at.button if b.label == "管理层经营周报").click().run()
    assert {"净营收", "订单量"} <= {m.label for m in at.metric}
    assert recent_chats(at)[1] == "**管理层经营周报**"

    at.sidebar.button[0].click().run()
    ask(at, "Why did net revenue in the West fall last week?")
    assert recent_chats(at)[0] == "**西区营收为何下降**"
    assert len(recent_chats(at)) == 3


def test_followups_send_their_prompt(at: AppTest) -> None:
    ask(at, "Why did net revenue in the West fall last week?")
    followup = next(p for p in at.pills if p.key.startswith("followup_"))
    followup.set_value(":material/sell: 比较定价方案").run()
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert labels[-3:] == ["$224（-10%）", "$249（现价）", "$274（+10%）"]


def test_unknown_requests_get_help(at: AppTest) -> None:
    ask(at, "What's the weather in Reno?")
    assert "这个问题暂时没有对应的演示分析" in answers(at)


def test_routing() -> None:
    assert agent.route("Draft restock orders", []) == "restock"
    assert agent.route("Summarize the week", []) == "summary"
    assert agent.route("What if we cut the price?", []) == "pricing"
    assert agent.route("Why did sales drop?", []) == "revenue"
    assert agent.route("为有缺货风险的商品起草采购订单", []) == "restock"
    assert agent.route("为管理层总结上周经营情况", []) == "summary"
    assert agent.route("比较 巅峰羽绒服的三种定价方案", []) == "pricing"
    assert agent.route("上周西区的净营收为什么下降？", []) == "revenue"


def test_orders_need_whole_cases_and_a_selection() -> None:
    table = agent.proposals()
    assert agent.validate_orders(table) is None
    assert (
        agent.validate_orders(table.assign(approve=False))
        == "请至少选择一笔要批准的订单。"
    )
    odd = table.copy()
    odd.loc[0, "order_qty"] += 1
    assert "须按整箱订购" in agent.validate_orders(odd)


def test_csv_profile_finds_the_series() -> None:
    csv = (
        b"date,units,revenue\n2026-01-01,10,120.5\n2026-01-02,12,140\n2026-01-03,,98\n"
    )
    profile = files.profile(files.Attachment("sales.csv", "text/csv", len(csv), csv))
    assert profile.kind == "table"
    assert profile.series is not None and profile.series.value == "revenue"
    assert "3 行、3 列" in files.describe(profile, "")
