"""Rendering for Cairn Analyst: messages, the agent's steps, results, and the canvas."""

from __future__ import annotations

import inspect
import os
import re
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from utils import agent, charts, data, pricing
from utils.files import Attachment, Profile
from utils.format import money, pct

STATIC = Path(__file__).parent.parent / "static"
AVATAR = str(STATIC / "icon.svg")
CURSOR = ":primary[▍]"
PACES = {"Natural": 0.45, "Instant": 0.0}
PACE_LABELS = {"Natural": "逐步显示", "Instant": "立即显示"}
CANVAS_KINDS = {"revenue", "pricing", "restock", "summary", "file"}

COLUMNS: dict[str, Any] = {
    "channel": st.column_config.TextColumn("渠道"),
    "category": st.column_config.TextColumn("品类"),
    "previous": st.column_config.NumberColumn("前一周", format="$%,.0f"),
    "last": st.column_config.NumberColumn("上周", format="$%,.0f"),
    "change": st.column_config.NumberColumn("变动额", format="$%,.0f"),
    "change_pct": st.column_config.NumberColumn("变动率", format="percent"),
    "item": st.column_config.TextColumn("商品"),
    "dc": st.column_config.TextColumn("配送中心"),
    "on_hand": st.column_config.NumberColumn("现有库存", format="localized"),
    "on_order": st.column_config.NumberColumn("在途库存", format="localized"),
    "weekly_forecast": st.column_config.NumberColumn(
        "每周需求预测", format="localized"
    ),
    "days_of_cover": st.column_config.NumberColumn("库存可用天数", format="%d 天"),
    "order_qty": st.column_config.NumberColumn("订购数量", format="localized"),
    "value": st.column_config.NumberColumn("订单金额", format="$%,.0f"),
    "unit_cost": st.column_config.NumberColumn("单位成本", format="dollar"),
    "case_pack": st.column_config.NumberColumn("每箱件数"),
    "supplier": st.column_config.TextColumn("供应商"),
    "confidence": st.column_config.ProgressColumn(
        "置信度", format="percent", min_value=0, max_value=1, width="small"
    ),
    "po": st.column_config.TextColumn("采购单号"),
    "column": st.column_config.TextColumn("列名"),
    "type": st.column_config.TextColumn("数据类型"),
    "missing": st.column_config.ProgressColumn(
        "缺失比例", format="percent", min_value=0, max_value=1, width="small"
    ),
    "distinct": st.column_config.NumberColumn("不同值数量", format="localized"),
    "example": st.column_config.TextColumn("示例值"),
}


# Messages -------------------------------------------------------------------


def new_id() -> str:
    return uuid.uuid4().hex[:8]


def conversation(text: str) -> list[dict[str, Any]]:
    """A finished exchange for a request, as it's kept in history."""
    return [
        {"role": "user", "id": new_id(), "text": text, "attachments": []},
        {"role": "assistant", "id": new_id(), "reply": agent.reply(text)},
    ]


def chats() -> dict[str, list[dict[str, Any]]]:
    """Every conversation in the session by ID, least recently active first.

    A new session starts with a few earlier chats, so the sidebar has
    something to show.
    """
    if "chats" not in st.session_state:
        st.session_state.chats = {
            new_id(): conversation(text) for text in agent.EARLIER_CHATS
        }
    return st.session_state.chats


def chat_id() -> str:
    """The ID of the open conversation."""
    return st.session_state.setdefault("chat_id", new_id())


def messages() -> list[dict[str, Any]]:
    """The open conversation."""
    return chats().setdefault(chat_id(), [])


def title(history: list[dict[str, Any]]) -> str:
    return next(
        (m["reply"].title for m in history if "reply" in m), history[0]["text"][:48]
    )


def find(message_id: str) -> dict[str, Any]:
    return next(m for m in messages() if m["id"] == message_id)


def pace() -> float:
    if "AGENT_APP_PACE" in os.environ:
        return float(os.environ["AGENT_APP_PACE"])
    return PACES[st.session_state.get("pace", "Natural")]


def pause(seconds: float) -> None:
    if pace():
        time.sleep(seconds * pace())


def words(text: str) -> Iterator[str]:
    """The answer, a word at a time, the way a model streams it."""
    for token in re.findall(r"\s*(?:[\u3400-\u9fff]{1,4}|[^\s\u3400-\u9fff]+)", text):
        pause(0.04)
        yield token


def render_user(message: dict[str, Any]) -> None:
    with st.chat_message("user"):
        attachments: list[Attachment] = message.get("attachments", [])
        images = [a for a in attachments if a.is_image]
        others = [a for a in attachments if not a.is_image]
        if images:
            with st.container(horizontal=True):
                for image in images:
                    st.image(image.data, width=220, caption=image.name)
        if others:
            with st.container(horizontal=True, gap="small"):
                for file in others:
                    st.badge(
                        f"{file.name} · {file.size_label}",
                        icon=":material/attach_file:",
                        color="gray",
                    )
        if message["text"]:
            st.markdown(message["text"])


def render_assistant(message: dict[str, Any]) -> None:
    with st.chat_message("assistant", avatar=AVATAR):
        if "note" in message:
            st.markdown(message["note"])
            return
        reply: agent.Reply = message["reply"]
        steps(reply, live=False)
        st.markdown(reply.answer)
        result(reply, message["id"])
        actions(reply, message["id"])


def followups(slot: Any, message: dict[str, Any]) -> None:
    """The latest reply's follow-ups, in one row above the chat input.

    The pills sit in a container inside ``slot``, an ``st.bottom.empty()``. On
    a run that doesn't call this, such as while a new reply streams, the slot
    stays empty, which removes the pills right away. Pills placed directly in
    the slot would stay on screen until the reply finishes.
    """
    with slot.container():
        st.pills(
            "继续提问",
            list(message["reply"].followups),
            label_visibility="collapsed",
            wrap=False,
            key=f"followup_{message['id']}",
        )


def respond(text: str, attachments: list[Attachment]) -> dict[str, Any]:
    """Run the agent for a request and show its work as it happens."""
    message_id = new_id()
    with st.chat_message("assistant", avatar=AVATAR):
        reply = agent.reply(text, attachments)
        steps(reply, live=True)
        st.write_stream(words(reply.answer), cursor=CURSOR)
        result(reply, message_id)
        actions(reply, message_id)
    return {"role": "assistant", "id": message_id, "reply": reply}


def stopped(retry: Any) -> None:
    """The reply to a request whose run someone stopped."""
    with st.chat_message("assistant", avatar=AVATAR):
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("已停止回复。")
            st.button(
                "重试", icon=":material/refresh:", type="tertiary", on_click=retry
            )


# The agent's steps ----------------------------------------------------------


def steps(reply: agent.Reply, *, live: bool) -> None:
    """The agent's work as a compact "Thought for N seconds" toggle over a step timeline."""
    if not reply.steps:
        return
    seconds = reply.thinking_seconds
    done = f"分析用时 {seconds} 秒"
    if not live:
        with st.status(done, type="compact", state="complete"):
            for step in reply.steps:
                with st.status(step.label, type="step", state="complete"):
                    step_details(step)
        return

    show = st.session_state.get("show_steps", True)
    with st.status(":shimmer[正在分析]", type="compact", expanded=show) as thinking:
        for step in reply.steps:
            with st.status(
                f":shimmer[{step.running}]", type="step", expanded=True
            ) as status:
                pause(step.seconds)
                step_details(step)
                status.update(label=step.label, state="complete")
        thinking.update(label=done, state="complete", expanded=False)


def step_details(step: agent.Step) -> None:
    if step.detail:
        st.markdown(step.detail)
    if step.code:
        st.code(step.code, language=step.language, wrap_lines=True)
    if step.table is not None:
        st.dataframe(
            step.table.replace(
                {"channel": data.CHANNEL_LABELS, "category": data.CATEGORY_LABELS}
            ),
            hide_index=True,
            column_config=COLUMNS,
        )


# Results in the message -----------------------------------------------------


def result(reply: agent.Reply, message_id: str) -> None:
    artifact = reply.artifact
    if reply.kind == "revenue":
        revenue_metrics(artifact)
        with st.container(border=True):
            st.markdown("**营收变动瀑布图**")
            st.caption(
                f"西区 · {data.week_label(artifact.week)}当周与前一周对比"
            )
            st.echarts_chart(
                charts.revenue_bridge(artifact),
                height=280,
                alt="上周营收变动瀑布图。线上外套降幅最大，露营用品批发下降，鞋类增长。",
            )
    elif reply.kind == "pricing":
        pricing_metrics(artifact)
        with st.container(border=True):
            st.markdown("**未来八周毛利**")
            st.caption(
                "每个价格模拟 2,000 次，箱体显示中间 50% 的结果"
            )
            st.echarts_chart(
                charts.margin_range(artifact),
                height=260,
                alt="巅峰羽绒服三种定价方案的毛利区间",
            )
    elif reply.kind == "restock":
        restock_summary(artifact, message_id)
    elif reply.kind == "summary":
        kpi_grid(artifact.kpis)
    elif reply.kind == "file":
        file_result(artifact)


def revenue_metrics(change: data.RevenueChange) -> None:
    totals = data.weekly_revenue()
    weekly = (
        totals[totals["region"] == change.region]
        .groupby("week")[["net_revenue", "orders"]]
        .sum()
    )
    grid = st.grid(3, gap="small")
    grid.metric(
        "净营收",
        money(change.revenue),
        f"{change.change_pct:+.1%}",
        chart_data=weekly["net_revenue"],
        chart_type="area",
        delta_description="较前一周",
        border=True,
    )
    grid.metric(
        "订单量",
        f"{change.orders:,.0f}",
        f"{change.orders / change.previous_orders - 1:+.1%}",
        chart_data=weekly["orders"],
        chart_type="area",
        delta_description="较前一周",
        border=True,
    )
    grid.metric(
        "客单价",
        f"${change.average_order:,.0f}",
        f"{change.average_order / change.previous_average_order - 1:+.1%}",
        chart_data=weekly["net_revenue"] / weekly["orders"],
        chart_type="area",
        delta_description="较前一周",
        border=True,
    )


def price_name(outcome: pricing.Outcome) -> str:
    return f"${outcome.price:.0f}" + (
        "（现价）" if outcome.label == "Current price" else f"（{outcome.label}）"
    )


def pricing_metrics(outcomes: list[pricing.Outcome]) -> None:
    current = next(o for o in outcomes if o.label == "Current price")
    grid = st.grid(3, gap="small")
    for outcome in outcomes:
        gap = outcome.p(50) - current.p(50)
        grid.metric(
            price_name(outcome),
            money(outcome.p(50)),
            None
            if outcome is current
            else ("+" if gap >= 0 else "-") + money(abs(gap)),
            delta_description=None if outcome is current else "较现价",
            help=f"未来八周毛利中位数。第 10 百分位为 {money(outcome.p(10))}，"
            f"第 90 百分位为 {money(outcome.p(90))}。",
            border=True,
        )


def restock_summary(proposals: agent.Proposals, message_id: str) -> None:
    table = proposals.table
    view = table[["item", "dc", "days_of_cover", "order_qty", "value", "confidence"]]
    st.dataframe(view, hide_index=True, column_config=COLUMNS)
    with st.container(horizontal=True, vertical_alignment="center"):
        if proposals.submitted:
            st.badge(
                f"已批准 {len(proposals.approved)} 笔",
                icon=":material/task_alt:",
                color="green",
            )
        else:
            if st.button(
                "审核并批准",
                icon=":material/fact_check:",
                type="primary",
                key=f"review_{message_id}",
            ):
                canvas(message_id)
            st.caption("批准后才会提交采购订单。")


def kpi_grid(kpis: list[data.Kpi]) -> None:
    grid = st.grid(2, gap="small")
    for kpi in kpis:
        if kpi.kind == "percent":
            value, delta = (
                f"{kpi.value:.1%}",
                f"{(kpi.value - kpi.previous) * 100:+.1f} 个百分点",
            )
        else:
            value = money(kpi.value) if kpi.kind == "money" else f"{kpi.value:,.0f}"
            if kpi.label == "客单价":
                value = f"${kpi.value:,.2f}"
            delta = f"{kpi.value / kpi.previous - 1:+.1%}"
        grid.metric(
            kpi.label,
            value,
            delta,
            chart_data=kpi.history,
            chart_type="area",
            delta_description="较前一周",
            border=True,
        )


def file_result(profile: Profile) -> None:
    if profile.series is not None:
        with st.container(border=True):
            st.markdown(f"**{profile.series.value}**")
            st.caption(f"按 {profile.series.date} 汇总，来源为 {profile.name}")
            st.echarts_chart(
                charts.file_series(profile.series),
                height=240,
                alt=f"{profile.name} 中 {profile.series.value} 随时间的变化",
            )
    elif profile.frame is not None:
        st.dataframe(profile.frame.head(8), hide_index=True)


# Actions and follow-ups -----------------------------------------------------


def saved_feedback(message_id: str) -> None:
    score = st.session_state.get(f"feedback_{message_id}")
    if score is not None:
        st.toast(
            "感谢反馈。",
            icon=":material/thumb_up:" if score else ":material/thumb_down:",
        )


def actions(reply: agent.Reply, message_id: str) -> None:
    if reply.kind == "help":
        return
    with st.container(horizontal=True, vertical_alignment="center", gap="small"):
        st.feedback(
            "thumbs",
            key=f"feedback_{message_id}",
            on_change=saved_feedback,
            args=(message_id,),
        )
        if reply.kind in CANVAS_KINDS and not (
            reply.kind == "file" and reply.artifact.kind != "table"
        ):
            if st.button(
                "在分析面板中打开",
                icon=":material/right_panel_open:",
                type="tertiary",
                key=f"canvas_{message_id}",
            ):
                canvas(message_id)


# The canvas -----------------------------------------------------------------


@st.dialog("分析面板", position="right", width=860, icon=":material/right_panel_open:")
def canvas(message_id: str) -> None:
    """The full analysis behind a reply, in a resizable side drawer."""
    message = find(message_id)
    reply: agent.Reply = message["reply"]
    {
        "revenue": revenue_canvas,
        "pricing": pricing_canvas,
        "restock": restock_canvas,
        "summary": summary_canvas,
        "file": file_canvas,
    }[reply.kind](reply, message_id)


def revenue_canvas(reply: agent.Reply, message_id: str) -> None:
    change: data.RevenueChange = reply.artifact
    st.title(f"西区营收 · {data.week_label(change.week)}当周", anchor=False)
    st.caption(
        "净营收采用认证口径 · 来自 `cairn.sales.revenue` · "
        f"较前一周 {pct(change.change_pct)}"
    )
    revenue_metrics(change)
    bridge, trend, cells, query = st.tabs(["变动明细", "趋势", "按品类", "查询语句"])
    with bridge:
        st.echarts_chart(
            charts.revenue_bridge(change),
            height=340,
            alt="按影响因素拆解上周营收变动",
        )
        for driver in change.drivers:
            st.markdown(
                f"**{driver.label}** · {money(driver.change)} · {driver.detail}"
            )
    with trend:
        st.echarts_chart(
            charts.revenue_trend(change),
            height=320,
            alt="西区过去 12 周分渠道净营收",
        )
        st.caption(
            "上周线上营收下降，门店和批发渠道保持平稳。"
        )
    with cells:
        st.dataframe(
            change.by_cell.replace(
                {"channel": data.CHANNEL_LABELS, "category": data.CATEGORY_LABELS}
            ),
            hide_index=True,
            column_config=COLUMNS,
        )
    with query:
        st.code(agent.REVENUE_SQL, language="sql")
        st.markdown(
            "**净营收**为销售总额扣除退货和折扣后的金额，不含税。"
            "**订单量**为扣除取消订单后的已完成订单数。两项指标与营收仪表盘使用同一语义视图。"
        )


def pricing_canvas(reply: agent.Reply, message_id: str) -> None:
    outcomes: list[pricing.Outcome] = reply.artifact
    st.title(f"{data.JACKET.name}的三种定价方案", anchor=False)
    st.caption(
        f"每种价格模拟 {pricing.RUNS:,} 次 · 未来 {pricing.WEEKS} 周 · "
        "毛利已扣除商品成本"
    )
    pricing_metrics(outcomes)
    outcomes_tab, weekly_tab, assumptions_tab, method_tab = st.tabs(
        ["模拟结果", "每周销量", "模拟假设", "计算方法"]
    )
    with outcomes_tab:
        st.echarts_chart(
            charts.margin_range(outcomes),
            height=300,
            alt="各价格的毛利区间",
        )
        table = pd.DataFrame(
            {
                "价格": [price_name(o) for o in outcomes],
                "销量": [o.units_sold for o in outcomes],
                "未满足的需求": [o.lost_units for o in outcomes],
                "毛利第 10 百分位": [o.p(10) for o in outcomes],
                "毛利中位数": [o.p(50) for o in outcomes],
                "毛利第 90 百分位": [o.p(90) for o in outcomes],
            }
        )
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "销量": st.column_config.NumberColumn(format="localized"),
                "未满足的需求": st.column_config.NumberColumn(format="localized"),
                "毛利第 10 百分位": st.column_config.NumberColumn(format="$%,.0f"),
                "毛利中位数": st.column_config.NumberColumn(format="$%,.0f"),
                "毛利第 90 百分位": st.column_config.NumberColumn(format="$%,.0f"),
            },
        )
    with weekly_tab:
        st.echarts_chart(
            charts.weekly_units(outcomes),
            height=320,
            alt="各价格的周销量中位数与供货量对比",
        )
        st.caption(
            "里诺配送中心补货到仓前，所有定价方案的首周销量都受库存限制。"
        )
    with assumptions_tab:
        jacket = data.JACKET
        st.markdown(
            f"- **需求**每周 {jacket.weekly_demand:.0f} 件，售价为 ${jacket.price:.0f}\n"
            f"- **价格弹性**为 {jacket.elasticity} ± {jacket.elasticity_sd}, "
            "每次模拟抽样一次\n"
            "- **周度随机波动**服从对数正态分布，σ 为 0.16\n"
            f"- **单位成本**为 ${jacket.unit_cost:.0f}\n"
            f"- **供货**首周 {data.JACKET_SUPPLY[0]} 件，此后每周 "
            f"{data.JACKET_SUPPLY[1]} 件"
        )
    with method_tab:
        st.caption("模拟使用的函数如下。")
        st.code(inspect.getsource(pricing.simulate), language="python")


def restock_canvas(reply: agent.Reply, message_id: str) -> None:
    proposals: agent.Proposals = reply.artifact
    st.title("采购订单草稿", anchor=False)
    st.caption(
        "按每件商品未来六周的需求整箱订购。批准后才会提交采购订单。"
    )
    if proposals.submitted:
        st.success(
            f"已批准 {len(proposals.approved)} 笔订单，订单已进入采购队列。",
            icon=":material/task_alt:",
        )
        table = proposals.table.assign(
            status=proposals.table["po"].map(
                lambda po: "已批准" if po in proposals.approved else "草稿"
            )
        )
        st.dataframe(
            table[["status", "po", "item", "dc", "order_qty", "value"]],
            hide_index=True,
            column_config={**COLUMNS, "status": st.column_config.TextColumn("状态")},
        )
        return

    table = proposals.table.assign(
        supplier=proposals.table.apply(
            lambda row: (
                f"{row['supplier']}（新供应商）" if row["new_supplier"] else row["supplier"]
            ),
            axis=1,
        )
    )
    columns = [
        "approve",
        "item",
        "dc",
        "days_of_cover",
        "order_qty",
        "unit_cost",
        "supplier",
        "confidence",
    ]
    edited = st.data_editor(
        table[columns],
        hide_index=True,
        disabled=[c for c in columns if c not in ("approve", "order_qty")],
        column_config={
            **COLUMNS,
            "approve": st.column_config.CheckboxColumn("批准", width=100),
            "order_qty": st.column_config.NumberColumn(
                "订购数量",
                min_value=0,
                step=1,
                format="localized",
                help="只能按整箱订购",
            ),
        },
        key=f"orders_{message_id}",
    )
    edited = edited.assign(
        value=edited["order_qty"] * edited["unit_cost"],
        case_pack=proposals.table["case_pack"].values,
    )
    chosen = edited[edited["approve"]]
    with st.container(horizontal=True, gap="small"):
        st.metric("已选订单", f"{len(chosen)} / {len(edited)}", border=True)
        st.metric("订单总金额", money(chosen["value"].sum()), border=True)
        st.metric(
            "最大单笔金额",
            money(chosen["value"].max() if len(chosen) else 0),
            border=True,
            help=f"每笔订单金额不得超过 {money(agent.ORDER_CAP)}。",
        )

    problem = agent.validate_orders(edited)
    if st.button(
        f"批准 {len(chosen)} 笔订单",
        icon=":material/check:",
        type="primary",
        disabled=chosen.empty,
        key=f"approve_{message_id}",
    ):
        if problem:
            st.error(problem, icon=":material/error:")
        else:
            proposals.table = proposals.table.assign(
                order_qty=edited["order_qty"].values
            ).assign(value=lambda t: t["order_qty"] * t["unit_cost"])
            proposals.submitted = True
            proposals.approved = list(proposals.table.loc[chosen.index, "po"])
            drafts = len(edited) - len(chosen)
            messages().append(
                {
                    "role": "assistant",
                    "id": new_id(),
                    "note": f":green-badge[:material/task_alt: 已批准] "
                    f"**{len(chosen)} 笔采购订单**已进入采购队列，"
                    f"总金额为 **{money(chosen['value'].sum())}**。"
                    + (f"其余 {drafts} 笔仍为草稿。" if drafts else ""),
                }
            )
            st.rerun()


def summary_canvas(reply: agent.Reply, message_id: str) -> None:
    summary: agent.Summary = reply.artifact
    st.title(f"经营周报 · {summary.week}当周", anchor=False)
    st.caption("根据已认证的关键指标生成，请在发送前审阅。")
    kpi_grid(summary.kpis)
    with st.container(border=True):
        st.markdown(reply.answer)
    st.download_button(
        "下载文本周报（Markdown）",
        summary.document,
        file_name=f"经营周报-{summary.week}.md",
        mime="text/markdown",
        icon=":material/download:",
    )


def file_canvas(reply: agent.Reply, message_id: str) -> None:
    profile: Profile = reply.artifact
    st.title(profile.name, anchor=False)
    st.caption(profile.summary)
    if profile.frame is None:
        return
    tabs = ["数据行", "列概况"] + (["图表"] if profile.series is not None else [])
    rows, columns, *chart = st.tabs(tabs)
    with rows:
        st.dataframe(profile.frame, hide_index=True, height=420)
    with columns:
        st.dataframe(profile.columns, hide_index=True, column_config=COLUMNS)
    if chart and profile.series is not None:
        with chart[0]:
            st.echarts_chart(
                charts.file_series(profile.series),
                height=320,
                alt=f"{profile.series.value} 随时间的变化",
            )


def transcript() -> str:
    lines = []
    for message in messages():
        if message["role"] == "user":
            lines.append(f"**你** {message['text']}")
        elif "note" in message:
            lines.append(
                f"**凯恩智能分析助手** {re.sub(r':[a-z-]+\[[^\]]*\]', '', message['note']).strip()}"
            )
        else:
            lines.append(f"**凯恩智能分析助手** {message['reply'].answer}")
    return "\n\n".join(lines) + "\n"
