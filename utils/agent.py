"""The demo's agent: scripted analyses that compute real answers from synthetic data.

No model is called. ``reply`` picks one of the scripted analyses for the
request and returns a ``Reply``: the steps the agent took, the answer to
stream, and an artifact for the message and the canvas. The numbers come from
``utils.data`` and ``utils.pricing``, so they are consistent everywhere.

To use a real model, keep the ``Reply`` shape and build it from your model's
or agent framework's events: tool calls become ``Step`` objects, and the
answer is the model's streamed text.
"""

from __future__ import annotations

import inspect
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Literal

import pandas as pd

from utils import data, files, pricing
from utils.format import money, pct, signed_money

Kind = Literal["revenue", "pricing", "restock", "summary", "file", "help"]


@dataclass
class Step:
    """One tool call or stage of work, shown as a step in the timeline."""

    label: str  # When it's done, such as "Queried weekly revenue"
    running: str  # While it runs, such as "Querying weekly revenue"
    seconds: float  # How long the step takes in the demo's story
    detail: str = ""  # Markdown
    code: str | None = None
    language: str = "sql"
    table: pd.DataFrame | None = None


@dataclass
class Reply:
    kind: Kind
    title: str  # A short title for the conversation
    answer: str  # Markdown, streamed into the message
    steps: list[Step] = field(default_factory=list)
    artifact: Any = None
    followups: dict[str, str] = field(default_factory=dict)  # Label to prompt

    @property
    def thinking_seconds(self) -> int:
        return max(1, round(sum(step.seconds for step in self.steps)))


SUGGESTIONS = {
    ":material/trending_down: 西区营收为何下降": "上周西区的净营收为什么下降？",
    ":material/sell: 比较定价方案": "比较巅峰羽绒服的三种定价方案",
    ":material/inventory: 起草补货订单": "为有缺货风险的商品起草采购订单",
    ":material/summarize: 总结上周经营情况": "为管理层总结上周经营情况",
}
FOLLOWUPS = {
    **SUGGESTIONS,
    ":material/inventory: 为羽绒服补货": "为巅峰羽绒服起草补货订单",
}

# Requests from before the session, oldest first, so the recent chats aren't empty
EARLIER_CHATS = [
    "为管理层总结上周经营情况",
    "比较巅峰羽绒服的三种定价方案",
]

ROUTES: list[tuple[Kind, str]] = [
    ("pricing", r"price|pricing|scenario|elastic|discount|markdown|simulat|价格|定价|售价|降价|涨价|提价|折扣|价格弹性"),
    ("restock", r"restock|reorder|replenish|purchase|stock|inventory|\border|补货|采购|缺货|库存|备货"),
    ("summary", r"summar|leadership|update|brief|recap|report|kpi|周报|总结|简报|汇报|管理层|经营概况|经营指标"),
    ("revenue", r"revenue|sales|fell|fall|drop|declin|down|why|west|营收|收入|销售|收益|西区|西部"),
]


def followups(*labels: str) -> dict[str, str]:
    return {label: FOLLOWUPS[label] for label in labels}


def route(text: str, attachments: list[files.Attachment]) -> Kind:
    if attachments:
        return "file"
    lowered = text.lower()
    for kind, pattern in ROUTES:
        if re.search(pattern, lowered):
            return kind
    return "help"


def reply(text: str, attachments: list[files.Attachment] | None = None) -> Reply:
    """The agent's reply to a request, with the steps it took to get there."""
    attachments = attachments or []
    kind = route(text, attachments)
    if kind == "file":
        return file_reply(text, attachments)
    return {
        "revenue": revenue_reply,
        "pricing": pricing_reply,
        "restock": restock_reply,
        "summary": summary_reply,
        "help": help_reply,
    }[kind]()


def revenue_reply() -> Reply:
    change = data.revenue_change("West")
    stockout, slip, launch, other = change.drivers
    week = data.week_label(change.week)
    movers = change.by_cell.head(4)[
        ["channel", "category", "previous", "last", "change"]
    ]

    answer = (
        f"**上周西区净营收下降 {pct(change.change_pct, signed=False)}，降至 "
        f"{money(change.revenue)}**，比前一周少 {money(-change.change)}。主要有两个原因。\n\n"
        f"1. **{data.STOCKOUT_ITEM}线上售罄。** {data.STOCKOUT_DC}配送中心周二断货，"
        f"线上外套营收减少 {money(-stockout.change)}。商品页浏览量保持稳定，销售减少主要源于缺货。\n"
        f"2. **一笔批发订单延后了一周。** {data.WHOLESALE_ACCOUNT} 的露营用品订单"
        f"（{data.SLIPPED_PO}，{money(data.WHOLESALE_SLIP)}）推迟到本周，"
        f"上周露营用品批发营收因此减少 {money(-slip.change)}。\n\n"
        f"{data.LAUNCH_ITEM}上市带动鞋类营收增加 {money(launch.change)}，抵消了部分降幅。"
        f"其他业务合计变动 {signed_money(other.change)}，处于正常周度波动范围。\n\n"
        "可以先为羽绒服补货，再比较到货后的定价方案。"
    )

    steps = [
        Step(
            "已读取指标定义",
            "正在读取指标定义",
            0.9,
            "**净营收**为销售总额扣除退货和折扣后的金额，不含税。营收仪表盘使用同一认证口径。",
        ),
        Step(
            "已查询西区周度营收",
            "正在查询西区周度营收",
            2.1,
            f"12 周 · 3 个渠道 · 5 个品类 · {len(change.by_cell) * 12} 行",
            code=REVENUE_SQL,
        ),
        Step(
            "已按渠道和品类拆解变动",
            "正在拆解营收变动",
            1.6,
            f"{week}当周与前一周相比，变动最大的渠道和品类如下。",
            table=movers,
        ),
        Step(
            "已核对库存和订单记录",
            "正在核对库存和订单记录",
            1.4,
            f"- {data.STOCKOUT_ITEM}自周二起在{data.STOCKOUT_DC}配送中心库存为零，商品页浏览量持平。\n"
            f"- {data.WHOLESALE_ACCOUNT} 的订单 {data.SLIPPED_PO} 延后一周发货。",
        ),
    ]
    return Reply(
        "revenue",
        "西区营收为何下降",
        answer,
        steps,
        artifact=change,
        followups=followups(
            ":material/inventory: 为羽绒服补货",
            ":material/sell: 比较定价方案",
            ":material/summarize: 总结上周经营情况",
        ),
    )


def pricing_reply() -> Reply:
    started = time.perf_counter()
    outcomes = pricing.compare()
    elapsed = time.perf_counter() - started
    cut, current, raised = outcomes
    best = max(outcomes, key=lambda o: o.p(50))

    def describe(outcome: pricing.Outcome) -> str:
        label = "现价" if outcome is current else outcome.label
        description = (
            f"**${outcome.price:.0f}**（{label}）预计售出约 {outcome.units_sold:,.0f} 件，"
            f"毛利中位数为 {money(outcome.p(50))}。"
        )
        if outcome is cut:
            description += (
                f"该方案销量最高，但里诺配送中心下周才到货，"
                f"预计约有 {outcome.lost_units:,.0f} 件需求无法满足。"
            )
        if outcome is raised and outcome.p(10) > current.p(50):
            description += f"即使在第 10 百分位情形下（{money(outcome.p(10))}），毛利也超过现价方案的中位数。"
        return description

    if best is current:
        lead = (
            f"**建议维持现价 ${current.price:.0f}。**"
            f"该方案未来八周的毛利中位数最高，为 {money(current.p(50))}。"
        )
        trade_off = ""
    else:
        gap = best.p(50) - current.p(50)
        action = "提价" if best.price > current.price else "降价"
        lead = (
            f"**{action}至 ${best.price:.0f} 时，未来八周的毛利中位数最高，为 {money(best.p(50))}。**"
            f"比维持现价 ${current.price:.0f} 多 {money(gap)}。"
        )
        fewer = current.units_sold - best.units_sold
        trade_off = (
            f"\n\n代价是旺季初预计少卖约 {fewer:,.0f} 件。若优先维持销量，可以保留现价。"
            if fewer > 0
            else ""
        )

    answer = (
        lead
        + "\n\n"
        + "\n".join(f"- {describe(outcome)}" for outcome in (raised, current, cut))
        + trade_off
        + "\n\n三个方案使用同一组模拟情景，结果差异来自价格变化。"
    )
    steps = [
        Step(
            "已加载需求模型",
            "正在加载需求模型",
            1.1,
            f"根据两个销售季的周度数据，估计价格弹性为 {data.JACKET.elasticity} ± "
            f"{data.JACKET.elasticity_sd}。在 ${data.JACKET.price:.0f} 价位，"
            f"每周需求为 {data.JACKET.weekly_demand:.0f} 件。",
        ),
        Step(
            "已核对供货量",
            "正在核对供货量",
            1.0,
            f"本周可供 {data.JACKET_SUPPLY[0]} 件，里诺配送中心补货到仓后每周可供 "
            f"{data.JACKET_SUPPLY[1]} 件。",
        ),
        Step(
            f"已为每种价格模拟 {pricing.RUNS:,} 次",
            f"正在为每种价格模拟 {pricing.RUNS:,} 次",
            2.4,
            f"用时 {elapsed * 1000:.0f} 毫秒，共完成 {pricing.RUNS * len(outcomes):,} 次 "
            f"{pricing.WEEKS} 周模拟，各价格使用相同的随机情景。",
            code=inspect.getsource(pricing.simulate),
            language="python",
        ),
        Step(
            "已比较毛利与风险",
            "正在比较毛利与风险",
            0.8,
            " · ".join(f"${o.price:.0f}（毛利中位数 {money(o.p(50))}）" for o in outcomes),
        ),
    ]
    return Reply(
        "pricing",
        "巅峰羽绒服定价方案",
        answer,
        steps,
        artifact=outcomes,
        followups=followups(
            ":material/inventory: 为羽绒服补货",
            ":material/trending_down: 西区营收为何下降",
        ),
    )


@dataclass
class Proposals:
    """Draft purchase orders and what the person reviewing them decided."""

    table: pd.DataFrame
    submitted: bool = False
    approved: list[str] = field(default_factory=list)


def proposals() -> pd.DataFrame:
    stock = data.stock_positions()
    need = 6 * stock["weekly_forecast"] - stock["on_hand"] - stock["on_order"]
    cases = (need.clip(lower=0) / stock["case_pack"]).map(math.ceil)
    stock["order_qty"] = cases * stock["case_pack"]
    stock["value"] = stock["order_qty"] * stock["unit_cost"]
    stock["days_of_cover"] = (stock["on_hand"] / (stock["weekly_forecast"] / 7)).round()
    stock["po"] = [f"PO-{49100 + i}" for i in range(len(stock))]
    stock["approve"] = ~stock["new_supplier"] & (stock["confidence"] >= 0.8)
    return stock.sort_values("days_of_cover").reset_index(drop=True)


def restock_reply() -> Reply:
    table = proposals()
    urgent = table.iloc[0]
    flagged = table[table["new_supplier"]]
    arrival = urgent["lead_days"]
    answer = (
        f"**已起草 {len(table)} 笔采购订单，总金额 {money(table['value'].sum())}，"
        f"用于覆盖未来六周的需求。** 批准后才会提交订单。\n\n"
        f"**{urgent['dc']}配送中心的{urgent['item']}**最紧急，当前已断货。"
        f"若今天批准，预计 {arrival} 天后到货。建议订购 {urgent['order_qty']:,} 件"
        f"（{urgent['order_qty'] // urgent['case_pack']} 箱），可覆盖六周需求。"
    )
    if not flagged.empty:
        item = flagged.iloc[0]
        answer += (
            f"\n\n**{item['item']}**由新供应商 {item['supplier']} 供货，"
            "请审核后自行勾选。"
        )
    answer += "\n\n请核对数量，再批准要提交的采购订单。"

    steps = [
        Step(
            "已找到有缺货风险的商品",
            "正在查找有缺货风险的商品",
            1.3,
            f"412 个商品与配送中心组合中，有 {len(table)} 个组合的库存不足三周。",
        ),
        Step(
            "已预测未来六周的需求",
            "正在预测未来六周的需求",
            1.5,
            "根据需求模型的周度预测计算，并扣除现有库存和在途库存。",
            table=table[["item", "dc", "on_hand", "on_order", "weekly_forecast"]],
        ),
        Step(
            "已将订购数量调整为整箱",
            "正在计算订购数量",
            0.9,
            "按供应商的装箱规格向上取整，确保每笔订单都按整箱发货。",
        ),
        Step(
            "已检查采购限制",
            "正在检查采购限制",
            0.8,
            guardrail_check(table, flagged),
        ),
    ]
    return Reply(
        "restock",
        "补货订单",
        answer,
        steps,
        artifact=Proposals(table),
        followups=followups(":material/summarize: 总结上周经营情况"),
    )


ORDER_CAP = 300_000


def guardrail_check(table: pd.DataFrame, flagged: pd.DataFrame) -> str:
    over = table[table["value"] > ORDER_CAP]
    cap = (
        f"所有订单均在 {money(ORDER_CAP)} 的单笔限额内。"
        if over.empty
        else f"{len(over)} 笔订单超过 {money(ORDER_CAP)} 的单笔限额。"
    )
    suppliers = (
        f"有 {len(flagged)} 笔订单来自新供应商，需要人工批准。"
        if len(flagged)
        else "本批订单均来自现有供应商。"
    )
    return cap + suppliers


def validate_orders(table: pd.DataFrame) -> str | None:
    """A problem with the orders people chose to approve, or None."""
    chosen = table[table["approve"]]
    if chosen.empty:
        return "请至少选择一笔要批准的订单。"
    for _, row in chosen.iterrows():
        if row["order_qty"] <= 0:
            return f"请填写{row['dc']}配送中心的{row['item']}订购数量。"
        if row["order_qty"] % row["case_pack"]:
            return f"{row['item']}须按整箱订购，每箱 {row['case_pack']} 件。"
        if row["order_qty"] * row["unit_cost"] > ORDER_CAP:
            return f"{row['dc']}配送中心的{row['item']}订单金额超过单笔限额 {money(ORDER_CAP)}。"
    return None


@dataclass
class Summary:
    kpis: list[data.Kpi]
    document: str
    week: str


def summary_reply() -> Reply:
    kpis = data.company_kpis()
    revenue, orders, average_order, margin = kpis
    regions = (
        data.weekly_revenue().groupby(["week", "region"])["net_revenue"].sum().unstack()
    )
    change = regions.iloc[-1] / regions.iloc[-2] - 1
    week = data.week_label(data.week_starts()[-1])
    restock = proposals()

    answer = (
        f"**上周净营收为 {money(revenue.value)}，较前一周 "
        f"{pct(revenue.value / revenue.previous - 1)}，较计划 "
        f"{pct(revenue.value / revenue.plan - 1)}。**"
        f"订单量较前一周变动 {pct(orders.value / orders.previous - 1)}，"
        f"毛利率维持在 {margin.value:.1%}。\n\n"
        f"- **西区（{pct(change['West'])}）**。{data.STOCKOUT_ITEM}线上售罄，"
        f"{data.WHOLESALE_ACCOUNT} 的订单推迟了一周。{data.LAUNCH_ITEM}上市带动了鞋类营收。\n"
        f"- **中区（{pct(change['Central'])}）和东区（{pct(change['East'])}）**。"
        "表现符合季节规律。\n\n"
        f"**后续事项**。审核羽绒服补货建议（共 {len(restock)} 笔，"
        f"金额 {money(restock['value'].sum())}），并跟进预计本周发货的批发订单。"
    )
    document = f"# 经营周报 · {week}当周\n\n{answer}\n"
    steps = [
        Step(
            "已提取认证指标",
            "正在提取认证指标",
            1.2,
            "净营收、订单量、客单价和毛利率均采用营收仪表盘的口径。",
        ),
        Step(
            "已与前一周和计划比较",
            "正在与前一周和计划比较",
            1.0,
            " · ".join(
                f"{k.label} {pct(k.value / k.previous - 1)}" for k in (revenue, orders)
            ),
        ),
        Step(
            "已解释主要变动",
            "正在解释主要变动",
            1.6,
            "西区贡献了大部分变动，沿用本周的西区营收分析。",
        ),
        Step("已起草周报", "正在起草周报", 0.9, "汇总区域表现和后续事项。"),
    ]
    return Reply(
        "summary",
        "管理层经营周报",
        answer,
        steps,
        artifact=Summary(kpis, document, week),
        followups=followups(":material/trending_down: 西区营收为何下降"),
    )


def file_reply(text: str, attachments: list[files.Attachment]) -> Reply:
    profiles = [files.profile(attachment) for attachment in attachments]
    lead = profiles[0]
    steps = [
        Step(
            f"已读取 {p.name}",
            f"正在读取 {p.name}",
            0.8,
            p.summary,
            table=p.columns if p.columns is not None else None,
        )
        for p in profiles
    ]
    if lead.frame is not None and lead.series is not None:
        steps.append(
            Step(
                "已找到时间序列",
                "正在查找时间序列",
                0.9,
                f"按 `{lead.series.date}` 查看 `{lead.series.value}`，共 {lead.series.points} 个数据点。",
            )
        )
    answer = files.describe(lead, text)
    if len(profiles) > 1:
        answer += f"\n\n已分析全部 {len(profiles)} 个附件，可在上方展开查看各文件概况。"
    return Reply(
        "file",
        lead.name,
        answer,
        steps,
        artifact=lead,
        followups=dict(list(SUGGESTIONS.items())[:2]),
    )


def help_reply() -> Reply:
    answer = (
        "这个问题暂时没有对应的演示分析。这里可以分析凯恩的销售、需求和库存数据。\n\n"
        "可以试试下方的问题，或上传表格文件（CSV）查看数据概况和图表。"
    )
    steps = [
        Step(
            "已匹配演示分析",
            "正在读取问题",
            0.6,
            "当前问题未匹配到预设分析流程。",
        )
    ]
    return Reply("help", "使用帮助", answer, steps, followups=SUGGESTIONS)


REVENUE_SQL = """\
select week, channel, category,
       sum(net_revenue) as net_revenue,
       sum(orders) as orders
from cairn.sales.revenue        -- 语义视图
where region = 'West'
  and week >= dateadd(week, -12, current_date)
group by all"""
