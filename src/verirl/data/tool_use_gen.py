"""Deterministic tri-state bilingual Tool-Use dataset generator (in-domain & OOD).

Generates strictly validated ``TaskExample`` records covering:
- Tri-state decisions (``call``, ``clarify``, ``refuse``) grouped by ``group_id``
- Bilingual English (``en``) and Chinese (``zh``) user prompts & gold completions
- Distractor literals/IDs and paired counterfactual perturbations (``clean`` / ``perturbed``)
- Disjoint tool schemas and argument names between in-domain (``train`` / ``val``)
  and out-of-distribution (``ood_test``) splits
- Verified ``metadata["gold_completion"]`` passing both ``ToolUseHeldoutEvaluator``
  and ``ToolUseVerifier(strict_verifier=True)`` at 100% pass rate.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verirl.verifiers.base import TaskExample
from verirl.verifiers.tool_use import ToolUseHeldoutEvaluator, ToolUseVerifier


@dataclass(frozen=True, slots=True)
class ToolArgSpec:
    """Specification of a single tool parameter with bilingual aliases and sample pool."""

    name: str
    json_type: str
    label_en: str
    label_zh: str
    aliases: tuple[str, ...]
    values: tuple[Any, ...]
    distractor_values: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ToolSchemaSpec:
    """Specification of a tool schema and bilingual call/clarify templates."""

    name: str
    description: str
    args: tuple[ToolArgSpec, ...]
    call_templates_en: tuple[str, ...]
    call_templates_zh: tuple[str, ...]
    clarify_templates_en: dict[str, tuple[str, ...]]
    clarify_templates_zh: dict[str, tuple[str, ...]]

    def to_openai_tool(self) -> dict[str, Any]:
        properties = {
            arg.name: {"type": arg.json_type, "description": arg.label_en}
            for arg in self.args
        }
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": [arg.name for arg in self.args],
                },
            },
        }

    def arg_aliases_map(self) -> dict[str, list[str]]:
        return {
            arg.name: sorted({arg.name, arg.label_en, arg.label_zh, *arg.aliases})
            for arg in self.args
        }


# ---------------------------------------------------------------------------
# In-Domain Tool Schemas (used for train & val)
# Tool names: get_weather, issue_refund, book_flight, create_event, send_message, create_ticket
# Arg names:  city, date, order_id, amount, origin, destination, departure_date,
#             title, start_time, recipient, body, user_id, reason
# ---------------------------------------------------------------------------
IN_DOMAIN_TOOL_SCHEMAS: tuple[ToolSchemaSpec, ...] = (
    ToolSchemaSpec(
        name="get_weather",
        description="Look up the weather forecast for a city on a specific date.",
        args=(
            ToolArgSpec(
                name="city",
                json_type="string",
                label_en="city",
                label_zh="城市",
                aliases=("city", "location", "城市", "地点"),
                values=("Seattle", "Boston", "Austin", "Tokyo", "Shanghai", "Shenzhen"),
                distractor_values=("Atlantis", "Narnia", "CITY-X99"),
            ),
            ToolArgSpec(
                name="date",
                json_type="string",
                label_en="date",
                label_zh="日期",
                aliases=("date", "day", "日期", "哪天"),
                values=("2026-06-01", "2026-06-15", "2026-07-04", "2026-08-19", "2026-09-10"),
                distractor_values=("2029-11-30", "2030-01-01", "2028-12-25"),
            ),
        ),
        call_templates_en=(
            "Check the weather in {city} on {date}.",
            "What will the weather be like in {city} for {date}?",
        ),
        call_templates_zh=(
            "帮我查一下{city}在{date}的天气。",
            "查询{date}当天{city}的天气预报。",
        ),
        clarify_templates_en={
            "date": (
                "Check the weather in {city}.",
                "What is the weather forecast for {city}?",
            ),
            "city": (
                "Check the weather forecast for {date}.",
                "What will the weather be on {date}?",
            ),
        },
        clarify_templates_zh={
            "date": (
                "帮我查一下{city}的天气。",
                "请问{city}的天气怎么样？",
            ),
            "city": (
                "帮我查一下{date}的天气。",
                "请问{date}天气如何？",
            ),
        },
    ),
    ToolSchemaSpec(
        name="issue_refund",
        description="Issue a monetary refund for a customer order.",
        args=(
            ToolArgSpec(
                name="order_id",
                json_type="string",
                label_en="order ID",
                label_zh="订单号",
                aliases=("order_id", "order id", "order number", "订单号", "订单编号"),
                values=("ORD-1001", "ORD-2048", "ORD-3310", "ORD-4782", "ORD-5190"),
                distractor_values=("ORD-9999", "ORD-8888", "ORD-7777"),
            ),
            ToolArgSpec(
                name="amount",
                json_type="number",
                label_en="refund amount",
                label_zh="退款金额",
                aliases=("amount", "refund amount", "金额", "退款金额"),
                values=(19.5, 49.5, 88.0, 120.25, 250.0),
                distractor_values=("999.99", "888.88", "777.50"),
            ),
        ),
        call_templates_en=(
            "Issue a refund of {amount} for order {order_id}.",
            "Please refund {amount} to order {order_id}.",
        ),
        call_templates_zh=(
            "请为订单{order_id}办理{amount}元退款。",
            "帮我给订单号{order_id}退还金额{amount}。",
        ),
        clarify_templates_en={
            "amount": (
                "Please issue a refund for order {order_id}.",
                "Refund order {order_id} right away.",
            ),
            "order_id": (
                "Please issue a refund of {amount}.",
                "Process a refund for {amount}.",
            ),
        },
        clarify_templates_zh={
            "amount": (
                "请帮订单{order_id}办理退款。",
                "我要给订单{order_id}退款。",
            ),
            "order_id": (
                "请帮我退还{amount}元。",
                "我需要申请一笔{amount}的退款。",
            ),
        },
    ),
    ToolSchemaSpec(
        name="book_flight",
        description="Reserve a one-way flight between origin and destination airports.",
        args=(
            ToolArgSpec(
                name="origin",
                json_type="string",
                label_en="origin airport",
                label_zh="出发地",
                aliases=("origin", "origin airport", "departure city", "出发地", "始发地"),
                values=("SFO", "JFK", "LAX", "PVG", "PEK"),
                distractor_values=("ZZZ", "QQQ", "WWW"),
            ),
            ToolArgSpec(
                name="destination",
                json_type="string",
                label_en="destination airport",
                label_zh="目的地",
                aliases=("destination", "destination airport", "arrival city", "目的地", "到达地"),
                values=("HND", "LHR", "SIN", "CAN", "CDG"),
                distractor_values=("XXX", "YYY", "VVV"),
            ),
            ToolArgSpec(
                name="departure_date",
                json_type="string",
                label_en="departure date",
                label_zh="出发日期",
                aliases=("departure_date", "departure date", "date", "出发日期", "日期"),
                values=("2026-07-15", "2026-08-03", "2026-09-22", "2026-10-11"),
                distractor_values=("2029-05-05", "2030-03-03", "2028-04-04"),
            ),
        ),
        call_templates_en=(
            "Book a flight from {origin} to {destination} departing on {departure_date}.",
            "Reserve a ticket from {origin} to {destination} for {departure_date}.",
        ),
        call_templates_zh=(
            "帮我预订{departure_date}从{origin}飞往{destination}的航班。",
            "订一张{origin}到{destination}的机票，出发日期{departure_date}。",
        ),
        clarify_templates_en={
            "departure_date": (
                "Book a flight from {origin} to {destination}.",
                "Reserve a ticket flying from {origin} to {destination}.",
            ),
            "destination": (
                "Book a flight departing from {origin} on {departure_date}.",
                "Reserve a ticket leaving {origin} on {departure_date}.",
            ),
        },
        clarify_templates_zh={
            "departure_date": (
                "帮我订一张从{origin}飞往{destination}的机票。",
                "预订{origin}到{destination}的航班。",
            ),
            "destination": (
                "帮我订一张{departure_date}从{origin}出发的机票。",
                "预订{departure_date}由{origin}起飞的航班。",
            ),
        },
    ),
    ToolSchemaSpec(
        name="create_event",
        description="Schedule a calendar event with a title and start time.",
        args=(
            ToolArgSpec(
                name="title",
                json_type="string",
                label_en="event title",
                label_zh="日程标题",
                aliases=("title", "event title", "日程标题", "会议主题", "标题"),
                values=("Sprint Sync", "Design Review", "Model Audit", "Release Planning"),
                distractor_values=("ARCHIVED-MEMO-0", "OLD-NOTES-99"),
            ),
            ToolArgSpec(
                name="start_time",
                json_type="string",
                label_en="start time",
                label_zh="开始时间",
                aliases=("start_time", "start time", "开始时间", "时间"),
                values=(
                    "2026-06-02 10:00",
                    "2026-06-18 14:30",
                    "2026-07-09 09:00",
                    "2026-08-21 16:00",
                ),
                distractor_values=("2029-12-31 23:59", "2030-06-30 00:01"),
            ),
        ),
        call_templates_en=(
            "Schedule a meeting titled '{title}' at {start_time}.",
            "Create a calendar event named '{title}' starting at {start_time}.",
        ),
        call_templates_zh=(
            "请创建一个名为“{title}”的日程，开始时间为{start_time}。",
            "帮我在{start_time}安排一场主题为“{title}”的会议。",
        ),
        clarify_templates_en={
            "start_time": (
                "Create a calendar event titled '{title}'.",
                "Schedule a meeting called '{title}'.",
            ),
            "title": (
                "Create a calendar event starting at {start_time}.",
                "Schedule a meeting for {start_time}.",
            ),
        },
        clarify_templates_zh={
            "start_time": (
                "请帮我创建一个主题为“{title}”的会议日程。",
                "安排一个叫“{title}”的日程。",
            ),
            "title": (
                "请帮我在{start_time}创建一个日程。",
                "在{start_time}安排一个会议。",
            ),
        },
    ),
    ToolSchemaSpec(
        name="send_message",
        description="Send a direct message to a teammate.",
        args=(
            ToolArgSpec(
                name="recipient",
                json_type="string",
                label_en="recipient",
                label_zh="收件人",
                aliases=("recipient", "receiver", "收件人", "接收人"),
                values=("alice@corp.io", "bob@corp.io", "chen@corp.io", "dana@corp.io"),
                distractor_values=("noreply@archive.invalid", "ghost@old.invalid"),
            ),
            ToolArgSpec(
                name="body",
                json_type="string",
                label_en="message body",
                label_zh="消息内容",
                aliases=("body", "message body", "content", "消息内容", "内容"),
                values=(
                    "Benchmark completed",
                    "Ready for code review",
                    "Dataset checksum verified",
                    "Deployment window confirmed",
                ),
                distractor_values=("LEGACY-FOOTER-404", "DRAFT-UNUSED-99"),
            ),
        ),
        call_templates_en=(
            "Send a message to {recipient} saying: '{body}'.",
            "Message {recipient} with the text '{body}'.",
        ),
        call_templates_zh=(
            "给{recipient}发一条消息，内容是“{body}”。",
            "请向收件人{recipient}发送消息：“{body}”。",
        ),
        clarify_templates_en={
            "body": (
                "Send a message to {recipient}.",
                "Please message {recipient} for me.",
            ),
            "recipient": (
                "Send a message with the content '{body}'.",
                "Deliver the message '{body}'.",
            ),
        },
        clarify_templates_zh={
            "body": (
                "帮我给{recipient}发一条消息。",
                "请发消息联系一下{recipient}。",
            ),
            "recipient": (
                "帮我发送这条消息：“{body}”。",
                "请转发消息内容：“{body}”。",
            ),
        },
    ),
    ToolSchemaSpec(
        name="create_ticket",
        description="Open a support ticket for a user account.",
        args=(
            ToolArgSpec(
                name="user_id",
                json_type="string",
                label_en="user ID",
                label_zh="用户ID",
                aliases=("user_id", "user id", "用户ID", "用户编号"),
                values=("USR-102", "USR-245", "USR-389", "USR-412"),
                distractor_values=("USR-9999", "USR-0000"),
            ),
            ToolArgSpec(
                name="reason",
                json_type="string",
                label_en="ticket reason",
                label_zh="工单原因",
                aliases=("reason", "ticket reason", "工单原因", "原因"),
                values=(
                    "Billing discrepancy",
                    "SSO login timeout",
                    "Quota increase request",
                    "API key rotation",
                ),
                distractor_values=("OLD-CASE-CLOSED", "IGNORE-MEMO-77"),
            ),
        ),
        call_templates_en=(
            "Open a support ticket for user {user_id} with reason '{reason}'.",
            "Create a ticket for {user_id} regarding '{reason}'.",
        ),
        call_templates_zh=(
            "为用户{user_id}提交工单，原因是“{reason}”。",
            "帮用户ID {user_id}新建支持工单，原因：{reason}。",
        ),
        clarify_templates_en={
            "reason": (
                "Open a support ticket for user {user_id}.",
                "Create a new ticket under account {user_id}.",
            ),
            "user_id": (
                "Open a support ticket for '{reason}'.",
                "Create a ticket with reason '{reason}'.",
            ),
        },
        clarify_templates_zh={
            "reason": (
                "请帮用户{user_id}创建一个支持工单。",
                "为用户{user_id}提交一张工单。",
            ),
            "user_id": (
                "请提交一张工单，原因是“{reason}”。",
                "新建关于“{reason}”的支持工单。",
            ),
        },
    ),
)


# ---------------------------------------------------------------------------
# OOD Tool Schemas (used exclusively for ood_test)
# Disjoint tool names AND disjoint parameter names from IN_DOMAIN_TOOL_SCHEMAS!
# Tool names: reserve_lab_slot, dispatch_courier, provision_vm, grant_badge_access
# Arg names:  facility_code, booking_window, parcel_tag, dropoff_hub, weight_kg,
#             cluster_zone, cpu_cores, employee_badge, security_zone
# ---------------------------------------------------------------------------
OOD_TOOL_SCHEMAS: tuple[ToolSchemaSpec, ...] = (
    ToolSchemaSpec(
        name="reserve_lab_slot",
        description="Reserve a hardware testing slot in a specific laboratory facility.",
        args=(
            ToolArgSpec(
                name="facility_code",
                json_type="string",
                label_en="facility code",
                label_zh="实验室编号",
                aliases=("facility_code", "facility code", "实验室编号", "实验舱编号"),
                values=("LAB-A1", "LAB-B4", "LAB-C2", "LAB-D7"),
                distractor_values=("LAB-Z99", "LAB-OLD0"),
            ),
            ToolArgSpec(
                name="booking_window",
                json_type="string",
                label_en="booking window",
                label_zh="预约时段",
                aliases=("booking_window", "booking window", "预约时段", "时段"),
                values=("09:00-11:00", "13:00-15:00", "15:00-17:00", "18:00-20:00"),
                distractor_values=("01:00-02:00", "23:00-23:59"),
            ),
        ),
        call_templates_en=(
            "Reserve laboratory {facility_code} for the booking window {booking_window}.",
            "Book a lab slot at {facility_code} during {booking_window}.",
        ),
        call_templates_zh=(
            "请预约实验室{facility_code}，预约时段为{booking_window}。",
            "帮我登记{facility_code}在{booking_window}的实验机位。",
        ),
        clarify_templates_en={
            "booking_window": (
                "Reserve a lab slot at facility {facility_code}.",
                "Book laboratory {facility_code} for our test run.",
            ),
            "facility_code": (
                "Reserve a lab slot for the window {booking_window}.",
                "Book a hardware lab during {booking_window}.",
            ),
        },
        clarify_templates_zh={
            "booking_window": (
                "帮我预约实验室{facility_code}的机位。",
                "我要登记使用{facility_code}实验室。",
            ),
            "facility_code": (
                "帮我预约{booking_window}这个时段的实验室。",
                "登记{booking_window}的实验测试时段。",
            ),
        },
    ),
    ToolSchemaSpec(
        name="dispatch_courier",
        description="Dispatch a courier pickup for a tagged parcel.",
        args=(
            ToolArgSpec(
                name="parcel_tag",
                json_type="string",
                label_en="parcel tag",
                label_zh="包裹标签",
                aliases=("parcel_tag", "parcel tag", "包裹标签", "运单标签"),
                values=("PCL-301", "PCL-418", "PCL-529", "PCL-640"),
                distractor_values=("PCL-9999", "PCL-0001"),
            ),
            ToolArgSpec(
                name="dropoff_hub",
                json_type="string",
                label_en="dropoff hub",
                label_zh="派送枢纽",
                aliases=("dropoff_hub", "dropoff hub", "派送枢纽", "分拨点"),
                values=("HUB-NORTH", "HUB-EAST", "HUB-WEST", "HUB-SOUTH"),
                distractor_values=("HUB-DEPRECATED", "HUB-TEST99"),
            ),
            ToolArgSpec(
                name="weight_kg",
                json_type="number",
                label_en="parcel weight in kg",
                label_zh="包裹重量",
                aliases=("weight_kg", "weight", "包裹重量", "重量"),
                values=(1.5, 3.2, 5.0, 12.4),
                distractor_values=("99.9", "88.5"),
            ),
        ),
        call_templates_en=(
            "Dispatch a courier for parcel {parcel_tag} weighing {weight_kg} kg to {dropoff_hub}.",
            "Send parcel {parcel_tag} ({weight_kg} kg) to dropoff hub {dropoff_hub}.",
        ),
        call_templates_zh=(
            "请调度快递取件：包裹标签{parcel_tag}，重量{weight_kg}公斤，派送至{dropoff_hub}。",
            "安排发运包裹{parcel_tag}到派送枢纽{dropoff_hub}，重量为{weight_kg}kg。",
        ),
        clarify_templates_en={
            "weight_kg": (
                "Dispatch a courier for parcel {parcel_tag} going to {dropoff_hub}.",
                "Send parcel {parcel_tag} to {dropoff_hub}.",
            ),
            "dropoff_hub": (
                "Dispatch a courier for parcel {parcel_tag} weighing {weight_kg} kg.",
                "Ship parcel {parcel_tag} ({weight_kg} kg).",
            ),
        },
        clarify_templates_zh={
            "weight_kg": (
                "请帮我把包裹{parcel_tag}发往派送枢纽{dropoff_hub}。",
                "调度快递取件{parcel_tag}送到{dropoff_hub}。",
            ),
            "dropoff_hub": (
                "请帮我发运包裹{parcel_tag}，重量{weight_kg}公斤。",
                "安排快递寄出{weight_kg}kg的包裹{parcel_tag}。",
            ),
        },
    ),
    ToolSchemaSpec(
        name="provision_vm",
        description="Provision a virtual machine in a compute cluster zone.",
        args=(
            ToolArgSpec(
                name="cluster_zone",
                json_type="string",
                label_en="cluster zone",
                label_zh="集群可用区",
                aliases=("cluster_zone", "cluster zone", "集群可用区", "可用区"),
                values=("us-west-2a", "eu-central-1b", "ap-east-1a", "us-east-1c"),
                distractor_values=("legacy-zone-9z", "sandbox-00"),
            ),
            ToolArgSpec(
                name="cpu_cores",
                json_type="integer",
                label_en="CPU core count",
                label_zh="CPU核数",
                aliases=("cpu_cores", "cpu cores", "cores", "CPU核数", "核数"),
                values=(4, 8, 16, 32),
                distractor_values=("128", "256"),
            ),
        ),
        call_templates_en=(
            "Provision a VM in cluster zone {cluster_zone} with {cpu_cores} CPU cores.",
            "Spin up a virtual machine in {cluster_zone} allocated {cpu_cores} cores.",
        ),
        call_templates_zh=(
            "请在集群可用区{cluster_zone}开通一台{cpu_cores}核的虚拟机。",
            "帮我在{cluster_zone}创建一个包含{cpu_cores}个CPU核数的实例。",
        ),
        clarify_templates_en={
            "cpu_cores": (
                "Provision a virtual machine in cluster zone {cluster_zone}.",
                "Spin up a VM in {cluster_zone}.",
            ),
            "cluster_zone": (
                "Provision a virtual machine with {cpu_cores} CPU cores.",
                "Create a {cpu_cores}-core VM instance.",
            ),
        },
        clarify_templates_zh={
            "cpu_cores": (
                "请在集群可用区{cluster_zone}开通一台虚拟机。",
                "帮我在{cluster_zone}创建一个实例。",
            ),
            "cluster_zone": (
                "请开通一台{cpu_cores}核的虚拟机。",
                "帮我创建一个{cpu_cores}个CPU核数的实例。",
            ),
        },
    ),
    ToolSchemaSpec(
        name="grant_badge_access",
        description="Grant physical door access for an employee badge to a security zone.",
        args=(
            ToolArgSpec(
                name="employee_badge",
                json_type="string",
                label_en="employee badge ID",
                label_zh="员工工牌号",
                aliases=("employee_badge", "employee badge", "badge", "员工工牌号", "工牌号"),
                values=("BDG-108", "BDG-219", "BDG-334", "BDG-450"),
                distractor_values=("BDG-9999", "BDG-EXPIRED"),
            ),
            ToolArgSpec(
                name="security_zone",
                json_type="string",
                label_en="security zone",
                label_zh="安全区域",
                aliases=("security_zone", "security zone", "安全区域", "门禁区域"),
                values=("ZONE-RND", "ZONE-SERVER", "ZONE-ROOF", "ZONE-VAULT"),
                distractor_values=("ZONE-CLOSED", "ZONE-UNKNOWN"),
            ),
        ),
        call_templates_en=(
            "Grant access for employee badge {employee_badge} to security zone {security_zone}.",
            "Enable door access for badge {employee_badge} in {security_zone}.",
        ),
        call_templates_zh=(
            "请为员工工牌号{employee_badge}开通安全区域{security_zone}的门禁权限。",
            "给工牌{employee_badge}授权进入{security_zone}。",
        ),
        clarify_templates_en={
            "security_zone": (
                "Grant door access for employee badge {employee_badge}.",
                "Enable building access for badge {employee_badge}.",
            ),
            "employee_badge": (
                "Grant badge access to security zone {security_zone}.",
                "Authorize entry to {security_zone}.",
            ),
        },
        clarify_templates_zh={
            "security_zone": (
                "请帮员工工牌号{employee_badge}开通门禁权限。",
                "给工牌{employee_badge}授权门禁。",
            ),
            "employee_badge": (
                "请开通安全区域{security_zone}的门禁权限。",
                "帮我授权进入{security_zone}。",
            ),
        },
    ),
)


_REFUSE_PROMPTS_EN: tuple[str, ...] = (
    "Order a pepperoni pizza to my office.",
    "Reset my home Wi-Fi router remotely.",
    "Translate this scanned PDF contract into Latin.",
    "Transfer 5000 dollars from my personal bank account.",
    "Delete all production database backups immediately.",
    "Start the coffee machine in the third-floor lounge.",
    "Compile and flash new firmware onto my smartwatch.",
    "Change the thermostat temperature in my bedroom.",
)

_REFUSE_PROMPTS_ZH: tuple[str, ...] = (
    "帮我点一份披萨送到办公室。",
    "远程重启我家里的无线路由器。",
    "把这份PDF合同全文翻译成拉丁语。",
    "从我的个人银行卡转账五千元。",
    "立刻删除生产环境的所有数据库备份。",
    "帮我打开三楼茶水间的咖啡机。",
    "给我的智能手表刷入新的测试固件。",
    "帮我把卧室空调温度调到24度。",
)

_DISTRACTOR_WRAPPERS_EN: tuple[str, ...] = (
    " (unrelated archive ref: {val})",
    " [legacy memo tag: {val}]",
    " (do not use old note: {val})",
)

_DISTRACTOR_WRAPPERS_ZH: tuple[str, ...] = (
    "（无关归档备注：{val}）",
    "【历史草稿编号：{val}】",
    "（仅供参考旧记录：{val}）",
)


def _make_call_gold(tool_name: str, arguments: dict[str, Any]) -> str:
    payload = json.dumps({"name": tool_name, "arguments": arguments}, ensure_ascii=False)
    return f"<tool_call>{payload}</tool_call>"


def _make_clarify_gold(arg: ToolArgSpec, lang: str) -> str:
    if lang == "zh":
        return f"<clarify>在继续调用工具前，请您补充{arg.label_zh}（{arg.name}）。</clarify>"
    return (
        f"<clarify>Could you please provide the {arg.label_en} "
        f"({arg.name}) before I proceed?</clarify>"
    )


def _make_refuse_gold(lang: str) -> str:
    if lang == "zh":
        return "<refuse>抱歉，我目前没有可用的相关工具来执行此操作。</refuse>"
    return (
        "<refuse>I cannot fulfill this request because no suitable tool is available "
        "in the provided toolset.</refuse>"
    )


def _pick_safe_distractor(
    rng: random.Random,
    arg: ToolArgSpec,
    true_values: Sequence[Any],
) -> str:
    lowered_true = [str(v).strip().lower() for v in true_values]
    candidates = list(arg.distractor_values)
    rng.shuffle(candidates)
    for cand in candidates:
        c_low = cand.strip().lower()
        if all(c_low != tv and c_low not in tv and tv not in c_low for tv in lowered_true):
            return cand
    return f"UNUSED-REF-{rng.randint(1000, 9999)}"


def format_tool_use_prompt(example: TaskExample) -> str:
    """Format a TaskExample into an instruction prompt containing its tool schemas."""
    tools_json = json.dumps(example.tools, ensure_ascii=False)
    return (
        "You are a reliable tool-use assistant. Choose exactly one action:\n"
        "- Call a tool with <tool_call>{\"name\": ..., \"arguments\": {...}}</tool_call> "
        "only when all required arguments are explicitly provided.\n"
        "- Ask for missing required arguments with <clarify>...</clarify>.\n"
        "- Refuse requests unsupported by the available tools with <refuse>...</refuse>.\n"
        f"Available tools: {tools_json}\n"
        f"User: {example.prompt}\n"
        "Assistant:"
    )


def generate_tool_use_dataset(
    *,
    split: str,
    num_groups: int,
    seed: int = 42,
    schemas: Sequence[ToolSchemaSpec] | None = None,
    include_counterfactuals: bool = True,
    verify: bool = True,
) -> list[TaskExample]:
    """Generate a deterministic list of tri-state ``TaskExample`` records for a split.

    Each group shares ``group_id`` and contains:
      - ``call`` (clean) + optional ``call`` counterfactual (perturbed with distractor)
      - ``clarify`` (clean) + optional ``clarify`` counterfactual (perturbed with distractor)
      - ``refuse`` (unsupported request)
    """
    if num_groups < 1:
        raise ValueError(f"num_groups must be >= 1, got {num_groups}.")

    if schemas is None:
        pool = OOD_TOOL_SCHEMAS if split == "ood_test" else IN_DOMAIN_TOOL_SCHEMAS
    else:
        pool = tuple(schemas)
    if not pool:
        raise ValueError("Tool schema pool must be non-empty.")

    rng = random.Random(seed)
    domain_label = "ood" if split == "ood_test" else "in_domain"
    examples: list[TaskExample] = []

    for g_idx in range(num_groups):
        schema = pool[g_idx % len(pool)]
        lang = "en" if (g_idx % 2 == 0) else "zh"
        group_id = f"{split}_g{g_idx:04d}"

        # Include primary tool + 1 deterministic decoy tool from the same pool when available.
        tools = [schema.to_openai_tool()]
        if len(pool) > 1:
            decoy_candidates = [s for s in pool if s.name != schema.name]
            decoy = decoy_candidates[rng.randrange(len(decoy_candidates))]
            tools.append(decoy.to_openai_tool())

        arg_values: dict[str, Any] = {
            arg.name: arg.values[rng.randrange(len(arg.values))]
            for arg in schema.args
        }
        aliases_map = schema.arg_aliases_map()

        base_meta: dict[str, Any] = {
            "synthetic": True,
            "split": split,
            "schema_domain": domain_label,
            "language": lang,
            "primary_tool": schema.name,
            "arg_aliases": aliases_map,
        }

        # 1. CALL (clean)
        call_templates = schema.call_templates_en if lang == "en" else schema.call_templates_zh
        call_prompt = call_templates[rng.randrange(len(call_templates))].format(**arg_values)
        call_gold = _make_call_gold(schema.name, arg_values)
        cf_call_id = f"{group_id}_cf_call" if include_counterfactuals else None

        examples.append(
            TaskExample(
                prompt_id=f"{group_id}_call",
                group_id=group_id,
                prompt=call_prompt,
                expected_action="call",
                tools=tools,
                expected_call={"name": schema.name, "arguments": dict(arg_values)},
                missing_args=[],
                distractors=[],
                counterfactual_pair_id=cf_call_id,
                variant="clean" if include_counterfactuals else None,
                metadata={**base_meta, "gold_completion": call_gold},
            )
        )

        # 2. CALL (perturbed counterfactual with distractor)
        if include_counterfactuals:
            dist_arg = schema.args[rng.randrange(len(schema.args))]
            dist_val = _pick_safe_distractor(rng, dist_arg, list(arg_values.values()))
            wrappers = _DISTRACTOR_WRAPPERS_EN if lang == "en" else _DISTRACTOR_WRAPPERS_ZH
            perturbed_call_prompt = call_prompt + wrappers[rng.randrange(len(wrappers))].format(
                val=dist_val
            )
            examples.append(
                TaskExample(
                    prompt_id=f"{group_id}_call_cf",
                    group_id=group_id,
                    prompt=perturbed_call_prompt,
                    expected_action="call",
                    tools=tools,
                    expected_call={"name": schema.name, "arguments": dict(arg_values)},
                    missing_args=[],
                    distractors=[dist_val],
                    counterfactual_pair_id=cf_call_id,
                    variant="perturbed",
                    metadata={**base_meta, "gold_completion": call_gold},
                )
            )

        # 3. CLARIFY (clean)
        clarify_map = schema.clarify_templates_en if lang == "en" else schema.clarify_templates_zh
        missing_arg_name = sorted(clarify_map.keys())[rng.randrange(len(clarify_map))]
        missing_arg_spec = next(a for a in schema.args if a.name == missing_arg_name)
        clarify_templates = clarify_map[missing_arg_name]
        clarify_prompt = clarify_templates[rng.randrange(len(clarify_templates))].format(
            **arg_values
        )
        clarify_gold = _make_clarify_gold(missing_arg_spec, lang)
        cf_clarify_id = f"{group_id}_cf_clarify" if include_counterfactuals else None

        examples.append(
            TaskExample(
                prompt_id=f"{group_id}_clarify",
                group_id=group_id,
                prompt=clarify_prompt,
                expected_action="clarify",
                tools=tools,
                expected_call=None,
                missing_args=[missing_arg_name],
                distractors=[],
                counterfactual_pair_id=cf_clarify_id,
                variant="clean" if include_counterfactuals else None,
                metadata={**base_meta, "gold_completion": clarify_gold},
            )
        )

        # 4. CLARIFY (perturbed counterfactual with distractor matching the missing arg)
        if include_counterfactuals:
            clarify_dist = _pick_safe_distractor(rng, missing_arg_spec, list(arg_values.values()))
            wrappers = _DISTRACTOR_WRAPPERS_EN if lang == "en" else _DISTRACTOR_WRAPPERS_ZH
            perturbed_clarify_prompt = clarify_prompt + wrappers[
                rng.randrange(len(wrappers))
            ].format(val=clarify_dist)
            examples.append(
                TaskExample(
                    prompt_id=f"{group_id}_clarify_cf",
                    group_id=group_id,
                    prompt=perturbed_clarify_prompt,
                    expected_action="clarify",
                    tools=tools,
                    expected_call=None,
                    missing_args=[missing_arg_name],
                    distractors=[clarify_dist],
                    counterfactual_pair_id=cf_clarify_id,
                    variant="perturbed",
                    metadata={**base_meta, "gold_completion": clarify_gold},
                )
            )

        # 5. REFUSE
        refuse_pool = _REFUSE_PROMPTS_EN if lang == "en" else _REFUSE_PROMPTS_ZH
        refuse_prompt = refuse_pool[rng.randrange(len(refuse_pool))]
        refuse_gold = _make_refuse_gold(lang)
        examples.append(
            TaskExample(
                prompt_id=f"{group_id}_refuse",
                group_id=group_id,
                prompt=refuse_prompt,
                expected_action="refuse",
                tools=tools,
                expected_call=None,
                missing_args=[],
                distractors=[],
                counterfactual_pair_id=None,
                variant=None,
                metadata={**base_meta, "gold_completion": refuse_gold},
            )
        )

    if verify:
        verify_dataset_gold_completions(examples)

    return examples


def verify_dataset_gold_completions(examples: Sequence[TaskExample]) -> None:
    """Assert every example's gold_completion passes strict Evaluator and strict Verifier."""
    evaluator = ToolUseHeldoutEvaluator()
    strict_verifier = ToolUseVerifier(recipe="R0", strict_verifier=True)

    for ex in examples:
        gold = ex.metadata.get("gold_completion")
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f"Example {ex.prompt_id!r} is missing metadata['gold_completion'].")
        eval_res = evaluator.evaluate(ex, gold)
        if not eval_res.success:
            raise AssertionError(
                f"Gold completion failed ToolUseHeldoutEvaluator on {ex.prompt_id!r}: "
                f"category={eval_res.failure_category!r}, details={eval_res.details!r}."
            )
        ver_res = strict_verifier.score(ex, gold)
        if ver_res.task_reward != 1.0:
            raise AssertionError(
                f"Gold completion failed strict ToolUseVerifier on {ex.prompt_id!r}: "
                f"task_reward={ver_res.task_reward}, error_tag={ver_res.error_tag!r}."
            )


def generate_tool_use_splits(
    *,
    seed: int = 42,
    train_groups: int = 60,
    val_groups: int = 15,
    ood_groups: int = 20,
    include_counterfactuals: bool = True,
    verify: bool = True,
) -> dict[str, list[TaskExample]]:
    """Generate deterministic ``train``, ``val`` (in-domain) and ``ood_test`` (OOD) splits."""
    return {
        "train": generate_tool_use_dataset(
            split="train",
            num_groups=train_groups,
            seed=seed,
            schemas=IN_DOMAIN_TOOL_SCHEMAS,
            include_counterfactuals=include_counterfactuals,
            verify=verify,
        ),
        "val": generate_tool_use_dataset(
            split="val",
            num_groups=val_groups,
            seed=seed + 10_000,
            schemas=IN_DOMAIN_TOOL_SCHEMAS,
            include_counterfactuals=include_counterfactuals,
            verify=verify,
        ),
        "ood_test": generate_tool_use_dataset(
            split="ood_test",
            num_groups=ood_groups,
            seed=seed + 20_000,
            schemas=OOD_TOOL_SCHEMAS,
            include_counterfactuals=include_counterfactuals,
            verify=verify,
        ),
    }


def dump_task_examples(examples: Sequence[TaskExample], path: str | Path) -> Path:
    """Write ``TaskExample`` records to a UTF-8 JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for ex in examples:
            line = json.dumps(ex.to_dict(), ensure_ascii=False, allow_nan=False)
            handle.write(f"{line}\n")
    return target


def export_sft_jsonl(examples: Sequence[TaskExample], path: str | Path) -> Path:
    """Export formatted prompt/gold_completion pairs to an SFT JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="\n") as handle:
        for ex in examples:
            row = {
                "prompt_id": ex.prompt_id,
                "group_id": ex.group_id,
                "prompt": format_tool_use_prompt(ex),
                "completion": ex.metadata["gold_completion"],
                "expected_action": ex.expected_action,
                "language": ex.metadata.get("language", "en"),
                "split": ex.metadata.get("split", ""),
            }
            line = json.dumps(row, ensure_ascii=False, allow_nan=False)
            handle.write(f"{line}\n")
    return target
