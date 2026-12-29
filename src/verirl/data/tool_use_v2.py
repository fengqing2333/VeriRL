"""VeriRL v2.0 Tool-Use data protocol: balanced generation, leakage audit, and stress tests.

Preserves v1 ``tool_use_gen.py`` untouched while implementing the v1.1 / v2.0 protocol:
  - 4 splits: ``train`` (48 groups / 240 examples), ``dev`` (24 / 120),
    ``id_test`` (24 / 120), ``ood_test`` (24 / 120).
  - Exact cross-coverage of primary tool x language (en/zh) x target tool position (0/1).
    In-domain has 6 tools x 2 langs x 2 positions = 24 balanced cells per cycle;
    OOD has 4 tools x 2 langs x 2 positions = 16 cells with balanced 24-group marginals.
  - Identical tool ordering before and after counterfactual distractor perturbation.
  - Separate paired position-swap stress test sets (never mixed into main metrics).
  - Three-level collision checks (order-invariant scenario signature, formatted input,
    actual truncated token sequence) with whole-group resampling and hard failure on
    exhaustion — zero ID-mutating or filler-text deduplication.
  - Frozen SHA-256 dataset digests, template reuse stats, truncation counts, and
    per-group provenance manifests.
"""

from __future__ import annotations

import copy
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from verirl.data.tool_use_gen import (
    ToolArgSpec,
    ToolSchemaSpec,
    _make_call_gold,
    _make_clarify_gold,
    _make_refuse_gold,
    _pick_safe_distractor,
    dump_task_examples,
    export_sft_jsonl,
    format_tool_use_prompt,
    verify_dataset_gold_completions,
)
from verirl.verifiers.base import TaskExample

V2_PROTOCOL_VERSION = "v2.0"

# ---------------------------------------------------------------------------
# Expanded V2 In-Domain Tool Schemas (same 6 tool names & arg schemas as v1)
# ---------------------------------------------------------------------------
V2_IN_DOMAIN_TOOL_SCHEMAS: tuple[ToolSchemaSpec, ...] = (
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
                values=(
                    "Seattle",
                    "Boston",
                    "Austin",
                    "Tokyo",
                    "Shanghai",
                    "Shenzhen",
                    "Denver",
                    "Chicago",
                    "Hangzhou",
                    "Chengdu",
                    "Osaka",
                    "Zurich",
                ),
                distractor_values=(
                    "Atlantis",
                    "Narnia",
                    "CITY-X99",
                    "Gotham",
                    "Metropolis",
                    "CITY-Z01",
                ),
            ),
            ToolArgSpec(
                name="date",
                json_type="string",
                label_en="date",
                label_zh="日期",
                aliases=("date", "day", "日期", "哪天"),
                values=(
                    "2026-06-01",
                    "2026-06-15",
                    "2026-07-04",
                    "2026-07-22",
                    "2026-08-19",
                    "2026-09-10",
                    "2026-09-28",
                    "2026-10-12",
                    "2026-11-05",
                    "2026-11-20",
                ),
                distractor_values=(
                    "2029-11-30",
                    "2030-01-01",
                    "2028-12-25",
                    "2031-04-15",
                    "2032-08-08",
                    "2029-02-14",
                ),
            ),
        ),
        call_templates_en=(
            "Check the weather in {city} on {date}.",
            "What will the weather be like in {city} for {date}?",
            "Look up the forecast for {city} on {date}.",
            "Please retrieve weather conditions in {city} for {date}.",
        ),
        call_templates_zh=(
            "帮我查一下{city}在{date}的天气。",
            "查询{date}当天{city}的天气预报。",
            "请看一下{city}于{date}的天气情况。",
            "获取{city}在{date}这一天的天气信息。",
        ),
        clarify_templates_en={
            "date": (
                "Check the weather in {city}.",
                "What is the weather forecast for {city}?",
                "Look up weather conditions in {city}.",
                "Please fetch the forecast for {city}.",
            ),
            "city": (
                "Check the weather forecast for {date}.",
                "What will the weather be on {date}?",
                "Look up weather conditions on {date}.",
                "Please fetch the forecast for {date}.",
            ),
        },
        clarify_templates_zh={
            "date": (
                "帮我查一下{city}的天气。",
                "请问{city}的天气怎么样？",
                "请查询{city}的天气预报。",
                "帮我获取{city}的天气情况。",
            ),
            "city": (
                "帮我查一下{date}的天气。",
                "请问{date}天气如何？",
                "请查询{date}当天的天气预报。",
                "帮我获取{date}的天气情况。",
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
                values=(
                    "ORD-1001",
                    "ORD-2048",
                    "ORD-3310",
                    "ORD-4782",
                    "ORD-5190",
                    "ORD-6024",
                    "ORD-6415",
                    "ORD-7108",
                    "ORD-7542",
                    "ORD-8219",
                ),
                distractor_values=(
                    "ORD-9999",
                    "ORD-8888",
                    "ORD-7777",
                    "ORD-0001",
                    "ORD-9876",
                    "ORD-9555",
                ),
            ),
            ToolArgSpec(
                name="amount",
                json_type="number",
                label_en="refund amount",
                label_zh="退款金额",
                aliases=("amount", "refund amount", "金额", "退款金额"),
                values=(19.5, 35.0, 49.5, 64.25, 88.0, 120.25, 145.5, 199.0, 250.0, 312.75),
                distractor_values=(
                    "999.99",
                    "888.88",
                    "777.50",
                    "666.66",
                    "555.25",
                    "940.00",
                ),
            ),
        ),
        call_templates_en=(
            "Issue a refund of {amount} for order {order_id}.",
            "Please refund {amount} to order {order_id}.",
            "Process a {amount} refund against order {order_id}.",
            "Return {amount} for customer order {order_id}.",
        ),
        call_templates_zh=(
            "请为订单{order_id}办理{amount}元退款。",
            "帮我给订单号{order_id}退还金额{amount}。",
            "请对订单{order_id}执行{amount}元退款操作。",
            "为客户订单{order_id}退回{amount}元。",
        ),
        clarify_templates_en={
            "amount": (
                "Please issue a refund for order {order_id}.",
                "Refund order {order_id} right away.",
                "Process a refund for customer order {order_id}.",
                "Return the payment on order {order_id}.",
            ),
            "order_id": (
                "Please issue a refund of {amount}.",
                "Process a refund for {amount}.",
                "Refund {amount} to the customer.",
                "Return {amount} for the recent order.",
            ),
        },
        clarify_templates_zh={
            "amount": (
                "请帮订单{order_id}办理退款。",
                "我要给订单{order_id}退款。",
                "请处理订单{order_id}的退款申请。",
                "为客户订单{order_id}执行退费。",
            ),
            "order_id": (
                "请帮我退还{amount}元。",
                "我需要申请一笔{amount}的退款。",
                "请处理一笔金额为{amount}元的退款。",
                "帮客户退回{amount}元款项。",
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
                values=("SFO", "JFK", "LAX", "PVG", "PEK", "ORD", "SEA", "BOS"),
                distractor_values=("ZZZ", "QQQ", "WWW", "UUU", "NNN", "MMM"),
            ),
            ToolArgSpec(
                name="destination",
                json_type="string",
                label_en="destination airport",
                label_zh="目的地",
                aliases=("destination", "destination airport", "arrival city", "目的地", "到达地"),
                values=("HND", "LHR", "SIN", "CAN", "CDG", "FRA", "ICN", "SYD"),
                distractor_values=("XXX", "YYY", "VVV", "KKK", "JJJ", "TTT"),
            ),
            ToolArgSpec(
                name="departure_date",
                json_type="string",
                label_en="departure date",
                label_zh="出发日期",
                aliases=("departure_date", "departure date", "date", "出发日期", "日期"),
                values=(
                    "2026-07-15",
                    "2026-08-03",
                    "2026-08-27",
                    "2026-09-22",
                    "2026-10-11",
                    "2026-10-29",
                    "2026-11-14",
                    "2026-12-03",
                ),
                distractor_values=(
                    "2029-05-05",
                    "2030-03-03",
                    "2028-04-04",
                    "2031-07-07",
                    "2032-09-09",
                    "2029-10-10",
                ),
            ),
        ),
        call_templates_en=(
            "Book a flight from {origin} to {destination} departing on {departure_date}.",
            "Reserve a ticket from {origin} to {destination} for {departure_date}.",
            "Please book a one-way flight leaving {origin} for {destination} on {departure_date}.",
            "Arrange air travel from {origin} to {destination} on {departure_date}.",
        ),
        call_templates_zh=(
            "帮我预订{departure_date}从{origin}飞往{destination}的航班。",
            "订一张{origin}到{destination}的机票，出发日期{departure_date}。",
            "请为我预约{departure_date}由{origin}前往{destination}的单程航班。",
            "安排一张{origin}出发、{destination}到达、日期为{departure_date}的机票。",
        ),
        clarify_templates_en={
            "departure_date": (
                "Book a flight from {origin} to {destination}.",
                "Reserve a ticket flying from {origin} to {destination}.",
                "Please arrange a one-way flight from {origin} to {destination}.",
                "Book air travel departing {origin} for {destination}.",
            ),
            "destination": (
                "Book a flight departing from {origin} on {departure_date}.",
                "Reserve a ticket leaving {origin} on {departure_date}.",
                "Please arrange a one-way flight from {origin} on {departure_date}.",
                "Book air travel starting at {origin} for {departure_date}.",
            ),
        },
        clarify_templates_zh={
            "departure_date": (
                "帮我订一张从{origin}飞往{destination}的机票。",
                "预订{origin}到{destination}的航班。",
                "请安排一班由{origin}前往{destination}的单程航班。",
                "帮我预约从{origin}出发到{destination}的机票。",
            ),
            "destination": (
                "帮我订一张{departure_date}从{origin}出发的机票。",
                "预订{departure_date}由{origin}起飞的航班。",
                "请安排{departure_date}从{origin}始发的单程机票。",
                "预约{departure_date}在{origin}登机的航班。",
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
                values=(
                    "Sprint Sync",
                    "Design Review",
                    "Model Audit",
                    "Release Planning",
                    "Latency Triage",
                    "Schema Walkthrough",
                    "Roadmap Checkin",
                    "Quarterly Retro",
                    "Infra Standup",
                    "Eval Debrief",
                ),
                distractor_values=(
                    "ARCHIVED-MEMO-0",
                    "OLD-NOTES-99",
                    "STALE-DRAFT-42",
                    "UNUSED-TOPIC-7",
                    "LEGACY-AGENDA-8",
                    "CANCELLED-ITEM-3",
                ),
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
                    "2026-07-24 11:15",
                    "2026-08-21 16:00",
                    "2026-09-04 13:30",
                    "2026-09-17 15:00",
                    "2026-10-06 10:30",
                    "2026-10-22 17:00",
                    "2026-11-11 09:30",
                ),
                distractor_values=(
                    "2029-12-31 23:59",
                    "2030-06-30 00:01",
                    "2031-01-15 03:45",
                    "2032-05-20 22:15",
                    "2029-08-08 04:00",
                    "2030-11-11 23:30",
                ),
            ),
        ),
        call_templates_en=(
            "Schedule a meeting titled '{title}' at {start_time}.",
            "Create a calendar event named '{title}' starting at {start_time}.",
            "Add '{title}' to the calendar for {start_time}.",
            "Book a calendar slot for '{title}' beginning at {start_time}.",
        ),
        call_templates_zh=(
            "请创建一个名为“{title}”的日程，开始时间为{start_time}。",
            "帮我在{start_time}安排一场主题为“{title}”的会议。",
            "在日历中添加“{title}”日程，时间定在{start_time}。",
            "预约一个从{start_time}开始的会议，标题为“{title}”。",
        ),
        clarify_templates_en={
            "start_time": (
                "Create a calendar event titled '{title}'.",
                "Schedule a meeting called '{title}'.",
                "Add '{title}' to my calendar.",
                "Book a calendar slot for '{title}'.",
            ),
            "title": (
                "Create a calendar event starting at {start_time}.",
                "Schedule a meeting for {start_time}.",
                "Add a new calendar item at {start_time}.",
                "Book a meeting slot beginning at {start_time}.",
            ),
        },
        clarify_templates_zh={
            "start_time": (
                "请帮我创建一个主题为“{title}”的会议日程。",
                "安排一个叫“{title}”的日程。",
                "在日历里新增“{title}”这项活动。",
                "请为“{title}”预约一个日程。",
            ),
            "title": (
                "请帮我在{start_time}创建一个日程。",
                "在{start_time}安排一个会议。",
                "请在日历中预订{start_time}这个时间段。",
                "帮我设置一个{start_time}开始的日程。",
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
                values=(
                    "alice@corp.io",
                    "bob@corp.io",
                    "chen@corp.io",
                    "dana@corp.io",
                    "eli@corp.io",
                    "fang@corp.io",
                    "grace@corp.io",
                    "hector@corp.io",
                    "iris@corp.io",
                    "jun@corp.io",
                ),
                distractor_values=(
                    "noreply@archive.invalid",
                    "ghost@old.invalid",
                    "bounce@legacy.invalid",
                    "deadletter@test.invalid",
                    "unused@void.invalid",
                    "stale@null.invalid",
                ),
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
                    "Checkpoint saved cleanly",
                    "Metrics table updated",
                    "Rollout audit finished",
                    "Schema test passed",
                    "GPU queue is clear",
                    "Release notes drafted",
                ),
                distractor_values=(
                    "LEGACY-FOOTER-404",
                    "DRAFT-UNUSED-99",
                    "OLD-SIGNATURE-77",
                    "EXPIRED-BANNER-12",
                    "OBSOLETE-NOTE-88",
                    "SCRATCH-TEXT-55",
                ),
            ),
        ),
        call_templates_en=(
            "Send a message to {recipient} saying: '{body}'.",
            "Message {recipient} with the text '{body}'.",
            "Deliver a direct note to {recipient}: '{body}'.",
            "Notify {recipient} via direct message with '{body}'.",
        ),
        call_templates_zh=(
            "给{recipient}发一条消息，内容是“{body}”。",
            "请向收件人{recipient}发送消息：“{body}”。",
            "帮我私信{recipient}，告知内容：“{body}”。",
            "向{recipient}投递一条直达消息，正文为“{body}”。",
        ),
        clarify_templates_en={
            "body": (
                "Send a message to {recipient}.",
                "Please message {recipient} for me.",
                "Deliver a direct note to {recipient}.",
                "Notify {recipient} via direct message.",
            ),
            "recipient": (
                "Send a message with the content '{body}'.",
                "Deliver the message '{body}'.",
                "Forward this direct note: '{body}'.",
                "Post the direct message '{body}'.",
            ),
        },
        clarify_templates_zh={
            "body": (
                "帮我给{recipient}发一条消息。",
                "请发消息联系一下{recipient}。",
                "向收件人{recipient}发送一条私信。",
                "帮我通知一下{recipient}。",
            ),
            "recipient": (
                "帮我发送这条消息：“{body}”。",
                "请转发消息内容：“{body}”。",
                "投递以下直达消息：“{body}”。",
                "把“{body}”作为私信发出去。",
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
                values=(
                    "USR-102",
                    "USR-245",
                    "USR-389",
                    "USR-412",
                    "USR-518",
                    "USR-627",
                    "USR-734",
                    "USR-819",
                    "USR-905",
                    "USR-941",
                ),
                distractor_values=(
                    "USR-9999",
                    "USR-0000",
                    "USR-8888",
                    "USR-7777",
                    "USR-6666",
                    "USR-5555",
                ),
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
                    "Webhook retry failure",
                    "Role permission mismatch",
                    "Invoice export error",
                    "MFA device reset",
                    "Audit log delay",
                    "Seat license transfer",
                ),
                distractor_values=(
                    "OLD-CASE-CLOSED",
                    "IGNORE-MEMO-77",
                    "DUPLICATE-REF-99",
                    "ARCHIVED-NOTE-44",
                    "STALE-INCIDENT-11",
                    "LEGACY-TAG-22",
                ),
            ),
        ),
        call_templates_en=(
            "Open a support ticket for user {user_id} with reason '{reason}'.",
            "Create a ticket for {user_id} regarding '{reason}'.",
            "File a support case under account {user_id} about '{reason}'.",
            "Submit a helpdesk ticket for {user_id} citing '{reason}'.",
        ),
        call_templates_zh=(
            "为用户{user_id}提交工单，原因是“{reason}”。",
            "帮用户ID {user_id}新建支持工单，原因：{reason}。",
            "请为账号{user_id}登记一条关于“{reason}”的支持工单。",
            "给{user_id}创建帮助台工单，说明原因为“{reason}”。",
        ),
        clarify_templates_en={
            "reason": (
                "Open a support ticket for user {user_id}.",
                "Create a new ticket under account {user_id}.",
                "File a support case for {user_id}.",
                "Submit a helpdesk ticket for account {user_id}.",
            ),
            "user_id": (
                "Open a support ticket for '{reason}'.",
                "Create a ticket with reason '{reason}'.",
                "File a support case regarding '{reason}'.",
                "Submit a helpdesk ticket citing '{reason}'.",
            ),
        },
        clarify_templates_zh={
            "reason": (
                "请帮用户{user_id}创建一个支持工单。",
                "为用户{user_id}提交一张工单。",
                "给账号{user_id}登记一条帮助台工单。",
                "帮{user_id}新建一个支持请求工单。",
            ),
            "user_id": (
                "请提交一张工单，原因是“{reason}”。",
                "新建关于“{reason}”的支持工单。",
                "登记一条说明原因为“{reason}”的帮助台工单。",
                "提交有关“{reason}”的客服工单。",
            ),
        },
    ),
)

# ---------------------------------------------------------------------------
# Expanded V2 OOD Tool Schemas (same 4 OOD tool names & disjoint args as v1)
# ---------------------------------------------------------------------------
V2_OOD_TOOL_SCHEMAS: tuple[ToolSchemaSpec, ...] = (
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
                values=(
                    "LAB-A1",
                    "LAB-B4",
                    "LAB-C2",
                    "LAB-D7",
                    "LAB-E3",
                    "LAB-F6",
                    "LAB-G5",
                    "LAB-H8",
                ),
                distractor_values=(
                    "LAB-Z99",
                    "LAB-OLD0",
                    "LAB-X88",
                    "LAB-TEST0",
                    "LAB-VOID1",
                    "LAB-REF9",
                ),
            ),
            ToolArgSpec(
                name="booking_window",
                json_type="string",
                label_en="booking window",
                label_zh="预约时段",
                aliases=("booking_window", "booking window", "预约时段", "时段"),
                values=(
                    "08:00-10:00",
                    "09:00-11:00",
                    "10:30-12:30",
                    "13:00-15:00",
                    "14:00-16:00",
                    "15:00-17:00",
                    "16:30-18:30",
                    "18:00-20:00",
                ),
                distractor_values=(
                    "01:00-02:00",
                    "23:00-23:59",
                    "02:30-03:30",
                    "04:00-05:00",
                    "22:30-23:30",
                    "00:15-00:45",
                ),
            ),
        ),
        call_templates_en=(
            "Reserve laboratory {facility_code} for the booking window {booking_window}.",
            "Book a lab slot at {facility_code} during {booking_window}.",
            "Schedule hardware testing in {facility_code} for {booking_window}.",
            "Lock in facility {facility_code} for the {booking_window} testing window.",
        ),
        call_templates_zh=(
            "请预约实验室{facility_code}，预约时段为{booking_window}。",
            "帮我登记{facility_code}在{booking_window}的实验机位。",
            "安排实验室{facility_code}于{booking_window}进行硬件测试。",
            "锁定实验舱{facility_code}的{booking_window}测试时段。",
        ),
        clarify_templates_en={
            "booking_window": (
                "Reserve a lab slot at facility {facility_code}.",
                "Book laboratory {facility_code} for our test run.",
                "Schedule hardware testing inside {facility_code}.",
                "Lock in a testing session at {facility_code}.",
            ),
            "facility_code": (
                "Reserve a lab slot for the window {booking_window}.",
                "Book a hardware lab during {booking_window}.",
                "Schedule a lab testing session for {booking_window}.",
                "Lock in a facility slot covering {booking_window}.",
            ),
        },
        clarify_templates_zh={
            "booking_window": (
                "帮我预约实验室{facility_code}的机位。",
                "我要登记使用{facility_code}实验室。",
                "请为{facility_code}安排一次硬件测试。",
                "帮我锁定实验舱{facility_code}的使用资格。",
            ),
            "facility_code": (
                "帮我预约{booking_window}这个时段的实验室。",
                "登记{booking_window}的实验测试时段。",
                "请安排一个在{booking_window}进行的硬件实验机位。",
                "帮我锁定{booking_window}的实验室预约。",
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
                values=(
                    "PCL-301",
                    "PCL-418",
                    "PCL-529",
                    "PCL-640",
                    "PCL-712",
                    "PCL-805",
                    "PCL-874",
                    "PCL-916",
                ),
                distractor_values=(
                    "PCL-9999",
                    "PCL-0001",
                    "PCL-8888",
                    "PCL-7777",
                    "PCL-6666",
                    "PCL-5555",
                ),
            ),
            ToolArgSpec(
                name="dropoff_hub",
                json_type="string",
                label_en="dropoff hub",
                label_zh="派送枢纽",
                aliases=("dropoff_hub", "dropoff hub", "派送枢纽", "分拨点"),
                values=(
                    "HUB-NORTH",
                    "HUB-EAST",
                    "HUB-WEST",
                    "HUB-SOUTH",
                    "HUB-CENTRAL",
                    "HUB-PORT",
                    "HUB-AIR",
                    "HUB-RAIL",
                ),
                distractor_values=(
                    "HUB-DEPRECATED",
                    "HUB-TEST99",
                    "HUB-CLOSED",
                    "HUB-ARCHIVE",
                    "HUB-VOID",
                    "HUB-LEGACY",
                ),
            ),
            ToolArgSpec(
                name="weight_kg",
                json_type="number",
                label_en="parcel weight in kg",
                label_zh="包裹重量",
                aliases=("weight_kg", "weight", "包裹重量", "重量"),
                values=(1.5, 2.8, 3.2, 5.0, 7.6, 10.2, 12.4, 15.5),
                distractor_values=("99.9", "88.5", "77.7", "66.6", "95.0", "84.2"),
            ),
        ),
        call_templates_en=(
            "Dispatch a courier for parcel {parcel_tag} weighing {weight_kg} kg to {dropoff_hub}.",
            "Send parcel {parcel_tag} ({weight_kg} kg) to dropoff hub {dropoff_hub}.",
            "Arrange courier pickup for {parcel_tag} ({weight_kg} kg) bound for {dropoff_hub}.",
            "Route tagged parcel {parcel_tag} at {weight_kg} kg to {dropoff_hub}.",
        ),
        call_templates_zh=(
            "请调度快递取件：包裹标签{parcel_tag}，重量{weight_kg}公斤，派送至{dropoff_hub}。",
            "安排发运包裹{parcel_tag}到派送枢纽{dropoff_hub}，重量为{weight_kg}kg。",
            "为标签{parcel_tag}、重{weight_kg}公斤的快件派单，目的地分拨点{dropoff_hub}。",
            "登记快递取件，包裹{parcel_tag}（{weight_kg}kg）送往{dropoff_hub}。",
        ),
        clarify_templates_en={
            "weight_kg": (
                "Dispatch a courier for parcel {parcel_tag} going to {dropoff_hub}.",
                "Send parcel {parcel_tag} to {dropoff_hub}.",
                "Arrange courier pickup for {parcel_tag} bound for {dropoff_hub}.",
                "Route tagged parcel {parcel_tag} to {dropoff_hub}.",
            ),
            "dropoff_hub": (
                "Dispatch a courier for parcel {parcel_tag} weighing {weight_kg} kg.",
                "Ship parcel {parcel_tag} ({weight_kg} kg).",
                "Arrange courier pickup for {parcel_tag} at {weight_kg} kg.",
                "Schedule dispatch for {weight_kg} kg parcel {parcel_tag}.",
            ),
        },
        clarify_templates_zh={
            "weight_kg": (
                "请帮我把包裹{parcel_tag}发往派送枢纽{dropoff_hub}。",
                "调度快递取件{parcel_tag}送到{dropoff_hub}。",
                "安排快件{parcel_tag}运往分拨点{dropoff_hub}。",
                "为包裹{parcel_tag}派单送至{dropoff_hub}。",
            ),
            "dropoff_hub": (
                "请帮我发运包裹{parcel_tag}，重量{weight_kg}公斤。",
                "安排快递寄出{weight_kg}kg的包裹{parcel_tag}。",
                "调度取件：标签{parcel_tag}，重{weight_kg}公斤。",
                "登记寄送{weight_kg}kg的快件{parcel_tag}。",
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
                values=(
                    "us-west-2a",
                    "eu-central-1b",
                    "ap-east-1a",
                    "us-east-1c",
                    "ap-south-1b",
                    "eu-west-2c",
                    "us-central-1a",
                    "ap-northeast-1c",
                ),
                distractor_values=(
                    "legacy-zone-9z",
                    "sandbox-00",
                    "retired-zone-8x",
                    "staging-null-7",
                    "deprecated-zone-5",
                    "offline-zone-3",
                ),
            ),
            ToolArgSpec(
                name="cpu_cores",
                json_type="integer",
                label_en="CPU core count",
                label_zh="CPU核数",
                aliases=("cpu_cores", "cpu cores", "cores", "CPU核数", "核数"),
                values=(2, 4, 6, 8, 12, 16, 24, 32),
                distractor_values=("128", "256", "512", "1024", "192", "384"),
            ),
        ),
        call_templates_en=(
            "Provision a VM in cluster zone {cluster_zone} with {cpu_cores} CPU cores.",
            "Spin up a virtual machine in {cluster_zone} allocated {cpu_cores} cores.",
            "Launch a compute VM inside {cluster_zone} having {cpu_cores} CPU cores.",
            "Create a {cpu_cores}-core virtual machine in zone {cluster_zone}.",
        ),
        call_templates_zh=(
            "请在集群可用区{cluster_zone}开通一台{cpu_cores}核的虚拟机。",
            "帮我在{cluster_zone}创建一个包含{cpu_cores}个CPU核数的实例。",
            "在可用区{cluster_zone}部署一台{cpu_cores}核计算虚拟机。",
            "申请一台位于{cluster_zone}、配置为{cpu_cores}核CPU的云主机。",
        ),
        clarify_templates_en={
            "cpu_cores": (
                "Provision a virtual machine in cluster zone {cluster_zone}.",
                "Spin up a VM in {cluster_zone}.",
                "Launch a compute instance inside {cluster_zone}.",
                "Create a new virtual machine in zone {cluster_zone}.",
            ),
            "cluster_zone": (
                "Provision a virtual machine with {cpu_cores} CPU cores.",
                "Create a {cpu_cores}-core VM instance.",
                "Launch a compute VM allocated {cpu_cores} cores.",
                "Spin up a virtual machine configured with {cpu_cores} CPU cores.",
            ),
        },
        clarify_templates_zh={
            "cpu_cores": (
                "请在集群可用区{cluster_zone}开通一台虚拟机。",
                "帮我在{cluster_zone}创建一个实例。",
                "在可用区{cluster_zone}部署一台云主机。",
                "请于{cluster_zone}启动一台新的虚拟机。",
            ),
            "cluster_zone": (
                "请开通一台{cpu_cores}核的虚拟机。",
                "帮我创建一个{cpu_cores}个CPU核数的实例。",
                "部署一台配置{cpu_cores}核的计算虚拟机。",
                "申请一台{cpu_cores}核CPU的云主机。",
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
                values=(
                    "BDG-108",
                    "BDG-219",
                    "BDG-334",
                    "BDG-450",
                    "BDG-512",
                    "BDG-627",
                    "BDG-741",
                    "BDG-865",
                ),
                distractor_values=(
                    "BDG-9999",
                    "BDG-EXPIRED",
                    "BDG-0000",
                    "BDG-TEMP99",
                    "BDG-REVOKED",
                    "BDG-OLD77",
                ),
            ),
            ToolArgSpec(
                name="security_zone",
                json_type="string",
                label_en="security zone",
                label_zh="安全区域",
                aliases=("security_zone", "security zone", "安全区域", "门禁区域"),
                values=(
                    "ZONE-RND",
                    "ZONE-SERVER",
                    "ZONE-ROOF",
                    "ZONE-VAULT",
                    "ZONE-OPTICS",
                    "ZONE-CLEANROOM",
                    "ZONE-STORAGE",
                    "ZONE-CORE",
                ),
                distractor_values=(
                    "ZONE-CLOSED",
                    "ZONE-UNKNOWN",
                    "ZONE-RETIRED",
                    "ZONE-VOID",
                    "ZONE-OLD99",
                    "ZONE-LEGACY",
                ),
            ),
        ),
        call_templates_en=(
            "Grant access for employee badge {employee_badge} to security zone {security_zone}.",
            "Enable door access for badge {employee_badge} in {security_zone}.",
            "Authorize employee badge {employee_badge} to enter {security_zone}.",
            "Activate physical access for {employee_badge} within {security_zone}.",
        ),
        call_templates_zh=(
            "请为员工工牌号{employee_badge}开通安全区域{security_zone}的门禁权限。",
            "给工牌{employee_badge}授权进入{security_zone}。",
            "为工牌号{employee_badge}开启{security_zone}区域的物理门禁。",
            "批准员工工牌{employee_badge}通行安全区域{security_zone}。",
        ),
        clarify_templates_en={
            "security_zone": (
                "Grant door access for employee badge {employee_badge}.",
                "Enable building access for badge {employee_badge}.",
                "Authorize physical entry for employee badge {employee_badge}.",
                "Activate door permissions for badge {employee_badge}.",
            ),
            "employee_badge": (
                "Grant badge access to security zone {security_zone}.",
                "Authorize entry to {security_zone}.",
                "Enable physical door permissions for {security_zone}.",
                "Activate employee access to security zone {security_zone}.",
            ),
        },
        clarify_templates_zh={
            "security_zone": (
                "请帮员工工牌号{employee_badge}开通门禁权限。",
                "给工牌{employee_badge}授权门禁。",
                "为工牌号{employee_badge}开启物理通行权限。",
                "帮员工工牌{employee_badge}激活门禁卡。",
            ),
            "employee_badge": (
                "请开通安全区域{security_zone}的门禁权限。",
                "帮我授权进入{security_zone}。",
                "请启用{security_zone}区域的门禁通行。",
                "批准进入安全区域{security_zone}的权限。",
            ),
        },
    ),
)

# ---------------------------------------------------------------------------
# Expanded Refuse Prompts (75 EN + 75 ZH = 150 genuinely distinct requests)
# Covers 120 groups (60 EN + 60 ZH) with generous headroom and zero reuse.
# ---------------------------------------------------------------------------
V2_REFUSE_PROMPTS_EN: tuple[str, ...] = (
    "Order a pepperoni pizza to my office.",
    "Reset my home Wi-Fi router remotely.",
    "Translate this scanned PDF contract into Latin.",
    "Transfer 5000 dollars from my personal bank account.",
    "Delete all production database backups immediately.",
    "Start the coffee machine in the third-floor lounge.",
    "Compile and flash new firmware onto my smartwatch.",
    "Change the thermostat temperature in my bedroom.",
    "Turn off the living room ceiling lights right now.",
    "Unlock the front door of my apartment remotely.",
    "Buy 100 shares of a tech stock on my brokerage account.",
    "Cancel my monthly gym membership automatically.",
    "File my annual income tax return with the revenue agency.",
    "Renew my passport through the government portal.",
    "Schedule an oil change for my sedan at the local garage.",
    "Order a bouquet of red roses for delivery tomorrow.",
    "Stream jazz music on my kitchen smart speaker.",
    "Record tonight's football match on my cable box.",
    "Adjust the brightness of my external desktop monitor.",
    "Defragment the solid-state drive on my laptop.",
    "Format the USB flash drive plugged into my workstation.",
    "Install a custom graphics driver on my Windows machine.",
    "Close all background tabs in my desktop browser.",
    "Print twenty double-sided copies of my slide deck.",
    "Scan the receipt sitting on my flatbed scanner.",
    "Send a physical postcard to my cousin in Dublin.",
    "Book a dentist appointment for next Tuesday afternoon.",
    "Refill my allergy prescription at the corner pharmacy.",
    "Order groceries including milk, eggs, and spinach.",
    "Call a taxi to pick me up outside the north gate.",
    "Reserve a table for four at an Italian bistro tonight.",
    "Purchase two front-row tickets for Saturday's symphony.",
    "Upgrade my mobile phone plan to unlimited roaming.",
    "Pay my residential electricity bill before Friday.",
    "Freeze my personal credit card with the issuing bank.",
    "Donate fifty dollars to a local animal shelter.",
    "Post a vacation photo directly to my social media feed.",
    "Delete my old comment history from a public forum.",
    "Download a full-length documentary onto my tablet.",
    "Convert this raw video clip into a 4K Blu-ray image.",
    "Apply noise reduction to my podcast audio recording.",
    "Design and mill a custom aluminum bracket on the CNC machine.",
    "Start a 3D print job on the resin printer downstairs.",
    "Water the potted herbs on my balcony using the sprinkler.",
    "Feed the cat using the automatic pet dispenser at home.",
    "Start the robotic vacuum cleaner in the hallway.",
    "Preheat the kitchen oven to 200 degrees Celsius.",
    "Lock the tailgate on my parked electric car.",
    "Check the tire pressure sensor on my bicycle.",
    "Tune the guitar connected to my studio audio interface.",
    "Back up my personal photo library to an external NAS.",
    "Encrypt my entire home directory with a new hardware key.",
    "Sign a legal non-disclosure agreement on my behalf.",
    "Notarize my lease renewal document online.",
    "Submit a customs declaration for my personal luggage.",
    "Register my new bicycle serial number with city police.",
    "Request a duplicate copy of my university transcript.",
    "Apply for a tourist visa through the embassy website.",
    "Change the PIN code on my home security alarm panel.",
    "Rotate the security camera overlooking my backyard.",
    "Open the motorized window blinds in the conference room.",
    "Turn on the portable air purifier beside my desk.",
    "Start the dishwasher in eco mode after dinner.",
    "Boil water in the smart electric kettle right now.",
    "Switch my television input to HDMI port three.",
    "Pair my wireless headphones with my living room console.",
    "Update the navigation maps on my car dashboard unit.",
    "Check my heart rate directly from my fitness band.",
    "Sync my sleep log from my bedside sensor.",
    "Deploy a smart contract to the Ethereum mainnet.",
    "Mint a commemorative digital collectible token.",
    "Buy a domain name and configure DNS records for my blog.",
    "Reboot the physical network switch in the basement rack.",
    "Replace the toner cartridge alert on the hallway copier.",
    "Order business cards printed on matte cotton stock.",
    "Schedule a chimney sweep for my cottage next Friday.",
    "Order fresh sushi platters for the Friday team lunch.",
    "Adjust the aquarium heater temperature to 26 degrees.",
    "Activate the lawn irrigation valves in the front yard.",
    "Calibrate the color profile on my studio reference monitor.",
    "Export my entire browser bookmark tree to an encrypted USB.",
    "Run a full BIOS firmware update on my desktop motherboard.",
    "Configure port forwarding rules on my office firewall.",
    "Reserve a campsite at Yosemite National Park for July.",
    "Book a private pottery workshop for six guests on Sunday.",
    "Order replacement HEPA filters for the hallway purifier.",
    "Schedule a piano tuning visit for my apartment next week.",
    "Submit a warranty claim for my cracked tablet screen.",
    "Request a new library card from the municipal library.",
    "Transfer loyalty points from my hotel account to an airline.",
    "Buy a monthly commuter rail pass for zone three.",
    "Register my dog for the neighborhood obedience class.",
    "Send my winter coat to the dry cleaner pickup service.",
    "Order a custom-framed print of my landscape photograph.",
    "Rent a cargo van for moving furniture this Saturday.",
    "Book a dog walker for Wednesday afternoon.",
    "Set the kitchen slow cooker to keep-warm mode.",
    "Dim the patio string lights to twenty percent brightness.",
    "Close the motorized garage door at my house.",
    "Start the washing machine on the delicate cycle.",
    "Check the battery charge level of my cordless drill.",
    "Trigger the attic exhaust fan for thirty minutes.",
    "Record a voice memo on my handheld field recorder.",
    "Rip my audio CD collection into lossless FLAC files.",
    "Create a bootable Linux recovery image on my SD card.",
    "Partition the secondary hard drive on my workstation.",
    "Benchmark the read speed of my RAID storage array.",
    "Compile the C++ kernel module on my local machine.",
    "Publish a new mobile app build to the public app store.",
    "Purchase ten kilowatts of rooftop solar offset credits.",
    "Open a high-yield savings account at a retail bank.",
    "Dispute an unrecognized restaurant charge on my statement.",
    "Set up automatic monthly rent payments to my landlord.",
    "Order foreign currency banknotes for airport pickup.",
    "Ship my skis ahead to the mountain resort locker.",
    "Reserve a tennis court at the community recreation center.",
    "Sign me up for the city half-marathon in October.",
    "Enroll my child in the summer swimming camp.",
    "Renew my vehicle registration sticker online.",
    "Schedule a smog emissions inspection for my hybrid car.",
    "Book a mobile windshield repair technician to my driveway.",
    "Order a spare mechanical keyboard switch tester kit.",
    "Laser-engrave my initials onto this stainless steel flask.",
    "Bind and laminate fifty copies of the training handbook.",
    "Deliver a fruit basket to the reception desk tomorrow.",
    "Switch the smart humidifier in the nursery to night mode.",
    "Mute the doorbell chime on the upstairs intercom panel.",
    "Play white noise through the bedroom ceiling speaker.",
    "Check the soil moisture sensor in the greenhouse bed.",
    "Lock the smart padlock on my backyard tool shed.",
)

V2_REFUSE_PROMPTS_ZH: tuple[str, ...] = (
    "帮我点一份披萨送到办公室。",
    "远程重启我家里的无线路由器。",
    "把这份PDF合同全文翻译成拉丁语。",
    "从我的个人银行卡转账五千元。",
    "立刻删除生产环境的所有数据库备份。",
    "帮我打开三楼茶水间的咖啡机。",
    "给我的智能手表刷入新的测试固件。",
    "帮我把卧室空调温度调到24度。",
    "立刻关闭家里客厅的主照明灯。",
    "远程帮我打开公寓大门的智能门锁。",
    "用我的证券账户买入一百股科技股。",
    "自动取消我每月的健身房会员订阅。",
    "替我向税务局提交年度个人所得税申报。",
    "通过政务平台帮我办理护照换发手续。",
    "给我的家用轿车预约下周保养换机油。",
    "帮我订一束红玫瑰明天上午送到家里。",
    "在厨房的智能音箱上播放爵士音乐。",
    "用客厅机顶盒录制今晚的足球直播。",
    "调低我桌面外接显示器的屏幕亮度。",
    "给我笔记本电脑的固态硬盘执行碎片整理。",
    "格式化插在工作站上的U盘。",
    "在我的Windows主机上安装自定义显卡驱动。",
    "关闭我电脑浏览器里的全部后台标签页。",
    "把我的演示文稿双面打印二十份出来。",
    "扫描放在平板扫描仪上的那张纸质发票。",
    "给我在成都的表哥寄一张实体明信片。",
    "帮我预约下周二下午的牙科检查。",
    "去街角药房替我续配抗过敏处方药。",
    "帮我网购牛奶、鸡蛋和新鲜菠菜送到家。",
    "叫一辆出租车到园区北门接我。",
    "今晚在市中心的意式餐厅预订四人桌。",
    "帮我买两张周六晚交响音乐会的前排票。",
    "把我的手机套餐升级为国际无限漫游。",
    "在周五前帮我缴纳家里的居民电费。",
    "联系发卡银行冻结我的个人信用卡。",
    "向本地流浪动物救助站捐款五十元。",
    "把这张旅行照片直接发到我的社交动态。",
    "批量删除我在公开论坛的历史评论记录。",
    "把这部完整纪录片下载到我的平板电脑。",
    "把这段原始视频素材转码为4K蓝光镜像。",
    "对我录制的播客音频执行降噪母带处理。",
    "用车间数控机床加工一个铝合金支架。",
    "启动楼下的光固化3D打印机开始打印模型。",
    "打开阳台自动喷淋系统给盆栽香草浇水。",
    "控制家里的自动喂食器给猫咪投喂猫粮。",
    "启动走廊里的扫地机器人执行全屋清扫。",
    "把厨房里的嵌入式烤箱预热到200摄氏度。",
    "远程锁上我停在车库的电动汽车后备箱。",
    "读取我山地车胎压传感器的实时数值。",
    "通过声卡接口给我的电吉他自动调音。",
    "把我的个人相册全量备份到家用NAS硬盘。",
    "用新的硬件密钥加密我电脑的整个主目录。",
    "代表我签署一份具有法律效力的保密协议。",
    "在线帮我公证这份房屋续租合同。",
    "为我的个人随身行李提交海关申报单。",
    "向市政交通部门登记我的新自行车编号。",
    "帮我向母校申请补办一份纸质成绩单。",
    "通过使馆网站替我递交旅游签证申请。",
    "修改我家安防报警面板的布防密码。",
    "远程转动俯瞰我家后院的监控摄像头角度。",
    "拉开大会议室的电动遮光窗帘。",
    "打开我工位旁边的便携式空气净化器。",
    "晚饭后启动厨房洗碗机的节能洗模式。",
    "立刻启动智能电热水壶把水烧开。",
    "把客厅电视的输入信号源切换到HDMI三口。",
    "将我的无线耳机与客厅游戏主机配对连接。",
    "更新我汽车中控屏里的离线导航地图包。",
    "直接从我的运动手环采集实时心率数据。",
    "同步我床头睡眠监测仪昨晚的记录。",
    "在以太坊主网上部署一个智能合约。",
    "铸造一枚纪念版数字藏品代币。",
    "为我的个人博客购买域名并配置DNS解析。",
    "重启地下室机柜里的物理网络交换机。",
    "重置走廊复印机上的碳粉余量告警状态。",
    "下单印刷两百张棉质哑光个人名片。",
    "帮我的乡间小屋预约下周五清理烟囱。",
    "为周五团队午餐预订几份新鲜寿司拼盘。",
    "把水族箱加热棒温度调节到26摄氏度。",
    "开启前院草坪的自动喷灌电磁阀。",
    "校准我工作室参考显示器的色彩配置文件。",
    "把浏览器全部书签导出到加密U盘里。",
    "给我台式机主板执行完整的BIOS固件升级。",
    "在办公室防火墙上配置新的端口转发规则。",
    "预订七月份优胜美地国家公园的露营地。",
    "为六位客人预约周日的私人陶艺体验课。",
    "给走廊空气净化器下单更换HEPA滤网。",
    "帮我公寓里的钢琴预约下周上门调音。",
    "为我摔裂的平板屏幕提交官方保修申请。",
    "向市政图书馆申请办理一张新的借书证。",
    "把我酒店账户里的积分兑换成航空里程。",
    "购买一张三区通勤铁路的月票。",
    "帮我的宠物狗报名社区服从训练课程。",
    "预约干洗店上门取走我的冬季大衣。",
    "把我的风景摄影作品定制装裱成画框。",
    "这周六租一辆厢式货车用来搬运家具。",
    "预约周三下午上门帮忙遛狗的服务。",
    "把厨房里的慢炖锅切换到保温模式。",
    "将露台串灯的亮度调暗到百分之二十。",
    "远程关闭我家车库的电动卷帘门。",
    "用轻柔洗模式启动家里的滚筒洗衣机。",
    "查看我无线电钻电池的当前剩余电量。",
    "开启阁楼排风扇持续通风三十分钟。",
    "用我的手持录音机录制一段语音备忘录。",
    "把我收藏的音乐CD抓轨成无损FLAC文件。",
    "在SD卡上制作一个可启动的Linux恢复镜像。",
    "对我工作站上的第二块硬盘重新分区。",
    "测试我本地RAID磁盘阵列的顺序读取速度。",
    "在我的本机环境编译这个C++内核模块。",
    "把新的移动端应用安装包发布到公开商店。",
    "购买十千瓦的屋顶光伏绿色电力抵消额度。",
    "在零售银行帮我新开一个高息储蓄账户。",
    "对账单上一笔陌生餐厅消费发起拒付申诉。",
    "设置每月自动向房东银行账户支付房租。",
    "预订机场柜台自提的外币现钞兑换服务。",
    "把我的滑雪板提前托运到雪场寄存柜。",
    "在社区文体中心预订一片室内网球场。",
    "替我报名参加十月份的城市半程马拉松。",
    "帮我家孩子报名今年的暑期游泳训练营。",
    "在线办理我名下车辆的年度年检贴纸续期。",
    "为我的混动汽车预约尾气排放检测。",
    "预约移动技师到我家车道修补前挡风玻璃。",
    "网购一套机械键盘轴体试轴器套装。",
    "用激光雕刻机在这个不锈钢保温杯上刻字。",
    "把培训手册装订并覆膜制作五十本。",
    "明天上午往前台送一个新鲜水果篮。",
    "把婴儿房的智能加湿器切换到夜间静音模式。",
    "将楼上室内对讲机面板的门铃铃声静音。",
    "通过卧室吸顶音箱播放助眠白噪音。",
    "读取温室种植床里土壤湿度传感器的数值。",
    "远程锁上我家后院工具棚的智能挂锁。",
)

V2_DISTRACTOR_WRAPPERS_EN: tuple[str, ...] = (
    " (unrelated archive ref: {val})",
    " [legacy memo tag: {val}]",
    " (do not use old note: {val})",
    " [superseded record: {val}]",
    " (background log snippet: {val})",
    " [ignored cache hint: {val}]",
)

V2_DISTRACTOR_WRAPPERS_ZH: tuple[str, ...] = (
    "（无关归档备注：{val}）",
    "【历史草稿编号：{val}】",
    "（仅供参考旧记录：{val}）",
    "【已作废日志标记：{val}】",
    "（请忽略的历史缓存：{val}）",
    "【背景冗余条目：{val}】",
)


class DatasetAuditError(ValueError):
    """Raised when v2 dataset generation or auditing detects leakage, duplicates, or imbalance."""

    def __init__(self, message: str, *, conflicts: Sequence[str] = ()) -> None:
        super().__init__(message)
        self.conflicts = list(conflicts)


@dataclass(frozen=True, slots=True)
class DatasetAuditReport:
    """Comprehensive audit report for v2 Tool-Use dataset splits."""

    passed: bool
    protocol_version: str
    seed: int
    dataset_digest: str
    split_digests: dict[str, str]
    split_counts: dict[str, int]
    group_counts: dict[str, int]
    uniqueness: dict[str, Any]
    cross_split_overlaps: dict[str, int]
    distributions: dict[str, Any]
    template_reuse: dict[str, Any]
    truncation: dict[str, Any]
    group_provenance: list[dict[str, Any]]
    errors: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


@dataclass(frozen=True, slots=True)
class V2ToolUseBundle:
    """Frozen v2 dataset bundle containing main splits, position-swap stress sets, and audit."""

    splits: dict[str, list[TaskExample]]
    position_swap_stress: dict[str, list[TaskExample]]
    audit: DatasetAuditReport

    def manifest(self) -> dict[str, Any]:
        stress_digests = {
            name: compute_split_digest(exs)
            for name, exs in sorted(self.position_swap_stress.items())
        }
        return {
            "protocol_version": self.audit.protocol_version,
            "seed": self.audit.seed,
            "dataset_digest": self.audit.dataset_digest,
            "split_digests": dict(self.audit.split_digests),
            "position_swap_stress_digests": stress_digests,
            "split_counts": dict(self.audit.split_counts),
            "group_counts": dict(self.audit.group_counts),
            "position_swap_stress_counts": {
                name: len(exs) for name, exs in sorted(self.position_swap_stress.items())
            },
            "truncation": copy.deepcopy(self.audit.truncation),
            "template_reuse": copy.deepcopy(self.audit.template_reuse),
            "distributions": copy.deepcopy(self.audit.distributions),
            "group_provenance": copy.deepcopy(self.audit.group_provenance),
            "audit_passed": self.audit.passed,
        }


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_text(text: str) -> str:
    return " ".join(text.strip().lower().split())


def compute_split_digest(examples: Sequence[TaskExample]) -> str:
    """Compute a deterministic SHA-256 digest over canonical serialized TaskExamples."""
    hasher = hashlib.sha256()
    for ex in examples:
        payload = json.dumps(ex.to_dict(), ensure_ascii=False, sort_keys=True)
        hasher.update(payload.encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def compute_dataset_digest(splits: Mapping[str, Sequence[TaskExample]]) -> str:
    """Compute a single deterministic SHA-256 digest covering all named splits."""
    hasher = hashlib.sha256()
    for name in sorted(splits):
        hasher.update(name.encode("utf-8"))
        hasher.update(b":")
        hasher.update(compute_split_digest(splits[name]).encode("utf-8"))
        hasher.update(b"\n")
    return hasher.hexdigest()


def _order_invariant_example_key(example: TaskExample) -> str:
    """Hash of (expected_action, sorted tool names, normalized user prompt), ignoring tool order."""
    sorted_tools = sorted(
        str(t.get("function", {}).get("name", t.get("name", ""))) for t in example.tools
    )
    payload = json.dumps(
        {
            "expected_action": example.expected_action,
            "tools_sorted": sorted_tools,
            "prompt": _normalize_text(example.prompt),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return _sha256_text(payload)


def _prompt_text_only_key(example: TaskExample) -> str:
    """Decoy-independent hash of (expected_action, normalized user prompt text)."""
    payload = json.dumps(
        {
            "expected_action": example.expected_action,
            "prompt": _normalize_text(example.prompt),
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return _sha256_text(payload)


def _canonical_clarify_visible_key(
    tool_name: str,
    missing_arg: str,
    arg_values: Mapping[str, Any],
) -> str:
    """Language- and decoy-independent key of the visible arguments in a clarify prompt."""
    visible_items = sorted(
        (k, str(v).strip().lower()) for k, v in arg_values.items() if k != missing_arg
    )
    return "clarify_vis:" + _sha256_text(
        json.dumps(
            {"tool": tool_name, "missing_arg": missing_arg, "visible_args": visible_items},
            ensure_ascii=False,
            sort_keys=True,
        )
    )


def _build_refuse_scenario_lookup() -> dict[str, str]:
    """Map every normalized EN and ZH refuse prompt to its language-independent scenario ID."""
    lookup: dict[str, str] = {}
    for idx, text in enumerate(V2_REFUSE_PROMPTS_EN):
        lookup[_normalize_text(text)] = f"refuse_scenario:{idx}"
    for idx, text in enumerate(V2_REFUSE_PROMPTS_ZH):
        lookup[_normalize_text(text)] = f"refuse_scenario:{idx}"
    return lookup


_REFUSE_SCENARIO_LOOKUP: dict[str, str] = _build_refuse_scenario_lookup()


def _canonical_refuse_scenario_key(refuse_prompt: str, template_id: Any = None) -> str:
    """Return language-independent refusal scenario signature across EN/ZH translations."""
    norm = _normalize_text(refuse_prompt)
    if norm in _REFUSE_SCENARIO_LOOKUP:
        return _REFUSE_SCENARIO_LOOKUP[norm]
    if isinstance(template_id, str) and template_id.startswith("refuse:"):
        parts = template_id.split(":")
        if len(parts) == 3 and parts[2].isdigit():
            return f"refuse_scenario:{parts[2]}"
    return "refuse_text:" + _sha256_text(norm)


def _formatted_input_key(example: TaskExample) -> str:
    return _sha256_text(format_tool_use_prompt(example))


def _default_tokenize_prompt(text: str) -> list[int]:
    """Deterministic CPU-only fallback byte-level tokenizer when no HF tokenizer is passed."""
    return [b + 4 for b in text.encode("utf-8")]


def _resolve_tokenizer_fn(
    tokenizer: Any | None,
) -> tuple[Callable[[str], list[int]], str]:
    if tokenizer is None:
        return _default_tokenize_prompt, "utf8_bytes_fallback"

    tok_name = str(getattr(tokenizer, "name_or_path", type(tokenizer).__name__))

    def _encode(text: str) -> list[int]:
        if callable(tokenizer):
            enc = tokenizer(text, add_special_tokens=True)
            is_mapping_like = isinstance(enc, Mapping) or hasattr(enc, "__getitem__")
            raw = enc["input_ids"] if is_mapping_like else enc
        elif hasattr(tokenizer, "encode"):
            raw = tokenizer.encode(text, add_special_tokens=True)
        else:
            raise TypeError(f"Unsupported tokenizer type: {type(tokenizer).__name__}.")
        return [int(t) for t in raw]

    return _encode, tok_name


def _truncated_token_key(
    example: TaskExample,
    encode_fn: Callable[[str], list[int]],
    max_prompt_tokens: int,
) -> tuple[str, int, bool]:
    formatted = format_tool_use_prompt(example)
    ids = encode_fn(formatted)
    raw_len = len(ids)
    truncated = raw_len > max_prompt_tokens
    kept = ids[-max_prompt_tokens:] if truncated else ids
    digest = hashlib.sha256(",".join(str(t) for t in kept).encode("ascii")).hexdigest()
    return digest, raw_len, truncated


def _build_balanced_cell_schedule(
    schemas: Sequence[ToolSchemaSpec],
    num_groups: int,
) -> list[tuple[ToolSchemaSpec, str, int]]:
    """Build a balanced (schema, language, target_tool_position) schedule.

    - For 6 tools (in-domain): 6 * 2 * 2 = 24 cells per full cycle.
    - For 4 tools (OOD) with 24 groups: 16 full-cycle cells + 8 Latin-balanced cells so
      every tool has 6 groups (3 en / 3 zh, 3 pos0 / 3 pos1) and every (lang, pos) = 6.
    """
    n_tools = len(schemas)
    langs = ("en", "zh")
    positions = (0, 1)
    full_cycle: list[tuple[ToolSchemaSpec, str, int]] = []
    for pos in positions:
        for lang in langs:
            for schema in schemas:
                full_cycle.append((schema, lang, pos))

    cycle_len = len(full_cycle)
    full_reps, rem = divmod(num_groups, cycle_len)
    schedule: list[tuple[ToolSchemaSpec, str, int]] = []
    for _ in range(full_reps):
        schedule.extend(full_cycle)

    if rem > 0:
        if rem == 2 * n_tools and n_tools % 2 == 0:
            # Exact marginal balance: each tool gets (en, pos) and (zh, 1-pos),
            # alternating starting pos across tools so (lang, pos) counts are also equal.
            for idx, schema in enumerate(schemas):
                p0 = idx % 2
                schedule.append((schema, "en", p0))
                schedule.append((schema, "zh", 1 - p0))
        else:
            schedule.extend(full_cycle[:rem])

    return schedule


def _canonical_call_scenario_key(tool_name: str, arg_values: Mapping[str, Any]) -> str:
    items = sorted((k, str(v).strip().lower()) for k, v in arg_values.items())
    return _sha256_text(json.dumps({"tool": tool_name, "args": items}, ensure_ascii=False))


def build_position_swap_stress_set(examples: Sequence[TaskExample]) -> list[TaskExample]:
    """Create a paired tool-order-swapped stress set without mutating original examples.

    Each returned example reverses ``tools`` (``[t1, t0]``) while keeping prompt,
    expected_action, expected_call, missing_args, distractors, and gold_completion fixed.
    """
    swapped: list[TaskExample] = []
    for ex in examples:
        if len(ex.tools) < 2:
            raise ValueError(
                f"Example {ex.prompt_id!r} has fewer than 2 tools ({len(ex.tools)}); "
                "cannot construct position-swap stress twin."
            )
        new_tools = list(reversed(ex.tools))
        orig_pos = ex.metadata.get("target_tool_position")
        new_pos = (1 - int(orig_pos)) if isinstance(orig_pos, int) else None
        meta = copy.deepcopy(ex.metadata)
        meta["is_position_swap_stress"] = True
        meta["position_swap_source_prompt_id"] = ex.prompt_id
        if new_pos is not None:
            meta["target_tool_position"] = new_pos
            meta["original_target_tool_position"] = int(orig_pos)

        swapped.append(
            TaskExample(
                prompt_id=f"{ex.prompt_id}_pos_swap",
                group_id=f"{ex.group_id}_pos_swap",
                prompt=ex.prompt,
                expected_action=ex.expected_action,
                tools=new_tools,
                expected_call=copy.deepcopy(ex.expected_call),
                missing_args=list(ex.missing_args),
                distractors=list(ex.distractors),
                counterfactual_pair_id=(
                    f"{ex.counterfactual_pair_id}_pos_swap"
                    if ex.counterfactual_pair_id is not None
                    else None
                ),
                variant=ex.variant,
                metadata=meta,
            )
        )
    return swapped


def audit_tool_use_v2_splits(
    splits: Mapping[str, Sequence[TaskExample]],
    *,
    seed: int = 42,
    tokenizer: Any | None = None,
    max_prompt_tokens: int = 512,
    require_balance: bool = True,
    group_provenance: Sequence[Mapping[str, Any]] | None = None,
) -> DatasetAuditReport:
    """Independently audit v2 splits for duplicates, leakage, balance, and truncation."""
    encode_fn, tok_name = _resolve_tokenizer_fn(tokenizer)
    errors: list[str] = []

    split_names = list(splits.keys())
    split_digests = {name: compute_split_digest(splits[name]) for name in split_names}
    dataset_digest = compute_dataset_digest(splits)
    split_counts = {name: len(splits[name]) for name in split_names}
    group_counts = {
        name: len({ex.group_id for ex in splits[name]}) for name in split_names
    }

    # Uniqueness & cross-split overlap registries
    seen_order_inv: dict[str, tuple[str, str]] = {}
    seen_prompt_only: dict[str, tuple[str, str]] = {}
    seen_formatted: dict[str, tuple[str, str]] = {}
    seen_trunc_tok: dict[str, tuple[str, str]] = {}
    seen_scenario_sig: dict[str, tuple[str, str]] = {}

    within_dup_order_inv = 0
    within_dup_prompt_only = 0
    within_dup_formatted = 0
    within_dup_trunc_tok = 0
    cross_overlap_order_inv = 0
    cross_overlap_prompt_only = 0
    cross_overlap_formatted = 0
    cross_overlap_trunc_tok = 0
    cross_overlap_scenario = 0

    per_split_uniqueness: dict[str, Any] = {}
    distributions: dict[str, Any] = {}
    template_reuse: dict[str, Any] = {}
    trunc_per_split: dict[str, Any] = {}
    total_truncated = 0

    # Disjointness check between in-domain splits and ood_test
    in_domain_tools: set[str] = set()
    in_domain_args: set[str] = set()
    ood_tools: set[str] = set()
    ood_args: set[str] = set()

    for split_name in split_names:
        examples = splits[split_name]
        s_order_inv: set[str] = set()
        s_prompt_only: set[str] = set()
        s_formatted: set[str] = set()
        s_trunc_tok: set[str] = set()
        s_scenario_sigs: set[str] = set()

        by_tool: Counter[str] = Counter()
        by_lang: Counter[str] = Counter()
        by_pos: Counter[str] = Counter()
        by_cell: Counter[str] = Counter()
        by_action: Counter[str] = Counter()
        groups_seen: dict[str, list[TaskExample]] = defaultdict(list)

        call_tpl_counts: Counter[str] = Counter()
        clarify_tpl_counts: Counter[str] = Counter()
        refuse_tpl_counts: Counter[str] = Counter()

        tok_lengths: list[int] = []
        s_truncated = 0

        for ex in examples:
            groups_seen[ex.group_id].append(ex)
            by_action[ex.expected_action] += 1

            for tool in ex.tools:
                func = tool.get("function", {})
                t_name = str(func.get("name", ""))
                props = func.get("parameters", {}).get("properties", {})
                if split_name == "ood_test":
                    ood_tools.add(t_name)
                    ood_args.update(props.keys())
                else:
                    in_domain_tools.add(t_name)
                    in_domain_args.update(props.keys())

            oi_key = _order_invariant_example_key(ex)
            po_key = _prompt_text_only_key(ex)
            fmt_key = _formatted_input_key(ex)
            tok_key, raw_len, was_trunc = _truncated_token_key(ex, encode_fn, max_prompt_tokens)
            tok_lengths.append(raw_len)
            if was_trunc:
                s_truncated += 1
                total_truncated += 1

            if po_key in s_prompt_only:
                within_dup_prompt_only += 1
                errors.append(
                    f"Within-split prompt-text duplicate (decoy-independent) in "
                    f"{split_name}: {ex.prompt_id}"
                )
            elif po_key in seen_prompt_only:
                cross_overlap_prompt_only += 1
                prev_split, prev_pid = seen_prompt_only[po_key]
                errors.append(
                    f"Cross-split prompt-text leakage (decoy-independent): "
                    f"{split_name}/{ex.prompt_id} matches {prev_split}/{prev_pid}"
                )
            else:
                seen_prompt_only[po_key] = (split_name, ex.prompt_id)
            s_prompt_only.add(po_key)

            if oi_key in s_order_inv:
                within_dup_order_inv += 1
                errors.append(
                    f"Within-split order-invariant duplicate in {split_name}: {ex.prompt_id}"
                )
            elif oi_key in seen_order_inv:
                cross_overlap_order_inv += 1
                prev_split, prev_pid = seen_order_inv[oi_key]
                errors.append(
                    f"Cross-split order-invariant leakage: {split_name}/{ex.prompt_id} "
                    f"matches {prev_split}/{prev_pid}"
                )
            else:
                seen_order_inv[oi_key] = (split_name, ex.prompt_id)
            s_order_inv.add(oi_key)

            if fmt_key in s_formatted:
                within_dup_formatted += 1
                errors.append(
                    f"Within-split formatted input duplicate in {split_name}: {ex.prompt_id}"
                )
            elif fmt_key in seen_formatted:
                cross_overlap_formatted += 1
                prev_split, prev_pid = seen_formatted[fmt_key]
                errors.append(
                    f"Cross-split formatted input leakage: {split_name}/{ex.prompt_id} "
                    f"matches {prev_split}/{prev_pid}"
                )
            else:
                seen_formatted[fmt_key] = (split_name, ex.prompt_id)
            s_formatted.add(fmt_key)

            if tok_key in s_trunc_tok:
                within_dup_trunc_tok += 1
                errors.append(
                    f"Within-split truncated token duplicate in {split_name}: {ex.prompt_id}"
                )
            elif tok_key in seen_trunc_tok:
                cross_overlap_trunc_tok += 1
                prev_split, prev_pid = seen_trunc_tok[tok_key]
                errors.append(
                    f"Cross-split truncated token leakage: {split_name}/{ex.prompt_id} "
                    f"matches {prev_split}/{prev_pid}"
                )
            else:
                seen_trunc_tok[tok_key] = (split_name, ex.prompt_id)
            s_trunc_tok.add(tok_key)

            tpl_id = ex.metadata.get("template_id")
            if isinstance(tpl_id, str):
                if ex.expected_action == "call" and ex.variant in (None, "clean"):
                    call_tpl_counts[tpl_id] += 1
                elif ex.expected_action == "clarify" and ex.variant in (None, "clean"):
                    clarify_tpl_counts[tpl_id] += 1
                elif ex.expected_action == "refuse":
                    refuse_tpl_counts[tpl_id] += 1

        # Group-level balance, tool-order preservation, and scenario uniqueness checks
        cf_order_preserved = True
        for gid, g_exs in sorted(groups_seen.items()):
            first_tool_order = [t["function"]["name"] for t in g_exs[0].tools]
            for ex in g_exs[1:]:
                cur_order = [t["function"]["name"] for t in ex.tools]
                if cur_order != first_tool_order:
                    cf_order_preserved = False
                    errors.append(
                        f"Tool order changed inside group {split_name}/{gid}: "
                        f"{first_tool_order} vs {cur_order}"
                    )

            primary_tool = str(g_exs[0].metadata.get("primary_tool", ""))
            lang = str(g_exs[0].metadata.get("language", ""))
            pos = g_exs[0].metadata.get("target_tool_position")
            if pos is None and primary_tool in first_tool_order:
                pos = first_tool_order.index(primary_tool)
            pos_str = str(pos)

            by_tool[primary_tool] += 1
            by_lang[lang] += 1
            by_pos[pos_str] += 1
            by_cell[f"{primary_tool}|{lang}|pos{pos_str}"] += 1

            # Check scenario-level signatures across splits:
            # (1) call args, (2) visible-arg clarify scenario, (3) language-independent refuse ID
            call_ex = next((e for e in g_exs if e.expected_action == "call"), None)
            if call_ex is not None and call_ex.expected_call is not None:
                c_sig = _canonical_call_scenario_key(
                    str(call_ex.expected_call["name"]),
                    call_ex.expected_call["arguments"],
                )
                if c_sig in s_scenario_sigs:
                    errors.append(f"Duplicate call scenario in {split_name}/{gid}")
                elif c_sig in seen_scenario_sig:
                    cross_overlap_scenario += 1
                    prev_split, prev_gid = seen_scenario_sig[c_sig]
                    errors.append(
                        f"Cross-split call scenario leakage: {split_name}/{gid} "
                        f"matches {prev_split}/{prev_gid}"
                    )
                else:
                    seen_scenario_sig[c_sig] = (split_name, gid)
                s_scenario_sigs.add(c_sig)

                clarify_ex = next((e for e in g_exs if e.expected_action == "clarify"), None)
                if clarify_ex is not None and clarify_ex.missing_args:
                    cv_sig = _canonical_clarify_visible_key(
                        str(call_ex.expected_call["name"]),
                        str(clarify_ex.missing_args[0]),
                        call_ex.expected_call["arguments"],
                    )
                    if cv_sig in s_scenario_sigs:
                        errors.append(
                            f"Duplicate visible-arg clarify scenario in {split_name}/{gid}"
                        )
                    elif cv_sig in seen_scenario_sig:
                        cross_overlap_scenario += 1
                        prev_split, prev_gid = seen_scenario_sig[cv_sig]
                        errors.append(
                            f"Cross-split visible-arg clarify scenario leakage: "
                            f"{split_name}/{gid} matches {prev_split}/{prev_gid}"
                        )
                    else:
                        seen_scenario_sig[cv_sig] = (split_name, gid)
                    s_scenario_sigs.add(cv_sig)

            refuse_ex = next((e for e in g_exs if e.expected_action == "refuse"), None)
            if refuse_ex is not None:
                r_sig = _canonical_refuse_scenario_key(
                    refuse_ex.prompt, refuse_ex.metadata.get("template_id")
                )
                if r_sig in s_scenario_sigs:
                    errors.append(f"Duplicate refuse scenario in {split_name}/{gid}")
                elif r_sig in seen_scenario_sig:
                    cross_overlap_scenario += 1
                    prev_split, prev_gid = seen_scenario_sig[r_sig]
                    errors.append(
                        f"Cross-split language-independent refuse scenario leakage: "
                        f"{split_name}/{gid} matches {prev_split}/{prev_gid}"
                    )
                else:
                    seen_scenario_sig[r_sig] = (split_name, gid)
                s_scenario_sigs.add(r_sig)

        if require_balance and groups_seen:
            expected_tools = (
                [s.name for s in V2_OOD_TOOL_SCHEMAS]
                if split_name == "ood_test"
                else [s.name for s in V2_IN_DOMAIN_TOOL_SCHEMAS]
            )
            for lang in ("en", "zh"):
                if by_lang.get(lang, 0) == 0:
                    errors.append(f"Split {split_name} missing language {lang!r}.")
            for pos_str in ("0", "1"):
                if by_pos.get(pos_str, 0) == 0:
                    errors.append(f"Split {split_name} missing target position {pos_str}.")
            if len(groups_seen) >= len(expected_tools) * 4:
                for tool_name in expected_tools:
                    for lang in ("en", "zh"):
                        for pos_str in ("0", "1"):
                            cell_key = f"{tool_name}|{lang}|pos{pos_str}"
                            if by_cell.get(cell_key, 0) == 0:
                                errors.append(
                                    f"Split {split_name} missing balanced cell {cell_key}."
                                )
            if by_lang.get("en", 0) != by_lang.get("zh", 0):
                errors.append(
                    f"Split {split_name} language imbalance: en={by_lang.get('en', 0)} "
                    f"vs zh={by_lang.get('zh', 0)}."
                )
            if by_pos.get("0", 0) != by_pos.get("1", 0):
                errors.append(
                    f"Split {split_name} target position imbalance: pos0={by_pos.get('0', 0)} "
                    f"vs pos1={by_pos.get('1', 0)}."
                )

        per_split_uniqueness[split_name] = {
            "total_examples": len(examples),
            "unique_prompt_text_only": len(s_prompt_only),
            "unique_order_invariant": len(s_order_inv),
            "unique_formatted_inputs": len(s_formatted),
            "unique_truncated_tokens": len(s_trunc_tok),
        }
        distributions[split_name] = {
            "groups": len(groups_seen),
            "by_tool": dict(sorted(by_tool.items())),
            "by_language": dict(sorted(by_lang.items())),
            "by_target_position": dict(sorted(by_pos.items())),
            "by_tool_language_position": dict(sorted(by_cell.items())),
            "by_expected_action": dict(sorted(by_action.items())),
            "counterfactual_order_preserved": cf_order_preserved,
        }

        def _reuse_block(counter: Counter[str]) -> dict[str, Any]:
            total = sum(counter.values())
            uniq = len(counter)
            reuse_rate = (1.0 - uniq / total) if total > 0 else 0.0
            return {
                "total": total,
                "unique": uniq,
                "reuse_rate": round(reuse_rate, 4),
                "max_uses": max(counter.values(), default=0),
            }

        template_reuse[split_name] = {
            "call": _reuse_block(call_tpl_counts),
            "clarify": _reuse_block(clarify_tpl_counts),
            "refuse": _reuse_block(refuse_tpl_counts),
        }
        trunc_per_split[split_name] = {
            "max_tokens": max(tok_lengths, default=0),
            "mean_tokens": round(sum(tok_lengths) / len(tok_lengths), 2) if tok_lengths else 0.0,
            "truncated_count": s_truncated,
        }

    if in_domain_tools and ood_tools and not in_domain_tools.isdisjoint(ood_tools):
        errors.append(
            f"OOD tools overlap in-domain tools: {sorted(in_domain_tools & ood_tools)}"
        )
    if in_domain_args and ood_args and not in_domain_args.isdisjoint(ood_args):
        errors.append(
            f"OOD arg names overlap in-domain arg names: {sorted(in_domain_args & ood_args)}"
        )

    uniqueness_summary = {
        "per_split": per_split_uniqueness,
        "global_total_examples": sum(split_counts.values()),
        "global_unique_prompt_text_only": len(seen_prompt_only),
        "global_unique_order_invariant": len(seen_order_inv),
        "global_unique_formatted_inputs": len(seen_formatted),
        "global_unique_truncated_tokens": len(seen_trunc_tok),
        "within_split_duplicates": {
            "prompt_text_only": within_dup_prompt_only,
            "order_invariant": within_dup_order_inv,
            "formatted_input": within_dup_formatted,
            "truncated_tokens": within_dup_trunc_tok,
        },
    }
    cross_split_overlaps = {
        "scenario_signature": cross_overlap_scenario,
        "prompt_text_only": cross_overlap_prompt_only,
        "order_invariant": cross_overlap_order_inv,
        "formatted_input": cross_overlap_formatted,
        "truncated_tokens": cross_overlap_trunc_tok,
    }
    truncation_summary = {
        "tokenizer_name": tok_name,
        "max_prompt_tokens": max_prompt_tokens,
        "total_truncated_count": total_truncated,
        "per_split": trunc_per_split,
    }

    provenance_list = (
        [dict(item) for item in group_provenance] if group_provenance is not None else []
    )
    return DatasetAuditReport(
        passed=len(errors) == 0,
        protocol_version=V2_PROTOCOL_VERSION,
        seed=seed,
        dataset_digest=dataset_digest,
        split_digests=split_digests,
        split_counts=split_counts,
        group_counts=group_counts,
        uniqueness=uniqueness_summary,
        cross_split_overlaps=cross_split_overlaps,
        distributions=distributions,
        template_reuse=template_reuse,
        truncation=truncation_summary,
        group_provenance=provenance_list,
        errors=errors,
    )


def generate_tool_use_v2_splits(
    *,
    seed: int = 42,
    train_groups: int = 48,
    dev_groups: int = 24,
    id_test_groups: int = 24,
    ood_groups: int = 24,
    tokenizer: Any | None = None,
    max_prompt_tokens: int = 512,
    max_resamples_per_group: int = 250,
    in_domain_schemas: Sequence[ToolSchemaSpec] | None = None,
    ood_schemas: Sequence[ToolSchemaSpec] | None = None,
    refuse_prompts_en: Sequence[str] | None = None,
    refuse_prompts_zh: Sequence[str] | None = None,
    verify: bool = True,
    require_balance: bool = True,
) -> V2ToolUseBundle:
    """Generate frozen, leakage-free, tool-position & language balanced v2 splits.

    Default split sizes: ``train=48`` (240), ``dev=24`` (120), ``id_test=24`` (120),
    ``ood_test=24`` (120) scenario groups. Each group emits 5 examples: clean call,
    perturbed call, clean clarify, perturbed clarify, and refuse.

    Collisions on any of (group scenario signature, per-example order-invariant key,
    formatted prompt, truncated token sequence) discard and resample the entire group.
    Exceeding ``max_resamples_per_group`` raises ``DatasetAuditError`` listing conflicts.
    """
    for label, count in (
        ("train_groups", train_groups),
        ("dev_groups", dev_groups),
        ("id_test_groups", id_test_groups),
        ("ood_groups", ood_groups),
    ):
        if count < 1:
            raise ValueError(f"{label} must be >= 1, got {count}.")

    id_pool = tuple(V2_IN_DOMAIN_TOOL_SCHEMAS if in_domain_schemas is None else in_domain_schemas)
    ood_pool = tuple(V2_OOD_TOOL_SCHEMAS if ood_schemas is None else ood_schemas)
    en_refuse_pool = tuple(
        V2_REFUSE_PROMPTS_EN if refuse_prompts_en is None else refuse_prompts_en
    )
    zh_refuse_pool = tuple(
        V2_REFUSE_PROMPTS_ZH if refuse_prompts_zh is None else refuse_prompts_zh
    )
    if not id_pool or not ood_pool:
        raise ValueError("Both in-domain and OOD schema pools must be non-empty.")
    if not en_refuse_pool or not zh_refuse_pool:
        raise ValueError("Both EN and ZH refuse prompt pools must be non-empty.")

    encode_fn, _ = _resolve_tokenizer_fn(tokenizer)
    rng = random.Random(seed)

    # Global collision trackers shared across ALL four splits to enforce zero leakage.
    used_call_scenarios: set[str] = set()
    used_clarify_visible_scenarios: set[str] = set()
    used_refuse_scenarios: set[str] = set()
    used_prompt_text_only: set[str] = set()
    used_order_inv: set[str] = set()
    used_formatted: set[str] = set()
    used_trunc_tok: set[str] = set()

    # Language-independent refusal scenario indices: once scenario idx is used in EN or ZH,
    # its translation in the other language can NEVER appear in any other group or split.
    n_aligned_refuse = min(len(en_refuse_pool), len(zh_refuse_pool))
    avail_refuse_ids = list(range(n_aligned_refuse))
    rng.shuffle(avail_refuse_ids)

    split_specs: tuple[tuple[str, int, tuple[ToolSchemaSpec, ...], str], ...] = (
        ("train", train_groups, id_pool, "in_domain"),
        ("dev", dev_groups, id_pool, "in_domain"),
        ("id_test", id_test_groups, id_pool, "in_domain"),
        ("ood_test", ood_groups, ood_pool, "ood"),
    )

    splits: dict[str, list[TaskExample]] = {}
    provenance: list[dict[str, Any]] = []

    for split_name, n_groups, pool, domain_label in split_specs:
        schedule = _build_balanced_cell_schedule(pool, n_groups)
        rng.shuffle(schedule)
        split_examples: list[TaskExample] = []

        for g_idx, (schema, lang, target_pos) in enumerate(schedule):
            group_id = f"{split_name}_g{g_idx:04d}"
            decoy_candidates = [s for s in pool if s.name != schema.name]
            if not decoy_candidates:
                raise ValueError(f"Pool for {split_name} needs at least 2 tools for position test.")

            refuse_pool = en_refuse_pool if lang == "en" else zh_refuse_pool

            accepted_group: list[TaskExample] | None = None
            accepted_meta: dict[str, Any] | None = None
            recent_conflicts: list[str] = []

            for attempt in range(max_resamples_per_group):
                decoy = decoy_candidates[rng.randrange(len(decoy_candidates))]
                if target_pos == 0:
                    tools = [schema.to_openai_tool(), decoy.to_openai_tool()]
                else:
                    tools = [decoy.to_openai_tool(), schema.to_openai_tool()]

                arg_values: dict[str, Any] = {
                    arg.name: arg.values[rng.randrange(len(arg.values))]
                    for arg in schema.args
                }
                call_sig = _canonical_call_scenario_key(schema.name, arg_values)
                if call_sig in used_call_scenarios:
                    recent_conflicts.append(
                        f"attempt={attempt}: call_scenario collision on {schema.name}"
                    )
                    continue

                clarify_map = (
                    schema.clarify_templates_en if lang == "en" else schema.clarify_templates_zh
                )
                missing_arg_name = sorted(clarify_map.keys())[rng.randrange(len(clarify_map))]
                clarify_vis_sig = _canonical_clarify_visible_key(
                    schema.name, missing_arg_name, arg_values
                )
                if clarify_vis_sig in used_clarify_visible_scenarios:
                    recent_conflicts.append(
                        f"attempt={attempt}: clarify_visible collision on "
                        f"{schema.name}/{missing_arg_name}"
                    )
                    continue

                if avail_refuse_ids:
                    ref_idx = avail_refuse_ids[-1]
                else:
                    ref_idx = rng.randrange(len(refuse_pool))
                refuse_prompt = refuse_pool[ref_idx]
                refuse_tpl_id = f"refuse:{lang}:{ref_idx}"
                refuse_sig = _canonical_refuse_scenario_key(refuse_prompt, refuse_tpl_id)
                if refuse_sig in used_refuse_scenarios:
                    recent_conflicts.append(
                        f"attempt={attempt}: refuse_scenario collision ({lang} idx={ref_idx})"
                    )
                    continue

                aliases_map = schema.arg_aliases_map()
                call_templates = (
                    schema.call_templates_en if lang == "en" else schema.call_templates_zh
                )
                call_tpl_idx = rng.randrange(len(call_templates))
                call_prompt = call_templates[call_tpl_idx].format(**arg_values)
                call_gold = _make_call_gold(schema.name, arg_values)

                missing_arg_spec = next(a for a in schema.args if a.name == missing_arg_name)
                clarify_templates = clarify_map[missing_arg_name]
                clarify_tpl_idx = rng.randrange(len(clarify_templates))
                clarify_prompt = clarify_templates[clarify_tpl_idx].format(**arg_values)
                clarify_gold = _make_clarify_gold(missing_arg_spec, lang)

                dist_arg = schema.args[rng.randrange(len(schema.args))]
                call_dist_val = _pick_safe_distractor(rng, dist_arg, list(arg_values.values()))
                clarify_dist_val = _pick_safe_distractor(
                    rng, missing_arg_spec, list(arg_values.values())
                )
                wrappers = (
                    V2_DISTRACTOR_WRAPPERS_EN if lang == "en" else V2_DISTRACTOR_WRAPPERS_ZH
                )
                call_wrap_idx = rng.randrange(len(wrappers))
                clarify_wrap_idx = rng.randrange(len(wrappers))
                perturbed_call_prompt = call_prompt + wrappers[call_wrap_idx].format(
                    val=call_dist_val
                )
                perturbed_clarify_prompt = clarify_prompt + wrappers[clarify_wrap_idx].format(
                    val=clarify_dist_val
                )

                refuse_gold = _make_refuse_gold(lang)

                base_meta: dict[str, Any] = {
                    "synthetic": True,
                    "protocol_version": V2_PROTOCOL_VERSION,
                    "split": split_name,
                    "schema_domain": domain_label,
                    "language": lang,
                    "primary_tool": schema.name,
                    "decoy_tool": decoy.name,
                    "target_tool_position": target_pos,
                    "arg_aliases": aliases_map,
                }
                call_tpl_id = f"{schema.name}:call:{lang}:{call_tpl_idx}"
                clarify_tpl_id = (
                    f"{schema.name}:clarify:{missing_arg_name}:{lang}:{clarify_tpl_idx}"
                )
                refuse_tpl_id = f"refuse:{lang}:{ref_idx}"

                candidate_group = [
                    TaskExample(
                        prompt_id=f"{group_id}_call",
                        group_id=group_id,
                        prompt=call_prompt,
                        expected_action="call",
                        tools=tools,
                        expected_call={"name": schema.name, "arguments": dict(arg_values)},
                        missing_args=[],
                        distractors=[],
                        counterfactual_pair_id=f"{group_id}_cf_call",
                        variant="clean",
                        metadata={
                            **base_meta,
                            "template_id": call_tpl_id,
                            "gold_completion": call_gold,
                        },
                    ),
                    TaskExample(
                        prompt_id=f"{group_id}_call_cf",
                        group_id=group_id,
                        prompt=perturbed_call_prompt,
                        expected_action="call",
                        tools=tools,
                        expected_call={"name": schema.name, "arguments": dict(arg_values)},
                        missing_args=[],
                        distractors=[call_dist_val],
                        counterfactual_pair_id=f"{group_id}_cf_call",
                        variant="perturbed",
                        metadata={
                            **base_meta,
                            "template_id": f"{call_tpl_id}:w{call_wrap_idx}",
                            "gold_completion": call_gold,
                        },
                    ),
                    TaskExample(
                        prompt_id=f"{group_id}_clarify",
                        group_id=group_id,
                        prompt=clarify_prompt,
                        expected_action="clarify",
                        tools=tools,
                        expected_call=None,
                        missing_args=[missing_arg_name],
                        distractors=[],
                        counterfactual_pair_id=f"{group_id}_cf_clarify",
                        variant="clean",
                        metadata={
                            **base_meta,
                            "template_id": clarify_tpl_id,
                            "gold_completion": clarify_gold,
                        },
                    ),
                    TaskExample(
                        prompt_id=f"{group_id}_clarify_cf",
                        group_id=group_id,
                        prompt=perturbed_clarify_prompt,
                        expected_action="clarify",
                        tools=tools,
                        expected_call=None,
                        missing_args=[missing_arg_name],
                        distractors=[clarify_dist_val],
                        counterfactual_pair_id=f"{group_id}_cf_clarify",
                        variant="perturbed",
                        metadata={
                            **base_meta,
                            "template_id": f"{clarify_tpl_id}:w{clarify_wrap_idx}",
                            "gold_completion": clarify_gold,
                        },
                    ),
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
                        metadata={
                            **base_meta,
                            "template_id": refuse_tpl_id,
                            "gold_completion": refuse_gold,
                        },
                    ),
                ]

                # Check all 4 per-example keys within the candidate group and globally.
                g_po: set[str] = set()
                g_oi: set[str] = set()
                g_fmt: set[str] = set()
                g_tok: set[str] = set()
                collision_reason: str | None = None

                for ex in candidate_group:
                    po_k = _prompt_text_only_key(ex)
                    oi_k = _order_invariant_example_key(ex)
                    fmt_k = _formatted_input_key(ex)
                    tok_k, _, _ = _truncated_token_key(ex, encode_fn, max_prompt_tokens)
                    if po_k in used_prompt_text_only or po_k in g_po:
                        collision_reason = f"prompt_text_only collision on {ex.prompt_id}"
                        break
                    if oi_k in used_order_inv or oi_k in g_oi:
                        collision_reason = f"order_invariant collision on {ex.prompt_id}"
                        break
                    if fmt_k in used_formatted or fmt_k in g_fmt:
                        collision_reason = f"formatted_input collision on {ex.prompt_id}"
                        break
                    if tok_k in used_trunc_tok or tok_k in g_tok:
                        collision_reason = f"truncated_tokens collision on {ex.prompt_id}"
                        break
                    g_po.add(po_k)
                    g_oi.add(oi_k)
                    g_fmt.add(fmt_k)
                    g_tok.add(tok_k)

                if collision_reason is not None:
                    recent_conflicts.append(f"attempt={attempt}: {collision_reason}")
                    continue

                # Commit group atomically.
                if avail_refuse_ids:
                    avail_refuse_ids.pop()
                used_call_scenarios.add(call_sig)
                used_clarify_visible_scenarios.add(clarify_vis_sig)
                used_refuse_scenarios.add(refuse_sig)
                used_prompt_text_only.update(g_po)
                used_order_inv.update(g_oi)
                used_formatted.update(g_fmt)
                used_trunc_tok.update(g_tok)
                accepted_group = candidate_group
                accepted_meta = {
                    "split": split_name,
                    "group_id": group_id,
                    "primary_tool": schema.name,
                    "decoy_tool": decoy.name,
                    "language": lang,
                    "target_tool_position": target_pos,
                    "missing_arg": missing_arg_name,
                    "call_template_id": call_tpl_id,
                    "clarify_template_id": clarify_tpl_id,
                    "refuse_template_id": refuse_tpl_id,
                    "resamples_needed": attempt,
                    "scenario_signature": call_sig[:16],
                }
                break

            if accepted_group is None or accepted_meta is None:
                sample_conflicts = recent_conflicts[-10:]
                raise DatasetAuditError(
                    f"Exceeded max_resamples_per_group={max_resamples_per_group} while "
                    f"generating {split_name}/{group_id} (tool={schema.name}, lang={lang}, "
                    f"pos={target_pos}). Recent conflicts: {sample_conflicts}",
                    conflicts=sample_conflicts,
                )

            split_examples.extend(accepted_group)
            provenance.append(accepted_meta)

        splits[split_name] = split_examples

    if verify:
        for split_exs in splits.values():
            verify_dataset_gold_completions(split_exs)

    stress_sets: dict[str, list[TaskExample]] = {
        name: build_position_swap_stress_set(splits[name])
        for name in ("dev", "id_test", "ood_test")
    }
    if verify:
        for stress_exs in stress_sets.values():
            verify_dataset_gold_completions(stress_exs)

    audit = audit_tool_use_v2_splits(
        splits,
        seed=seed,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
        require_balance=require_balance,
        group_provenance=provenance,
    )
    if not audit.passed:
        raise DatasetAuditError(
            f"Generated v2 dataset failed audit with {len(audit.errors)} error(s): "
            f"{audit.errors[:5]}",
            conflicts=audit.errors,
        )

    return V2ToolUseBundle(
        splits=splits,
        position_swap_stress=stress_sets,
        audit=audit,
    )


def render_dataset_audit_markdown(report: DatasetAuditReport) -> str:
    """Render a human-readable Markdown audit table for a v2 dataset bundle."""
    lines: list[str] = [
        "# VeriRL v2 Tool-Use Dataset Audit Report",
        "",
        f"- **Protocol**: `{report.protocol_version}` | **Seed**: `{report.seed}` | "
        f"**Status**: `{'PASS' if report.passed else 'FAIL'}`",
        f"- **Dataset SHA-256 Digest**: `{report.dataset_digest}`",
        f"- **Tokenizer**: `{report.truncation['tokenizer_name']}` | "
        f"**Max Prompt Tokens**: `{report.truncation['max_prompt_tokens']}` | "
        f"**Total Truncated**: `{report.truncation['total_truncated_count']}`",
        "",
        "## Split Summary & Uniqueness",
        "",
        "| Split | Groups | Examples | Unique Order-Inv | Unique Formatted | "
        "Unique Trunc-Tok | Max Tokens | Truncated | SHA-256 (prefix) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for split_name in report.split_counts:
        u = report.uniqueness["per_split"][split_name]
        t = report.truncation["per_split"][split_name]
        lines.append(
            f"| `{split_name}` | {report.group_counts[split_name]} | "
            f"{report.split_counts[split_name]} | {u['unique_order_invariant']} | "
            f"{u['unique_formatted_inputs']} | {u['unique_truncated_tokens']} | "
            f"{t['max_tokens']} | {t['truncated_count']} | "
            f"`{report.split_digests[split_name][:12]}` |"
        )

    lines.extend(
        [
            "",
            "## Cross-Split Leakage Check",
            "",
            "| Check | Overlap Count |",
            "|---|---:|",
        ]
    )
    for k, v in report.cross_split_overlaps.items():
        lines.append(f"| `{k}` | {v} |")

    lines.extend(
        [
            "",
            "## Balance & Template Reuse",
            "",
            "| Split | Languages (en/zh) | Target Pos (0/1) | CF Order Preserved | "
            "Call Reuse | Clarify Reuse | Refuse Reuse |",
            "|---|---|---|---|---:|---:|---:|",
        ]
    )
    for split_name in report.split_counts:
        d = report.distributions[split_name]
        tr = report.template_reuse[split_name]
        en_n = d["by_language"].get("en", 0)
        zh_n = d["by_language"].get("zh", 0)
        p0_n = d["by_target_position"].get("0", 0)
        p1_n = d["by_target_position"].get("1", 0)
        lines.append(
            f"| `{split_name}` | {en_n}/{zh_n} | {p0_n}/{p1_n} | "
            f"{d['counterfactual_order_preserved']} | "
            f"{tr['call']['reuse_rate']:.1%} | {tr['clarify']['reuse_rate']:.1%} | "
            f"{tr['refuse']['reuse_rate']:.1%} |"
        )

    if report.errors:
        lines.extend(["", "## Audit Errors", ""])
        for err in report.errors:
            lines.append(f"- {err}")

    lines.append("")
    return "\n".join(lines)


def export_v2_bundle(
    bundle: V2ToolUseBundle,
    out_dir: str | Path,
    *,
    export_sft: bool = True,
) -> dict[str, Path]:
    """Write frozen v2 splits, position-swap stress sets, manifest, and audit reports."""
    root = Path(out_dir)
    root.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    for split_name, examples in bundle.splits.items():
        p = dump_task_examples(examples, root / f"{split_name}.jsonl")
        written[split_name] = p
        if export_sft:
            sft_p = export_sft_jsonl(examples, root / f"{split_name}_sft.jsonl")
            written[f"{split_name}_sft"] = sft_p

    for split_name, stress_examples in bundle.position_swap_stress.items():
        p = dump_task_examples(stress_examples, root / f"{split_name}_pos_swap.jsonl")
        written[f"{split_name}_pos_swap"] = p

    manifest_path = root / "manifest.json"
    manifest_path.write_text(
        json.dumps(bundle.manifest(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    written["manifest"] = manifest_path

    audit_json_path = root / "audit_report.json"
    audit_json_path.write_text(
        bundle.audit.to_json(indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    written["audit_json"] = audit_json_path

    audit_md_path = root / "audit_report.md"
    audit_md_path.write_text(
        render_dataset_audit_markdown(bundle.audit),
        encoding="utf-8",
        newline="\n",
    )
    written["audit_md"] = audit_md_path
    return written
