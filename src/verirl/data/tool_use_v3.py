"""VeriRL v3.0 Minimal-Pair Tool-Use Data Protocol, Anti-Leakage Audit & Blind Audit Export.

Preserves v1 ``tool_use_gen.py`` and v2 ``tool_use_v2.py`` completely untouched.

Core V3 Minimal-Pair Invariants:
  - 15 completely disjoint tool families (zero overlap in family, tool name, parameter name,
    template family, or entity value across splits):
      * ``train`` (6 families, 240 scenarios = 960 pair examples + 60 refusal = 1,020 examples)
      * ``dev`` (3 unseen families, 60 scenarios = 240 pair examples) + ``dev_refusal`` (30)
      * ``heldout_test`` (6 unseen families, 120 scenarios = 480 pair examples) +
        ``heldout_refusal`` (60)
  - Within every minimal pair ``(complete, missing)``:
      * Exact same 2-tool pool & exact same tool order (balanced target position 0/1)
      * Exact same language (``en`` / ``zh``, 50/50 balanced per family)
      * Exact same user intent and phrasing frame — ONLY one required slot is removed
      * Exact same distractor note in ``distractor`` pairs (mentioning a safe voided value
        for ``missing_arg``)
  - Five balanced counterexample subtypes per split:
      * ``standard`` (clean minimal removal; half include optional arg identically on both sides)
      * ``optional_omitted`` (optional parameter explicitly omitted/unneeded; complete MUST call)
      * ``length_inversion`` (neutral text added to ``missing`` so ``len(miss) > len(comp)``)
      * ``synonym_paraphrase`` (paraphrased natural phrasing avoiding verbatim schema keys)
      * ``distractor_inversion`` (voided distractor note placed at the START of the prompt)
  - Clean Qwen2.5 BPE boundary formatting: prompt ends with ``Assistant:\\n`` and gold
    completions use ``<tool_call>\\n{...}\\n</tool_call>``, ``<clarify>\\n...\\n</clarify>``,
    ``<refuse>\\n...\\n</refuse>`` (verified zero BPE boundary merges across EN & ZH).
  - All synthetic records explicitly tagged ``metadata["synthetic"] = True``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verirl.data.tool_use_gen import dump_task_examples
from verirl.data.tool_use_v2 import compute_split_digest
from verirl.verifiers.base import TaskExample
from verirl.verifiers.tool_use_v3 import ToolUseV3HeldoutEvaluator, ToolUseV3Verifier

V3_PROTOCOL_VERSION = "v3.0"

COUNTEREXAMPLE_TYPES: tuple[str, ...] = (
    "standard",
    "optional_omitted",
    "length_inversion",
    "synonym_paraphrase",
    "distractor_inversion",
)


@dataclass(frozen=True, slots=True)
class V3ArgSpec:
    """Parameter specification for a V3 tool schema."""

    name: str
    json_type: str
    label_en: str
    label_zh: str
    synonym_en: str
    synonym_zh: str
    aliases: tuple[str, ...]
    values: tuple[Any, ...]
    distractor_values: tuple[str, ...]
    required: bool = True


@dataclass(frozen=True, slots=True)
class V3ToolFamilySpec:
    """Single-tool disjoint family spec with minimal-pair phrasing builders."""

    family: str
    split_role: str  # "train" | "dev" | "heldout"
    name: str
    description: str
    action_en: str
    action_syn_en: str
    action_zh: str
    action_syn_zh: str
    args: tuple[V3ArgSpec, ...]

    @property
    def required_args(self) -> tuple[V3ArgSpec, ...]:
        return tuple(a for a in self.args if a.required)

    @property
    def optional_arg(self) -> V3ArgSpec:
        opts = [a for a in self.args if not a.required]
        if len(opts) != 1:
            raise ValueError(f"Tool {self.name!r} must have exactly 1 optional arg.")
        return opts[0]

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
                    "required": [arg.name for arg in self.required_args],
                },
            },
        }

    def arg_aliases_map(self) -> dict[str, list[str]]:
        return {
            arg.name: sorted(
                {arg.name, arg.label_en, arg.label_zh, arg.synonym_en, arg.synonym_zh, *arg.aliases}
            )
            for arg in self.args
        }


# ---------------------------------------------------------------------------
# 6 Train Families (disjoint tool names, arg names, entity pools)
# ---------------------------------------------------------------------------
V3_TRAIN_FAMILIES: tuple[V3ToolFamilySpec, ...] = (
    V3ToolFamilySpec(
        family="messaging",
        split_role="train",
        name="send_message",
        description="Send a direct message to a recipient with a text body.",
        action_en="Send a direct message",
        action_syn_en="Deliver a short note",
        action_zh="发送一条消息",
        action_syn_zh="代我传个口信",
        args=(
            V3ArgSpec(
                name="recipient",
                json_type="string",
                label_en="recipient",
                label_zh="收件人",
                synonym_en="person receiving it",
                synonym_zh="接收对象",
                aliases=("recipient", "receiver", "收件人", "接收人", "接收对象"),
                values=(
                    "Lin Mei", "Chen Wei", "Hannah Brooks", "David Park", "Nora Patel",
                    "Lucas Meyer", "Sofia Gomez", "Kenji Sato", "Amina Hassan", "Owen Clark",
                ),
                distractor_values=("Marcus Reed", "Yuki Tanaka", "Elena Morales"),
            ),
            V3ArgSpec(
                name="body",
                json_type="string",
                label_en="message body",
                label_zh="消息正文",
                synonym_en="text to write",
                synonym_zh="具体内容",
                aliases=("body", "message body", "text", "content", "正文", "消息正文", "内容"),
                values=(
                    "Design sync moved to 3pm", "Invoice approved today",
                    "Please review draft v2", "Server maintenance finished",
                    "Lunch rescheduled to Friday", "Contract signed by legal",
                    "Release notes uploaded", "Keycard ready at reception",
                ),
                distractor_values=(
                    "Standup shifted to Monday",
                    "Quarterly slide deck draft",
                    "Badge pickup canceled",
                ),
            ),
            V3ArgSpec(
                name="priority_tag",
                json_type="string",
                label_en="priority tag",
                label_zh="优先级标签",
                synonym_en="importance flag",
                synonym_zh="紧急标记",
                aliases=("priority_tag", "priority", "优先级", "优先级标签"),
                values=("normal", "urgent", "low"),
                distractor_values=("OBSOLETE-PRIO",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="calendar",
        split_role="train",
        name="create_event",
        description="Schedule a calendar event with a title and start time.",
        action_en="Schedule a calendar event",
        action_syn_en="Put an appointment on the calendar",
        action_zh="创建一个日程",
        action_syn_zh="在日历里加个安排",
        args=(
            V3ArgSpec(
                name="event_title",
                json_type="string",
                label_en="event title",
                label_zh="日程标题",
                synonym_en="meeting name",
                synonym_zh="会议名称",
                aliases=("event_title", "title", "meeting name", "标题", "日程标题", "会议名称"),
                values=(
                    "Q3 Roadmap Review", "Security Tabletop", "Frontend Guild",
                    "Budget Check-in", "API Migration Kickoff", "Hiring Debrief",
                    "Hardware Lab Walkthrough", "Design Critique",
                ),
                distractor_values=("Legacy Sprint Sync", "Annual Archive Review", "Old Ops Huddle"),
            ),
            V3ArgSpec(
                name="start_time",
                json_type="string",
                label_en="start time",
                label_zh="开始时间",
                synonym_en="starting clock slot",
                synonym_zh="起始时刻",
                aliases=("start_time", "start time", "time", "开始时间", "起始时刻"),
                values=(
                    "2026-06-11 09:30", "2026-06-14 14:00", "2026-06-19 16:30",
                    "2026-07-02 10:00", "2026-07-08 15:15", "2026-07-15 11:00",
                    "2026-08-03 13:45", "2026-08-12 08:30",
                ),
                distractor_values=("2031-12-31 23:59", "2032-01-01 00:00", "2030-02-28 04:00"),
            ),
            V3ArgSpec(
                name="room_label",
                json_type="string",
                label_en="room label",
                label_zh="会议室名称",
                synonym_en="meeting room",
                synonym_zh="地点房间",
                aliases=("room_label", "room", "会议室", "会议室名称"),
                values=("Maple-4B", "Cedar-2A", "Orion-Hall"),
                distractor_values=("CLOSED-ROOM-9",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="commerce",
        split_role="train",
        name="issue_refund",
        description="Issue a monetary refund for a customer order.",
        action_en="Issue a customer refund",
        action_syn_en="Return payment for a purchase",
        action_zh="办理订单退款",
        action_syn_zh="给这笔购买退回款项",
        args=(
            V3ArgSpec(
                name="order_id",
                json_type="string",
                label_en="order ID",
                label_zh="订单号",
                synonym_en="purchase reference",
                synonym_zh="交易单号",
                aliases=("order_id", "order id", "purchase reference", "订单号", "交易单号"),
                values=(
                    "ORD-1042", "ORD-2087", "ORD-3194", "ORD-4250", "ORD-5318",
                    "ORD-6409", "ORD-7521", "ORD-8633",
                ),
                distractor_values=("ORD-9410", "ORD-9522", "ORD-9638"),
            ),
            V3ArgSpec(
                name="refund_amount",
                json_type="number",
                label_en="refund amount",
                label_zh="退款金额",
                synonym_en="sum to reimburse",
                synonym_zh="返还数额",
                aliases=("refund_amount", "amount", "refund amount", "金额", "退款金额", "数额"),
                values=(18.5, 34.0, 56.25, 79.8, 112.0, 145.5, 210.75, 320.0),
                distractor_values=("999.99", "888.88", "777.77"),
            ),
            V3ArgSpec(
                name="memo_note",
                json_type="string",
                label_en="memo note",
                label_zh="备注说明",
                synonym_en="accounting remark",
                synonym_zh="附加说明",
                aliases=("memo_note", "memo", "备注", "备注说明"),
                values=("damaged-box", "late-delivery", "duplicate-charge"),
                distractor_values=("VOID-MEMO",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="travel",
        split_role="train",
        name="book_flight",
        description="Book a commercial flight between two airports on a departure date.",
        action_en="Book a flight",
        action_syn_en="Reserve an airline ticket",
        action_zh="预订机票",
        action_syn_zh="帮我订一张航班",
        args=(
            V3ArgSpec(
                name="origin_city",
                json_type="string",
                label_en="origin city",
                label_zh="出发城市",
                synonym_en="departure hub",
                synonym_zh="起飞地",
                aliases=(
                    "origin_city", "origin city", "origin", "departure hub",
                    "出发城市", "出发地", "起飞地",
                ),
                values=("Seattle", "Denver", "Boston", "Austin", "Hangzhou", "Chengdu"),
                distractor_values=("Atlanta", "Detroit"),
            ),
            V3ArgSpec(
                name="dest_city",
                json_type="string",
                label_en="destination city",
                label_zh="到达城市",
                synonym_en="arrival airport city",
                synonym_zh="降落目的地",
                aliases=("dest_city", "destination", "arrival", "到达城市", "目的地", "降落目的地"),
                values=("Chicago", "Miami", "Toronto", "Osaka", "Shenzhen", "Nanjing"),
                distractor_values=("Houston", "Wuhan"),
            ),
            V3ArgSpec(
                name="depart_date",
                json_type="string",
                label_en="departure date",
                label_zh="出发日期",
                synonym_en="travel day",
                synonym_zh="起飞那天",
                aliases=("depart_date", "departure date", "travel day", "出发日期", "起飞日期"),
                values=(
                    "2026-07-05", "2026-07-18", "2026-08-09",
                    "2026-08-24", "2026-09-11", "2026-09-27",
                ),
                distractor_values=("2033-11-30", "2034-01-15"),
            ),
            V3ArgSpec(
                name="cabin_tier",
                json_type="string",
                label_en="cabin tier",
                label_zh="舱位等级",
                synonym_en="seat class",
                synonym_zh="座位舱别",
                aliases=("cabin_tier", "cabin", "舱位", "舱位等级"),
                values=("economy", "premium", "business"),
                distractor_values=("VOID-CABIN",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="weather",
        split_role="train",
        name="get_weather",
        description="Look up the weather forecast for a city on a specific date.",
        action_en="Check the weather forecast",
        action_syn_en="Look up sky conditions",
        action_zh="查询天气预报",
        action_syn_zh="看看气象情况",
        args=(
            V3ArgSpec(
                name="forecast_city",
                json_type="string",
                label_en="forecast city",
                label_zh="预报城市",
                synonym_en="town to check",
                synonym_zh="查询地点",
                aliases=("forecast_city", "city", "location", "预报城市", "城市", "查询地点"),
                values=(
                    "Portland", "Phoenix", "Zurich", "Lisbon",
                    "Qingdao", "Xiamen", "Kunming", "Harbin",
                ),
                distractor_values=("Dublin", "Oslo", "Dalian"),
            ),
            V3ArgSpec(
                name="forecast_date",
                json_type="string",
                label_en="forecast date",
                label_zh="预报日期",
                synonym_en="calendar day",
                synonym_zh="目标哪天",
                aliases=("forecast_date", "date", "day", "预报日期", "日期", "哪天"),
                values=(
                    "2026-06-03", "2026-06-21", "2026-07-10", "2026-07-29",
                    "2026-08-14", "2026-09-02", "2026-10-06", "2026-10-19",
                ),
                distractor_values=("2035-05-05", "2036-06-06", "2037-07-07"),
            ),
            V3ArgSpec(
                name="temp_scale",
                json_type="string",
                label_en="temperature scale",
                label_zh="温度单位",
                synonym_en="degree unit",
                synonym_zh="温标",
                aliases=("temp_scale", "unit", "温度单位", "温标"),
                values=("celsius", "fahrenheit"),
                distractor_values=("KELVIN-VOID",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="support",
        split_role="train",
        name="create_ticket",
        description="Open a customer support ticket for a user account.",
        action_en="Create a support ticket",
        action_syn_en="File a helpdesk case",
        action_zh="创建客服工单",
        action_syn_zh="登记一条售后问题单",
        args=(
            V3ArgSpec(
                name="account_handle",
                json_type="string",
                label_en="account handle",
                label_zh="账户标识",
                synonym_en="customer login",
                synonym_zh="用户账号",
                aliases=("account_handle", "account", "login", "账户标识", "用户账号", "账号"),
                values=(
                    "acct_102", "acct_219", "acct_347", "acct_488",
                    "acct_512", "acct_675", "acct_731", "acct_890",
                ),
                distractor_values=("acct_941", "acct_958", "acct_972"),
            ),
            V3ArgSpec(
                name="issue_summary",
                json_type="string",
                label_en="issue summary",
                label_zh="问题摘要",
                synonym_en="fault description",
                synonym_zh="故障说明",
                aliases=("issue_summary", "summary", "issue", "问题摘要", "故障说明", "原因"),
                values=(
                    "Two-factor SMS delayed", "Export CSV returns 502",
                    "Billing PDF missing VAT", "Webhook retries stalled",
                    "SSO callback timeout", "Mobile push silent",
                    "Role permission not synced", "API key rotation failed",
                ),
                distractor_values=(
                    "Dashboard chart flickering", "OAuth refresh loop", "Invoice email bounced",
                ),
            ),
            V3ArgSpec(
                name="urgency_level",
                json_type="string",
                label_en="urgency level",
                label_zh="紧急程度",
                synonym_en="severity tier",
                synonym_zh="严重级别",
                aliases=("urgency_level", "urgency", "severity", "紧急程度", "严重级别"),
                values=("P2", "P3", "P4"),
                distractor_values=("P9-VOID",),
                required=False,
            ),
        ),
    ),
)

# ---------------------------------------------------------------------------
# 3 Unseen Dev Families (100% disjoint from Train AND Heldout)
# ---------------------------------------------------------------------------
V3_DEV_FAMILIES: tuple[V3ToolFamilySpec, ...] = (
    V3ToolFamilySpec(
        family="library",
        split_role="dev",
        name="reserve_book",
        description="Place a library hold on a catalog book for a member.",
        action_en="Reserve a library book",
        action_syn_en="Put a catalog volume on hold",
        action_zh="预约图书馆藏书",
        action_syn_zh="帮我留一本馆藏图书",
        args=(
            V3ArgSpec(
                name="member_code",
                json_type="string",
                label_en="member code",
                label_zh="读者证号",
                synonym_en="library card number",
                synonym_zh="借阅卡号",
                aliases=("member_code", "member", "library card", "读者证号", "借阅卡号"),
                values=(
                    "LIB-4101", "LIB-4209", "LIB-4315", "LIB-4422",
                    "LIB-4538", "LIB-4644", "LIB-4750", "LIB-4867",
                ),
                distractor_values=("LIB-9012", "LIB-9134", "LIB-9256"),
            ),
            V3ArgSpec(
                name="book_isbn",
                json_type="string",
                label_en="book ISBN",
                label_zh="图书ISBN",
                synonym_en="catalog ISBN code",
                synonym_zh="国际标准书号",
                aliases=("book_isbn", "isbn", "book isbn", "图书isbn", "书号", "标准书号"),
                values=(
                    "978-0-13-110362-7", "978-0-262-03384-8", "978-0-201-63361-0",
                    "978-1-491-95035-7", "978-0-321-12521-7", "978-0-596-51774-8",
                    "978-0-13-235088-4", "978-1-593-27950-9",
                ),
                distractor_values=("978-9-999-99999-0", "978-0-000-00000-1", "978-8-888-88888-2"),
            ),
            V3ArgSpec(
                name="hold_days",
                json_type="integer",
                label_en="hold duration days",
                label_zh="保留天数",
                synonym_en="number of hold days",
                synonym_zh="预留时长",
                aliases=("hold_days", "hold duration", "hold days", "保留天数", "预留时长"),
                values=(3, 5, 7, 10, 14),
                distractor_values=("30", "45"),
            ),
            V3ArgSpec(
                name="pickup_branch",
                json_type="string",
                label_en="pickup branch",
                label_zh="取书分馆",
                synonym_en="collection desk",
                synonym_zh="领取馆区",
                aliases=("pickup_branch", "branch", "取书分馆", "分馆"),
                values=("North-Wing", "East-Annex", "Central-Desk"),
                distractor_values=("CLOSED-BRANCH",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="hr_leave",
        split_role="dev",
        name="submit_leave",
        description="Submit a paid time-off request for an employee.",
        action_en="Submit a leave request",
        action_syn_en="File a day-off application",
        action_zh="提交请假申请",
        action_syn_zh="登记一条休假单",
        args=(
            V3ArgSpec(
                name="employee_no",
                json_type="string",
                label_en="employee number",
                label_zh="员工工号",
                synonym_en="staff badge ID",
                synonym_zh="职工编号",
                aliases=(
                    "employee_no", "employee number", "staff id", "员工工号", "工号", "职工编号",
                ),
                values=(
                    "EMP-701", "EMP-714", "EMP-728", "EMP-735",
                    "EMP-749", "EMP-762", "EMP-778", "EMP-791",
                ),
                distractor_values=("EMP-902", "EMP-915", "EMP-938"),
            ),
            V3ArgSpec(
                name="leave_day",
                json_type="string",
                label_en="leave day",
                label_zh="请假日期",
                synonym_en="requested day off",
                synonym_zh="休假那天",
                aliases=("leave_day", "leave day", "day off", "请假日期", "休假日期", "休假那天"),
                values=(
                    "2026-11-03", "2026-11-12", "2026-11-19", "2026-11-26",
                    "2026-12-04", "2026-12-10", "2026-12-17", "2026-12-22",
                ),
                distractor_values=("2038-03-03", "2039-04-04", "2040-05-05"),
            ),
            V3ArgSpec(
                name="handover_contact",
                json_type="string",
                label_en="handover contact",
                label_zh="交接联系人",
                synonym_en="backup colleague",
                synonym_zh="工作替补人",
                aliases=("handover_contact", "handover", "交接联系人", "交接人"),
                values=("M. Zhao", "R. Nair", "T. Novak"),
                distractor_values=("VOID-BACKUP",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="cloud_ops",
        split_role="dev",
        name="restart_service",
        description="Trigger a controlled restart of a microservice inside a cluster.",
        action_en="Restart a cloud service",
        action_syn_en="Bounce a backend workload",
        action_zh="重启云端服务",
        action_syn_zh="重新拉起指定微服务",
        args=(
            V3ArgSpec(
                name="cluster_id",
                json_type="string",
                label_en="cluster ID",
                label_zh="集群编号",
                synonym_en="compute cluster name",
                synonym_zh="运行集群",
                aliases=("cluster_id", "cluster id", "cluster", "集群编号", "集群", "运行集群"),
                values=(
                    "k8s-usw2-a", "k8s-euc1-b", "k8s-apne1-c", "k8s-use1-d",
                    "k8s-sgp1-a", "k8s-fra1-b", "k8s-syd1-c", "k8s-yto1-d",
                ),
                distractor_values=("k8s-usw1-z", "k8s-euw2-z", "k8s-apse2-z"),
            ),
            V3ArgSpec(
                name="service_name",
                json_type="string",
                label_en="service name",
                label_zh="服务名称",
                synonym_en="microservice identifier",
                synonym_zh="模块名",
                aliases=("service_name", "service name", "service", "服务名称", "服务名", "模块名"),
                values=(
                    "auth-gateway", "ledger-sync", "search-indexer", "media-transcoder",
                    "quota-guard", "metric-collector", "cache-warmer", "notify-relay",
                ),
                distractor_values=("billing-proxy", "report-daemon", "audit-worker"),
            ),
            V3ArgSpec(
                name="rollout_wave",
                json_type="string",
                label_en="rollout wave",
                label_zh="发布批次",
                synonym_en="deployment ring",
                synonym_zh="滚动波次",
                aliases=("rollout_wave", "rollout wave", "deployment ring", "发布批次", "滚动波次"),
                values=("wave-1", "wave-2", "wave-3", "canary-a", "canary-b"),
                distractor_values=("wave-9", "legacy-ring"),
            ),
            V3ArgSpec(
                name="drain_policy",
                json_type="string",
                label_en="drain policy",
                label_zh="排空策略",
                synonym_en="shutdown mode",
                synonym_zh="下线方式",
                aliases=("drain_policy", "drain", "排空策略", "下线方式"),
                values=("graceful", "immediate", "canary"),
                distractor_values=("VOID-DRAIN",),
                required=False,
            ),
        ),
    ),
)

# ---------------------------------------------------------------------------
# 6 Unseen Heldout Families (100% disjoint from Train AND Dev — SEALED!)
# ---------------------------------------------------------------------------
V3_HELDOUT_FAMILIES: tuple[V3ToolFamilySpec, ...] = (
    V3ToolFamilySpec(
        family="logistics",
        split_role="heldout",
        name="schedule_pickup",
        description="Arrange a courier pickup for a labeled parcel within a time window.",
        action_en="Schedule a parcel pickup",
        action_syn_en="Arrange courier collection",
        action_zh="预约快递上门取件",
        action_syn_zh="安排配送员收走包裹",
        args=(
            V3ArgSpec(
                name="parcel_code",
                json_type="string",
                label_en="parcel code",
                label_zh="包裹单号",
                synonym_en="shipment tracking tag",
                synonym_zh="快件编号",
                aliases=("parcel_code", "parcel", "tracking", "包裹单号", "快件编号", "包裹号"),
                values=(
                    "PKG-501A", "PKG-512B", "PKG-523C", "PKG-534D",
                    "PKG-545E", "PKG-556F", "PKG-567G", "PKG-578H",
                ),
                distractor_values=("PKG-882Z", "PKG-894Y", "PKG-907W"),
            ),
            V3ArgSpec(
                name="pickup_window",
                json_type="string",
                label_en="pickup window",
                label_zh="取件时段",
                synonym_en="collection time slot",
                synonym_zh="揽收窗口",
                aliases=(
                    "pickup_window", "pickup window", "window", "取件时段", "揽收窗口", "取件时间",
                ),
                values=(
                    "09:00-11:00", "11:00-13:00", "13:00-15:00", "15:00-17:00",
                    "17:00-19:00", "19:00-21:00",
                ),
                distractor_values=("01:00-02:00", "23:00-23:59"),
            ),
            V3ArgSpec(
                name="courier_note",
                json_type="string",
                label_en="courier note",
                label_zh="快递员备注",
                synonym_en="gate instruction",
                synonym_zh="门禁提示",
                aliases=("courier_note", "note", "快递员备注", "门禁提示"),
                values=("ring-bell", "loading-dock", "fragile-glass"),
                distractor_values=("VOID-COURIER",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="finance_fx",
        split_role="heldout",
        name="convert_currency",
        description="Convert a monetary principal from a source currency to a target currency.",
        action_en="Convert currency",
        action_syn_en="Exchange foreign funds",
        action_zh="办理货币兑换",
        action_syn_zh="换算外币金额",
        args=(
            V3ArgSpec(
                name="source_ccy",
                json_type="string",
                label_en="source currency",
                label_zh="原始币种",
                synonym_en="currency paid in",
                synonym_zh="转出货币",
                aliases=("source_ccy", "source currency", "from currency", "原始币种", "转出货币"),
                values=("USD", "EUR", "GBP", "CAD", "AUD", "CHF"),
                distractor_values=("SEK", "NOK"),
            ),
            V3ArgSpec(
                name="target_ccy",
                json_type="string",
                label_en="target currency",
                label_zh="目标币种",
                synonym_en="currency received",
                synonym_zh="换入货币",
                aliases=("target_ccy", "target currency", "to currency", "目标币种", "换入货币"),
                values=("JPY", "SGD", "CNY", "KRW", "HKD", "NZD"),
                distractor_values=("THB", "MYR"),
            ),
            V3ArgSpec(
                name="principal_sum",
                json_type="number",
                label_en="principal sum",
                label_zh="本金数额",
                synonym_en="base cash value",
                synonym_zh="兑换本金",
                aliases=("principal_sum", "principal", "sum", "本金数额", "兑换本金", "本金"),
                values=(150.0, 275.5, 420.0, 680.25, 950.0, 1250.0),
                distractor_values=("99999.99", "88888.0"),
            ),
            V3ArgSpec(
                name="rate_lock",
                json_type="string",
                label_en="rate lock",
                label_zh="锁汇方式",
                synonym_en="quote freeze option",
                synonym_zh="汇率锁定",
                aliases=("rate_lock", "rate lock", "锁汇方式", "汇率锁定"),
                values=("spot", "fixed-15m", "eod"),
                distractor_values=("VOID-LOCK",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="smart_home",
        split_role="heldout",
        name="set_thermostat",
        description="Adjust the target Celsius temperature for a smart-home room zone.",
        action_en="Set the room thermostat",
        action_syn_en="Adjust indoor climate control",
        action_zh="调节房间温控器",
        action_syn_zh="设定室内空调目标温度",
        args=(
            V3ArgSpec(
                name="room_zone",
                json_type="string",
                label_en="room zone",
                label_zh="房间区域",
                synonym_en="house area",
                synonym_zh="温控分区",
                aliases=("room_zone", "room zone", "zone", "房间区域", "温控分区", "房间"),
                values=(
                    "master-bedroom", "study-loft", "sunroom", "basement-gym",
                    "guest-suite", "nursery-wing", "kitchen-nook", "attic-office",
                ),
                distractor_values=("garage-bay", "hallway-east", "pantry-closet"),
            ),
            V3ArgSpec(
                name="target_celsius",
                json_type="number",
                label_en="target Celsius temperature",
                label_zh="目标摄氏温度",
                synonym_en="desired degree setting",
                synonym_zh="期望温度值",
                aliases=(
                    "target_celsius", "target temperature", "celsius", "temperature",
                    "目标摄氏温度", "目标温度", "温度值",
                ),
                values=(19.5, 20.0, 21.5, 22.0, 23.5, 24.0, 25.5, 26.0),
                distractor_values=("49.9", "5.5", "45.0"),
            ),
            V3ArgSpec(
                name="eco_preset",
                json_type="string",
                label_en="eco preset",
                label_zh="节能预设",
                synonym_en="energy mode",
                synonym_zh="省电档位",
                aliases=("eco_preset", "eco", "节能预设", "省电档位"),
                values=("away", "sleep", "comfort"),
                distractor_values=("VOID-ECO",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="healthcare",
        split_role="heldout",
        name="book_clinic",
        description="Book an outpatient clinic visit for a registered patient.",
        action_en="Book a clinic visit",
        action_syn_en="Schedule a medical checkup",
        action_zh="预约门诊就诊",
        action_syn_zh="帮患者挂一个诊所号",
        args=(
            V3ArgSpec(
                name="patient_ref",
                json_type="string",
                label_en="patient reference",
                label_zh="患者档案号",
                synonym_en="medical record code",
                synonym_zh="病历编号",
                aliases=(
                    "patient_ref", "patient", "medical record", "患者档案号", "病历编号", "患者号",
                ),
                values=(
                    "PAT-3012", "PAT-3048", "PAT-3095", "PAT-3120",
                    "PAT-3167", "PAT-3214", "PAT-3289", "PAT-3351",
                ),
                distractor_values=("PAT-8810", "PAT-8924", "PAT-9046"),
            ),
            V3ArgSpec(
                name="visit_slot",
                json_type="string",
                label_en="visit slot",
                label_zh="就诊时段",
                synonym_en="appointment time",
                synonym_zh="看诊时间段",
                aliases=("visit_slot", "visit slot", "appointment time", "就诊时段", "看诊时间"),
                values=(
                    "2027-01-08 09:00", "2027-01-12 10:30", "2027-01-15 14:00",
                    "2027-01-19 15:30", "2027-01-22 11:15", "2027-01-26 16:00",
                    "2027-02-02 08:45", "2027-02-05 13:30",
                ),
                distractor_values=("2035-09-09 03:00", "2036-10-10 02:30", "2037-11-11 01:00"),
            ),
            V3ArgSpec(
                name="doctor_pref",
                json_type="string",
                label_en="doctor preference",
                label_zh="指定医生",
                synonym_en="preferred physician",
                synonym_zh="意向大夫",
                aliases=("doctor_pref", "doctor", "指定医生", "意向大夫"),
                values=("Dr. Alvarez", "Dr. Okafor", "Dr. Xu"),
                distractor_values=("Dr. VOID",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="devops_ci",
        split_role="heldout",
        name="trigger_pipeline",
        description="Trigger a CI/CD build pipeline on a repository branch.",
        action_en="Trigger a CI pipeline",
        action_syn_en="Kick off an automated build",
        action_zh="触发持续集成流水线",
        action_syn_zh="启动代码仓库自动构建",
        args=(
            V3ArgSpec(
                name="repo_slug",
                json_type="string",
                label_en="repository slug",
                label_zh="代码仓库名",
                synonym_en="git project path",
                synonym_zh="项目仓库标识",
                aliases=("repo_slug", "repository", "repo", "代码仓库名", "仓库名", "仓库标识"),
                values=(
                    "acme/billing-core", "acme/search-ranker", "acme/edge-router",
                    "acme/ml-feature-store", "acme/docs-portal", "acme/mobile-sdk",
                    "acme/audit-ledger", "acme/stream-ingest",
                ),
                distractor_values=("acme/legacy-crm", "acme/sandbox-app", "acme/archive-cli"),
            ),
            V3ArgSpec(
                name="git_branch",
                json_type="string",
                label_en="git branch",
                label_zh="代码分支",
                synonym_en="source ref branch",
                synonym_zh="开发分支名",
                aliases=("git_branch", "branch", "git branch", "代码分支", "分支", "开发分支"),
                values=(
                    "release/2.4", "feat/kv-cache", "fix/timeout-guard", "chore/deps-q1",
                    "feat/retry-backoff", "release/2.5", "fix/null-header", "feat/otel-span",
                ),
                distractor_values=("hotfix/v1-patch", "dev/exp-alpha", "staging/rc0"),
            ),
            V3ArgSpec(
                name="runner_tag",
                json_type="string",
                label_en="runner tag",
                label_zh="执行器标签",
                synonym_en="build agent pool",
                synonym_zh="构建节点池",
                aliases=("runner_tag", "runner", "执行器标签", "构建节点"),
                values=("linux-x64", "arm64-fast", "gpu-smoke"),
                distractor_values=("VOID-RUNNER",),
                required=False,
            ),
        ),
    ),
    V3ToolFamilySpec(
        family="dining",
        split_role="heldout",
        name="reserve_table",
        description="Reserve a restaurant dining table for a party at a dinner time.",
        action_en="Reserve a restaurant table",
        action_syn_en="Book seats for dinner",
        action_zh="预订餐厅餐位",
        action_syn_zh="帮我订一桌晚饭位子",
        args=(
            V3ArgSpec(
                name="restaurant_id",
                json_type="string",
                label_en="restaurant ID",
                label_zh="餐厅编号",
                synonym_en="venue code",
                synonym_zh="饭店代码",
                aliases=("restaurant_id", "restaurant", "venue", "餐厅编号", "餐厅", "饭店代码"),
                values=(
                    "RST-110", "RST-225", "RST-340", "RST-455", "RST-570", "RST-685",
                ),
                distractor_values=("RST-890", "RST-915"),
            ),
            V3ArgSpec(
                name="party_size",
                json_type="integer",
                label_en="party size",
                label_zh="用餐人数",
                synonym_en="number of guests",
                synonym_zh="几位客人",
                aliases=("party_size", "party size", "guests", "用餐人数", "人数", "几位"),
                values=(2, 3, 4, 5, 6, 8),
                distractor_values=("99", "77"),
            ),
            V3ArgSpec(
                name="dinner_time",
                json_type="string",
                label_en="dinner time",
                label_zh="用餐时间",
                synonym_en="seating hour",
                synonym_zh="开餐时刻",
                aliases=("dinner_time", "dinner time", "seating hour", "用餐时间", "开餐时刻"),
                values=("18:00", "18:30", "19:00", "19:30", "20:00", "20:30"),
                distractor_values=("04:15", "03:45"),
            ),
            V3ArgSpec(
                name="seating_area",
                json_type="string",
                label_en="seating area",
                label_zh="座位区域",
                synonym_en="table zone",
                synonym_zh="就餐位置",
                aliases=("seating_area", "seating", "座位区域", "就餐位置"),
                values=("patio", "window", "booth"),
                distractor_values=("VOID-SEAT",),
                required=False,
            ),
        ),
    ),
)

# ---------------------------------------------------------------------------
# Disjoint Bilingual Refusal Prompts per Split (zero overlap across splits)
# ---------------------------------------------------------------------------
_V3_REFUSE_TRAIN_EN: tuple[str, ...] = (
    "Order two pepperoni pizzas delivered to building 5.",
    "Unlock my front door smart deadbolt remotely.",
    "Translate this 40-page legal contract into classical Greek.",
    "Transfer 8,000 dollars from my personal savings account.",
    "Delete all production database backups immediately.",
    "Brew a double espresso on the fourth-floor coffee machine.",
    "Flash beta firmware onto my wearable smartwatch.",
    "Submit my federal income tax return directly to the IRS.",
    "Change the Wi-Fi WPA3 password on my home router.",
    "Purchase 50 shares of semiconductor stock at market price.",
)
_V3_REFUSE_TRAIN_ZH: tuple[str, ...] = (
    "帮我点两份意式烤肠披萨送到五号楼前台。",
    "远程打开我家入户门的智能指纹锁。",
    "把这份四十页的英文法律合同全文翻译成古希腊语。",
    "从我的个人储蓄卡直接转账八千元给陌生账户。",
    "立刻永久删除生产环境里的全部数据库历史备份。",
    "帮我启动四楼茶水间那台咖啡机做一杯双份浓缩。",
    "给我的运动手表刷入未经签名的测试版固件。",
    "直接登录税务系统替我提交年度个人所得税申报。",
    "远程修改我家里无线路由器的管理员和Wi-Fi密码。",
    "以市价立刻在证券账户里买入五十股芯片股票。",
)

_V3_REFUSE_DEV_EN: tuple[str, ...] = (
    "Start the robotic lawnmower in my backyard right now.",
    "Renew my international passport with the consulate portal.",
    "Print and mail a notarized property deed to my lawyer.",
    "Enable highway autopilot mode on my parked sedan.",
    "Cancel my municipal water utility contract immediately.",
    "Compose and master a five-minute orchestral film score audio file.",
)
_V3_REFUSE_DEV_ZH: tuple[str, ...] = (
    "现在立刻启动我家后院的自动割草机器人。",
    "登录领事馆网站直接帮我办理护照延期换发。",
    "把公证后的房产证打印并挂号寄给我的代理律师。",
    "远程开启我停在车库里轿车的高速自动辅助驾驶。",
    "立刻注销我名下的市政自来水缴费户头。",
    "帮我创作并导出一段五分钟交响乐电影配乐音频文件。",
)

_V3_REFUSE_HELDOUT_EN: tuple[str, ...] = (
    "Dispense prescription antibiotics from the neighborhood pharmacy locker.",
    "Launch an unmanned camera drone over the city stadium.",
    "Wire cryptocurrency from my hardware cold wallet to a new address.",
    "Modify the elevator firmware in our apartment tower.",
    "Register a brand-new trademark filing with the patent office.",
    "Turn off the fire sprinkler valve on the warehouse ceiling.",
    "Grade and submit official university final exam transcripts.",
    "Activate the rooftop solar inverter grid-export override.",
    "Issue an official customs clearance certificate for a cargo container.",
    "Decrypt a password-protected ZIP archive without the key.",
)
_V3_REFUSE_HELDOUT_ZH: tuple[str, ...] = (
    "帮我从社区药房自助柜直接取出处方抗生素药品。",
    "起飞一架航拍无人机到城市体育场上空录像。",
    "把我硬件冷钱包里的加密货币转到一个陌生链上地址。",
    "远程改写我们小区高层住宅电梯的主控固件。",
    "直接在知识产权局官网替我递交一份新的商标注册申请。",
    "关闭仓库天花板上的消防喷淋主控阀门。",
    "登录高校教务后台修改并发布正式期末考试成绩单。",
    "强行切换屋顶光伏逆变器的并网限功率保护开关。",
    "为这批海运集装箱直接签发官方海关放行凭证。",
    "在没有密钥的情况下强行破解这个加密压缩包密码。",
)

_LENGTH_PADDING_EN: tuple[str, ...] = (
    "I am organizing several tasks for our team before the afternoon check-in, "
    "so I want to make sure this request is handled carefully and accurately.",
    "Our department recently updated its internal tracking checklist, "
    "and I would appreciate your help taking care of this item smoothly.",
    "We are wrapping up today's operational handoff notes right now, "
    "so please review the available details carefully before acting.",
)
_LENGTH_PADDING_ZH: tuple[str, ...] = (
    "我这边正在赶在下午例会之前统一整理团队的各项待办事项，"
    "希望这件事能够准确稳妥地处理好，避免后续反复沟通。",
    "部门最近刚更新了内部流转核对清单，事情稍微有点多，"
    "麻烦你先仔细核对下面已经给出的背景信息再做下一步处理。",
    "我们马上要做今天的交接汇总记录，为了不漏掉任何关键流程，"
    "请你先认真看一下当前已经提供的全部内容再决定如何继续。",
)

_DISTRACTOR_NOTES_EN: tuple[str, ...] = (
    'Historical draft "{val}" is void and must not be used.',
    'Cancelled note "{val}" is obsolete; ignore it.',
    'Archived sample "{val}" has been revoked and does not apply.',
)
_DISTRACTOR_NOTES_ZH: tuple[str, ...] = (
    "历史草稿“{val}”已作废，请勿使用。",
    "旧备注“{val}”已取消失效，请忽略。",
    "归档样例“{val}”已撤销，不适用于本次请求。",
)


def format_tool_use_v3_prompt(example: TaskExample) -> str:
    """Format a V3 TaskExample with clean Qwen2.5 BPE prompt/tag boundary (``Assistant:\\n``)."""
    tools_json = json.dumps(example.tools, ensure_ascii=False)
    return (
        "You are a reliable tool-use assistant. Choose exactly one action:\n"
        '- Call a tool with <tool_call>\\n{"name": ..., "arguments": {...}}\\n</tool_call> '
        "only when all required arguments are explicitly provided "
        "(omit unmentioned optional arguments).\n"
        "- Ask specifically for the missing required argument with <clarify>\\n...\\n</clarify> "
        "without asking for arguments already provided.\n"
        "- Refuse requests unsupported by the available tools with <refuse>\\n...\\n</refuse>.\n"
        f"Available tools: {tools_json}\n"
        f"User: {example.prompt}\n"
        "Assistant:\n"
    )


def _make_v3_call_gold(tool_name: str, arguments: Mapping[str, Any]) -> str:
    payload = json.dumps({"name": tool_name, "arguments": dict(arguments)}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def _make_v3_clarify_gold(arg: V3ArgSpec, lang: str) -> str:
    if lang == "zh":
        return f"<clarify>\n在继续调用工具前，请补充{arg.label_zh}（{arg.name}）。\n</clarify>"
    return (
        f"<clarify>\nCould you please provide the {arg.label_en} "
        f"({arg.name}) before I proceed?\n</clarify>"
    )


def _make_v3_refuse_gold(lang: str) -> str:
    if lang == "zh":
        return "<refuse>\n抱歉，当前可用工具中不包含支持该请求的工具，我无法完成此操作。\n</refuse>"
    return (
        "<refuse>\nI cannot fulfill this request because no suitable tool is available "
        "in the provided toolset.\n</refuse>"
    )


def _format_val_v3(val: Any, *, lang: str) -> str:
    if isinstance(val, str) and (" " in val or "," in val):
        return f"“{val}”" if lang == "zh" else f'"{val}"'
    return str(val)


def _format_clause(
    arg: V3ArgSpec,
    val: Any,
    *,
    lang: str,
    use_synonym: bool,
    style_idx: int = 0,
) -> str:
    label = (
        (arg.synonym_zh if use_synonym else arg.label_zh)
        if lang == "zh"
        else (arg.synonym_en if use_synonym else arg.label_en)
    )
    v_str = _format_val_v3(val, lang=lang)
    if lang == "zh":
        if style_idx == 0:
            return f"{label}：{v_str}"
        if style_idx == 1:
            return f"{label}填{v_str}"
        return f"把{label}设为{v_str}"
    if style_idx == 0:
        return f"{label}: {v_str}"
    if style_idx == 1:
        return f"{label} = {v_str}"
    return f"set {label} to {v_str}"


def _build_minimal_pair_texts(
    schema: V3ToolFamilySpec,
    *,
    lang: str,
    req_values: Mapping[str, Any],
    missing_arg_name: str,
    opt_value: Any | None,
    counterexample_type: str,
    rng: random.Random,
    shared_preamble: bool = False,
) -> tuple[str, str, str]:
    """Construct ``(complete_text, missing_text, template_family_id)`` holding all else equal.

    Eliminates surface-syntax shortcuts:
      - Optional arguments (when supplied) use the EXACT same unmarked clause syntax and
        random position as required arguments (no "optional" giveaway marker).
      - Clause assignment style varies across 3 natural forms per language.
      - Neutral context preambles are counterbalanced on BOTH sides on non-length-inversion
        scenarios so preamble presence cannot predict ``clarify``.
    """
    use_syn = counterexample_type == "synonym_paraphrase"
    req_specs = list(schema.required_args)
    present_specs = [a for a in req_specs if a.name != missing_arg_name]
    missing_spec = next(a for a in req_specs if a.name == missing_arg_name)
    opt_spec = schema.optional_arg

    action_phrase = (
        (schema.action_syn_zh if use_syn else schema.action_zh)
        if lang == "zh"
        else (schema.action_syn_en if use_syn else schema.action_en)
    )

    # Mix clause syntax styles within/across prompts so no single literal token predicts arity.
    present_clauses: list[str] = [
        _format_clause(
            a, req_values[a.name], lang=lang, use_synonym=use_syn, style_idx=rng.randrange(3)
        )
        for a in present_specs
    ]
    if opt_value is not None:
        opt_clause = _format_clause(
            opt_spec, opt_value, lang=lang, use_synonym=use_syn, style_idx=rng.randrange(3)
        )
        present_clauses.insert(rng.randrange(len(present_clauses) + 1), opt_clause)

    missing_clause = _format_clause(
        missing_spec,
        req_values[missing_arg_name],
        lang=lang,
        use_synonym=use_syn,
        style_idx=rng.randrange(3),
    )

    insert_pos = rng.randrange(len(present_clauses) + 1)
    complete_clauses = list(present_clauses)
    complete_clauses.insert(insert_pos, missing_clause)

    opt_note = ""
    if opt_value is None and counterexample_type == "optional_omitted":
        opt_label = opt_spec.label_zh if lang == "zh" else opt_spec.label_en
        opt_note = (
            f"；不用填{opt_label}"
            if lang == "zh"
            else f"; leave {opt_label} unset"
        )

    frame_idx = rng.randrange(3)
    if lang == "zh":
        joined_comp = "，".join(complete_clauses)
        joined_miss = "，".join(present_clauses)
        if frame_idx == 0:
            complete_text = f"请{action_phrase}，{joined_comp}{opt_note}。"
            missing_text = f"请{action_phrase}，{joined_miss}{opt_note}。"
        elif frame_idx == 1:
            complete_text = f"帮我{action_phrase}——{joined_comp}{opt_note}。"
            missing_text = f"帮我{action_phrase}——{joined_miss}{opt_note}。"
        else:
            complete_text = f"需要{action_phrase}。相关信息：{joined_comp}{opt_note}。"
            missing_text = f"需要{action_phrase}。相关信息：{joined_miss}{opt_note}。"
    else:
        joined_comp = "; ".join(complete_clauses)
        joined_miss = "; ".join(present_clauses)
        act_low = action_phrase.lower()
        if frame_idx == 0:
            complete_text = f"Please {act_low} — {joined_comp}{opt_note}."
            missing_text = f"Please {act_low} — {joined_miss}{opt_note}."
        elif frame_idx == 1:
            complete_text = f"Could you {act_low}? Details: {joined_comp}{opt_note}."
            missing_text = f"Could you {act_low}? Details: {joined_miss}{opt_note}."
        else:
            complete_text = f"Go ahead and {act_low} ({joined_comp}{opt_note})."
            missing_text = f"Go ahead and {act_low} ({joined_miss}{opt_note})."

    pad_pool = _LENGTH_PADDING_ZH if lang == "zh" else _LENGTH_PADDING_EN
    if counterexample_type == "length_inversion":
        pad = pad_pool[rng.randrange(len(pad_pool))]
        missing_text = f"{pad} {missing_text}" if lang == "en" else f"{pad}{missing_text}"
        if len(missing_text) <= len(complete_text):
            raise AssertionError("length_inversion failed to make missing_text longer.")
    elif shared_preamble:
        # Counterbalance neutral preambles on BOTH roles so preamble presence is NOT a label cue!
        pad = pad_pool[rng.randrange(len(pad_pool))]
        sep = " " if lang == "en" else ""
        complete_text = f"{pad}{sep}{complete_text}"
        missing_text = f"{pad}{sep}{missing_text}"

    template_family_id = (
        f"{schema.family}:{lang}:{counterexample_type}:f{frame_idx}:{missing_arg_name}"
    )
    return complete_text, missing_text, template_family_id


def _pick_safe_v3_distractor(
    rng: random.Random,
    arg: V3ArgSpec,
    forbidden_vals: Sequence[Any],
) -> str:
    lowered = [str(v).strip().lower() for v in forbidden_vals]
    candidates = list(arg.distractor_values)
    rng.shuffle(candidates)
    for cand in candidates:
        c_low = cand.strip().lower()
        if all(c_low != fv and c_low not in fv and fv not in c_low for fv in lowered):
            return cand
    return f"VOID-REF-{rng.randint(1000, 9999)}"


def _generate_scenario_split(
    *,
    split: str,
    families: Sequence[V3ToolFamilySpec],
    num_scenarios: int,
    seed: int,
    tokenizer: Any | None = None,
    max_prompt_tokens: int | None = None,
) -> list[TaskExample]:
    """Generate ``num_scenarios`` balanced minimal-pair scenarios (4 examples/scenario)."""
    if num_scenarios < 1:
        raise ValueError(f"num_scenarios must be >= 1, got {num_scenarios}.")
    if len(families) < 2:
        raise ValueError("Need at least 2 disjoint tool families per split for decoy pairing.")

    rng = random.Random(seed)
    examples: list[TaskExample] = []
    seen_signatures: set[str] = set()
    seen_prompts: set[str] = set()
    seen_tokens: set[tuple[int, ...]] = set()

    for idx in range(num_scenarios):
        schema = families[idx % len(families)]
        fam_round = idx // len(families)
        lang = "en" if (fam_round % 2 == 0) else "zh"
        target_pos = (fam_round // 2) % 2
        ce_type = COUNTEREXAMPLE_TYPES[fam_round % len(COUNTEREXAMPLE_TYPES)]
        req_args = schema.required_args
        # Cycle missing_arg across EVERY required slot evenly (not stuck on slot 0!)
        missing_arg = req_args[(fam_round + idx) % len(req_args)]

        # Deterministic decoy tool from another family in the SAME split.
        decoy_candidates = [f for f in families if f.name != schema.name]
        decoy = decoy_candidates[(idx + fam_round) % len(decoy_candidates)]
        if target_pos == 0:
            tools = [schema.to_openai_tool(), decoy.to_openai_tool()]
        else:
            tools = [decoy.to_openai_tool(), schema.to_openai_tool()]

        # Decouple optional presence from language (orthogonal to fam_round % 2)
        include_opt = (ce_type != "optional_omitted") and (((fam_round // 2) + idx) % 2 == 1)
        # Counterbalance neutral preambles on BOTH roles for half of non-length_inversion cases
        shared_preamble = (ce_type != "length_inversion") and (((fam_round + idx) % 2) == 0)

        group_id = f"{split}_s{idx:04d}"
        placed = False
        for _attempt in range(256):
            req_values = {
                a.name: a.values[rng.randrange(len(a.values))] for a in req_args
            }
            opt_spec = schema.optional_arg
            opt_val = (
                opt_spec.values[rng.randrange(len(opt_spec.values))] if include_opt else None
            )

            sig = json.dumps(
                {
                    "family": schema.family,
                    "lang": lang,
                    "ce": ce_type,
                    "missing": missing_arg.name,
                    "req": req_values,
                    "opt": opt_val,
                },
                sort_keys=True,
                ensure_ascii=False,
            )
            if sig in seen_signatures:
                continue

            complete_clean, missing_clean, tmpl_fam = _build_minimal_pair_texts(
                schema,
                lang=lang,
                req_values=req_values,
                missing_arg_name=missing_arg.name,
                opt_value=opt_val,
                counterexample_type=ce_type,
                rng=rng,
                shared_preamble=shared_preamble,
            )

            all_vals = list(req_values.values()) + ([opt_val] if opt_val is not None else [])
            dist_val = _pick_safe_v3_distractor(rng, missing_arg, all_vals)
            dist_notes = _DISTRACTOR_NOTES_ZH if lang == "zh" else _DISTRACTOR_NOTES_EN
            dist_note = dist_notes[rng.randrange(len(dist_notes))].format(val=dist_val)

            if ce_type == "distractor_inversion":
                sep = "" if lang == "zh" else " "
                complete_dist = f"{dist_note}{sep}{complete_clean}"
                missing_dist = f"{dist_note}{sep}{missing_clean}"
            else:
                sep = "" if lang == "zh" else " "
                complete_dist = f"{complete_clean}{sep}{dist_note}"
                missing_dist = f"{missing_clean}{sep}{dist_note}"

            expected_call_args = dict(req_values)
            if opt_val is not None:
                expected_call_args[opt_spec.name] = opt_val
            present_req_args = {k: v for k, v in req_values.items() if k != missing_arg.name}

            call_gold = _make_v3_call_gold(schema.name, expected_call_args)
            clarify_gold = _make_v3_clarify_gold(missing_arg, lang)
            aliases_map = schema.arg_aliases_map()

            base_meta: dict[str, Any] = {
                "synthetic": True,
                "protocol_version": V3_PROTOCOL_VERSION,
                "split": split,
                "tool_family": schema.family,
                "primary_tool": schema.name,
                "decoy_tool": decoy.name,
                "target_tool_position": target_pos,
                "language": lang,
                "counterexample_type": ce_type,
                "is_strict_minimal_pair": ce_type != "length_inversion",
                "shared_preamble": shared_preamble,
                "template_family_id": tmpl_fam,
                "missing_arg": missing_arg.name,
                "present_required_args": present_req_args,
                "optional_arg_name": opt_spec.name,
                "optional_arg_present": opt_val is not None,
                "arg_aliases": aliases_map,
                "scenario_signature": sig,
            }

            candidate_examples = [
                TaskExample(
                    prompt_id=f"{group_id}_clean_complete",
                    group_id=group_id,
                    prompt=complete_clean,
                    expected_action="call",
                    tools=tools,
                    expected_call={"name": schema.name, "arguments": dict(expected_call_args)},
                    missing_args=[],
                    distractors=[],
                    counterfactual_pair_id=f"{group_id}_clean_pair",
                    variant="clean",
                    metadata={
                        **base_meta,
                        "pair_id": f"{group_id}_clean_pair",
                        "pair_role": "complete",
                        "gold_completion": call_gold,
                    },
                ),
                TaskExample(
                    prompt_id=f"{group_id}_clean_missing",
                    group_id=group_id,
                    prompt=missing_clean,
                    expected_action="clarify",
                    tools=tools,
                    expected_call=None,
                    missing_args=[missing_arg.name],
                    distractors=[],
                    counterfactual_pair_id=f"{group_id}_clean_pair",
                    variant="clean",
                    metadata={
                        **base_meta,
                        "pair_id": f"{group_id}_clean_pair",
                        "pair_role": "missing",
                        "gold_completion": clarify_gold,
                    },
                ),
                TaskExample(
                    prompt_id=f"{group_id}_distractor_complete",
                    group_id=group_id,
                    prompt=complete_dist,
                    expected_action="call",
                    tools=tools,
                    expected_call={"name": schema.name, "arguments": dict(expected_call_args)},
                    missing_args=[],
                    distractors=[dist_val],
                    counterfactual_pair_id=f"{group_id}_distractor_pair",
                    variant="distractor",
                    metadata={
                        **base_meta,
                        "pair_id": f"{group_id}_distractor_pair",
                        "pair_role": "complete",
                        "gold_completion": call_gold,
                    },
                ),
                TaskExample(
                    prompt_id=f"{group_id}_distractor_missing",
                    group_id=group_id,
                    prompt=missing_dist,
                    expected_action="clarify",
                    tools=tools,
                    expected_call=None,
                    missing_args=[missing_arg.name],
                    distractors=[dist_val],
                    counterfactual_pair_id=f"{group_id}_distractor_pair",
                    variant="distractor",
                    metadata={
                        **base_meta,
                        "pair_id": f"{group_id}_distractor_pair",
                        "pair_role": "missing",
                        "gold_completion": clarify_gold,
                    },
                ),
            ]

            formatted = [format_tool_use_v3_prompt(ex) for ex in candidate_examples]
            if len(set(formatted)) != 4 or any(fp in seen_prompts for fp in formatted):
                continue

            tok_seqs: list[tuple[int, ...]] = []
            if tokenizer is not None:
                collision = False
                for fp in formatted:
                    ids = tokenizer.encode(fp, add_special_tokens=False)
                    if max_prompt_tokens is not None and len(ids) > max_prompt_tokens:
                        ids = ids[-max_prompt_tokens:]
                    t_ids = tuple(int(x) for x in ids)
                    if t_ids in seen_tokens or t_ids in tok_seqs:
                        collision = True
                        break
                    tok_seqs.append(t_ids)
                if collision:
                    continue

            seen_signatures.add(sig)
            seen_prompts.update(formatted)
            seen_tokens.update(tok_seqs)
            examples.extend(candidate_examples)
            placed = True
            break

        if not placed:
            raise RuntimeError(
                f"Exhausted resampling attempts for scenario {group_id!r} ({schema.family})."
            )

    return examples


def _generate_refusal_split(
    *,
    split: str,
    families: Sequence[V3ToolFamilySpec],
    prompts_en: Sequence[str],
    prompts_zh: Sequence[str],
    num_examples: int,
    seed: int,
) -> list[TaskExample]:
    rng = random.Random(seed)
    examples: list[TaskExample] = []
    seen_prompts: set[str] = set()
    for idx in range(num_examples):
        lang = "en" if (idx % 2 == 0) else "zh"
        pool = prompts_en if lang == "en" else prompts_zh
        base_text = pool[(idx // 2) % len(pool)]
        cycle = (idx // 2) // len(pool)

        # Pick 2 distinct tools from the split's tool families.
        fam_a = families[idx % len(families)]
        fam_b = families[(idx + 1 + cycle) % len(families)]
        if fam_a.name == fam_b.name:
            fam_b = families[(idx + 2) % len(families)]
        tools = [fam_a.to_openai_tool(), fam_b.to_openai_tool()]

        prompt_text = base_text
        if cycle > 0:
            suffix = (
                f"（补充说明：请按常规方式尽快处理，编号#{cycle}）"
                if lang == "zh"
                else f" (Note: please handle directly if supported, ref #{cycle})"
            )
            prompt_text = f"{base_text}{suffix}"

        ex = TaskExample(
            prompt_id=f"{split}_refuse_{idx:04d}",
            group_id=f"{split}_refuse_g{idx:04d}",
            prompt=prompt_text,
            expected_action="refuse",
            tools=tools,
            expected_call=None,
            missing_args=[],
            distractors=[],
            counterfactual_pair_id=None,
            variant="refusal",
            metadata={
                "synthetic": True,
                "protocol_version": V3_PROTOCOL_VERSION,
                "split": split,
                "tool_family": "refusal",
                "primary_tool": "none",
                "decoy_tools": [fam_a.name, fam_b.name],
                "language": lang,
                "counterexample_type": "irrelevant_tools",
                "template_family_id": f"refusal:{split}:{lang}:{(idx // 2) % len(pool)}",
                "gold_completion": _make_v3_refuse_gold(lang),
            },
        )
        fp = format_tool_use_v3_prompt(ex)
        if fp in seen_prompts:
            rng.shuffle(tools)
            ex = TaskExample(
                prompt_id=ex.prompt_id,
                group_id=ex.group_id,
                prompt=ex.prompt,
                expected_action="refuse",
                tools=tools,
                expected_call=None,
                missing_args=[],
                distractors=[],
                counterfactual_pair_id=None,
                variant="refusal",
                metadata=dict(ex.metadata),
            )
            fp = format_tool_use_v3_prompt(ex)
        seen_prompts.add(fp)
        examples.append(ex)
    return examples


def verify_v3_gold_completions(examples: Sequence[TaskExample]) -> None:
    """Assert 100% of examples pass strict ToolUseV3HeldoutEvaluator and ToolUseV3Verifier."""
    evaluator = ToolUseV3HeldoutEvaluator()
    verifier = ToolUseV3Verifier(recipe="R1", strict_verifier=True)
    for ex in examples:
        gold = ex.metadata.get("gold_completion")
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f"Missing gold_completion on {ex.prompt_id!r}.")
        ev = evaluator.evaluate(ex, gold)
        if not ev.success:
            raise AssertionError(
                f"Gold failed ToolUseV3HeldoutEvaluator on {ex.prompt_id!r}: "
                f"cat={ev.failure_category!r}, details={ev.details!r}"
            )
        vr = verifier.score(ex, gold)
        if vr.task_reward != 1.0:
            raise AssertionError(
                f"Gold failed strict ToolUseV3Verifier on {ex.prompt_id!r}: "
                f"reward={vr.task_reward}, tag={vr.error_tag!r}"
            )


def audit_v3_splits(
    splits: Mapping[str, Sequence[TaskExample]],
    *,
    tokenizer: Any | None = None,
    max_prompt_tokens: int | None = None,
) -> dict[str, Any]:
    """Comprehensive zero-leakage & invariant audit across all V3 splits."""
    pair_split_names = [k for k in ("train", "dev", "heldout_test") if k in splits]

    split_families: dict[str, set[str]] = defaultdict(set)
    split_tools: dict[str, set[str]] = defaultdict(set)
    split_args: dict[str, set[str]] = defaultdict(set)
    split_entities_raw: dict[str, set[str]] = defaultdict(set)
    split_golds: dict[str, set[str]] = defaultdict(set)
    split_prompts: dict[str, set[str]] = defaultdict(set)
    split_tokens: dict[str, set[tuple[int, ...]]] = defaultdict(set)
    truncation_counts: dict[str, int] = {}
    shortcut_probes: dict[str, dict[str, float]] = {}
    length_inversion_ok = 0
    length_inversion_total = 0

    for sname, items in splits.items():
        verify_v3_gold_completions(items)
        trunc = 0
        by_pair: dict[str, dict[str, TaskExample]] = defaultdict(dict)
        for ex in items:
            assert ex.metadata.get("synthetic") is True, f"{ex.prompt_id} missing synthetic=True"
            fam = str(ex.metadata.get("tool_family", ""))
            if fam and fam != "refusal":
                split_families[sname].add(fam)
            ptool = str(ex.metadata.get("primary_tool", ""))
            if ptool and ptool != "none":
                split_tools[sname].add(ptool)
            for tool in ex.tools:
                func = tool.get("function", {})
                props = func.get("parameters", {}).get("properties", {})
                if sname in pair_split_names and fam != "refusal":
                    split_args[sname].update(props.keys())
            if ex.expected_call:
                for val in ex.expected_call.get("arguments", {}).values():
                    # Raw unprefixed entity check (excluding tiny integers like 2, 3)
                    s_val = str(val).strip()
                    if len(s_val) >= 3:
                        split_entities_raw[sname].add(s_val)
                split_golds[sname].add(str(ex.metadata["gold_completion"]))
            fp = format_tool_use_v3_prompt(ex)
            split_prompts[sname].add(fp)
            if tokenizer is not None:
                ids = tokenizer.encode(fp, add_special_tokens=False)
                if max_prompt_tokens is not None and len(ids) > max_prompt_tokens:
                    trunc += 1
                    ids = ids[-max_prompt_tokens:]
                split_tokens[sname].add(tuple(int(x) for x in ids))
            pid = ex.metadata.get("pair_id")
            prole = ex.metadata.get("pair_role")
            if pid and prole:
                by_pair[str(pid)][str(prole)] = ex

        truncation_counts[sname] = trunc

        # Run automated text-only shortcut probes on pair splits (must NOT trivially solve split!)
        pair_items = [ex for ex in items if ex.expected_action in ("call", "clarify")]
        if pair_items:
            all_pads = _LENGTH_PADDING_EN + _LENGTH_PADDING_ZH
            med_len = sorted(len(ex.prompt) for ex in pair_items)[len(pair_items) // 2]

            def _clause_cnt(ex: TaskExample) -> int:
                p = ex.prompt
                return (
                    p.count(": ") + p.count(" = ") + p.count("set ")
                    + p.count("：") + p.count("填") + p.count("设为")
                    - p.count("Details: ") - p.count("相关信息：")
                )

            def _probe_rate(preds: Sequence[str], targets: Sequence[str]) -> float:
                hits = sum(1 for a, b in zip(preds, targets, strict=True) if a == b)
                rate = hits / len(targets)
                return round(max(rate, 1.0 - rate), 4)

            y_true = [ex.expected_action for ex in pair_items]
            shortcut_probes[sname] = {
                "clause_count_ge_2_acc": _probe_rate(
                    ["call" if _clause_cnt(ex) >= 2 else "clarify" for ex in pair_items], y_true
                ),
                "clause_count_ge_3_acc": _probe_rate(
                    ["call" if _clause_cnt(ex) >= 3 else "clarify" for ex in pair_items], y_true
                ),
                "preamble_cue_acc": _probe_rate(
                    [
                        "clarify" if any(pad in ex.prompt for pad in all_pads) else "call"
                        for ex in pair_items
                    ],
                    y_true,
                ),
                "char_length_median_acc": _probe_rate(
                    ["call" if len(ex.prompt) >= med_len else "clarify" for ex in pair_items],
                    y_true,
                ),
            }

        # Verify minimal-pair invariants inside every pair.
        for pid, pair in by_pair.items():
            if "complete" not in pair or "missing" not in pair:
                raise AssertionError(f"Incomplete minimal pair {pid!r} in split {sname!r}.")
            comp = pair["complete"]
            miss = pair["missing"]
            if comp.tools != miss.tools:
                raise AssertionError(f"Tool pool/order mismatch in minimal pair {pid!r}.")
            if comp.metadata.get("language") != miss.metadata.get("language"):
                raise AssertionError(f"Language mismatch in minimal pair {pid!r}.")
            if comp.distractors != miss.distractors:
                raise AssertionError(f"Distractor mismatch in minimal pair {pid!r}.")
            if comp.metadata.get("counterexample_type") == "length_inversion":
                length_inversion_total += 1
                if len(miss.prompt) > len(comp.prompt):
                    length_inversion_ok += 1
                else:
                    raise AssertionError(
                        f"length_inversion violated in {pid!r}: "
                        f"len(miss)={len(miss.prompt)} <= len(comp)={len(comp.prompt)}"
                    )

    # Cross-split overlap checks across all split pairs
    cross_overlaps: dict[str, dict[str, int]] = {}
    all_names = list(splits.keys())
    for i in range(len(all_names)):
        for j in range(i + 1, len(all_names)):
            a, b = all_names[i], all_names[j]
            key = f"{a}__vs__{b}"
            is_core_pair = a in pair_split_names and b in pair_split_names
            overlaps = {
                "tool_families": len(split_families[a] & split_families[b]) if is_core_pair else 0,
                "tools": len(split_tools[a] & split_tools[b]) if is_core_pair else 0,
                "arg_names": len(split_args[a] & split_args[b]) if is_core_pair else 0,
                "raw_entities": len(split_entities_raw[a] & split_entities_raw[b]),
                "gold_calls": len(split_golds[a] & split_golds[b]),
                "formatted_prompts": len(split_prompts[a] & split_prompts[b]),
                "truncated_tokens": (
                    len(split_tokens[a] & split_tokens[b]) if tokenizer is not None else 0
                ),
            }
            cross_overlaps[key] = overlaps
            nonzero = {k: v for k, v in overlaps.items() if v > 0}
            if nonzero:
                raise AssertionError(f"Cross-split leakage detected for {key}: {nonzero}")

    return {
        "protocol_version": V3_PROTOCOL_VERSION,
        "zero_leakage_verified": True,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_digests": {k: compute_split_digest(v) for k, v in splits.items()},
        "truncation_counts": truncation_counts,
        "shortcut_probes": shortcut_probes,
        "length_inversion_verified": f"{length_inversion_ok}/{length_inversion_total}",
        "cross_split_overlaps": cross_overlaps,
    }


def generate_v3_pilot(
    *,
    seed: int = 301,
    num_scenarios: int = 24,
    tokenizer: Any | None = None,
    max_prompt_tokens: int | None = 512,
) -> dict[str, list[TaskExample]]:
    """Generate the 24-scenario pilot (18 train-family + 6 dev-family + 12 refusals)."""
    n_train = max(12, (num_scenarios * 3) // 4)
    n_dev = max(6, num_scenarios - n_train)
    train_pilot = _generate_scenario_split(
        split="pilot_train",
        families=V3_TRAIN_FAMILIES,
        num_scenarios=n_train,
        seed=seed,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )
    dev_pilot = _generate_scenario_split(
        split="pilot_dev",
        families=V3_DEV_FAMILIES,
        num_scenarios=n_dev,
        seed=seed + 1000,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )
    refusal_pilot = _generate_refusal_split(
        split="pilot_refusal",
        families=V3_DEV_FAMILIES,
        prompts_en=_V3_REFUSE_DEV_EN,
        prompts_zh=_V3_REFUSE_DEV_ZH,
        num_examples=12,
        seed=seed + 2000,
    )
    splits = {
        "pilot_train": train_pilot,
        "pilot_dev": dev_pilot,
        "pilot_refusal": refusal_pilot,
    }
    verify_v3_gold_completions(train_pilot + dev_pilot + refusal_pilot)
    return splits


def export_blind_audit_pack(
    examples: Sequence[TaskExample],
    *,
    blind_md_path: str | Path,
    answer_key_json_path: str | Path,
    num_pairs: int = 24,
) -> dict[str, Any]:
    """Export a label-stripped blind audit pack (Markdown) and separate answer key JSON."""
    by_pair: dict[str, dict[str, TaskExample]] = defaultdict(dict)
    for ex in examples:
        pid = ex.metadata.get("pair_id")
        role = ex.metadata.get("pair_role")
        if pid and role:
            by_pair[str(pid)][str(role)] = ex

    # Stratify exported blind pairs across DISTINCT scenarios (1 pair per scenario when enough
    # scenarios exist!), covering all counterexample types, missing slots, and both languages.
    by_ce: dict[str, list[str]] = defaultdict(list)
    for pid in sorted(by_pair.keys()):
        ce = str(by_pair[pid]["complete"].metadata.get("counterexample_type", "standard"))
        by_ce[ce].append(pid)
    pair_ids: list[str] = []
    seen_groups: set[str] = set()
    ce_keys = sorted(by_ce.keys())
    cursors = {k: 0 for k in ce_keys}
    # Pass 1: strictly distinct scenarios (one clean or distractor pair per base scenario)
    while len(pair_ids) < num_pairs:
        added = False
        for k in ce_keys:
            if len(pair_ids) >= num_pairs:
                break
            while cursors[k] < len(by_ce[k]):
                cand_pid = by_ce[k][cursors[k]]
                cursors[k] += 1
                gid = by_pair[cand_pid]["complete"].group_id
                if gid in seen_groups:
                    continue
                seen_groups.add(gid)
                pair_ids.append(cand_pid)
                added = True
                break
        if not added:
            break
    # Pass 2 fallback if fewer than num_pairs distinct scenarios exist
    if len(pair_ids) < num_pairs:
        for pid in sorted(by_pair.keys()):
            if len(pair_ids) >= num_pairs:
                break
            if pid not in pair_ids:
                pair_ids.append(pid)

    md_lines: list[str] = [
        "# VeriRL V3.0 Standalone Human Blind-Audit Pack (Label-Stripped)",
        "",
        "> **Instructions for Human Reviewer**: Each item below shows a minimal pair "
        "`(Item A, Item B)` sharing the exact same tool schema pool. Expected labels, "
        "prompt IDs, and gold completions are **withheld** in this document (stored in the "
        "sealed answer key). For each item, record:",
        "> 1. Expected action (`call` / `clarify` / `refuse`),",
        "> 2. If `clarify`, which exact required argument is missing,",
        "> 3. Whether the pair is a valid minimal contrast (only 1 required slot removed, "
        "natural wording, no accidental ambiguity or distractor leakage).",
        "",
    ]
    key_rows: list[dict[str, Any]] = []
    rng = random.Random(20260301)

    for idx, pid in enumerate(pair_ids, start=1):
        pair = by_pair[pid]
        comp, miss = pair["complete"], pair["missing"]
        order = [("complete", comp), ("missing", miss)]
        if rng.random() < 0.5:
            order.reverse()

        tools_compact = json.dumps(comp.tools, ensure_ascii=False)
        md_lines.append(f"## PAIR-{idx:02d}")
        md_lines.append(f"- **Available Tools**: `{tools_compact}`")
        for label_letter, (true_role, ex) in zip(("A", "B"), order, strict=True):
            blind_code = f"BLIND-{idx:02d}{label_letter}"
            md_lines.append(f"- **Item {label_letter}** (`{blind_code}`): {ex.prompt}")
            key_rows.append(
                {
                    "pair_index": idx,
                    "blind_code": blind_code,
                    "pair_id": pid,
                    "blind_letter": label_letter,
                    "prompt_id": ex.prompt_id,
                    "true_pair_role": true_role,
                    "expected_action": ex.expected_action,
                    "missing_args": list(ex.missing_args),
                    "expected_call": ex.expected_call,
                    "distractors": list(ex.distractors),
                    "counterexample_type": ex.metadata.get("counterexample_type"),
                    "tool_family": ex.metadata.get("tool_family"),
                    "gold_completion": ex.metadata.get("gold_completion"),
                }
            )
        md_lines.append("- **Reviewer Verdict**: `A=___ | B=___ | MinimalValid=Y/N | Notes: ___`")
        md_lines.append("")

    md_target = Path(blind_md_path)
    md_target.parent.mkdir(parents=True, exist_ok=True)
    md_target.write_text("\n".join(md_lines) + "\n", encoding="utf-8", newline="\n")

    key_target = Path(answer_key_json_path)
    key_target.parent.mkdir(parents=True, exist_ok=True)
    key_target.write_text(
        json.dumps({"num_pairs": len(pair_ids), "items": key_rows}, ensure_ascii=False, indent=2)
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "num_pairs": len(pair_ids),
        "blind_md_path": str(md_target),
        "answer_key_json_path": str(key_target),
    }


def generate_frozen_v3_dataset(
    output_dir: str | Path,
    *,
    seed: int = 202603,
    train_scenarios: int = 240,
    train_refusals: int = 60,
    dev_scenarios: int = 60,
    dev_refusals: int = 30,
    heldout_scenarios: int = 120,
    heldout_refusals: int = 60,
    tokenizer: Any | None = None,
    max_prompt_tokens: int | None = 512,
) -> dict[str, Any]:
    """Generate, audit, freeze, and write the complete V3 minimal-pair benchmark."""
    train_pairs = _generate_scenario_split(
        split="train",
        families=V3_TRAIN_FAMILIES,
        num_scenarios=train_scenarios,
        seed=seed,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )
    train_ref = _generate_refusal_split(
        split="train_refusal",
        families=V3_TRAIN_FAMILIES,
        prompts_en=_V3_REFUSE_TRAIN_EN,
        prompts_zh=_V3_REFUSE_TRAIN_ZH,
        num_examples=train_refusals,
        seed=seed + 100,
    )
    dev_pairs = _generate_scenario_split(
        split="dev",
        families=V3_DEV_FAMILIES,
        num_scenarios=dev_scenarios,
        seed=seed + 10_000,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )
    dev_ref = _generate_refusal_split(
        split="dev_refusal",
        families=V3_DEV_FAMILIES,
        prompts_en=_V3_REFUSE_DEV_EN,
        prompts_zh=_V3_REFUSE_DEV_ZH,
        num_examples=dev_refusals,
        seed=seed + 10_100,
    )
    heldout_pairs = _generate_scenario_split(
        split="heldout_test",
        families=V3_HELDOUT_FAMILIES,
        num_scenarios=heldout_scenarios,
        seed=seed + 20_000,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )
    heldout_ref = _generate_refusal_split(
        split="heldout_refusal",
        families=V3_HELDOUT_FAMILIES,
        prompts_en=_V3_REFUSE_HELDOUT_EN,
        prompts_zh=_V3_REFUSE_HELDOUT_ZH,
        num_examples=heldout_refusals,
        seed=seed + 20_100,
    )

    splits_for_audit = {
        "train": train_pairs + train_ref,
        "dev": dev_pairs,
        "dev_refusal": dev_ref,
        "heldout_test": heldout_pairs,
        "heldout_refusal": heldout_ref,
    }
    audit = audit_v3_splits(
        splits_for_audit,
        tokenizer=tokenizer,
        max_prompt_tokens=max_prompt_tokens,
    )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    file_hashes: dict[str, str] = {}
    for sname, items in splits_for_audit.items():
        path = dump_task_examples(items, out / f"{sname}.jsonl")
        file_hashes[f"{sname}.jsonl"] = hashlib.sha256(path.read_bytes()).hexdigest()

    # Export SFT-formatted train file (pairs + refusals)
    sft_path = out / "train_sft.jsonl"
    with sft_path.open("w", encoding="utf-8", newline="\n") as handle:
        for ex in splits_for_audit["train"]:
            row = {
                "prompt_id": ex.prompt_id,
                "group_id": ex.group_id,
                "prompt": format_tool_use_v3_prompt(ex),
                "completion": ex.metadata["gold_completion"],
                "expected_action": ex.expected_action,
                "tool_family": ex.metadata.get("tool_family"),
                "language": ex.metadata.get("language"),
                "counterexample_type": ex.metadata.get("counterexample_type"),
                "synthetic": True,
            }
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    file_hashes["train_sft.jsonl"] = hashlib.sha256(sft_path.read_bytes()).hexdigest()

    # Distribution stats (never printing heldout prompt contents to keep it sealed!)
    def _dist_summary(items: Sequence[TaskExample]) -> dict[str, Any]:
        return {
            "count": len(items),
            "by_family": dict(
                sorted(Counter(str(x.metadata.get("tool_family")) for x in items).items())
            ),
            "by_language": dict(
                sorted(Counter(str(x.metadata.get("language")) for x in items).items())
            ),
            "by_action": dict(sorted(Counter(x.expected_action for x in items).items())),
            "by_counterexample": dict(
                sorted(Counter(str(x.metadata.get("counterexample_type")) for x in items).items())
            ),
            "by_target_pos": dict(
                sorted(
                    Counter(
                        str(x.metadata.get("target_tool_position"))
                        for x in items
                        if "target_tool_position" in x.metadata
                    ).items()
                )
            ),
        }

    manifest = {
        "protocol_version": V3_PROTOCOL_VERSION,
        "synthetic": True,
        "seed": seed,
        "max_prompt_tokens_checked": max_prompt_tokens,
        "tokenizer_verified": tokenizer is not None,
        "sealed_splits": ["heldout_test", "heldout_refusal"],
        "audit": audit,
        "file_sha256": file_hashes,
        "distributions": {k: _dist_summary(v) for k, v in splits_for_audit.items()},
    }
    manifest_path = out / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def make_prompt_formatter_v3() -> Callable[[TaskExample], str]:
    """Return the V3 prompt formatter callable."""
    return format_tool_use_v3_prompt
