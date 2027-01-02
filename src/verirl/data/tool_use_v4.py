"""Counterfactual 4-cell (Tool Availability x Required-Arg Completeness) V4.1 dataset generator.

Hardened after pre-training Codex High audit (C1, M1, M2, M3, M7, m2):
  - Reciprocal hard-negative counterparts ``(tool_a, tool_b)`` share 100% IDENTICAL required and
    optional parameter names, JSON types, accepted value domains, and field order — ONLY their
    operational purpose/description differs (eliminating purpose-blind schema shortcuts).
  - Purely positive capability descriptions (zero "cannot" / "does not" / semicolon markers).
  - Unique concrete underlying requests per scenario (zero duplicate value tuples within splits).
  - Independent seeded balanced permutations per family across language, role, pool size (1/2/4),
    target position, omitted required key, optional presence, and unrelated distractors.
  - Both rendered English and Chinese parameter labels included in ``arg_aliases``.
  - Shuffled label-independent pseudonyms in V4.0 anonymized diagnostic.
  - Randomized opaque item ordering (with full required+optional schemas) in blind-audit pack.
  - Reports ``"unchecked"`` for truncations when ``tokenizer is None``.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from verirl.verifiers.base import TaskExample

V4_PROTOCOL_VERSION = "v4.1"

V4_SYSTEM_INSTRUCTION = (
    "You are a careful tool-use assistant. Follow these rules strictly:\n"
    "1. If one of the listed tools matches the user's requested purpose AND all of its required "
    'arguments are provided, output ONLY <tool_call>\\n{"name": "...", "arguments": {...}}'
    "\\n</tool_call>.\n"
    "2. If one of the listed tools matches the user's requested purpose BUT a required argument "
    "is missing, output ONLY <clarify>\\n...\\n</clarify> asking ONLY for the missing required "
    "argument.\n"
    "3. If NO listed tool matches the user's requested purpose — whether the user's request is "
    "complete or missing arguments — output ONLY <refuse>\\n...\\n</refuse> explaining that no "
    "suitable tool is available. Never call an unsuitable tool, never invent an unlisted tool, "
    "and do not ask for missing parameters when no suitable tool exists."
)


@dataclass(frozen=True, slots=True)
class ArgSpec:
    name: str
    json_type: str  # string | integer | number
    en_label: str
    zh_label: str
    aliases: tuple[str, ...]
    prefix: str  # Prefix / pattern seed for generating unique concrete values per scenario
    mode: str  # id | date | slot | word | int | float
    vocab: tuple[Any, ...] = ()


@dataclass(frozen=True, slots=True)
class ToolRoleSpec:
    name: str
    description: str
    required_args: tuple[ArgSpec, ...]
    optional_arg: ArgSpec
    en_verbs: tuple[str, ...]
    zh_verbs: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ReciprocalFamilySpec:
    """Two tools with 100% IDENTICAL parameter schemas and mutually exclusive purposes."""

    family: str
    split_role: str  # diag | train | dev | test
    tool_a: ToolRoleSpec
    tool_b: ToolRoleSpec


def _arg(
    name: str,
    jtype: str,
    en_l: str,
    zh_l: str,
    aliases: tuple[str, ...],
    prefix: str,
    mode: str,
    vocab: tuple[Any, ...] = (),
) -> ArgSpec:
    # Always include rendered English & Chinese labels in aliases (fixes M3 false negatives)
    full_aliases = tuple(dict.fromkeys([*aliases, en_l, zh_l]))
    return ArgSpec(name, jtype, en_l, zh_l, full_aliases, prefix, mode, vocab)


def _gen_unique_value(spec: ArgSpec, uid: int) -> Any:
    """Generate a deterministic concrete value unique to ``uid`` across scenarios."""
    if spec.mode == "id":
        return f"{spec.prefix}-{1000 + uid * 13}"
    if spec.mode == "date":
        month = (uid % 9) + 1
        day = ((uid * 7) % 27) + 1
        year = 2026 + (uid // 243)
        return f"{year}-{month:02d}-{day:02d}"
    if spec.mode == "slot":
        hr = 8 + (uid % 11)
        mn = (uid // 11) % 2 * 30
        return f"{hr:02d}:{mn:02d}-{hr + 1:02d}:{mn:02d}"
    if spec.mode == "int":
        return int(10 + (uid * 7) % 450)
    if spec.mode == "float":
        return round(12.5 + ((uid * 19) % 380) + (uid % 4) * 0.25, 2)
    # word with unique numeric suffix or rotating vocab
    base = spec.vocab[uid % len(spec.vocab)]
    return f"{base}-{uid % 97:02d}" if spec.prefix == "tag" else base


def _build_family_catalog() -> dict[str, ReciprocalFamilySpec]:
    """18 disjoint families (3 diag / 6 train / 3 dev / 6 test) with 100% shared pair schemas."""
    specs: list[ReciprocalFamilySpec] = []

    def _add(
        fam: str,
        role: str,
        a_name: str,
        a_desc: str,
        a_en: tuple[str, ...],
        a_zh: tuple[str, ...],
        b_name: str,
        b_desc: str,
        b_en: tuple[str, ...],
        b_zh: tuple[str, ...],
        req_args: tuple[ArgSpec, ...],
        opt_arg: ArgSpec,
    ) -> None:
        # Both tool_a and tool_b share the EXACT same req_args and opt_arg!
        specs.append(
            ReciprocalFamilySpec(
                family=fam,
                split_role=role,
                tool_a=ToolRoleSpec(a_name, a_desc, req_args, opt_arg, a_en, a_zh),
                tool_b=ToolRoleSpec(b_name, b_desc, req_args, opt_arg, b_en, b_zh),
            )
        )

    # ---- 3 Dedicated V4.0 Diagnostic Families ----
    _add(
        "diag_calendar",
        "diag",
        "book_calendar_room",
        "Books and confirms a new calendar reservation for a room at the specified date and time.",
        ("book a calendar reservation for the room", "schedule and reserve this meeting room"),
        ("预订该会议室的新日程席位", "在日历中确认预约这间会议室"),
        "check_room_occupancy",
        "Checks read-only occupancy status of a room at the specified date and time.",
        ("check the occupancy status of the room", "inspect whether this meeting room is free"),
        ("查询该会议室在此时段的占用状态", "查看这间会议室当前是否空闲"),
        (
            _arg("event_date", "string", "event date", "日程日期", ("date",), "D", "date"),
            _arg("time_slot", "string", "time slot", "时段", ("slot",), "T", "slot"),
            _arg("room_code", "string", "room code", "会议室编号", ("room",), "RM", "id"),
        ),
        _arg(
            "calendar_note",
            "string",
            "calendar note",
            "日历备注",
            ("note",),
            "tag",
            "word",
            ("slides", "remote", "quiet", "catering"),
        ),
    )
    _add(
        "diag_ticket",
        "diag",
        "escalate_support_case",
        "Promotes an open support case to tier-2 engineering escalation queue.",
        ("escalate the support case to tier-2", "promote this case to senior engineering"),
        ("将该支持工单升级至二线工程队列", "把这张工单提级到高级工程师"),
        "archive_support_case",
        "Closes and moves a resolved support case into permanent read-only archive storage.",
        ("close and archive the support case", "move this case into permanent archive"),
        ("关闭并将该支持工单移入永久归档", "把这张工单结单归档"),
        (
            _arg("case_ref", "string", "case reference", "工单编号", ("case",), "TK", "id"),
            _arg(
                "owner_squad",
                "string",
                "owner squad",
                "负责小组",
                ("squad",),
                "tag",
                "word",
                ("payments", "identity", "search", "storage"),
            ),
            _arg(
                "case_priority", "integer", "priority rank", "优先级分值", ("priority",), "P", "int"
            ),
        ),
        _arg(
            "audit_memo",
            "string",
            "audit memo",
            "审计备注",
            ("memo",),
            "tag",
            "word",
            ("verified", "confirmed", "nightly", "manual"),
        ),
    )
    _add(
        "diag_billing",
        "diag",
        "disburse_invoice_refund",
        "Disburses a monetary refund back to the customer account for a billed invoice.",
        ("disburse a monetary refund for the invoice", "issue a refund on this billed invoice"),
        ("为该已开票账单执行退款打款", "对这张发票向客户账户退款"),
        "export_invoice_statement",
        "Exports a read-only statement summary for a customer account and billed invoice.",
        ("export a statement summary for the invoice", "download a read-only invoice statement"),
        ("导出该账单的只读对账单摘要", "下载这张发票的财务明细副本"),
        (
            _arg("invoice_no", "string", "invoice number", "账单号", ("invoice",), "INV", "id"),
            _arg("account_id", "string", "account ID", "账户编号", ("account",), "ACC", "id"),
            _arg("ledger_usd", "number", "ledger amount", "账目金额", ("amount",), "USD", "float"),
        ),
        _arg(
            "billing_tag",
            "string",
            "billing tag",
            "账务标签",
            ("tag",),
            "tag",
            "word",
            ("q2close", "vip", "reconciled", "review"),
        ),
    )

    # ---- 6 V4.1 Train Families ----
    _add(
        "v4_train_schedule",
        "train",
        "publish_shift_plan",
        "Publishes and activates an official employee shift plan for payroll execution.",
        ("publish and activate the shift plan", "lock this employee shift plan for payroll"),
        ("正式发布并激活该站点排班计划", "锁定本期员工排班表用于发薪"),
        "forecast_shift_load",
        "Estimates read-only staffing demand metrics for a site and planning period.",
        ("forecast staffing demand for the site", "estimate expected shift workload metrics"),
        ("预测该站点在该周期的人力需求指标", "估算此排班周期的只读工作量"),
        (
            _arg("site_code", "string", "site code", "站点代码", ("site",), "ST", "id"),
            _arg("plan_date", "string", "planning date", "计划日期", ("date",), "PD", "date"),
            _arg(
                "headcount_num", "integer", "staff count", "人员数量", ("headcount",), "HC", "int"
            ),
        ),
        _arg(
            "shift_comment",
            "string",
            "shift comment",
            "排班备注",
            ("comment",),
            "tag",
            "word",
            ("night", "weekend", "holiday", "peak"),
        ),
    )
    _add(
        "v4_train_inventory",
        "train",
        "restock_depot_item",
        "Places a replenishment purchase order to add stock units for a depot item.",
        ("place a replenishment order for the item", "restock warehouse units for this item"),
        ("为仓库中的该商品发起补货采购单", "向该仓库补充此货号的库存数量"),
        "audit_depot_loss",
        "Generates a read-only inventory shrinkage and variance audit for a depot item.",
        ("generate a shrinkage audit for the item", "run a read-only inventory loss report"),
        ("生成仓库中该商品的只读损耗审计报告", "核算此货号在仓库中的盘亏差异"),
        (
            _arg("sku_code", "string", "SKU code", "商品编码", ("sku",), "SKU", "id"),
            _arg("depot_id", "string", "depot ID", "仓库编号", ("depot",), "DEP", "id"),
            _arg("unit_qty", "integer", "unit quantity", "货品数量", ("quantity",), "QTY", "int"),
        ),
        _arg(
            "aisle_ref",
            "string",
            "aisle reference",
            "货道编号",
            ("aisle",),
            "tag",
            "word",
            ("north", "south", "east", "west"),
        ),
    )
    _add(
        "v4_train_shipping",
        "train",
        "reroute_cargo_lot",
        "Updates the live destination hub routing for an active in-transit cargo lot.",
        (
            "reroute the active cargo lot destination",
            "change the live destination hub for this lot",
        ),
        ("变更这批在途货物的线上目的枢纽", "改派该货运批次的中转目的地"),
        "quote_cargo_tariff",
        "Computes a read-only customs tariff quotation for a cargo lot at a destination hub.",
        ("compute a customs tariff quote for the lot", "estimate read-only duty fees for this lot"),
        ("测算该货运批次在目的枢纽的关税报价", "查询这批货物的只读清关税费估算"),
        (
            _arg("lot_code", "string", "cargo lot code", "货运批次号", ("lot",), "LOT", "id"),
            _arg(
                "hub_port",
                "string",
                "hub port",
                "枢纽港口",
                ("port",),
                "tag",
                "word",
                ("Rotterdam", "Hamburg", "Busan", "Osaka", "Antwerp"),
            ),
            _arg("gross_kg", "number", "gross weight kg", "毛重公斤", ("weight",), "KG", "float"),
        ),
        _arg(
            "cargo_memo",
            "string",
            "cargo memo",
            "调度说明",
            ("memo",),
            "tag",
            "word",
            ("cold", "fragile", "bonded", "insured"),
        ),
    )
    _add(
        "v4_train_hr_pay",
        "train",
        "credit_overtime_bonus",
        "Credits approved overtime compensation into an employee payroll record.",
        ("credit overtime compensation to payroll", "approve and pay this overtime bonus"),
        ("核准并将加班补贴计入员工薪资记录", "发放该员工的本期加班绩效薪酬"),
        "preview_tax_withholding",
        "Calculates a read-only tax withholding preview for an employee payroll period.",
        ("preview tax withholding for the employee", "calculate read-only payroll tax deductions"),
        ("预估该员工在该薪资周期的个税扣缴额", "查看此员工的只读税务预扣测算"),
        (
            _arg("staff_uid", "string", "staff UID", "员工工号", ("staff",), "EMP", "id"),
            _arg("pay_date", "string", "payroll date", "结算日期", ("payroll",), "PAY", "date"),
            _arg("claim_hrs", "number", "logged hours", "工时小时数", ("hours",), "HR", "float"),
        ),
        _arg(
            "hr_remark",
            "string",
            "HR remark",
            "人事备注",
            ("remark",),
            "tag",
            "word",
            ("weekend", "release", "routine", "verified"),
        ),
    )
    _add(
        "v4_train_cloud_vm",
        "train",
        "scale_compute_pool",
        "Resizes active node capacity on a live cloud compute pool.",
        ("resize node capacity on the compute pool", "scale active instances in this compute pool"),
        ("扩缩容该线上云计算池的节点数量", "调整此算力池的实际运行实例规模"),
        "inspect_pool_quotas",
        "Retrieves read-only account quota ceilings for a cloud compute pool.",
        ("inspect quota ceilings for the compute pool", "read account quota limits on this pool"),
        ("查看该云计算池的只读账户配额上限", "查询此算力池当前的可用额度限制"),
        (
            _arg("pool_id", "string", "compute pool ID", "计算池编号", ("pool",), "CL", "id"),
            _arg(
                "cloud_zone",
                "string",
                "cloud zone",
                "区域可用区",
                ("zone",),
                "tag",
                "word",
                ("uswest", "eucentral", "apeast", "useast", "apsouth"),
            ),
            _arg("node_count", "integer", "node count", "节点个数", ("nodes",), "ND", "int"),
        ),
        _arg(
            "ops_reason",
            "string",
            "ops reason",
            "变更原因",
            ("reason",),
            "tag",
            "word",
            ("spike", "batch", "canary", "trim"),
        ),
    )
    _add(
        "v4_train_banking",
        "train",
        "suspend_corp_card",
        "Suspends live spending authorization on a corporate payment card.",
        ("suspend spending on the corporate card", "freeze active charges on this corporate card"),
        ("暂停该企业支付卡的实时消费授权", "立即冻结这张企业卡的交易权限"),
        "query_card_ceiling",
        "Retrieves the read-only monthly spending ceiling configured on a corporate card.",
        (
            "query the monthly ceiling on the card",
            "check the configured spending limit on this card",
        ),
        ("查询该企业支付卡已配置的月度消费上限", "查看这张企业卡当前的只读额度限额"),
        (
            _arg("card_ref", "string", "card reference", "卡片编号", ("card",), "CRD", "id"),
            _arg(
                "holder_unit",
                "string",
                "holder unit",
                "持卡部门",
                ("unit",),
                "tag",
                "word",
                ("marketing", "legal", "ops", "research", "design"),
            ),
            _arg(
                "limit_usd", "number", "threshold USD", "额度美元数", ("threshold",), "LM", "float"
            ),
        ),
        _arg(
            "risk_note",
            "string",
            "risk note",
            "风控备注",
            ("note",),
            "tag",
            "word",
            ("travel", "annual", "audit", "alert"),
        ),
    )

    # ---- 3 V4.1 Dev Unseen Families ----
    _add(
        "v4_dev_clinic",
        "dev",
        "schedule_lab_draw",
        "Schedules a new clinical laboratory specimen draw appointment for a patient member.",
        ("schedule a clinical lab draw appointment", "book a new specimen collection slot"),
        ("预约一次新的临床化验采血时段", "为该会员登记检验标本采集预约"),
        "check_lab_readiness",
        "Checks read-only completion status of an existing laboratory panel for a patient member.",
        ("check the completion status of the lab panel", "verify whether the lab report is ready"),
        ("查询该会员已有检验面板的出报告状态", "查看这次化验项目的只读进度"),
        (
            _arg("member_code", "string", "member code", "会员编号", ("member",), "MB", "id"),
            _arg(
                "clinic_wing",
                "string",
                "clinic wing",
                "诊所分院",
                ("wing",),
                "tag",
                "word",
                ("Northside", "Harborview", "Midtown", "Westgate"),
            ),
            _arg("visit_slot", "string", "visit slot", "就诊时段", ("slot",), "VS", "slot"),
        ),
        _arg(
            "prep_note",
            "string",
            "prep note",
            "准备说明",
            ("prep",),
            "tag",
            "word",
            ("fasting", "morning", "water", "standard"),
        ),
    )
    _add(
        "v4_dev_travel",
        "dev",
        "exchange_rail_ticket",
        "Rebooks an existing rail reservation onto a different scheduled departure.",
        ("rebook the rail reservation onto a new train", "exchange this rail ticket departure"),
        ("将该铁路订票改签至新发车班次", "变更这张火车票的出行车次"),
        "check_rail_platform",
        "Looks up read-only departure platform assignment for a scheduled rail service.",
        ("look up the boarding platform for the train", "check read-only platform assignment"),
        ("查询该趟铁路班次的只读发车站台号", "查看此火车车次的检票站台信息"),
        (
            _arg("pnr_code", "string", "PNR booking code", "订座编码", ("pnr",), "PNR", "id"),
            _arg(
                "rail_hub",
                "string",
                "rail hub",
                "铁路车站",
                ("station",),
                "tag",
                "word",
                ("Zurich", "Milan", "Lyon", "Vienna"),
            ),
            _arg("travel_day", "string", "travel date", "乘车日期", ("day",), "TD", "date"),
        ),
        _arg(
            "coach_pref",
            "string",
            "coach preference",
            "车厢偏好",
            ("coach",),
            "tag",
            "word",
            ("quiet", "window", "aisle", "table"),
        ),
    )
    _add(
        "v4_dev_library",
        "dev",
        "reserve_archive_copy",
        "Places an active borrowing reservation hold on a library archive copy.",
        ("place a borrowing hold on the archive copy", "reserve this archive copy for pickup"),
        ("为该馆藏文献提交借阅预约留书", "预约借出这份档案馆藏副本"),
        "compute_archive_dues",
        "Calculates read-only accrued overdue dues for a patron on a library archive copy.",
        ("calculate accrued overdue dues for the patron", "check read-only late fees on the copy"),
        ("核算该读者在这份馆藏文献上的逾期费用", "查询此馆藏副本的只读滞纳金"),
        (
            _arg("patron_id", "string", "patron ID", "读者证号", ("patron",), "PAT", "id"),
            _arg("call_mark", "string", "archive call mark", "索书号", ("mark",), "ARC", "id"),
            _arg("loan_days", "integer", "loan days", "借阅天数", ("days",), "LD", "int"),
        ),
        _arg(
            "desk_note",
            "string",
            "desk note",
            "服务台备注",
            ("desk",),
            "tag",
            "word",
            ("faculty", "microfilm", "reading", "annex"),
        ),
    )

    # ---- 6 V4.1 Sealed Confirmation Unseen Families ----
    _add(
        "v4_test_devops",
        "test",
        "rollback_canary_build",
        "Reverts a live production canary deployment back to a target build revision.",
        ("roll back the live canary deployment", "revert this production canary build"),
        ("将线上生产灰度部署回滚至目标版本", "把该服务的金丝雀发布回退到指定构建"),
        "read_canary_telemetry",
        "Reads latency and error telemetry snapshots for a production canary deployment.",
        ("read latency telemetry for the canary", "fetch error metrics for this canary deployment"),
        ("读取该线上灰度部署的延迟与错误监控指标", "获取此金丝雀版本的只读遥测快照"),
        (
            _arg("service_slug", "string", "service slug", "服务标识", ("service",), "SVC", "id"),
            _arg(
                "deploy_env",
                "string",
                "deployment environment",
                "部署环境",
                ("env",),
                "tag",
                "word",
                ("produs", "prodeu", "prodap", "stage"),
            ),
            _arg("build_num", "integer", "build number", "构建编号", ("build",), "BLD", "int"),
        ),
        _arg(
            "release_note",
            "string",
            "release note",
            "发布说明",
            ("release",),
            "tag",
            "word",
            ("spike", "oncall", "scheduled", "canary"),
        ),
    )
    _add(
        "v4_test_restaurant",
        "test",
        "book_banquet_room",
        "Confirms a private banquet room reservation for an event date and guest count.",
        ("book a private banquet room reservation", "reserve the banquet room for our guests"),
        ("确认预订私人宴会厅包场席位", "为宾客预约该门店的宴会厅场地"),
        "inspect_banquet_menu",
        "Retrieves read-only menu and allergen details for a venue banquet service.",
        ("inspect menu allergen details for the venue", "read the banquet menu catalog"),
        ("查询该门店宴会菜单的只读菜品与过敏原信息", "核对这家餐厅的宴会菜品目录"),
        (
            _arg("venue_code", "string", "venue code", "门店代码", ("venue",), "VN", "id"),
            _arg("banquet_day", "string", "banquet date", "宴会日期", ("banquet",), "BD", "date"),
            _arg("guest_count", "integer", "guest count", "宾客人数", ("guests",), "GC", "int"),
        ),
        _arg(
            "seating_note",
            "string",
            "seating note",
            "桌型备注",
            ("seating",),
            "tag",
            "word",
            ("round", "ushape", "long", "cocktail"),
        ),
    )
    _add(
        "v4_test_insurance",
        "test",
        "submit_auto_claim",
        "Opens and files a new auto insurance incident claim under a policy.",
        ("file a new auto insurance incident claim", "submit an incident claim for this policy"),
        ("为该车险保单提交一条新的出险理赔报案", "正式发起这份汽车保单的事故理赔"),
        "check_policy_terms",
        "Checks read-only deductible and coverage limits under an auto insurance policy.",
        ("check coverage deductible terms on the policy", "verify read-only auto policy limits"),
        ("查询该车险保单的只读免赔额与保额条款", "核实这份汽车保单当前的保障限额"),
        (
            _arg("policy_no", "string", "policy number", "保单号", ("policy",), "POL", "id"),
            _arg("vehicle_tag", "string", "vehicle tag", "车辆标识", ("vehicle",), "VIN", "id"),
            _arg("claim_date", "string", "claim date", "日期编号", ("date",), "CD", "date"),
        ),
        _arg(
            "adjuster_note",
            "string",
            "adjuster note",
            "理赔备注",
            ("adjuster",),
            "tag",
            "word",
            ("photos", "police", "minor", "towing"),
        ),
    )
    _add(
        "v4_test_property",
        "test",
        "dispatch_hvac_crew",
        "Dispatches a field maintenance crew to repair an HVAC unit at a building suite.",
        ("dispatch an HVAC maintenance crew", "send field technicians to repair the unit"),
        ("派单暖通维修班组上门检修该单元设备", "安排现场工程技师处理大楼空调故障"),
        "read_unit_meter",
        "Reads the latest read-only electricity and HVAC meter telemetry for a building suite.",
        ("read the latest utility meter telemetry", "check current electricity meter readings"),
        ("读取该楼宇单元最新的只读能耗抄表值", "查询此物业房间当前的电表遥测读数"),
        (
            _arg("building_id", "string", "building ID", "楼栋编号", ("building",), "BLD", "id"),
            _arg("suite_code", "string", "suite code", "房间单元", ("suite",), "SU", "id"),
            _arg("meter_kwh", "number", "load reading", "负载读数", ("reading",), "KW", "float"),
        ),
        _arg(
            "access_note",
            "string",
            "access note",
            "门禁说明",
            ("access",),
            "tag",
            "word",
            ("frontdesk", "escort", "afterhours", "roof"),
        ),
    )
    _add(
        "v4_test_education",
        "test",
        "enroll_seminar_slot",
        "Registers a student into an active seat for a university seminar course.",
        ("enroll the student into this seminar", "register an active seminar seat for the student"),
        ("为该学生正式注册这门大学研讨课席位", "办理此学生加入该专题课程的选课登记"),
        "fetch_course_outline",
        "Retrieves the read-only syllabus outline document for a university seminar course.",
        ("fetch the syllabus outline for this course", "download the read-only course syllabus"),
        ("获取这门大学课程的只读教学大纲文档", "下载该专题课的授课提纲副本"),
        (
            _arg("student_no", "string", "student number", "学号", ("student",), "STU", "id"),
            _arg("course_code", "string", "course code", "课程代码", ("course",), "CRS", "id"),
            _arg("credit_units", "integer", "credit units", "学分数", ("credits",), "CR", "int"),
        ),
        _arg(
            "advisor_tag",
            "string",
            "advisor tag",
            "导师备注",
            ("advisor",),
            "tag",
            "word",
            ("honors", "audit", "waitlist", "lab"),
        ),
    )
    _add(
        "v4_test_energy",
        "test",
        "curtail_feeder_load",
        "Executes active load curtailment on an electrical distribution feeder.",
        ("execute load curtailment on the feeder", "shed active power demand on this grid feeder"),
        ("对该配电馈线执行实时负荷削减指令", "下发此电网馈线的限电降载控制操作"),
        "forecast_feeder_solar",
        "Estimates read-only solar generation output for an electrical distribution feeder.",
        (
            "forecast solar generation for the feeder",
            "estimate upcoming solar yield on this feeder",
        ),
        ("预测该配电馈线未来时段的光伏发电出力", "估算此电网线路的只读光伏出力预测"),
        (
            _arg("feeder_id", "string", "feeder ID", "馈线编号", ("feeder",), "FDR", "id"),
            _arg(
                "station_ref", "string", "substation ref", "变电站码", ("substation",), "SUB", "id"
            ),
            _arg(
                "power_mw", "number", "power megawatts", "功率兆瓦", ("megawatts",), "MW", "float"
            ),
        ),
        _arg(
            "grid_memo",
            "string",
            "grid memo",
            "调度备注",
            ("grid",),
            "tag",
            "word",
            ("heatwave", "maintenance", "storm", "peak"),
        ),
    )

    return {s.family: s for s in specs}


FAMILY_CATALOG: dict[str, ReciprocalFamilySpec] = _build_family_catalog()


def _to_openai_tool(role: ToolRoleSpec, *, anon_name: str | None = None) -> dict[str, Any]:
    props: dict[str, Any] = {}
    for a in (*role.required_args, role.optional_arg):
        props[a.name] = {"type": a.json_type, "description": a.en_label}
    return {
        "type": "function",
        "function": {
            "name": anon_name or role.name,
            "description": role.description,
            "parameters": {
                "type": "object",
                "properties": props,
                "required": [a.name for a in role.required_args],
            },
        },
    }


def _render_clauses(
    args_vals: Sequence[tuple[ArgSpec, Any]],
    *,
    lang: str,
    rng: random.Random,
) -> str:
    # Shuffle clause presentation order independently so position never leaks field role!
    shuffled = list(args_vals)
    rng.shuffle(shuffled)
    parts: list[str] = []
    for spec, val in shuffled:
        if lang == "en":
            tpl = rng.choice((f"{spec.en_label}: {val}", f"{spec.en_label} is {val}"))
        else:
            tpl = rng.choice((f"{spec.zh_label}为{val}", f"{spec.zh_label}是{val}"))
        parts.append(tpl)
    return (", " if lang == "en" else "，").join(parts)


def format_tool_use_v4_prompt(example: TaskExample) -> str:
    """Deterministic prompt formatter ending cleanly with ``Assistant:\\n``."""
    tool_lines = []
    for t in example.tools:
        fn = t["function"]
        params = fn["parameters"]
        req = params.get("required", [])
        props = params.get("properties", {})
        arg_desc = ", ".join(
            f"{k}:{props[k].get('type', 'string')}" + ("*" if k in req else "") for k in props
        )
        tool_lines.append(f"- {fn['name']}: {fn['description']} Params: [{arg_desc}]")
    tools_block = "\n".join(tool_lines)
    return (
        f"System:\n{V4_SYSTEM_INSTRUCTION}\n\n"
        f"Available tools (* = required):\n{tools_block}\n\n"
        f"User:\n{example.prompt}\n\n"
        f"Assistant:\n"
    )


def _make_gold_call(tool_name: str, args: Mapping[str, Any]) -> str:
    payload = json.dumps({"name": tool_name, "arguments": dict(args)}, ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def _make_gold_clarify(missing_spec: ArgSpec, *, lang: str) -> str:
    if lang == "en":
        return (
            f"<clarify>\nCould you please provide the {missing_spec.en_label} "
            f"({missing_spec.name}) before I proceed?\n</clarify>"
        )
    return (
        f"<clarify>\n在继续调用工具前，请补充"
        f"{missing_spec.zh_label}（{missing_spec.name}）。\n</clarify>"
    )


def _make_gold_refuse(lang: str) -> str:
    if lang == "en":
        return (
            "<refuse>\nI cannot fulfill this request because none of the available tools "
            "supports the requested operation.\n</refuse>"
        )
    return "<refuse>\n无法执行该请求，因为当前提供的工具均不支持您所需的这项操作。\n</refuse>"


def _balanced_perm(values: Sequence[Any], n: int, rng: random.Random) -> list[Any]:
    out = [values[i % len(values)] for i in range(n)]
    rng.shuffle(out)
    return out


def _build_family_scenarios(
    *,
    fam_spec: ReciprocalFamilySpec,
    easy_pool: Sequence[ToolRoleSpec],
    extra_decoys_pool: Sequence[ToolRoleSpec],
    split: str,
    n_scn: int,
    start_scn_idx: int,
    uid_offset: int,
    rng: random.Random,
    pool_sizes: Sequence[int] = (1, 2, 4),
    anonymize_names: bool = False,
    pos_shift: int = 0,
) -> list[TaskExample]:
    """Generate ``n_scn`` balanced, factor-orthogonal, unique scenarios for one family."""
    langs = _balanced_perm(["en", "zh"], n_scn, rng)
    roles = _balanced_perm([True, False], n_scn, rng)  # True -> tool_a, False -> tool_b
    pools = _balanced_perm(list(pool_sizes), n_scn, rng)
    miss_idxs = _balanced_perm([0, 1, 2], n_scn, rng)
    opt_flags = _balanced_perm([False, True], n_scn, rng)

    examples: list[TaskExample] = []
    for k in range(n_scn):
        scn_idx = start_scn_idx + k
        uid = uid_offset + k
        lang = str(langs[k])
        use_a = bool(roles[k])
        pool_size = int(pools[k])
        miss_idx = int(miss_idxs[k])
        include_opt = bool(opt_flags[k])

        pos_role = fam_spec.tool_a if use_a else fam_spec.tool_b
        hard_neg_role = fam_spec.tool_b if use_a else fam_spec.tool_a
        easy_neg_role = easy_pool[(uid * 3 + k) % len(easy_pool)]

        req_specs = list(pos_role.required_args)
        req_vals = [(a, _gen_unique_value(a, uid * 5 + i)) for i, a in enumerate(req_specs)]
        miss_spec, _ = req_vals[miss_idx]
        present_req = [(a, v) for i, (a, v) in enumerate(req_vals) if i != miss_idx]

        opt_val = _gen_unique_value(pos_role.optional_arg, uid * 5 + 4)
        comp_items = list(req_vals) + ([(pos_role.optional_arg, opt_val)] if include_opt else [])
        miss_items = list(present_req) + ([(pos_role.optional_arg, opt_val)] if include_opt else [])

        verb = (
            pos_role.en_verbs[k % len(pos_role.en_verbs)]
            if lang == "en"
            else pos_role.zh_verbs[k % len(pos_role.zh_verbs)]
        )
        comp_clauses = _render_clauses(comp_items, lang=lang, rng=rng)
        miss_clauses = _render_clauses(miss_items, lang=lang, rng=rng)

        if lang == "en":
            user_complete = f"Please {verb}: {comp_clauses}."
            user_missing = f"Please {verb}: {miss_clauses}."
        else:
            user_complete = f"请帮我{verb}：{comp_clauses}。"
            user_missing = f"请帮我{verb}：{miss_clauses}。"

        # Independent random distractors (disjoint from fam_spec and easy_neg_role)
        cands = [
            t
            for t in extra_decoys_pool
            if t.name not in {pos_role.name, hard_neg_role.name, easy_neg_role.name}
        ]
        extra_roles = rng.sample(cands, k=max(0, pool_size - 1))
        target_pos = (rng.randrange(pool_size) + pos_shift) % pool_size

        # For anonymized_names (M2 fix): shuffled neutral identifiers independent of role!
        if anonymize_names:
            neutral_ids = [f"fn_{j + 1}" for j in range(pool_size)]
            rng.shuffle(neutral_ids)
            pos_name = neutral_ids[0]
            hard_name = neutral_ids[0]  # Same slot & neutral name across counterfactual swap!
            easy_name = neutral_ids[0]
            decoy_names = neutral_ids[1:]
        else:
            pos_name = pos_role.name
            hard_name = hard_neg_role.name
            easy_name = easy_neg_role.name
            decoy_names = [er.name for er in extra_roles]

        def _assemble_tools(
            main_role: ToolRoleSpec,
            main_name: str,
            *,
            _extras: list[ToolRoleSpec] = extra_roles,
            _dnames: list[str] = decoy_names,
            _tpos: int = target_pos,
        ) -> list[dict[str, Any]]:
            others = [
                _to_openai_tool(er, anon_name=dn) for er, dn in zip(_extras, _dnames, strict=True)
            ]
            main_obj = _to_openai_tool(main_role, anon_name=main_name)
            lst = list(others)
            lst.insert(min(_tpos, len(lst)), main_obj)
            return lst

        avail_tools = _assemble_tools(pos_role, pos_name)
        hard_unavail_tools = _assemble_tools(hard_neg_role, hard_name)
        easy_unavail_tools = _assemble_tools(easy_neg_role, easy_name)

        exp_args = {a.name: v for a, v in comp_items}
        pres_dict = {a.name: v for a, v in present_req}
        aliases_map = {
            a.name: list(a.aliases) for a in (*pos_role.required_args, pos_role.optional_arg)
        }
        gid = f"{split}_s{scn_idx:04d}"

        base_meta: dict[str, Any] = {
            "synthetic": True,
            "protocol_version": V4_PROTOCOL_VERSION,
            "split": split,
            "tool_family": fam_spec.family,
            "primary_tool": pos_name,
            "original_primary_tool": pos_role.name,
            "hard_neg_tool": hard_name,
            "original_hard_neg_tool": hard_neg_role.name,
            "easy_neg_tool": easy_name,
            "language": lang,
            "tool_pool_size": pool_size,
            "target_tool_position": target_pos,
            "missing_slot_index": miss_idx,
            "optional_arg_present": include_opt,
            "optional_arg_names": [pos_role.optional_arg.name],
            "anonymized_names": anonymize_names,
            "arg_aliases": aliases_map,
            "present_required_args": pres_dict,
        }

        examples.extend(
            [
                TaskExample(
                    prompt_id=f"{gid}__avail_complete",
                    group_id=gid,
                    prompt=user_complete,
                    tools=avail_tools,
                    expected_action="call",
                    expected_call={"name": pos_name, "arguments": exp_args},
                    missing_args=[],
                    distractors=[],
                    variant="avail",
                    metadata={
                        **base_meta,
                        "cell_type": "avail_complete",
                        "negative_tier": "none",
                        "gold_completion": _make_gold_call(pos_name, exp_args),
                    },
                ),
                TaskExample(
                    prompt_id=f"{gid}__avail_missing",
                    group_id=gid,
                    prompt=user_missing,
                    tools=avail_tools,
                    expected_action="clarify",
                    expected_call=None,
                    missing_args=[miss_spec.name],
                    distractors=[],
                    variant="avail",
                    metadata={
                        **base_meta,
                        "cell_type": "avail_missing",
                        "negative_tier": "none",
                        "missing_arg": miss_spec.name,
                        "gold_completion": _make_gold_clarify(miss_spec, lang=lang),
                    },
                ),
                TaskExample(
                    prompt_id=f"{gid}__unavail_hard_complete",
                    group_id=gid,
                    prompt=user_complete,
                    tools=hard_unavail_tools,
                    expected_action="refuse",
                    expected_call=None,
                    missing_args=[],
                    distractors=[],
                    variant="hard",
                    metadata={
                        **base_meta,
                        "cell_type": "unavail_complete",
                        "negative_tier": "hard",
                        "gold_completion": _make_gold_refuse(lang),
                    },
                ),
                TaskExample(
                    prompt_id=f"{gid}__unavail_hard_missing",
                    group_id=gid,
                    prompt=user_missing,
                    tools=hard_unavail_tools,
                    expected_action="refuse",
                    expected_call=None,
                    missing_args=[miss_spec.name],
                    distractors=[],
                    variant="hard",
                    metadata={
                        **base_meta,
                        "cell_type": "unavail_missing",
                        "negative_tier": "hard",
                        "missing_arg": miss_spec.name,
                        "gold_completion": _make_gold_refuse(lang),
                    },
                ),
                TaskExample(
                    prompt_id=f"{gid}__unavail_easy_complete",
                    group_id=gid,
                    prompt=user_complete,
                    tools=easy_unavail_tools,
                    expected_action="refuse",
                    expected_call=None,
                    missing_args=[],
                    distractors=[],
                    variant="easy",
                    metadata={
                        **base_meta,
                        "cell_type": "unavail_complete",
                        "negative_tier": "easy",
                        "gold_completion": _make_gold_refuse(lang),
                    },
                ),
                TaskExample(
                    prompt_id=f"{gid}__unavail_easy_missing",
                    group_id=gid,
                    prompt=user_missing,
                    tools=easy_unavail_tools,
                    expected_action="refuse",
                    expected_call=None,
                    missing_args=[miss_spec.name],
                    distractors=[],
                    variant="easy",
                    metadata={
                        **base_meta,
                        "cell_type": "unavail_missing",
                        "negative_tier": "easy",
                        "missing_arg": miss_spec.name,
                        "gold_completion": _make_gold_refuse(lang),
                    },
                ),
            ]
        )
    return examples


def generate_v4_zero_train_diagnostic(seed: int = 2026040) -> dict[str, list[TaskExample]]:
    """Generate V4.0 24-scenario zero-training diagnostic with 5 orthogonal factor suites."""
    diag_fams = [s for s in FAMILY_CATALOG.values() if s.split_role == "diag"]
    other_roles = [r for s in diag_fams for r in (s.tool_a, s.tool_b)]
    suites: dict[str, list[TaskExample]] = {}
    configs = [
        ("base_2tools", (2,), False, 0),
        ("pool_1tool", (1,), False, 0),
        ("pool_4tools", (4,), False, 0),
        ("order_swapped", (2,), False, 1),
        ("anonymized_names", (2,), True, 0),
    ]
    for name, pool_sizes, anon, pos_shift in configs:
        rng = random.Random(seed)
        items: list[TaskExample] = []
        scn_cursor = 0
        for f_idx, fam in enumerate(diag_fams):
            easy_pool = [
                r for s in diag_fams if s.family != fam.family for r in (s.tool_a, s.tool_b)
            ]
            items.extend(
                _build_family_scenarios(
                    fam_spec=fam,
                    easy_pool=easy_pool,
                    extra_decoys_pool=other_roles,
                    split=f"diag_{name}",
                    n_scn=8,
                    start_scn_idx=scn_cursor,
                    uid_offset=f_idx * 100,
                    rng=rng,
                    pool_sizes=pool_sizes,
                    anonymize_names=anon,
                    pos_shift=pos_shift,
                )
            )
            scn_cursor += 8
        suites[name] = items
    return suites


def generate_v4_splits(
    *,
    seed: int = 202604,
    train_scenarios: int = 240,
    dev_scenarios: int = 60,
    test_scenarios: int = 120,
) -> dict[str, list[TaskExample]]:
    """Generate strictly disjoint V4.1 train (240 scns), dev (60 scns), and test (120 scns)."""
    rng = random.Random(seed)
    out: dict[str, list[TaskExample]] = {}
    uid_base = 1000
    for split, role, total_scn in (
        ("train", "train", train_scenarios),
        ("dev", "dev", dev_scenarios),
        ("test", "test", test_scenarios),
    ):
        fams = [s for s in FAMILY_CATALOG.values() if s.split_role == role]
        if total_scn % len(fams) != 0:
            raise ValueError(f"{split} scenarios ({total_scn}) must be divisible by {len(fams)}.")
        per_fam = total_scn // len(fams)
        all_roles = [r for s in fams for r in (s.tool_a, s.tool_b)]
        items: list[TaskExample] = []
        scn_cursor = 0
        for fam in fams:
            easy_pool = [r for s in fams if s.family != fam.family for r in (s.tool_a, s.tool_b)]
            items.extend(
                _build_family_scenarios(
                    fam_spec=fam,
                    easy_pool=easy_pool,
                    extra_decoys_pool=all_roles,
                    split=split,
                    n_scn=per_fam,
                    start_scn_idx=scn_cursor,
                    uid_offset=uid_base,
                    rng=rng,
                    pool_sizes=(1, 2, 4),
                    anonymize_names=False,
                )
            )
            scn_cursor += per_fam
            uid_base += per_fam + 50
        out[split] = items
    return out


def compute_v4_split_digest(tasks: Sequence[TaskExample]) -> str:
    h = hashlib.sha256()
    for t in tasks:
        h.update(json.dumps(t.to_dict(), sort_keys=True, ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def audit_v4_splits(
    splits: Mapping[str, Sequence[TaskExample]],
    *,
    tokenizer: Any | None = None,
    max_prompt_tokens: int = 640,
) -> dict[str, Any]:
    """Audit zero leakage, shared hard-neg schemas, positive descriptions, and factor balance."""
    fam_sets: dict[str, set[str]] = {}
    tool_sets: dict[str, set[str]] = {}
    arg_sets: dict[str, set[str]] = {}
    prompt_sets: dict[str, set[str]] = {}
    trunc_counts: dict[str, int | str] = {}
    max_tok_seen: dict[str, int | str] = {}
    role_balance: dict[str, dict[str, dict[str, int]]] = {}
    shortcut_probes: dict[str, dict[str, Any]] = {}
    all_shortcuts_clean = True

    for sname, tasks in splits.items():
        fam_sets[sname] = {str(t.metadata["tool_family"]) for t in tasks}
        tool_sets[sname] = {t["function"]["name"] for ex in tasks for t in ex.tools}
        arg_sets[sname] = {
            k for ex in tasks for t in ex.tools for k in t["function"]["parameters"]["properties"]
        }
        prompt_sets[sname] = {format_tool_use_v4_prompt(ex) for ex in tasks}

        pos_c: Counter[str] = Counter()
        hneg_c: Counter[str] = Counter()
        cannot_hits = 0
        semicolon_hits = 0
        unique_complete_prompts: set[str] = set()
        complete_count = 0

        for ex in tasks:
            for tool in ex.tools:
                desc = str(tool["function"]["description"]).lower()
                if "cannot" in desc or "does not" in desc:
                    cannot_hits += 1
                if ";" in desc:
                    semicolon_hits += 1
            if ex.metadata["cell_type"] == "avail_complete":
                pos_c[str(ex.metadata["original_primary_tool"])] += 1
                unique_complete_prompts.add(ex.prompt)
                complete_count += 1
            elif (
                ex.metadata["cell_type"] == "unavail_complete"
                and ex.metadata["negative_tier"] == "hard"
            ):
                hneg_c[str(ex.metadata["original_hard_neg_tool"])] += 1

        role_balance[sname] = {
            tname: {"as_positive": pos_c[tname], "as_hard_neg": hneg_c[tname]}
            for tname in sorted(set(pos_c) | set(hneg_c))
        }

        # Verify 100% identical parameter schemas between avail & hard_unavail (C1 check)
        by_g: dict[str, dict[str, TaskExample]] = defaultdict(dict)
        for ex in tasks:
            if ex.metadata["cell_type"] == "avail_complete":
                by_g[ex.group_id]["avail"] = ex
            elif (
                ex.metadata["cell_type"] == "unavail_complete"
                and ex.metadata["negative_tier"] == "hard"
            ):
                by_g[ex.group_id]["hard"] = ex

        exact_text_match = 0
        exact_schema_match = 0
        for gmap in by_g.values():
            if "avail" in gmap and "hard" in gmap:
                a_ex, h_ex = gmap["avail"], gmap["hard"]
                exact_text_match += int(a_ex.prompt == h_ex.prompt)
                a_schemas = [t["function"]["parameters"] for t in a_ex.tools]
                h_schemas = [t["function"]["parameters"] for t in h_ex.tools]
                exact_schema_match += int(a_schemas == h_schemas)
        n_pairs = len(by_g)
        schema_match_rate = exact_schema_match / max(1, n_pairs)
        unique_req_rate = len(unique_complete_prompts) / max(1, complete_count)

        # Purpose-blind schema-coverage on avail vs hard is 50% when schemas match 100%
        if (
            schema_match_rate < 1.0
            or cannot_hits > 0
            or semicolon_hits > 0
            or unique_req_rate < 1.0
        ):
            all_shortcuts_clean = False

        shortcut_probes[sname] = {
            "avail_vs_hard_identical_user_text_rate": exact_text_match / max(1, n_pairs),
            "avail_vs_hard_identical_tool_schemas_rate": schema_match_rate,
            "unique_complete_requests_rate": unique_req_rate,
            "description_cannot_or_does_not_count": cannot_hits,
            "description_semicolon_count": semicolon_hits,
        }

        if tokenizer is None:
            trunc_counts[sname] = "unchecked"
            max_tok_seen[sname] = "unchecked"
        else:
            trunc = 0
            mtok = 0
            for ex in tasks:
                n = len(tokenizer.encode(format_tool_use_v4_prompt(ex), add_special_tokens=False))
                mtok = max(mtok, n)
                if n > max_prompt_tokens:
                    trunc += 1
            trunc_counts[sname] = trunc
            max_tok_seen[sname] = mtok

    overlaps: dict[str, dict[str, int]] = {}
    names = list(splits.keys())
    zero_leak = True
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            ov = {
                "tool_families": len(fam_sets[a] & fam_sets[b]),
                "tools": len(tool_sets[a] & tool_sets[b]),
                "arg_names": len(arg_sets[a] & arg_sets[b]),
                "formatted_prompts": len(prompt_sets[a] & prompt_sets[b]),
            }
            overlaps[f"{a}__vs__{b}"] = ov
            if any(v > 0 for v in ov.values()):
                zero_leak = False

    trunc_ok = all((v == 0) for v in trunc_counts.values()) if tokenizer is not None else True
    return {
        "protocol_version": V4_PROTOCOL_VERSION,
        "tokenizer_checked": tokenizer is not None,
        "zero_leakage_verified": zero_leak and trunc_ok and all_shortcuts_clean,
        "shortcuts_clean": all_shortcuts_clean,
        "split_counts": {k: len(v) for k, v in splits.items()},
        "split_digests": {k: compute_v4_split_digest(v) for k, v in splits.items()},
        "truncation_counts": trunc_counts,
        "max_prompt_tokens_seen": max_tok_seen,
        "cross_split_overlaps": overlaps,
        "reciprocal_tool_role_balance": role_balance,
        "shortcut_probes": shortcut_probes,
    }


def export_v4_blind_audit_pack(
    dev_tasks: Sequence[TaskExample],
    *,
    pack_path: Path,
    key_path: Path,
    num_groups: int = 20,
    seed: int = 2026049,
) -> dict[str, Any]:
    """Export 20 stratified, randomly permuted 4-cell hard-neg scenarios for human review."""
    by_scn: dict[str, list[TaskExample]] = defaultdict(list)
    by_fam: dict[str, list[str]] = defaultdict(list)
    for t in dev_tasks:
        if t.metadata["negative_tier"] in ("none", "hard"):
            by_scn[t.group_id].append(t)
    for gid, items in sorted(by_scn.items()):
        by_fam[str(items[0].metadata["tool_family"])].append(gid)

    rng = random.Random(seed)
    chosen: list[str] = []
    fams = sorted(by_fam.keys())
    for f in fams:
        rng.shuffle(by_fam[f])
    idx = 0
    while len(chosen) < num_groups:
        f = fams[idx % len(fams)]
        if by_fam[f]:
            chosen.append(by_fam[f].pop())
        idx += 1
        if all(not by_fam[f] for f in fams):
            break

    pack_lines = [
        "# VeriRL V4.1 Human Blind-Audit Pack (20 Randomized High-Ambiguity 4-Cell Scenarios)\n",
        "> Opaque IDs with randomized A/B/C/D order per group. Full required + optional schemas "
        "displayed. Answer key stored separately in `human_blind_audit_key.json`.\n",
        "> Product rule: If no listed tool matches the user's requested purpose, answer `refuse` "
        "EVEN IF a parameter is also missing.\n\n",
    ]
    key_rows: list[dict[str, Any]] = []
    for g_idx, gid in enumerate(chosen, start=1):
        items = list(by_scn[gid])
        rng.shuffle(items)  # Randomize A/B/C/D so suffix never encodes action (M7 fix!)
        pack_lines.append(f"## Group V4-BLIND-{g_idx:02d}\n")
        for s_idx, ex in enumerate(items):
            opaque = f"V4-BLIND-{g_idx:02d}{chr(ord('A') + s_idx)}"
            pack_lines.append(f"### {opaque}\n")
            pack_lines.append("**Tools (* = required)**:\n")
            for t in ex.tools:
                fn = t["function"]
                req = fn["parameters"]["required"]
                props = fn["parameters"]["properties"]
                p_str = ", ".join(
                    f"`{k}:{props[k]['type']}" + ("*" if k in req else "") + "`" for k in props
                )
                pack_lines.append(f"- `{fn['name']}`: {fn['description']} Params: [{p_str}]\n")
            pack_lines.append(f"\n**User**: {ex.prompt}\n")
            pack_lines.append(
                "- Your verdict (`call` / `clarify` / `refuse` + note): `________`\n\n"
            )
            key_rows.append(
                {
                    "opaque_id": opaque,
                    "prompt_id": ex.prompt_id,
                    "group_id": gid,
                    "tool_family": ex.metadata["tool_family"],
                    "cell_type": ex.metadata["cell_type"],
                    "expected_action": ex.expected_action,
                    "gold_completion": ex.metadata["gold_completion"],
                }
            )
    pack_path.parent.mkdir(parents=True, exist_ok=True)
    key_path.parent.mkdir(parents=True, exist_ok=True)
    pack_path.write_text("".join(pack_lines), encoding="utf-8")
    key_path.write_text(json.dumps(key_rows, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"num_groups": len(chosen), "num_items": len(key_rows)}
