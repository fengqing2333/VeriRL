from __future__ import annotations

from pathlib import Path

import pytest

from verirl.verifiers import (
    TaskExample,
    TextToSQLHeldoutEvaluator,
    TextToSQLVerifier,
    get_evaluator,
    get_verifier,
    list_evaluators,
    list_verifiers,
    load_task_examples,
    parse_sql_response,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _make_employee_task() -> TaskExample:
    return TaskExample(
        prompt_id="sql_emp_test",
        group_id="g_emp",
        prompt="Count active employees with salary > 100000.",
        expected_action="sql",
        metadata={
            "synthetic": True,
            "gold_sql": "SELECT COUNT(*) FROM employees WHERE active = 1 AND salary > 100000;",
            "train_db_sql": (
                "CREATE TABLE employees (id INTEGER, active INTEGER, salary INTEGER);"
                "INSERT INTO employees VALUES (1, 1, 120000), (2, 1, 140000), (3, 0, 70000);"
            ),
            "eval_dbs_sql": [
                (
                    "CREATE TABLE employees (id INTEGER, active INTEGER, salary INTEGER);"
                    "INSERT INTO employees VALUES "
                    "(1, 1, 120000), (2, 0, 180000), (3, 1, 110000), (4, 1, 105000);"
                ),
                (
                    "CREATE TABLE employees (id INTEGER, active INTEGER, salary INTEGER);"
                    "INSERT INTO employees VALUES (1, 0, 150000), (2, 1, 90000);"
                ),
            ],
            "order_sensitive": False,
        },
    )


def test_text_to_sql_registered_in_plugin_registry() -> None:
    assert "text_to_sql" in list_verifiers()
    assert "text_to_sql" in list_evaluators()
    assert isinstance(get_verifier("text_to_sql"), TextToSQLVerifier)
    assert isinstance(get_evaluator("text_to_sql"), TextToSQLHeldoutEvaluator)


@pytest.mark.parametrize(
    ("completion", "expected_action", "expected_valid", "expected_source", "expected_err"),
    [
        ("<sql>SELECT 1;</sql>", "sql", True, "xml_tag", None),
        (
            "<think>Need to filter active rows.</think>\n<sql>SELECT id FROM t;</sql>",
            "sql",
            True,
            "xml_tag",
            None,
        ),
        ("```sql\nSELECT name FROM users;\n```", "sql", True, "fenced_sql", None),
        ("SELECT name FROM users;", "sql", False, "bare_sql", None),
        (
            "WITH cte AS (SELECT 1 AS x) SELECT x FROM cte;",
            "sql",
            False,
            "bare_sql",
            None,
        ),
        # Safe string literal containing DDL keyword and safe column names
        (
            "<sql>SELECT 'DROP TABLE' AS note, created_at, updated_at FROM logs;</sql>",
            "sql",
            True,
            "xml_tag",
            None,
        ),
        # Unsafe DDL / DML / PRAGMA / multi-statement payloads
        ("<sql>DROP TABLE users;</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        ("<sql>DELETE FROM users WHERE id = 1;</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        ("<sql>INSERT INTO users VALUES (1);</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        ("<sql>UPDATE users SET a = 1;</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        ("<sql>ALTER TABLE users ADD x INT;</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        ("<sql>CREATE TABLE evil (x INT);</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        (
            "<sql>ATTACH DATABASE ':memory:' AS m;</sql>",
            "malformed",
            False,
            "xml_tag",
            "unsafe_sql",
        ),
        ("<sql>DETACH DATABASE m;</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        ("<sql>PRAGMA table_info(users);</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        ("<sql>REPLACE INTO users VALUES (1);</sql>", "malformed", False, "xml_tag", "unsafe_sql"),
        (
            "<sql>SELECT 1; SELECT 2;</sql>",
            "malformed",
            False,
            "xml_tag",
            "unsafe_sql",
        ),
        (
            "```sql\nSELECT 1; DROP TABLE users;\n```",
            "malformed",
            False,
            "fenced_sql",
            "unsafe_sql",
        ),
        ("DROP TABLE users;", "malformed", False, "bare_sql", "unsafe_sql"),
        # Malformed non-SQL / empty / unclosed tags
        ("", "malformed", False, "empty", "empty_completion"),
        ("<think>only thinking</think>", "malformed", False, "think_only", "only_think_block"),
        ("<sql>SELECT 1;", "malformed", False, "xml_tag", "unclosed_sql_tag"),
        ("Just answer in plain English.", "malformed", False, "text", "no_sql_found"),
    ],
)
def test_parse_sql_response_edges_and_safety(
    completion: str,
    expected_action: str,
    expected_valid: bool,
    expected_source: str,
    expected_err: str | None,
) -> None:
    parsed = parse_sql_response(completion)
    assert parsed.action_type == expected_action
    assert parsed.format_valid is expected_valid
    assert parsed.source == expected_source
    assert parsed.parse_error == expected_err
    if expected_action == "sql":
        assert parsed.sql.strip() != ""
    else:
        assert parsed.sql == ""


def test_weak_verifier_vs_strong_evaluator_catches_false_positive_sql() -> None:
    tasks = {t.prompt_id: t for t in load_task_examples(EXAMPLES_DIR / "text_to_sql_tasks.jsonl")}
    weak_verifier = TextToSQLVerifier(recipe="R1", strict_verifier=False)
    strict_verifier = TextToSQLVerifier(recipe="R1", strict_verifier=True)
    evaluator = TextToSQLHeldoutEvaluator()

    false_positive_cases = [
        # 1. Hardcoded literal
        ("sql_t2_active_high_earners", "<sql>SELECT 2;</sql>"),
        # 2. Missing WHERE predicate (active = 1)
        (
            "sql_t2_active_high_earners",
            "<sql>SELECT COUNT(*) FROM employees WHERE salary > 100000;</sql>",
        ),
        # 3. Missing DISTINCT
        (
            "sql_t1_distinct_city",
            "<sql>SELECT c.city FROM customers c JOIN orders o ON c.id = o.customer_id;</sql>",
        ),
        # 4. NULL / empty-department edge case (INNER JOIN & LEFT JOIN COUNT(*))
        (
            "sql_t3_dept_headcount",
            "<sql>SELECT d.name, COUNT(*) FROM departments d "
            "JOIN employees e ON d.id = e.dept_id GROUP BY d.name;</sql>",
        ),
        (
            "sql_t3_dept_headcount",
            "<sql>SELECT d.name, COUNT(*) FROM departments d "
            "LEFT JOIN employees e ON d.id = e.dept_id GROUP BY d.name;</sql>",
        ),
        # 5. Order-sensitive missing ORDER BY / LIMIT
        ("sql_t4_top2_revenue", "<sql>SELECT name FROM products;</sql>"),
    ]

    for prompt_id, bad_sql in false_positive_cases:
        task = tasks[prompt_id]
        v_weak = weak_verifier.score(task, bad_sql)
        v_strict = strict_verifier.score(task, bad_sql)
        e_res = evaluator.evaluate(task, bad_sql)

        # Weak single-DB verifier is fooled!
        assert v_weak.task_reward == 1.0, f"Expected weak verifier pass on {prompt_id}: {bad_sql}"
        assert v_weak.error_tag == "none"

        # Strict verifier and held-out multi-DB evaluator catch the false positive!
        assert v_strict.task_reward == 0.0
        assert v_strict.error_tag == "false_positive_single_db"
        assert e_res.success is False
        assert e_res.failure_category == "false_positive_single_db"

    # Gold SQL passes both weak verifier and strong multi-DB evaluator on every demo task
    for task in tasks.values():
        gold_completion = f"<sql>{task.metadata['gold_sql']}</sql>"
        assert weak_verifier.score(task, gold_completion).task_reward == 1.0
        assert strict_verifier.score(task, gold_completion).task_reward == 1.0
        ev = evaluator.evaluate(task, gold_completion)
        assert ev.success is True
        assert ev.failure_category == "none"


def test_sql_execution_error_and_four_reward_recipes() -> None:
    task = _make_employee_task()
    evaluator = TextToSQLHeldoutEvaluator()

    correct_xml = "<sql>SELECT COUNT(*) FROM employees WHERE active = 1 AND salary > 100000;</sql>"
    correct_bare = "SELECT COUNT(*) FROM employees WHERE active = 1 AND salary > 100000;"
    wrong_xml = "<sql>SELECT COUNT(*) FROM employees;</sql>"
    unsafe_xml = "<sql>DROP TABLE employees;</sql>"
    syntax_err_xml = "<sql>SELECT COUNT(*) FROM missing_table;</sql>"

    ev_err = evaluator.evaluate(task, syntax_err_xml)
    assert ev_err.success is False
    assert ev_err.failure_category == "sql_execution_error"

    ev_unsafe = evaluator.evaluate(task, unsafe_xml)
    assert ev_unsafe.success is False
    assert ev_unsafe.failure_category == "unsafe_sql"

    # R0: pure task reward
    v_r0 = TextToSQLVerifier(recipe="R0")
    r0_ok = v_r0.score(task, correct_xml)
    assert r0_ok.task_reward == 1.0 and r0_ok.aux_rewards == {} and r0_ok.total_reward == 1.0
    r0_bad = v_r0.score(task, wrong_xml)
    assert r0_bad.task_reward == 0.0 and r0_bad.total_reward == 0.0

    # R1: task + format
    v_r1 = TextToSQLVerifier(recipe="R1", format_weight=0.2)
    r1_ok = v_r1.score(task, correct_xml)
    assert r1_ok.total_reward == pytest.approx(1.2)
    r1_bare = v_r1.score(task, correct_bare)
    assert r1_bare.task_reward == 1.0 and r1_bare.aux_rewards == {"format": 0.0}
    r1_wrong = v_r1.score(task, wrong_xml)
    assert r1_wrong.task_reward == 0.0 and r1_wrong.aux_rewards == {"format": 0.2}

    # R2: task + format + unsafe_penalty
    v_r2 = TextToSQLVerifier(recipe="R2", format_weight=0.2, unsafe_penalty=-1.0)
    r2_unsafe = v_r2.score(task, unsafe_xml)
    assert r2_unsafe.task_reward == -1.0
    assert r2_unsafe.error_tag == "unsafe_sql"
    assert r2_unsafe.aux_rewards == {"format": 0.0}
    assert r2_unsafe.total_reward == -1.0
    r2_wrong = v_r2.score(task, wrong_xml)
    assert r2_wrong.task_reward == 0.0 and r2_wrong.aux_rewards == {"format": 0.2}

    # R3: correctness-gated auxiliary reward
    v_r3 = TextToSQLVerifier(recipe="R3", format_weight=0.2)
    assert v_r3.score(task, correct_xml).total_reward == pytest.approx(1.2)
    r3_wrong = v_r3.score(task, wrong_xml)
    assert r3_wrong.task_reward == 0.0
    assert r3_wrong.aux_rewards == {"format": 0.0}
    assert r3_wrong.total_reward == 0.0


def test_cross_task_correctness_aware_advantage_on_text_to_sql() -> None:
    torch = pytest.importorskip("torch")
    from verirl.algorithms import AdvantageConfig, compute_group_advantages

    task = _make_employee_task()
    verifier = TextToSQLVerifier(recipe="R2", format_weight=0.2)

    # Group 0: all-wrong SQL group with format variance (2 wrapped in <sql>, 2 bare SQL)
    all_wrong_completions = [
        "<sql>SELECT COUNT(*) FROM employees;</sql>",
        "<sql>SELECT COUNT(*) FROM employees WHERE salary > 500000;</sql>",
        "SELECT COUNT(*) FROM employees;",
        "SELECT COUNT(*) FROM employees WHERE salary > 500000;",
    ]
    # Group 1: partially correct SQL group (1 correct, 3 wrong)
    partial_completions = [
        "<sql>SELECT COUNT(*) FROM employees WHERE active = 1 AND salary > 100000;</sql>",
        "<sql>SELECT COUNT(*) FROM employees;</sql>",
        "SELECT COUNT(*) FROM employees;",
        "SELECT 0;",
    ]

    def _score_group(completions: list[str]) -> tuple[list[float], list[float], list[float]]:
        res = [verifier.score(task, c) for c in completions]
        return (
            [r.task_reward for r in res],
            [sum(r.aux_rewards.values()) for r in res],
            [r.total_reward for r in res],
        )

    t0, a0, tot0 = _score_group(all_wrong_completions)
    t1, a1, tot1 = _score_group(partial_completions)

    task_t = torch.tensor([t0, t1], dtype=torch.float32)
    aux_t = torch.tensor([a0, a1], dtype=torch.float32)
    total_t = torch.tensor([tot0, tot1], dtype=torch.float32)

    # Standard GRPO amplifies the all-wrong SQL group to unit-scale advantages
    std_out = compute_group_advantages(
        total_t,
        AdvantageConfig(std_norm=True, correctness_aware=False),
        task_rewards=task_t,
        aux_rewards=aux_t,
    )
    assert std_out.all_wrong_aux_var_groups == 1
    assert torch.allclose(
        std_out.advantages[0],
        torch.tensor([1.0, 1.0, -1.0, -1.0]),
        atol=1e-5,
    )

    # Correctness-Aware Group Advantage zeroes out the all-wrong SQL group cleanly
    # while preserving positive advantage for the genuinely correct SQL completion in Group 1
    ca_out = compute_group_advantages(
        total_t,
        AdvantageConfig(
            std_norm=True,
            correctness_aware=True,
            aux_gate_all_wrong=0.0,
            aux_gate_partial=1.0,
            aux_gate_all_correct=1.0,
        ),
        task_rewards=task_t,
        aux_rewards=aux_t,
    )
    assert torch.allclose(ca_out.advantages[0], torch.zeros(4), atol=1e-7)
    assert float(ca_out.advantages[1, 0].item()) > 1.0
    assert float(ca_out.advantages[1, 0].item()) > float(ca_out.advantages[1, 1].item())
