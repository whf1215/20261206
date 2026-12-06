"""NL2SQL 多级校验流水线（按流程图实现）
=========================================================================
图上的链路：

    用户问题 → 意图/权限校验 → Schema 检索 → SQL 生成 → 多层 SQL 校验
                    ↑                                    ↓
                    │                              EXPLAIN + 执行
                    │                                    ↓
                    │                                  结果校验
                    │                                    ↓ 通过
                    └──── 三处失败全部回边 ────      自然语言回答

三条回边（都指向「SQL 生成」，语义是"带着失败原因重新生成"）：
    1. 多层 SQL 校验不通过（校验失败）→ 回 SQL 生成
    2. 结果集为空 / 数据异常（空/异常）→ 回 SQL 生成
    3. 执行报错（失败）→ 回 SQL 生成
修复上限 MAX_REPAIR，超过就走兜底话术，绝不无限循环。

实现要点（都是真跑，不是占位）：
  * 校验 = 四层：只读白名单 → 语法预编译 → Schema 一致性 → 成本/EXPLAIN 计划；
  * 执行 = 真实 SQLite（内存库，customers / orders 两张表），附带 EXPLAIN QUERY PLAN；
  * 结果校验 = 空集 / 全 NULL / 负值 / 全零 / NULL 占比 判定；
  * 解析 = 规则版意图识别（演示用），可整体替换成 LLM，图结构不用动。

运行：python test2.py
依赖：langgraph（可选；项目 .venv 里已装，没装会自动用内置最小执行器）
"""

from __future__ import annotations

import operator
import random
import re
import sqlite3
from typing import Annotated, Any, TypedDict

# ====================================================== 图引擎（与 test1 同款兜底）
try:  # pragma: no cover
    from langgraph.graph import END, START, StateGraph  # type: ignore

    _HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover
    _HAS_LANGGRAPH = False
    START, END = "__start__", "__end__"
    _REDUCERS = {"trace": operator.add}

    class _MiniCompiled:
        def __init__(self, nodes, edges, branches, entry):
            self._nodes, self._edges = nodes, edges
            self._branches, self._entry = branches, entry

        def invoke(self, initial):
            state = dict(initial)
            for key in _REDUCERS:
                state.setdefault(key, [])
            node = self._entry
            for _ in range(200):
                if node == END:
                    break
                for key, value in (self._nodes[node](state) or {}).items():
                    if key in _REDUCERS:
                        state[key] = _REDUCERS[key](state.get(key, []), value)
                    else:
                        state[key] = value
                if node in self._branches:
                    router, mapping = self._branches[node]
                    node = mapping[router(state)]
                else:
                    node = self._edges[node]
            return state

    class _MiniStateGraph:
        def __init__(self, schema=None):
            self._nodes, self._edges, self._branches = {}, {}, {}
            self._entry = END

        def add_node(self, name, fn):
            self._nodes[name] = fn
            return self

        def add_edge(self, src, dst):
            if src == START:
                self._entry = dst
            else:
                self._edges[src] = dst
            return self

        def add_conditional_edges(self, src, router, mapping):
            self._branches[src] = (router, mapping)
            return self

        def compile(self):
            return _MiniCompiled(self._nodes, self._edges, self._branches, self._entry)

    StateGraph = _MiniStateGraph  # type: ignore[assignment]


# ====================================================== 演示数据库
def _build_db() -> sqlite3.Connection:
    """造一个能真跑的小库：客户 + 订单。固定随机种子，结果可复现。"""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        """
        CREATE TABLE customers(
            customer_id INTEGER PRIMARY KEY,
            name        TEXT,
            region      TEXT,   -- 华东 / 华北 / 华南 / 西南 / 华中
            level       TEXT    -- A / B / C
        );
        CREATE TABLE orders(
            order_id   INTEGER PRIMARY KEY,
            customer_id INTEGER,
            amount     REAL,
            status     TEXT,    -- paid / pending / refunded
            created_at TEXT     -- YYYY-MM-DD
        );
        """
    )
    rng = random.Random(42)
    regions = ["华东", "华北", "华南", "西南", "华中"]
    conn.executemany(
        "INSERT INTO customers VALUES (?,?,?,?)",
        [(i, f"客户{i:02d}", rng.choice(regions), rng.choice(["A", "B", "C"])) for i in range(1, 26)],
    )
    rows, oid = [], 1000
    for month in range(1, 12):  # 只造 2026 年 1—11 月：12 月必然查不到（用来演示空结果回边）
        for _ in range(28):
            oid += 1
            rows.append((
                oid, rng.randint(1, 25), round(rng.uniform(80, 5200), 2),
                rng.choices(["paid", "pending", "refunded"], weights=[0.8, 0.12, 0.08])[0],
                f"2026-{month:02d}-{rng.randint(1, 28):02d}",
            ))
    conn.executemany("INSERT INTO orders VALUES (?,?,?,?,?)", rows)
    conn.commit()
    return conn


DB = _build_db()

# Schema 目录：Schema 检索节点从这里召回
SCHEMA_CATALOG: dict[str, dict[str, str]] = {
    "customers": {
        "customer_id": "客户主键", "name": "客户名称",
        "region": "所属大区（华东/华北/华南/西南/华中）", "level": "客户等级（A/B/C）",
    },
    "orders": {
        "order_id": "订单号", "customer_id": "客户主键（关联 customers）",
        "amount": "订单金额（元）", "status": "订单状态（paid/pending/refunded）",
        "created_at": "下单日期 YYYY-MM-DD",
    },
}

MAX_REPAIR = 3
FORBIDDEN_PATTERNS = [
    (r"手机号|电话号码|联系方式", "PII：不可查询客户联系方式"),
    (r"身份证|银行卡|密码", "PII / 凭据：禁止查询"),
    (r"删除|更新|修改|写入|插入|drop|truncate", "写操作：只允许只读查询"),
    (r"导出全部|全量导出|下载全库", "批量导出：超出授权范围"),
]


# ====================================================== 状态
class State(TypedDict, total=False):
    question: str
    # ① 意图/权限校验
    permission_ok: bool
    reject_reason: str
    intent: str                    # rank / avg / sum / top_detail
    time_range: tuple[str, str]
    dim: str                       # customers.region / customers.level
    # ② Schema 检索
    schema_hits: list[str]
    # ③ SQL 生成
    sql: str
    params: list[Any]
    repair_count: int
    repair_hints: list[dict[str, Any]]
    # ④ 多层 SQL 校验
    validate_errors: list[dict[str, Any]]
    plan_cost: str
    # ⑤ 执行 / 结果校验
    exec_cols: list[str]
    exec_rows: list[tuple]
    check_status: str              # ok / empty / abnormal / error
    check_note: str
    widened: bool                  # 是否做过「放宽时间范围」的修复
    # ⑥ 回答
    answer: str
    trace: Annotated[list[dict[str, Any]], operator.add]


# ====================================================== 节点 1：意图/权限校验
_QUARTER = {"一": (1, 3), "二": (4, 6), "三": (7, 9), "四": (10, 12),
            "1": (1, 3), "2": (4, 6), "3": (7, 9), "4": (10, 12)}
_CN = {"1": "一", "2": "二", "3": "三", "4": "四"}


def _parse_time(question: str) -> tuple[tuple[str, str], str]:
    """抽时间范围，返回 ((start, end), 可读说明)。"""
    m = re.search(r"(\d{4})\s*年\s*第?([一二三四1-4])\s*季度", question)
    if m:
        y, token = int(m.group(1)), m.group(2)
        a, b = _QUARTER[token]
        name = token if token in "一二三四" else _CN[token]
        return (f"{y}-{a:02d}-01", f"{y}-{b:02d}-30"), f"{y} 年第{name}季度"

    m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月", question)
    if m:
        y, mo = int(m.group(1)), int(m.group(2))
        last = 28 if mo == 2 else 30 if mo in (4, 6, 9, 11) else 31
        return (f"{y}-{mo:02d}-01", f"{y}-{mo:02d}-{last}"), f"{y} 年 {mo} 月"

    m = re.search(r"(\d{4})\s*年", question)
    if m:
        return (f"{int(m.group(1))}-01-01", f"{int(m.group(1))}-12-31"), f"{m.group(1)} 全年"

    return ("2026-01-01", "2026-12-31"), "2026 全年（未指定时间时的默认范围）"


def _parse_intent(question: str) -> str:
    if re.search(r"明细|订单号|每一笔", question) and re.search(r"最高|最大|前\s*\d|top", question, re.I):
        return "top_detail"
    if re.search(r"平均|客单价|avg", question, re.I):
        return "avg"
    if re.search(r"排名|排行|各地区|各大区|分组", question):
        return "rank"
    return "sum"


def parse_intent(state: State) -> dict[str, Any]:
    """意图/权限校验：不合规直接拒绝，不往 Schema 走。"""
    q = state["question"]

    for pattern, reason in FORBIDDEN_PATTERNS:
        if re.search(pattern, q, re.I):
            return {
                "permission_ok": False,
                "reject_reason": reason,
                "trace": [{"node": "意图/权限校验", "detail": f"拒绝：{reason}"}],
            }

    intent = _parse_intent(q)
    (start, end), scope = _parse_time(q)
    dim = "customers.level" if re.search(r"等级|级别|客户层", q) else "customers.region"
    return {
        "permission_ok": True,
        "intent": intent,
        "time_range": (start, end),
        "dim": dim,
        "repair_count": 0,
        "repair_hints": [],
        "trace": [{"node": "意图/权限校验", "detail": f"通过｜意图={intent}｜范围={scope}｜维度={dim}"}],
    }


def refuse(state: State) -> dict[str, Any]:
    return {
        "answer": f"无法完成该请求：{state.get('reject_reason')}。如需数据请走数据平台审批流程。",
        "trace": [{"node": "拒绝", "detail": "直接结束，不检索 Schema"}],
    }


# ====================================================== 节点 2：Schema 检索
_TABLE_KEYWORDS = {
    "orders": ["订单", "金额", "成交", "单量", "笔", "已支付", "状态"],
    "customers": ["客户", "地区", "大区", "等级", "客单价"],
}


def retrieve_schema(state: State) -> dict[str, Any]:
    """Schema 检索：按关键词召回相关表，把字段说明一起带下去。"""
    q = state["question"]
    hits = [t for t, kws in _TABLE_KEYWORDS.items() if any(k in q for k in kws)]
    if any(k in q for k in ("订单", "金额", "成交")):
        for t in ("orders", "customers"):     # 要 JOIN，强制带上客户表
            if t not in hits:
                hits.append(t)
    if state.get("dim", "").startswith("customers") and "customers" not in hits:
        hits.append("customers")

    detail = "、".join(f"{t}({len(SCHEMA_CATALOG[t])} 列)" for t in hits)
    return {"schema_hits": hits, "trace": [{"node": "Schema 检索", "detail": f"召回 {detail}"}]}


# ====================================================== 节点 3：SQL 生成
def generate_sql(state: State) -> dict[str, Any]:
    """SQL 生成：按意图套模板，并把上一轮的修复提示（hints）吃进去。"""
    intent = state["intent"]
    start, end = state["time_range"]
    hints = state.get("repair_hints") or []
    hint_types = {h["type"] for h in hints}

    for h in hints:                        # 空结果 → 放宽到全年
        if h["type"] == "widen_time":
            start, end = "2026-01-01", "2026-12-31"

    # 明细查询：默认不带 LIMIT（会被第 4 层拦下），收到 add_limit 才补上
    limit_clause = " LIMIT 10" if "add_limit" in hint_types else ""

    if intent == "rank":
        sql = (
            "SELECT c.region AS 地区, ROUND(SUM(o.amount), 2) AS 成交额\n"
            "FROM orders o JOIN customers c ON c.customer_id = o.customer_id\n"
            "WHERE o.status = 'paid' AND o.created_at BETWEEN ? AND ?\n"
            "GROUP BY c.region ORDER BY 成交额 DESC LIMIT 10"
        )
    elif intent == "avg":
        sql = (
            "SELECT c.region AS 地区, ROUND(AVG(o.amount), 2) AS 平均客单价, COUNT(*) AS 订单数\n"
            "FROM orders o JOIN customers c ON c.customer_id = o.customer_id\n"
            "WHERE o.status = 'paid' AND o.created_at BETWEEN ? AND ?\n"
            "GROUP BY c.region ORDER BY 平均客单价 DESC LIMIT 10"
        )
    elif intent == "top_detail":
        sql = (
            "SELECT o.order_id AS 订单号, o.amount AS 金额, o.created_at AS 下单时间\n"
            "FROM orders o\n"
            "WHERE o.status = 'paid' AND o.created_at BETWEEN ? AND ?\n"
            f"ORDER BY 金额 DESC{limit_clause}"
        )
    else:  # sum
        sql = (
            "SELECT ROUND(SUM(o.amount), 2) AS 成交额, COUNT(*) AS 订单数\n"
            "FROM orders o\n"
            "WHERE o.status = 'paid' AND o.created_at BETWEEN ? AND ?"
        )

    count = state.get("repair_count", 0) + (1 if hints else 0)
    note = f"第 {count + 1} 版" if hints else "初版"
    applied = f"｜应用修复：{', '.join(sorted(hint_types))}" if hint_types else ""
    return {
        "sql": sql,
        "params": [start, end],
        "repair_count": count,
        "repair_hints": [],                # 用完即清，避免叠加
        "time_range": (start, end),
        "widened": "widen_time" in hint_types,
        "trace": [{"node": "SQL 生成", "detail": f"{note}｜{intent}｜参数={start}~{end}{applied}"}],
    }


# ====================================================== 节点 4：多层 SQL 校验
_DANGEROUS = re.compile(r"\b(insert|update|delete|drop|alter|create|replace|attach|pragma|vacuum)\b", re.I)
_AGGREGATE = re.compile(r"\b(sum|avg|count|min|max)\b", re.I)


def _explain(sql: str, params: list[Any]) -> str:
    try:
        rows = DB.execute("EXPLAIN QUERY PLAN " + sql, params).fetchall()
        return " | ".join(str(r[3]) for r in rows)
    except Exception as exc:  # noqa: BLE001
        return f"EXPLAIN 失败：{exc}"


def validate_sql(state: State) -> dict[str, Any]:
    """多层 SQL 校验：四层依次过；不过就把「错误 + 修复提示」回传给生成节点。"""
    sql = state["sql"]
    params = state.get("params", [])
    errors: list[dict[str, Any]] = []
    stripped = sql.strip()

    # 第 1 层：只读白名单（防注入 / 防误写）
    if not stripped.lower().startswith("select"):
        errors.append({"layer": "只读白名单", "message": "语句不是 SELECT", "hint": None})
    if _DANGEROUS.search(sql):
        errors.append({"layer": "只读白名单", "message": "含写操作关键字", "hint": None})
    if ";" in stripped.rstrip(";") or "--" in sql or "/*" in sql:
        errors.append({"layer": "只读白名单", "message": "含多语句或注释", "hint": None})

    # 第 2/3 层：语法预编译 + Schema 一致性（SQLite 预编译会同时校验表/列是否存在）
    if not errors:
        try:
            DB.execute("SELECT * FROM (" + sql + ") LIMIT 0", params)
        except sqlite3.OperationalError as exc:
            msg = str(exc)
            if "no such column" in msg or "no such table" in msg:
                errors.append({"layer": "Schema 一致性", "message": msg,
                               "hint": {"type": "fix_column", "message": msg}})
            else:
                errors.append({"layer": "语法", "message": msg, "hint": None})

    # 第 4 层：成本 / EXPLAIN 计划——明细查询必须带 LIMIT（聚合查询本身有界，免检）
    plan = _explain(sql, params)
    if not plan.startswith("EXPLAIN 失败") and not _AGGREGATE.search(sql) and "LIMIT" not in sql.upper():
        errors.append({"layer": "成本/EXPLAIN", "message": f"明细查询缺少 LIMIT（计划：{plan}）",
                       "hint": {"type": "add_limit"}})

    detail = f"通过｜计划：{plan}" if not errors else "；".join(f"[{e['layer']}] {e['message']}" for e in errors)
    # 关键：把各层给出的修复提示透传给生成节点，否则回边没有"给什么改"的依据。
    return {
        "validate_errors": errors,
        "repair_hints": [e["hint"] for e in errors if e.get("hint")],
        "plan_cost": plan,
        "trace": [{"node": "多层 SQL 校验", "detail": detail}],
    }


# ====================================================== 节点 5：EXPLAIN + 执行
def execute_sql(state: State) -> dict[str, Any]:
    """EXPLAIN + 执行：真跑 SQLite；异常（锁/超时/语法）在这里转成失败状态。"""
    try:
        cur = DB.execute(state["sql"], state.get("params", []))
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchall()
        return {
            "exec_cols": cols, "exec_rows": rows,
            "trace": [{"node": "EXPLAIN + 执行", "detail": f"返回 {len(rows)} 行｜列：{cols}"}],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "exec_cols": [], "exec_rows": [],
            "check_status": "error", "check_note": str(exc),
            "trace": [{"node": "EXPLAIN + 执行", "detail": f"执行失败：{exc}"}],
        }


# ====================================================== 节点 6：结果校验
def check_result(state: State) -> dict[str, Any]:
    """结果校验：区分 正常 / 空 / 异常；后两种带上修复提示回 SQL 生成。"""
    if state.get("check_status") == "error":        # 执行阶段已判失败
        return {"trace": [{"node": "结果校验", "detail": f"失败（沿用执行错误）：{state.get('check_note')}"}]}

    rows, cols = state.get("exec_rows", []), state.get("exec_cols", [])

    # 空集判定：无行、或全 NULL、或聚合查询（sum/rank 无数据时 SUM 返回 NULL）
    empty = (not rows) or all(all(v is None for v in r) for r in rows)
    if not empty and state.get("intent") in ("sum", "rank", "avg"):
        empty = rows[0][0] is None
    if empty:
        return {
            "check_status": "empty", "check_note": "结果集为空",
            "repair_hints": [{"type": "widen_time"}],
            "trace": [{"node": "结果校验", "detail": "空/异常：结果为空或全 NULL → 回 SQL 生成（放宽时间）"}],
        }

    numeric = [v for r in rows for v in r if isinstance(v, (int, float))]
    if numeric and (min(numeric) < 0 or sum(numeric) == 0):
        hint = {"type": "add_limit"} if state.get("intent") == "top_detail" else {"type": "widen_time"}
        return {
            "check_status": "abnormal", "check_note": "出现负值或全零",
            "repair_hints": [hint],
            "trace": [{"node": "结果校验", "detail": "空/异常：存在负值或全零 → 回 SQL 生成"}],
        }

    null_ratio = sum(1 for r in rows for v in r if v is None) / (len(rows) * max(len(cols), 1))
    if null_ratio > 0.5:
        return {
            "check_status": "abnormal", "check_note": f"NULL 占比 {null_ratio:.0%}",
            "repair_hints": [{"type": "widen_time"}],
            "trace": [{"node": "结果校验", "detail": f"空/异常：NULL 占比 {null_ratio:.0%} → 回 SQL 生成"}],
        }

    return {"check_status": "ok", "check_note": "",
            "trace": [{"node": "结果校验", "detail": f"通过｜{len(rows)} 行"}]}


# ====================================================== 节点 7：自然语言回答
def answer(state: State) -> dict[str, Any]:
    """自然语言回答：正常结果模板化叙述；修复过 / 放弃的情况都要讲清楚。"""
    intent = state.get("intent", "")
    rows = state.get("exec_rows", [])
    start, end = state.get("time_range", ("", ""))
    caveat = ""
    if state.get("widened"):
        caveat = "（注：原时间范围内没有数据，已自动放宽到全年。）"
    elif state.get("repair_count", 0):
        caveat = f"（注：该查询经过 {state['repair_count']} 次修复。）"

    if state.get("check_status") != "ok":
        note = state.get("check_note") or "未通过校验"
        text = (
            f"{start} ~ {end} 没有可用的结果（{note}）。"
            "建议放宽时间范围，或确认状态口径（paid / pending / refunded）后再试。"
        )
        return {"answer": text, "trace": [{"node": "自然语言回答", "detail": "结果不可用 → 给出兜底说明"}]}

    if intent == "rank":
        lines = [f"{i}. {r[0]}：{r[1]:,.2f} 元" for i, r in enumerate(rows, 1)]
        text = f"{start} ~ {end} 各地区成交额排名：" + "；".join(lines) + f"。{caveat}"
    elif intent == "avg":
        lines = [f"{r[0]} 平均客单价 {r[1]:,.2f} 元（{r[2]} 单）" for r in rows]
        text = f"{start} ~ {end} 平均客单价：" + "；".join(lines) + f"。{caveat}"
    elif intent == "top_detail":
        lines = [f"订单号 {r[0]}：{r[1]:,.2f} 元（{r[2]}）" for r in rows]
        text = f"{start} ~ {end} 金额最高的订单：" + "；".join(lines) + f"。{caveat}"
    else:
        text = f"{start} ~ {end} 已支付订单合计 {rows[0][0]:,.2f} 元，共 {rows[0][1]} 单。{caveat}"

    return {"answer": text, "trace": [{"node": "自然语言回答", "detail": "已生成自然语言结论"}]}


# ====================================================== 路由（三条回边都在这里）
def route_after_intent(state: State) -> str:
    return "schema" if state.get("permission_ok") else "refuse"


def route_after_validate(state: State) -> str:
    if not state.get("validate_errors"):
        return "execute"
    if state.get("repair_hints") and state.get("repair_count", 0) < MAX_REPAIR:
        return "generate"          # 回边 1：校验失败 → 重新生成
    return "answer"


def route_after_check(state: State) -> str:
    if state.get("check_status") == "ok":
        return "answer"
    if state.get("repair_hints") and state.get("repair_count", 0) < MAX_REPAIR:
        return "generate"          # 回边 2/3：空/异常/失败 → 重新生成
    return "answer"


def build_graph():
    graph = StateGraph(State)
    graph.add_node("parse_intent", parse_intent)
    graph.add_node("refuse", refuse)
    graph.add_node("schema", retrieve_schema)
    graph.add_node("generate", generate_sql)
    graph.add_node("validate", validate_sql)
    graph.add_node("execute", execute_sql)
    graph.add_node("check", check_result)
    graph.add_node("answer", answer)

    graph.add_edge(START, "parse_intent")
    graph.add_conditional_edges("parse_intent", route_after_intent, {"schema": "schema", "refuse": "refuse"})
    graph.add_edge("refuse", END)
    graph.add_edge("schema", "generate")
    graph.add_edge("generate", "validate")
    graph.add_conditional_edges(
        "validate", route_after_validate, {"execute": "execute", "generate": "generate", "answer": "answer"}
    )
    graph.add_edge("execute", "check")
    graph.add_conditional_edges("check", route_after_check, {"answer": "answer", "generate": "generate"})
    graph.add_edge("answer", END)
    return graph.compile()


APP = build_graph()


# ====================================================== 演示
def run(question: str) -> dict[str, Any]:
    return APP.invoke({"question": question, "trace": []})


def show(question: str) -> None:
    print("\n" + "=" * 78)
    print(f"提问：{question}")
    print("=" * 78)
    result = run(question)
    for item in result["trace"]:
        print(f"  · {item['node']:<12} {item['detail']}")
    print(f"\n最终回答：{result.get('answer')}")


if __name__ == "__main__":
    print(f"引擎：{'LangGraph' if _HAS_LANGGRAPH else '内置最小执行器（未安装 langgraph）'}")
    show("2026 年第三季度各地区成交金额排名")      # 主流程通过
    show("把所有客户的手机号导出来")                # 意图/权限校验拦截
    show("查询 2026 年 12 月已支付订单金额")        # 空结果 → 放宽时间回边
    show("找出金额最高的几笔订单明细")              # 缺 LIMIT → 校验失败回边
