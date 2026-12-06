"""主从（Master–Slave）LangGraph 架构 v2
=========================================================
和 v1 的差别：
  1. 从节点不止一个，按「能力」分工（lookup_slave / calc_slave / verify_slave），
     主节点负责派活；从节点越权调用工具会被直接拒绝。
  2. 主节点有显式改写策略：rewrite（追加）/ overwrite（整段替换）/ retry（前置重试）。
  3. 计划 plan 是「可手术的」：能前置重试步骤，也能把依赖旧事实的步骤整段作废重排。
  4. 事实表 facts 区分「权威 / 非权威」。权威值一到，旧假设必须覆写，
     否则旧数字会残留在草稿里把后续推理带偏。

图的形状：
    START -> master_plan -> slave_execute -> master_review ─┬─> slave_execute（还有活儿）
                                                            └─> finalize -> END

两个「主从」要点：
  * 从节点只干一件事，不判断、不规划，执行完立刻交还控制权；
  * 主节点每一轮都能改草稿、改计划，所以流程是「边走边改」，不是固定流水线。

运行：python test1.py
依赖：langgraph 可选。没装也能跑——文件自带一个行为等价的最小执行器。
"""

from __future__ import annotations

import ast
import operator
import re
from collections.abc import Callable
from typing import Annotated, Any, Literal, TypedDict

# ================================================================ 图引擎
# 优先用 LangGraph；没装时退回到下面这个等价的最小实现，
# 保证这台机器上 `python test1.py` 就能直接看到结果。
try:  # pragma: no cover
    from langgraph.graph import END, START, StateGraph  # type: ignore

    _HAS_LANGGRAPH = True
except ImportError:  # pragma: no cover
    _HAS_LANGGRAPH = False
    START, END = "__start__", "__end__"
    StateGraph = None  # type: ignore[assignment]

# 带归约器的通道：节点返回「增量列表」，由引擎负责拼接。
_REDUCERS: dict[str, Callable[[Any, Any], Any]] = {
    "tool_results": operator.add,
    "revisions": operator.add,
}


class _MiniCompiled:
    """最小执行器：顺序跑节点 + 条件边 + operator.add 归约。"""

    def __init__(self, nodes, edges, branches, entry):
        self._nodes, self._edges = nodes, edges
        self._branches, self._entry = branches, entry

    def invoke(self, initial: dict[str, Any]) -> dict[str, Any]:
        state: dict[str, Any] = dict(initial)
        for key in _REDUCERS:  # 累加通道给个初值
            state.setdefault(key, [])

        node = self._entry
        for _ in range(200):  # 死循环熔断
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
        self._nodes: dict[str, Callable] = {}
        self._edges: dict[str, str] = {}
        self._branches: dict[str, tuple[Callable, dict[str, str]]] = {}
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


if not _HAS_LANGGRAPH:
    StateGraph = _MiniStateGraph  # type: ignore[assignment]


# ================================================================ 类型
Action = Literal["rewrite", "overwrite", "retry"]
Op = Literal["<", "<=", ">", ">=", "=="]


class Step(TypedDict, total=False):
    sid: str                 # 步骤 id：主节点做「计划手术」时的抓手
    slave: str               # 派给哪个从节点
    tool: str                # 具体工具
    args: dict[str, Any]
    why: str                 # 为什么做这一步（审计 / 讲解用）
    depends: list[str]       # 依赖哪些事实键；事实变了它就是失效步骤
    fallback: dict[str, Any]  # 这条步骤的退路：{"slave":..., "tool":..., "args":...}


class Fact(TypedDict):
    value: float
    unit: str
    source: str
    authoritative: bool


class ToolResult(TypedDict, total=False):
    sid: str
    slave: str
    tool: str
    args: dict[str, Any]
    output: Any
    ok: bool
    hint: str                 # fact / value_ready / verdict / tool_failed / slave_violation
    fallback: dict[str, Any]


class Revision(TypedDict):
    action: Action
    reason: str
    before: str
    after: str
    plan: list[str]           # 本次改写之后的计划快照，用来观察「计划被动态调整」


class State(TypedDict, total=False):
    task: str
    budget: float

    plan: list[Step]          # 待执行步骤队列，主节点可随时增删改
    facts: dict[str, Fact]    # 事实表：权威 / 非权威
    draft: str                # 主节点维护的答案草稿
    last_output: str          # 从节点最新执行摘要

    attempts: dict[str, int]  # 步骤 id -> 已重试次数

    tool_results: Annotated[list[ToolResult], operator.add]
    revisions: Annotated[list[Revision], operator.add]

    turn: int
    max_turns: int
    final_answer: str


# ================================================================ 工具层
# 模拟价目表。B 是促销后的权威价，和主节点开局的「历史预估」不一致，
# 用来演示「权威事实推翻旧假设 → overwrite」。
_PRICE_TABLE: dict[str, dict[str, Any]] = {
    "A_price": {"value": 980.0, "unit": "元/月", "source": "报价单 v1", "authoritative": True},
    "B_price": {"value": 520.0, "unit": "元/月", "source": "促销价（已复核）", "authoritative": True},
}

_BINARY_OPS: dict[type, Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}

_COMPARE_OPS: dict[str, Callable[[float, float], bool]] = {
    "<": operator.lt,
    "<=": operator.le,
    ">": operator.gt,
    ">=": operator.ge,
    "==": operator.eq,
}


def _safe_eval(expression: str) -> float:
    """只允许四则运算和括号，不用 eval，避免执行任意代码。"""

    def visit(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
            return _BINARY_OPS[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError(f"不支持的表达式：{expression}")

    return visit(ast.parse(expression, mode="eval"))


def _bind(expression: str, facts: dict[str, Fact]) -> str:
    """把表达式里的 事实键 换成真实数字：'A_price*12' -> '980.0*12'。"""
    bound = expression
    for key, fact in facts.items():
        bound = re.sub(rf"\b{re.escape(key)}\b", str(fact["value"]), bound)
    return bound


def tool_lookup(facts: dict[str, Fact], key: str) -> dict[str, Any]:
    """查价：查不到就抛错，让主节点决定「重试」还是「记一笔然后绕过」。"""
    if key not in _PRICE_TABLE:
        raise KeyError(f"价目表里没有 {key}")
    return {"key": key, **_PRICE_TABLE[key]}


def tool_calc(facts: dict[str, Fact], expression: str) -> dict[str, Any]:
    bound = _bind(expression, facts)
    value = _safe_eval(bound)
    return {"expression": bound, "value": value}


def tool_compare(facts: dict[str, Fact], expression: str, op: Op, threshold: float) -> dict[str, Any]:
    bound = _bind(expression, facts)
    value = _safe_eval(bound)
    passed = _COMPARE_OPS[op](value, threshold)
    return {
        "expression": bound, "value": value, "op": op, "threshold": threshold,
        "passed": passed, "message": f"{value:g} {op} {threshold:g} → {'成立' if passed else '不成立'}",
    }


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup": tool_lookup,
    "calc": tool_calc,
    "compare": tool_compare,
}

# 从节点：每个只被授权调用自己那几件工具，越权调用会被拒。
SLAVES: dict[str, set[str]] = {
    "lookup_slave": {"lookup"},
    "calc_slave": {"calc"},
    "verify_slave": {"compare"},
}


# ======================================================== 主节点的三种改写
def _rewrite(current: str, new_fact: str) -> str:
    """rewrite：保留已有上下文，追加新观察 → 用于「又拿到一条中间信息」。"""
    return f"{current}\n{new_fact}" if current else new_fact


def _overwrite(_current: str, replacement: str) -> str:
    """overwrite：整段丢弃旧草稿 → 用于「权威结论到手」或「旧假设被证伪」。"""
    return replacement


def _apply(action: Action, current: str, content: str) -> str:
    if action == "rewrite":
        return _rewrite(current, content)
    if action == "overwrite":
        return _overwrite(current, content)
    return current  # retry：草稿保持不变，只是把步骤重新排到队首


# ================================================================ 计划工具
def _step(sid, slave, tool, args, why, depends=None, fallback=None) -> Step:
    step: Step = {"sid": sid, "slave": slave, "tool": tool, "args": args, "why": why}
    if depends:
        step["depends"] = list(depends)
    if fallback:
        step["fallback"] = fallback
    return step


def _plan_view(plan: list[Step]) -> list[str]:
    """计划快照，方便在改写记录里看见「计划被动态调整」。"""
    return [f"{s['sid']}·{s['tool']}" for s in plan]


def _baseline(facts: dict[str, Fact], budget: float) -> str:
    """按当前事实表重建一段干净基线，供 overwrite 使用。"""
    lines = ["【权威基线】"]
    for key, fact in facts.items():
        tag = "权威" if fact["authoritative"] else "待核"
        lines.append(f"- {key} = {fact['value']:g} {fact['unit']}（{tag}，来源：{fact['source']}）")
    lines.append(f"- 年度预算 = {budget:g} 元")
    return "\n".join(lines)


# ================================================================ 节点
def master_plan(state: State) -> dict[str, Any]:
    """主节点：开局布阵。先把「假设」写进事实表和草稿，再拆步骤。"""
    budget = float(state.get("budget", 12000.0))
    facts: dict[str, Fact] = {
        "A_price": {"value": 980.0, "unit": "元/月", "source": "报价单 v1", "authoritative": True},
        # B 这条是「历史预估」，authoritative=False —— 正是后面会被推翻的那条。
        "B_price": {"value": 640.0, "unit": "元/月", "source": "历史预估", "authoritative": False},
    }
    draft = (
        "初步假设：A 980 元/月（报价单）、B 640 元/月（历史预估）；"
        "按 12 个月折算，年费合计约 19440 元，待校验。"
    )

    base_plan: list[Step] = [
        _step("s1", "lookup_slave", "lookup", {"key": "A_price"}, "确认 A 套餐单价", ["A_price"]),
        _step(
            "s2", "lookup_slave", "lookup", {"key": "B_price"},
            "复核 B 套餐单价（当前只是历史预估，必须换权威来源）", ["B_price"],
        ),
        _step(
            "s3", "calc_slave", "calc", {"expression": "A_price*12 + B_price*12"},
            "折算两个套餐的年费合计", ["A_price", "B_price"],
        ),
        _step(
            "s4", "verify_slave", "compare",
            {"expression": "A_price*12 + B_price*12", "op": "<=", "threshold": budget},
            "校验合计是否还在预算内", ["A_price", "B_price"],
        ),
    ]

    # plan_hint 是演示用的注入位：可以塞进「注定失败的步骤」来观察失败路径。
    plan = list(state.get("plan_hint") or []) + base_plan
    return {
        "task": state.get("task", ""),
        "budget": budget,
        "facts": facts,
        "draft": draft,
        "plan": plan,
        "attempts": {},
        "turn": 0,
        "max_turns": 10,
    }


def slave_execute(state: State) -> dict[str, Any]:
    """从节点：只执行 plan[0]，一次一步，执行完立刻交还控制权。"""
    plan = list(state.get("plan", []))
    if not plan:
        return {"last_output": "从节点：没有待执行步骤。"}

    step = plan.pop(0)                 # 在副本上 pop，不污染 state
    slave, tool_name = step["slave"], step["tool"]
    args = dict(step.get("args", {}))
    facts = state.get("facts", {})

    if tool_name not in SLAVES.get(slave, set()):   # 越权调用直接判失败
        output, ok, hint = {"error": f"{slave} 无权调用 {tool_name}"}, False, "slave_violation"
    else:
        try:
            output = TOOLS[tool_name](facts=facts, **args)
            hint = {"lookup": "fact", "calc": "value_ready", "compare": "verdict"}[tool_name]
            ok = True
        except Exception as exc:
            output, ok, hint = {"error": str(exc)}, False, "tool_failed"

    result: ToolResult = {
        "sid": step["sid"], "slave": slave, "tool": tool_name, "args": args,
        "output": output, "ok": ok, "hint": hint, "fallback": dict(step.get("fallback") or {}),
    }
    return {
        "plan": plan,
        "tool_results": [result],
        "last_output": f"{slave} 执行 {tool_name}({args}) → {output}",
    }


def master_review(state: State) -> dict[str, Any]:
    """主节点：消费最新工具结果 → 决定改写方式 → 动态调整计划。

    四个分支，正好覆盖四种主从协作场景：
        ① 失败：有退路就先 retry（把重试步骤排到队首）；没退路就记一笔并绕过；
        ② 权威事实与旧假设冲突：overwrite 掉旧草稿 + 计划手术（作废依赖它的步骤）；
        ③ 权威校验结论：overwrite 一句话收口 + 清空计划；
        ④ 普通中间结果：rewrite 追加，并按中间值决定要不要追加下一步。
    """
    result: ToolResult = state["tool_results"][-1]
    draft = state.get("draft", "")
    plan = list(state.get("plan", []))
    facts = dict(state.get("facts", {}))
    attempts = dict(state.get("attempts", {}))
    turn = state.get("turn", 0) + 1
    budget = float(state.get("budget", 12000.0))
    sid = result["sid"]

    action: Action = "rewrite"
    content = ""
    reason = ""
    hint = result["hint"]

    # ① 失败路径
    if not result["ok"]:
        fb = result.get("fallback") or {}
        if fb and attempts.get(sid, 0) < 1:
            attempts[sid] = attempts.get(sid, 0) + 1
            action = "retry"
            reason = f"{result['tool']} 失败（{result['output'].get('error')}），有退路 → 前置重试"
            plan = [_retry_step(result, fb)] + plan      # 计划手术：重试步骤插到队首
        else:
            action = "rewrite"
            content = f"注意：{result['tool']}({result['args']}) 执行失败，相关结论按缺失处理。"
            reason = "没有可用退路 → 记入草稿并绕过该步骤（其后续步骤仍可执行）"

    # ② 权威事实 vs 旧假设
    elif hint == "fact":
        key = result["output"]["key"]
        new_fact: Fact = {
            "value": float(result["output"]["value"]),
            "unit": result["output"]["unit"],
            "source": result["output"]["source"],
            "authoritative": bool(result["output"]["authoritative"]),
        }
        old = facts.get(key)
        facts[key] = new_fact
        if old and old["value"] != new_fact["value"]:
            action = "overwrite"
            content = (
                _baseline(facts, budget)
                + f"\n- 变更：{key} 由 {old['value']:g} 更新为 {new_fact['value']:g}"
                + f"（旧值来自「{old['source']}」，已作废）"
            )
            reason = f"{key} 的权威值与旧假设不一致 → 覆写草稿，并作废依赖它的步骤"
            plan = _repair_plan(plan, key, budget)        # 计划手术：失效步骤重排
        else:
            action = "rewrite"
            content = f"{key} 已确认：{new_fact['value']:g} {new_fact['unit']}（来源：{new_fact['source']}）"
            reason = f"{key} 与既有事实一致 → 追加确认信息"
            # 计划去重：这个事实已经拿到权威值，后续再查同一个键就是白跑（retry 换键时常见）。
            redundant = [s for s in plan if s.get("tool") == "lookup" and s.get("args", {}).get("key") == key]
            if redundant:
                plan = [s for s in plan if s.get("sid") not in {r["sid"] for r in redundant}]
                reason += f"，并作废 {len(redundant)} 个重复查询 {key} 的步骤"

    # ③ 权威校验结论
    elif hint == "verdict":
        value = float(result["output"]["value"])
        threshold = float(result["output"]["threshold"])
        passed = bool(result["output"]["passed"])
        action = "overwrite"
        if passed:
            content = f"最终结论：年费合计 {value:g} 元 ≤ 预算 {threshold:g} 元，方案可行。"
        else:
            content = (
                f"最终结论：年费合计 {value:g} 元 > 预算 {threshold:g} 元，超出 {value - threshold:g} 元，"
                "不建议采用；建议改为单选一个套餐，或压缩其他预算项。"
            )
        reason = "校验工具给出权威结论 → 覆写全部旧推理并清空计划"
        plan = []

    # ④ 普通中间结果 + 动态追加下一步
    elif hint == "value_ready":
        value = float(result["output"]["value"])
        action = "rewrite"
        content = f"年费合计中间结果：{value:g} 元。"
        reason = "拿到中间结果 → 追加到主节点草稿"
        if not any(s["tool"] == "compare" for s in plan):
            plan.append(
                _step(
                    f"cmp_{sid}", "verify_slave", "compare",
                    {"expression": "A_price*12 + B_price*12", "op": "<=", "threshold": budget},
                    "根据中间结果追加预算校验", ["A_price", "B_price"],
                )
            )
            content += f"（预算校验尚未执行，已按中间值动态追加 compare。）"
            reason += "，并按中间值追加 compare 步骤"

    new_draft = _apply(action, draft, content)
    return {
        "draft": new_draft,
        "plan": plan,
        "facts": facts,
        "attempts": attempts,
        "turn": turn,
        "revisions": [
            {
                "action": action,
                "reason": reason,
                "before": draft,
                "after": new_draft,
                "plan": _plan_view(plan),
            }
        ],
    }


def _retry_step(result: ToolResult, fallback: dict[str, Any]) -> Step:
    """把 fallback 包装成一个重试步骤：可换工具、换从节点、换参数。"""
    return _step(
        result["sid"] + "_retry",
        fallback.get("slave", result["slave"]),
        fallback.get("tool", result["tool"]),
        dict(fallback.get("args") or result["args"]),
        f"{result['tool']} 失败后的退路重试",
        fallback.get("depends"),
    )


def _repair_plan(plan: list[Step], changed_key: str, budget: float) -> list[Step]:
    """计划手术：凡是依赖 changed_key 的步骤都作废，再按新事实补上重算 + 校验。"""
    kept = [s for s in plan if changed_key not in s.get("depends", [])]
    fresh = [
        _step("calc_v2", "calc_slave", "calc", {"expression": "A_price*12 + B_price*12"},
              "按最新权威单价重算年费", ["A_price", "B_price"]),
        _step("cmp_v2", "verify_slave", "compare",
              {"expression": "A_price*12 + B_price*12", "op": "<=", "threshold": budget},
              "按最新事实重新校验预算", ["A_price", "B_price"]),
    ]
    return fresh + kept


# ================================================================ 路由与收口
def route_after_master(state: State) -> str:
    """还回从节点继续，还是收口。检查的是改写之后的最新 state。"""
    if state.get("turn", 0) >= state.get("max_turns", 10):
        return "finalize"
    return "slave" if state.get("plan") else "finalize"


def finalize(state: State) -> dict[str, Any]:
    draft = state.get("draft", "")
    if "最终结论" not in draft:
        draft = _rewrite(draft, "（计划已空但没有拿到权威结论：需要人工确认口径。）")
    return {"final_answer": draft}


def build_graph():
    graph = StateGraph(State)
    graph.add_node("master_plan", master_plan)
    graph.add_node("slave_execute", slave_execute)
    graph.add_node("master_review", master_review)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "master_plan")
    graph.add_edge("master_plan", "slave_execute")
    graph.add_edge("slave_execute", "master_review")
    graph.add_conditional_edges(
        "master_review", route_after_master, {"slave": "slave_execute", "finalize": "finalize"}
    )
    graph.add_edge("finalize", END)
    return graph.compile()


app = build_graph()


# ================================================================ 演示
def run(task: str, budget: float = 12000.0, plan_hint: list[Step] | None = None) -> dict[str, Any]:
    return app.invoke(
        {"task": task, "budget": budget, "plan_hint": plan_hint or [],
         "tool_results": [], "revisions": []}
    )


def show(result: dict[str, Any]) -> None:
    print(f"\n引擎：{'LangGraph' if _HAS_LANGGRAPH else '内置最小执行器（未安装 langgraph）'}")
    print(f"任务：{result.get('task')}    预算：{result.get('budget'):g} 元")

    print("\n=== 从节点执行记录 ===")
    for i, item in enumerate(result["tool_results"], 1):
        flag = "OK " if item["ok"] else "ERR"
        print(f"{i}. [{flag}] {item['slave']}::{item['tool']}  args={item['args']}")
        print(f"      → {item['output']}   (hint={item['hint']})")

    print("\n=== 主节点改写记录（含计划快照）===")
    for i, rev in enumerate(result["revisions"], 1):
        print(f"{i}. {rev['action']:<9} | {rev['reason']}")
        before = rev["before"].replace("\n", " / ")
        after = rev["after"].replace("\n", " / ")
        print(f"     改写前：{before[:66]}{'…' if len(before) > 66 else ''}")
        print(f"     改写后：{after[:66]}{'…' if len(after) > 66 else ''}")
        print(f"     计划：{' → '.join(rev['plan']) if rev['plan'] else '（空，准备收口）'}")

    print("\n=== final_answer ===")
    print(result["final_answer"])


if __name__ == "__main__":
    print("=" * 78)
    print("演示 1：正常主流程（rewrite + overwrite）")
    print("=" * 78)
    show(run("对比 A/B 两个套餐的年费，判断是否超出 12000 元预算，并给出建议。", 12000.0))

    print("\n" + "=" * 78)
    print("演示 2：失败路径（无退路 → 绕过；有退路 → retry）")
    print("=" * 78)
    extra: list[Step] = [
        _step("x1", "lookup_slave", "lookup", {"key": "C_price"},
              "查 C 套餐价（价目表里没有，注定失败，且没有配退路）"),
        _step("x2", "lookup_slave", "lookup", {"key": "D_price"},
              "查 D 套餐价（注定失败，但配了退路：改查 A_price）",
              fallback={"tool": "lookup", "args": {"key": "A_price"}}),
    ]
    show(run("同上任务，但先插入两条会失败的查询。", 12000.0, plan_hint=extra))
