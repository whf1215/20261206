# 20261206 · LangGraph 多智能体实践

> 仓库所有者：whf1215
> 主题：主从（Master–Slave）多智能体架构 + NL2SQL 多级校验流水线

## 文件说明

### `test1.py` — 主从（Master–Slave）LangGraph 架构 v2
- 从节点按「能力」分工：`lookup_slave` / `calc_slave` / `verify_slave`，主节点负责派活；从节点越权调用工具会被直接拒绝。
- 主节点具备显式改写策略：`rewrite`（追加）、`overwrite`（整段替换）、`retry`（前置重试）。
- 计划 `plan` 可手术：能前置重试步骤，也能把依赖旧事实的步骤整段作废重排。
- 事实表 `facts` 区分「权威 / 非权威」：权威值一到，旧假设必须覆写，避免旧数字残留带偏后续推理。

图结构：
```
START -> master_plan -> slave_execute -> master_review ─┬─> slave_execute（还有活儿）
                                                        └─> finalize -> END
```

### `test2.py` — NL2SQL 多级校验流水线
- 链路：意图/权限校验 → Schema 检索 → SQL 生成 → 多层 SQL 校验 → EXPLAIN + 执行 → 结果校验 → 自然语言回答。
- 三处失败全部回边到「SQL 生成」，带失败原因重新生成，修复上限 `MAX_REPAIR`，不会无限循环。
- 校验四层：只读白名单 → 语法预编译 → Schema 一致性 → 成本/EXPLAIN 计划。
- 执行基于真实 SQLite 内存库（`customers` / `orders`），带 `EXPLAIN QUERY PLAN`。
- 结果校验：空集 / 全 NULL / 负值 / 全零 / NULL 占比。

## 运行

```bash
pip install langgraph   # 可选，未安装时脚本内置最小执行器，可直接跑
python test1.py
python test2.py
```

两个脚本都做了 LangGraph 缺失时的降级处理，不装依赖也能直接 `python xxx.py` 看到执行结果。
