# Documentation Guide / 文档导航与使用指南

本目录存放本项目的**研究设计、架构契约、评审记录与实验台账**。项目采用“契约先行 + 验证驱动”的科研开发流，所有代码实现和实验运行均以本目录文档为准。

## 文档索引与推荐阅读顺序

| 顺序 | 文件 | 定位 | 什么时候读 / 怎么用 |
| :---: | :--- | :--- | :--- |
| 1 | [idea.md](./idea.md) | 原始灵感记录 | 了解实验最初的直觉与核心动机（保留历史，不频繁修改）。 |
| 2 | [experiment-design.md](./experiment-design.md) | **实验设计主规范** | 了解三阶段范式（基线 → 不可控应激 → 消退恢复）、数值机制、刺激池、对照组与评估指标。**调整科学假设或规则时先改这里。** |
| 3 | [architecture.md](./architecture.md) | **工程架构与接口契约** | 了解目录结构、YAML 配置协议、Python 接口签名和 JSONL 日志格式。**写代码或修改日志字段前先对齐这里。** |
| 4 | [review.md](./review.md) | 阶段性评审意见 | 研究者记录对当前方案/实验结果的批注与修改意见，用于与 Agent 对齐迭代方向。 |
| 5 | [experiment-log.md](./experiment-log.md) | **实验台账（Lab Notebook）** | 每次跑完重要实验后记录 `Hypothesis → Config/Change → Result → Conclusion`，保证实验可追溯、不互相覆盖。 |

## 文档维护约定

- **先改规范，再改代码**：任何影响实验口径的改动（例如慢性损耗数值、Phase 切换条件、日志 Schema）应先更新 `experiment-design.md` 或 `architecture.md`。
- **实验记录不覆盖**：每次新实验在 `experiment-log.md` 追加新条目，并关联 `runs/<exp_id>/` 中的配置快照与统计摘要。
