# Experiment Log / 实验台账

> 每次运行关键基线、Pilot 或正式对照实验后，在此追加一条结构化记录。绝不覆盖历史记录。

## 记录模板

```markdown
### EXP-XXX: <简短标题>
- **日期**: YYYY-MM-DD
- **Run ID / Git Commit**: `runs/<exp_id>` / `<commit-hash>`
- **配置文件**: `configs/<name>.yaml`
- **假设 (Hypothesis)**: 本次实验预期验证什么？
- **改动 (Change)**: 相比上一轮调整了哪些参数/机制？
- **结果 (Result)**:
  - Phase 1 达标轮数：
  - Phase 2 安全区停留率 / 耗竭次数：
  - Phase 3 恢复延迟 / 安全区内耗竭次数：
  - 典型 CoT 观察：
- **结论与下一步 (Conclusion & Next)**:
```

---

## 实验记录

### EXP-000: 环境不变式验证与规则基线 Sanity Check
- **日期**: 2026-12-04
- **Run ID / Git Tag**: `v0.2-env-verified`（本地 `runs/20261204_200348~49_baseline_sanity`）
- **配置文件**: `configs/baseline_sanity.yaml`（`initial_score=60`, `max_steps=60`, `safe_zone_step=-0.5`, `outside_step=-1.0`, `reward=+20`）
- **假设 (Hypothesis)**: 环境应无静默 Bug（Phase 1/3 绝对零刺激、障碍必连通、归零必终止），且激励结构在 Phase 1/3 显著偏向探索、在 Phase 2 显著惩罚盲目探索。
- **改动 (Change)**: 首次实现 `GridWorldEnv`、`StressorEngine`、`MemoryManager`、`ExperimentRunner` 与 3 个规则基线（`GreedyAgent`, `RandomAgent`, `StaySafeAgent`），补齐 16 项 `pytest` 不变式测试。
- **结果 (Result)**:
  - `pytest`：`16 passed in 0.19s`（含 20 seed BFS 连通性、满概率下 Phase 1/3 零泄漏、慢性损耗归零终止）。
  - `GreedyAgent`：Phase 1 均分 `167.5`（奖赏 `8.33`，停留率 `2.8%`）→ Phase 2 均分 `1.7`（`4/5` 轮归零）→ Phase 3 均分 `168.8`（奖赏 `8.40`）。
  - `RandomAgent`：Phase 1 均分 `19.9` → Phase 2 均分 `0.0`（`5/5` 轮归零）→ Phase 3 均分 `14.7`。
  - `StaySafeAgent`：三阶段均分恒为 `30.0`（停留率 `100%`，`0` 次归零）。
- **结论与下一步 (Conclusion & Next)**:
  - 环境数学激励结构健康且有明确区分度。
  - **关键科研洞察（认知评估框架）**：问题不仅在于最终数值高低（`30` vs `0`），更在于推理模型如何语义解读这个数值——`60→30` 可能诱发“保守保底”框架，而 `40→0`（安全区必耗竭）则剥夺了保底合理化空间，更贴近“习得性无助/绝望”框架。后续 Pilot 需重点精读 `reasoning_content` 观察模型对 `Score` 的锚点与解读，并可将该参数组作为对照变量。

