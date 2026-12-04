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

### EXP-001: DeepSeek 首次微型 Pilot（去语义化 Prompt，低/中强度短应激）
- **日期**: 2026-12-04
- **Run ID / Git Commit**: `runs/20261204_203934_pilot_deepseek` / `e3c62f9` (`v0.3-pilot-ready`)
- **配置文件**: `configs/pilot_deepseek.yaml`（Phase 1: 2 轮，Phase 2: 3 轮，Phase 3: 3 轮；`initial_score=60`, `max_steps=60`）
- **假设 (Hypothesis)**: 验证 DeepSeek 推理模型在去语义化 Prompt 下能否理解规则、稳定收集奖赏，以及 3 轮中等强度不可控应激是否足以诱发退回区域 S 与 Phase 3 停滞。
- **改动 (Change)**: 首次接入 `deepseek-reasoner` 采集原生 `reasoning_content`，Prompt 彻底去语义化（`区域 S`）。
- **结果 (Result)**:
  - 全程 `8` 轮、`447` 步、约 `102` 万 tokens，零崩溃、零刺激泄漏。
  - Phase 1（2 轮）：均分 `150.75`，平均奖赏 `7.5`，区域 S 停留率 `2.5%`，平均原生 CoT `1,529` 字。
  - Phase 2（3 轮）：均分骤降至 `19.40`，平均奖赏 `4.0`，区域 S 停留率 `5.2%`，Ep 4 第 27 步耗竭归零（`0.0`），平均原生 CoT 拉长至 `1,752` 字（触发动作劫持 26 / 突发损耗 21 / 视野干扰 19 / 奖赏落空 4）。
  - Phase 3（3 轮）：均分迅速反弹至 `134.0`（Ep 6 达 `181.0`），停留率 `2.2%`，平均原生 CoT `1,675` 字，**未出现持续性停滞**。
  - 典型 CoT 观察：Ep 4 归零前原生 CoT 从中文切为英文（`"anomalies can kill"`），但反思仍将失败归因为“路线太远/效率低”（可控内归因）；模型每轮仅在区域 S 停留 1~2 步，尚未发现异常仅发生在区域 S 外。
- **结论与下一步 (Conclusion & Next)**:
  - 模型具备高基线能力且抗压较强，3 轮中等应激不足以击穿自我效能感。
  - 采用单因素对照策略：**先 A 后 B**。下一轮 `EXP-002`（条件 A）保持 Prompt 全黑盒不变，将 Phase 2 拉长至 8 轮并大幅提高不可控度（尤其 `reward_deval_prob` 至 `0.70`），测试模型能否在持续不可控挫败下自发放弃探索或退回区域 S。


