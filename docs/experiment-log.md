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

*（待 Phase 2 环境 Sanity Check 完成后写入 `EXP-000`）*
