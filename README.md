# Embodied Agent Task Lifecycle & Agent-Driven ResumeArbiter (Isolated PoC)

> 本目录是从线上 A800 `smart_duplex_embodied`（`:18026`）只读复制到本地的**完全隔离探索副本**，未对任何线上服务做修改。

## 本次架构升级清单

1. **持久化任务帧栈 `TaskFrameStack`**（`embodied_skill_runtime/world_memory.py`）
   - 新增 `TaskFrame` 数据结构与 SQLite `task_frames` 表，支持跨重启恢复；
   - 支持保存节点完成态（`DONE / PAUSED / PENDING`）、断点进度（`checkpoints`）、来源房间、已追问次数 `asked_count` 与时效 `ttl_s`。
2. **长工具断点续传接口**（`embodied_skill_runtime/hal.py`、`mock_hal.py`）
   - `fitness_start(..., start_count=0)` 支持从中断计数点继续数，不再从 0 重来；
   - `media_set("pause" / "resume")` 自动保留影片标题。
3. **7 模式中断仲裁**（`embodied_skill_runtime/reactive_planner.py`、`async_orchestrator.py`、`intent_router.py`）
   - 完整支持：`CANCEL_ALL`、`OVERRIDE_REPLACE`、`SIDE_QUERY`、`APPEND_QUEUE`、`PAUSE_CURRENT`、`PREEMPT_AND_SUSPEND`、`RESUME_TASK`；
   - 运动中说「先停一下，我接个电话」命中 `PAUSE_CHASSIS` 冻结断点，不再误杀为 `CANCEL_ALL`。
4. **双层自主恢复裁决器 `ResumeArbiter`**（`embodied_skill_runtime/evidence_synthesizer.py`）
   - **Layer 1（`<1ms` 代码硬护栏）**：TTL 过期/后置条件已满足/硬件锁止直接强制 `DROP`；P0 故障中断、显式暂停、健身计数、房间漂移强制封顶 `ASK_TO_RESUME`，禁止未经确认静默自启；
   - **Layer 2（并入 `EvidenceSynthesizer` 单次 LLM 调用，零额外 RTT）**：结合原任务与插队真实回执自主裁决 `AUTO_RESUME` / `ASK_TO_RESUME` / `DROP`，并在离线时走确定性语义裁决；
   - **防复读机机制**：用户无视追问转去闲聊/新指令时自动降级 `DORMANT`，不再反复追问。
5. **位置/姿态漂移自动修复**（`async_orchestrator.py`）
   - 恢复挂起任务时严格跳过已 `DONE` 节点；若机器人位置或头部/投影状态已漂移，自动前置补齐 `navigate_to_room → head_control → projector_control`。
6. **同步修复 3 个线上代码缺陷**
   - `IntentRouter.should_promote_c_to_k()`（及 `server/smart_duplex_embodied_server.py` 接入）：运行中/待确认期间的取消、暂停、恢复答复从 `C` 强提权至 `K`；
   - `complete_goals_matching()`：中途插一句无关指令不再误清空 `GoalStack` 里的澄清目标；
   - 全图确定后再做 `release_unused` 并保留非冲突的 `keep_alive` 租约，复合指令「关客厅灯继续看电影」不再先关投影再重开。

## v9 情景 Agent 架构升级清单

1. **六大域结构化记忆体系 `EmbodiedMemory`**（`embodied_skill_runtime/embodied_memory_mixin.py`、`world_memory.py`）
   - 覆盖用户 Profile（`person_attributes`）、宠物档案与常出没热力（`pet_memory` / `pet_sightings`）、空间与常放物品（`object_locations`）、场景策略偏好（激活 `scene_preferences`）、情景事件流（`episodes` + FTS5 全文检索）、持久化提醒与主动授权（`reminders` / `autonomy_grants` / `proactive_log`）。
   - 强制权威等级守卫（`factory_anchor > user_explicit > verified_observation > async_inferred`）与 7 天墓碑防复活保护（`memory_tombstones`）；`<1ms` 裁剪生成 `Memory Working Card`。
2. **独立异步记忆维护进程 `AsyncMemoryDaemon`**（`embodied_skill_runtime/memory_daemon.py`、`deepseek_client.py`）
   - 以独立 OS 子进程（`spawn`）持续消费 SQLite WAL `memory_inbox`，执行 4 级流水线（边沿去抖 → 确定性事实直写 → `deepseek-flash` 微批语义提炼与冲突合并 → 定时压缩衰减），0ms 阻塞实时双工音视频链路。
3. **Agent 自主判断的主动交互引擎 `ProactiveAgent`**（`embodied_skill_runtime/proactive_agent.py`）
   - 去硬编码场景规则：由通用注意力唤醒器（`GenericAttentionWakeup`）唤醒多模态 `deepseek-flash` Agent，结合实时画面、硬件/任务状态、记忆卡与用户历史反馈，自主决策 `SILENT | NOTE_ONLY | SPEAK (+ 35s PendingProposal) | ACT`。
   - 极薄礼仪与安全壳（`ThinEtiquetteAndSafetyShell`）：话权避让（不打断讲话与双人互视聊天）、TTL 过期丢弃、反馈冷却，以及未授权或冲突资源的 `ACT` 自动降级为口头提议。
4. **基于原子能力的自由正确规划 + 9 态全生命周期控制**（`plan_compiler.py`、`tool_registry.py`、`skill_registry.py`、`reactive_planner.py`、`async_orchestrator.py`）
   - 新增正交工具 `presentation_control`、`memory_query/upsert/forget`、`autonomy_grant_manage`，`SceneSkill` 升级为四主状态情景策略模板，`IntentRouter` 支持 5-State `K` 态去脆正则语义路由与 `PendingProposal` 一句确认。
   - 新增 4-Pass 确定性 `PlanCompiler`（可用性校验、对照黑板前置补齐与活跃租约复用、DAG 无环检查、安全硬拦截）与 `MODIFY_IN_PLACE`（含运动计数热更新不归零）及 `PARTIAL_CANCEL`（分支隔离局部取消）。

## 本地运行验证

```bash
PYTHONPATH=. python3.12 -m unittest discover -s tests -v
```
