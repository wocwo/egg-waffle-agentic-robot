# egg-waffle-agentic-robot

人形机器人鸡蛋仔制作 Demo（方案 A：固定站位、腰部转向、双臂协同、末端夹爪 + 专用夹具、头部视觉）的 **Step 1：本地无 GPU 骨架 + Mock CI**。

架构核心不是“多 Agent 自由聊天”，而是：

> **单本体全局总控（Supervisor）+ 阶段作用域子智能体（Scoped Stage Sub-Agents）+ 非对称 PPO/RMA 底层策略 + SafetyReflex 安全壳**

当前状态：**CPU-only 本地 CI 全部通过**（5 个 ONNX 策略、反射安全、订单 FSM、VLM 护栏）。远端 GPU 训练入口已就绪，等待真实机器人 / Isaac Lab 参数与硬件标定。

---

## 1. 为什么这样设计

| 风险 | 本仓库的硬约束 |
|---|---|
| 训练与部署观测维度漂移 | `hal/spec.py` 是唯一契约源，`train/` 与 `runtime/` 共同 import；导出策略带契约指纹 |
| 多 Agent 互相聊天导致不可审计 | 只有 Supervisor 能读写唯一 `WorldState`；Stage 2/3/4 顺序执行、互不通信 |
| Stage 1/5 被 LLM 拖慢或幻觉 | 接单与出餐是 0-LLM 确定性模块 |
| 夹爪/炉体碰撞 | 三层 `SafetyReflex`；95 N 硬件底线不可由模型绕过 |
| VLM 输出危险参数 | 本地三道护栏：硬钳位、安全走廊前置、5 s 超时降级 |
| 失败单无限重试 | Stage 3/4 品质失败强制 `dispose_waste` 回 Stage 2；全局连续失败 2 次暂停并转人工 |
| 无头 RTX 渲染崩溃 | `eval/render_offline_mp4.py` 用 PIL 等距 3D 投影离线出图/MP4 |

---

## 2. 架构

```
                        ┌─────────────────────────────────────┐
   order ingress ──────▶│ Supervisor (single writer)          │
                        │  WorldState / order queue / rollback│
                        │  circuit breaker: 2 consecutive fail│
                        └───────┬───────────────┬─────────────┘
                                │               │
                  Stage 1 (0-LLM)               Stage 5 (0-LLM)
                  intake / assign               announce / 60 s reminder
                                │               │ 5 s pickup -> reset
                 ┌──────────────┴───────────────┴──────────────┐
                 │ Stage 2 fetch   Stage 3 cook   Stage 4 pack  │
                 │ S1-1            S1-2/3/4        S1-5         │
                 │ ONNX + gate     ONNX + gate     ONNX + gate  │
                 │ scoped prompt   scoped prompt   scoped prompt│
                 └──────────────┬───────────────────────────────┘
                                │ one-way ExecutionReport
                        ┌───────▼────────┐
                        │ SafetyReflex   │  FREE_MOVE / CONTROLLED_CONTACT / HARD_LIMIT
                        └───────┬────────┘
                        ┌───────▼────────┐
                        │ HAL            │  MockRobot | IsaacLabRobot | RealRobotStub
                        └────────────────┘

   Exception / visual QC only:
   Supervisor ──▶ VLMClient (Qwen3-VL-Plus / Gemini-2.5-Pro, OpenAI-compatible)
                  ├─ guardrail 1: z_clearance [0.10,0.25], f_limit <= 45 N
                  ├─ guardrail 2: prepend move_to_safe_corridor
                  └─ guardrail 3: >5 s -> deterministic FallbackReasoner
```

### 阶段边界

- **Stage 1（接单）**：校验订单、分配号、写 `WorldState`，0 LLM。
- **Stage 2（取料）**：`S1-1 grasp_carry_cup`；只允许取杯/携带/放回相关工具。
- **Stage 3（加工）**：`S1-2 pour_and_return`、`S1-3 bimanual_flip`、`S1-4 demold_waffle`。
- **Stage 4（装盒）**：`S1-5 bimanual_box_pack`。
- **Stage 5（出餐）**：叫号、60 s 未取提醒、取走 5 s 内消单复位，0 LLM。

Stage 2/3/4 只在异常或视觉质检时唤醒精简 VLM，并将 `ExecutionReport + paeb_trace + 双视角图` 打包成一次工具调用请求。阶段之间没有平级通信。

---

## 3. 快速开始（本地 CPU）

要求：Python 3.10+、Git。无需 PyTorch、CUDA、Isaac Lab。

```bash
git clone <your-repo-url> egg-waffle-agentic-robot
cd egg-waffle-agentic-robot
bash scripts/run_local_ci.sh
```

脚本会自动：

1. 若无 `.venv` 或依赖缺失，创建 `.venv` 并安装 `requirements.txt`；
2. 打印统一契约（`obs=62`、`history=(16,50)`、`action=16`、契约指纹）；
3. 运行 5 个技能的零策略物理体检（重力必须开启、Clean Reset `|f_ee| < 1 N`）；
4. 运行 4 组 pytest；
5. 输出 JUnit 报告到 `artifacts/ci/`。

手动跑测试：

```bash
source .venv/bin/activate
pytest -v tests/test_onnx_pipeline.py tests/test_reflex_and_fsm.py \
         tests/test_full_mock_order.py tests/test_vlm_guardrails.py

# 单笔 Mock 订单（可切换 brain_mode；异常时才唤醒 VLM）
python -m runtime --brain_mode rule --orders 1
python -m runtime --brain_mode hybrid --drop 1
```

### 当前本地验收

```text
18 passed
```

覆盖点：

| 测试 | 验收 |
|---|---|
| `test_onnx_pipeline.py` | 5 个 RMA Actor CPU 前向无 NaN；导出 ONNX；`runtime/policy_runner.py` 纯 ONNXRuntime 加载并对齐 NumPy；`dummy.onnx` 可推理；部署路径不 import torch/train |
| `test_reflex_and_fsm.py` | 25 N 触发 `+f_vec + +Z` 柔顺退离至 <2 N（3–5 cm）；100 N 触发 `HARD_FAULT`；5 s 防抖；成品掉落清理并回 Stage 2；连续 2 次失败暂停告警 |
| `test_full_mock_order.py` | 完整 1 单：接单 → 取料 → 加工 → 装盒 → 出餐消单复位；`paeb_trace.jsonl` 可解析；60 s 提醒/取走复位 |
| `test_vlm_guardrails.py` | `z_clearance=0.01` 钳位到 `0.10`；`f_limit=80` 钳位到 `45`；高危动作自动前置安全走廊；>5 s 超时降级 Fallback Reasoner |

---

## 4. 目录结构

```text
egg-waffle-agentic-robot/
├── configs/
│   ├── robot_and_station.yaml     # 硬件/工位参数，全部待标定项显式 TODO
│   ├── train_dr.yaml              # 域随机化 + gravity=true + clean reset
│   ├── acceptance_criteria.yaml   # Gate 1/2/3 机器可读阈值
│   └── brain_config.yaml          # 双 VLM 端点、超时、护栏、工具范围
├── hal/
│   ├── spec.py                    # ★ 唯一契约源：obs/history/action/坐标变换
│   ├── base_robot.py              # HAL 抽象接口
│   ├── mock_robot.py              # 故障注入：超力/倾角/空抓/掉落/品质
│   ├── isaac_robot.py             # Isaac Lab 延迟导入适配层（远端 GPU）
│   └── real_robot_stub.py         # 真机 fail-closed 脚手架，禁止静默上线
├── train/
│   ├── rma_policy.py              # NumPy CPU Actor + torch GRU Actor-Critic + ONNX
│   ├── rewards/base_reward.py     # 4 层奖励：PBRS/里程碑/安全/平滑
│   ├── envs/base_task_env.py      # CPU 任务环境 + Clean Reset + V2 render hook
│   ├── envs/skill_envs.py         # 5 个技能环境与专属奖励
│   ├── train_skill.py             # DDP 非对称 PPO + ONNX/policy_meta 导出
│   ├── finetune_chained.py        # Phase 2 handoff_buffer 串联微调
│   └── env_health_check.py        # 零策略物理体检
├── runtime/
│   ├── types.py                   # ExecutionReport/ContactDiag/WorldState
│   ├── safety_reflex.py           # 三层安全反射
│   ├── policy_runner.py           # 纯 ONNXRuntime，无训练框架依赖
│   ├── primitives.py              # 确定性技能 + policy→safety→HAL
│   ├── vlm_client.py              # VLM 输入打包 + Tool Calling + 3 道护栏
│   ├── recovery_memory.py         # paeb_trace.jsonl
│   ├── order_service.py           # 5 s 防抖 + 3 s 出单 SLA
│   ├── supervisor.py              # 唯一总控 + 回滚 + 熔断
│   └── __main__.py                # `python -m runtime --brain_mode ...`
├── stages/
│   ├── base.py
│   ├── stage2_fetch/{sub_agent.py,prompt.yaml}
│   ├── stage3_cook/{sub_agent.py,prompt.yaml}
│   └── stage4_pack/{sub_agent.py,prompt.yaml}
├── eval/
│   ├── eval_gates.py              # Gate 1/2/3 自动验收
│   └── render_offline_mp4.py      # 离线 3D 渲染，无 RTX
├── tests/                         # 4 组 CPU 测试
├── scripts/
│   ├── run_local_ci.sh            # ★ 本地全量 Mock CI
│   ├── smoke_test_gpu.sh          # 远端 30 s / 4 env 冒烟
│   └── run_remote_pipeline.sh     # 冒烟→5 卡训练→串联微调→Gate→打包
├── docker/{Dockerfile,README.md}
├── .github/workflows/             # CPU CI + 手动 GPU 冒烟
├── requirements.txt               # 本地 CPU 依赖
├── requirements-gpu.txt           # 远端训练依赖
└── README.md
```

---

## 5. 唯一契约（`hal/spec.py`）

### 观测：62 维，固定偏移

| 段 | 维度 |
|---|---:|
| `joint_pos` | 14 |
| `joint_vel` | 14 |
| `ee_pose_left/right` | 7 + 7 |
| `ee_force_left/right` | 3 + 3 |
| `torso_yaw` | 1 |
| `target_rel_left/right` | 3 + 3 |
| `stage_onehot` | 5 |
| `gripper_state` | 2 |

- Actor 输入局部相对坐标，而非世界坐标。
- 历史缓冲区：`(16, 50)`，每步 `(q, dq, action, f_ee)`。
- 动作：16 维归一化 `[-1,1]`；最后 2 维映射到夹爪开度 `[0,1]`。
- 坐标变换：`world_to_local`、`local_to_world`、`relative_target_local`、`compliance_direction`。
- ONNX / `policy_meta.json` 写入 `contract_fingerprint`；部署端指纹不一致直接拒绝加载。

```python
from hal import spec

assert spec.OBS_DIM == 62
assert spec.HISTORY_SHAPE == (16, 50)
assert spec.ACTION_DIM == 16
spec.assert_contract()
```

### ONNX 接口

```text
obs      float32 [B, 62]
history  float32 [B, 16, 50]
action   float32 [B, 16]
```

`runtime/policy_runner.py` 只依赖 `numpy + onnxruntime`，禁止 import `torch` / `train.*`，并有对应测试守护。

---

## 6. SafetyReflex 三层

| 模式 | 行为 |
|---|---|
| `FREE_MOVE` | 接触 `|f| > 20 N` 不熔断；沿 `+f_vec/|f_vec|` 叠加微量 `+Z`，以 1 cm/步柔顺退离 3–5 cm；有效力 `< 2 N` 后返回 `BLOCKED_BY_CONTACT`，`recoverable=True` |
| `CONTROLLED_CONTACT` | 允许正常作业力 `< 45 N`；超过则进入柔顺退离 |
| `HARD_LIMIT` | `>= 95 N` 硬件急停，返回 `HARD_FAULT`，`recoverable=False`，必须人工复位 |

```python
from runtime.safety_reflex import SafetyReflex
from runtime.types import SafetyMode

reflex = SafetyReflex(SafetyMode.FREE_MOVE)
decision = reflex.process([20.0, 0.0, 15.0])
print(decision.status, decision.motion_vector, decision.recoverable)
```

---

## 7. Supervisor 订单 FSM

```text
RECEIVED -> QUEUED -> IN_PROGRESS
  Stage 1 (0-LLM)
  Stage 2 -> Stage 3 -> Stage 4 -> Stage 5 (0-LLM)
                         │
                         ├─ quality failure: dispose_waste -> Stage 2
                         └─ 2nd consecutive failure: PAUSED + human alert
  Stage 5: announce -> waiting pickup
           ├─ pickup <=5 s: complete -> home -> Stage 1
           └─ unclaimed >=60 s: re-announce + alert
```

关键 API：

```python
from hal.mock_robot import MockRobot
from runtime.order_service import OrderRequest
from runtime.supervisor import Supervisor

supervisor = Supervisor(MockRobot())
result = supervisor.process_order(OrderRequest("ORDER-001"), now=0.0)
assert result.success
assert result.stages_visited == [1, 2, 3, 4, 5]
```

- 订单 5 s 防抖：同订单 5 s 内重复提交只接收一次；超过 5 s 可重新提交。
- 出单 SLA：超过 3 s 记录 `dispatch_sla_missed` 告警，但不丢弃已接单。
- 品质失败：Stage 3/4 的 `undercooked/burnt/damaged/product_dropped` 必须 `dispose_waste` 并回到 Stage 2。
- 熔断：连续 2 次失败 `paused=True`，写 `human_alert` 与 `paused_for_human`，拒绝新单，等待 `resume()`。

---

## 8. VLM 大脑与三道本地护栏

- 默认模型：`qwen3-vl-plus`（主）/ `gemini-2.5-pro`（备），OpenAI 兼容接口。
- 运行模式：`--brain_mode rule | vlm | hybrid`（本地 CI 默认 `rule`，绝不发网络请求）。
- 输入：头部 + 腕部双视角 Base64、`ExecutionReport`、PAEB 最近 12 条。
- 输出强约束：`visual_diagnosis`、`recovery_strategy`、`tool_calls`。
- 护栏：
  1. `z_clearance ∈ [0.10, 0.25]`；`f_limit/force_limit <= 45 N`；
  2. 高危工具前自动补 `move_to_safe_corridor`；
  3. API `> 5 s`、无 key、坏 JSON → `FallbackReasoner`，确定性安全工具序列。

```python
from runtime.vlm_client import VLMClient
client = VLMClient(config_path="configs/brain_config.yaml", brain_mode="rule")
decision = client.diagnose(report, images={"head": head_jpg, "left_wrist": wrist_jpg})
```

---

## 9. 训练（远端 GPU）

### 5 个技能

| Skill | 环境 | 关键奖励/安全 |
|---|---|---|
| `S1-1:grasp_carry_cup` | `CupCarryEnv` | 20 N 自由移动阈值、杯距势能 |
| `S1-2:pour_and_return` | `PourEnv` | 倾角 3°、炉体位移 |
| `S1-3:bimanual_flip` | `BimanualFlipEnv` | 双臂内力 20 N、翻转里程碑 |
| `S1-4:demold_waffle` | `DemoldEnv` | 38 N 脱模力 |
| `S1-5:bimanual_box_pack` | `BoxPackEnv` | 18 N 双臂内力、装盒验收 |

### 训练约束

- `disable_gravity=False` 强制：传入 `True` 直接 `ValueError`。
- Clean Reset：静置 20 步后断言 `|f_ee| < 1.0 N`。
- Actor：局部相对坐标 + 16 步历史 GRU；Critic：额外 20 维特权物理（阻尼、摩擦、杯重、径向废力、双臂内力）。
- 4 层奖励：PBRS + ManiSkill 阶段门控 + 里程碑 − 安全（倾角 >5° 早停、>45 N、双臂内力、炉体位移）− 平滑（动作差分、关节限位 5% 软墙）。
- V2 录制钩子：`--record_v2_demos` 保存 `(head_rgb, wrist_rgb, state, action)`，供后续蒸馏 DiT/VLA。
- 导出：`policy.onnx + policy_meta.json + policy_state.pt + handoff_buffer.npz`。

```bash
# 单技能
python -m train.train_skill \
  --skill "S1-3:bimanual_flip" \
  --total-steps 2000000 --num-envs 64 --rollout-steps 128 \
  --record-v2-demos

# DDP 单机多卡
torchrun --standalone --nproc_per_node=4 -m train.train_skill \
  --skill "S1-1:grasp_carry_cup" --total-steps 2000000
```

Phase-2 导出的 `policy_state.pt` 可继续用于在线 PPO：

```bash
python -m train.train_skill --skill "S1-2:pour_and_return" \
  --init-from artifacts/chained/S1-2_pour_and_return/policy_state.pt
```

### Phase 2 串联微调

```bash
python -m train.finetune_chained \
  --handoff artifacts/policies/S1-1_grasp_carry_cup/handoff_buffer.npz \
  --skill "S1-2:pour_and_return" \
  --init-from artifacts/policies/S1-1_grasp_carry_cup/policy_state.pt \
  --only-success
```

### 一键远端流水线

```bash
TOTAL_STEPS=2000000 NUM_ENVS=64 bash scripts/run_remote_pipeline.sh
```

流程：`smoke_test_gpu.sh`（30 s / 4 env）→ 5 卡并行训练 → Phase 2 串联微调 → Gate 1–3 → `release_bundle.tar.gz`。

---

## 10. 验收与离线渲染

```bash
python eval/eval_gates.py --gate all
python eval/render_offline_mp4.py --output artifacts/offline_preview.mp4
```

- `Gate 1`：契约 + 5 个 ONNX 导出/加载 + `dummy.onnx`。
- `Gate 2`：25 N 柔顺退离、100 N 硬停、5 s 防抖、掉落回滚、2 次熔断。
- `Gate 3`：完整订单、Stage 1–5、PAEB、取餐复位。
- 渲染：PIL 等距 3D 投影，输出 PNG 序列；有 `imageio-ffmpeg` 或 `ffmpeg` 时编码 MP4。无 RTX / 无窗口依赖。

---

## 11. 硬件接入（上线前必须完成）

`configs/robot_and_station.yaml` 中所有 `TODO` 必须用实测数据替换，`hal/real_robot_stub.py` 会扫描并 fail-closed：

- 关节限位、速度、URDF 链接名、工具 TCP；
- 6 轴 F/T 量程/零漂、夹爪力控、硬件安全继电器与 95 N 急停链路；
- 视觉外参、头部/腕部相机标定；
- 炉体温度曲线、开合机构、杯/盒料仓定位；
- 工位号、网络、急停复位流程。

当前 `RealRobotStub` 故意不可用：它拒绝在参数未标定、看门狗/F-T 未验证时下发动作。

---

## 12. GitHub 初始化

本目录已经是一个完整可提交的仓库骨架。由于当前环境没有 `gh` 登录态，远端创建需在具备 GitHub 凭据的机器执行：

```bash
git init -b main
git add .
git commit -m "feat: step-1 egg-waffle agentic robot skeleton with CPU mock CI"
gh repo create egg-waffle-agentic-robot --private --source=. --remote=origin --push
# 或已有远端：
git remote add origin git@github.com:<account>/egg-waffle-agentic-robot.git
git push -u origin main
```

CI：

- `.github/workflows/cpu-ci.yml`：每次 push / PR 跑 CPU 全量 CI。
- `.github/workflows/gpu-smoke.yml`：`workflow_dispatch` 手动触发，需 self-hosted GPU runner。

---

## 13. 后续路线

1. 用真实 URDF / 工位标定替换 TODO，接入真机 F/T 与安全继电器。
2. 在 Isaac Lab 注册 5 个技能任务，替换 `train/envs` 的 CPU 占位环境。
3. 真实多卡跑满 5 技能，采集 `handoff_buffer.npz` 做 Phase 2。
4. 收集 V2 双视角数据，蒸馏 DiT/VLA 作为异常恢复的高层候选。
5. 现场做 FREE_MOVE / CONTROLLED_CONTACT 力阈值与柔顺步长标定，保留 95 N 硬件底线。
