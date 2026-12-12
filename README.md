# egg-waffle-agentic-robot

人形机器人鸡蛋仔制作 Demo（方案 A：固定站位、腰部转向、双臂协同、末端 Dex1-1 夹爪 + 专用夹具、头部视觉）。

当前版本已对齐 **宇树 Unitree G1-D + Dex1-1 + `lab_shop.usda`**，采用：

> **单本体全局总控 Supervisor + 阶段作用域子智能体（Stage Sub-Agents）+ 非对称 PPO/RMA 底层策略 + SafetyReflex 安全壳 + StationServices 场站服务层**

本地 CPU Mock CI 可运行；远端 GPU 训练强制使用 Isaac Lab，缺少 CUDA/Isaac/资产时直接失败，不静默退回 CPU 或 Mock。

---

## 1. G1-D 19 DoF 唯一契约

`hal/spec.py` 是训练与部署唯一契约源。动作顺序冻结为：

```text
[lift_sync, torso_pitch, torso_yaw,
 left_arm(7), right_arm(7),
 left_gripper, right_gripper] = 19
```

- `lift_sync` 对应物理 `LZ_mt + LZ_it`，两个源关节同步取均值/同目标。
- `torso_pitch` 对应 `Yaw_Joint`。
- `torso_yaw` 对应 `torso_Joint`。
- 固定轮式底座 `AGV_link`，符合方案 A 固定站位。
- 动作空间：`19`，归一化 `[-1,1]`；Isaac 适配层映射为**关节增量 + 限位/阻抗目标**，绝不直接把归一化值当绝对关节角。
- 观测：`obs_dim=72`；历史：`(16, 63)`，每步 `(q, dq, action, f_ee)`。
- 契约指纹随 `CONTRACT_VERSION` 写入每个 ONNX 的 `policy_meta.json`；部署端指纹不一致会拒绝加载。

```python
from hal import spec
assert spec.ACTION_DIM == 19
assert spec.OBS_DIM == 72
assert spec.HISTORY_SHAPE == (16, 63)
assert len(spec.ACTION_NAMES) == 19
spec.assert_contract()
```

---

## 2. G1-D 资产与挂载

官方远端默认路径（`configs/robot_and_station.yaml`）：

```text
robot.urdf_path = /workspace/assets/unitree_ros/robots/g1_d_description/g1_d_with_dex1_1.urdf
scene.usd_path  = /workspace/Tasks/humanoid/h-map/examples/lab_3x6/assets/scenes/lab_shop.usda
scene.default_station = E1
```

- `g1_d_with_dex1_1.urdf` 旁边需要 71 个官方 STL mesh。
- `lab_shop.usda` 默认工位 `E1`，包含 `/Model/Base`、`/Model/Lid`、`ServingCounter_01`、`SauceBottles_01`、`CoolingRack_01`。
- `Dex1_finger_link_{1,2}` 碰撞体在加载时替换为解析硅胶指垫，摩擦系数 `1.25`。
- `physics.disable_gravity: false` 是显式硬约束；`IsaacLabRobot` 会读取并校验，读取不到重力直接报错。

如服务器路径不同，设置根目录覆盖：

```bash
export EGG_WAFFLE_ASSETS_ROOT=/data/egg_waffle
# 则 /workspace/assets/... 会解析为 /data/egg_waffle/assets/...
```

---

## 3. 本地 CPU 快速验证

要求：Python 3.10+、Git；无需 GPU、PyTorch、Isaac Lab。

```bash
cd egg-waffle-agentic-robot
bash scripts/run_local_ci.sh
```

脚本会：

1. 自动创建 `.venv` 并安装 `requirements.txt`；
2. 打印 19 DoF 契约；
3. 运行 5 个技能的 CPU 零策略健康检查（显式 `gravity_enabled` 与 Clean Reset 元数据）；
4. 运行 pytest：19 DoF 契约、ONNX、SafetyReflex、订单 FSM、VLM 护栏、Gate 1 真实 ONNX 加载、PPO step-before 缓存；
5. 输出 `artifacts/ci/pytest.xml` / `pytest.log`。

本地模式仅用于 CPU Mock：

```bash
python -m runtime --brain_mode rule --orders 1
```

`Supervisor` 现在必须显式注入 `station_services` 与 `quality_oracle`；本地 Mock 使用：

```python
from hal.mock_robot import MockRobot
from runtime.station_services import MockQualityOracle, MockStationServices
from runtime.supervisor import Supervisor

supervisor = Supervisor(
    MockRobot(),
    station_services=MockStationServices(),
    quality_oracle=MockQualityOracle(),
)
```

---

## 4. 远端官方服务器环境（算力方指南）

### 4.1 软硬件需求表

| 项目 | 要求 |
|---|---|
| OS | Ubuntu 22.04 LTS |
| GPU 驱动 | NVIDIA Driver **535 / 550 稳定版**；**明确避开 595.80 系列的无头渲染段错误** |
| CUDA | 12.x |
| 仿真 | **Isaac Sim 5.1.0 + Isaac Lab 2.1.0** |
| Python | 3.10 |
| PyTorch | CUDA 12.x 版本，推荐 `torch==2.5.1` / `torchvision==0.20.1` |
| GPU | 推荐 5 × RTX 4090 24G 或 L40S 48G；单轮 3–5 小时 |
| 8 卡 3-Seed 赛马 | 8–12 小时 |
| 单卡保底 | 10–14 小时 |
| CPU/内存 | 每卡至少 8–12 核 CPU、32–64 GB 内存 |
| 无头渲染 | A100/H100 或高版本驱动全程使用 `--headless --no-video` + 离线渲染 |

> 版本必须固定。不要在 Isaac Lab 2.1.0 镜像里用 pip 随意升级/降级 Isaac Sim、PyTorch 或 CUDA。

### 4.2 Docker 镜像

`docker/Dockerfile` 基于：

```text
nvcr.io/nvidia/isaac-lab:2.1.0
```

NGC 访问需要 NVIDIA 账号并接受许可；如无法直连，请在内网镜像后通过：

```bash
docker build -f docker/Dockerfile \
  --build-arg ISAAC_LAB_IMAGE=<internal-mirror>/isaac-lab:2.1.0 \
  -t egg-waffle-g1d:isaac5.1 .
```

镜像内置 `torch==2.5.1`、`onnxruntime-gpu`、`gymnasium`、`trimesh`、`imageio[ffmpeg]`，并在构建时执行 `import isaaclab/torch`；CUDA 可用性由运行时严格冒烟检查，避免 Docker build 阶段无 GPU 误判。

### 4.3 六个步骤：从零到回传

#### Step 1 — 拉取私有仓库（Deploy Key）

在目标服务器生成只读 Deploy Key，添加到 GitHub 仓库 `Settings → Deploy keys`：

```bash
ssh-keygen -t ed25519 -C "g1d-remote" -f ~/.ssh/g1d_deploy
cat ~/.ssh/g1d_deploy.pub
git clone git@github.com:wocwo/egg-waffle-agentic-robot.git
cd egg-waffle-agentic-robot
```

#### Step 2 — 配环境 / 起 Docker

```bash
docker run --gpus all --rm -it \
  -e EGG_WAFFLE_ASSETS_ROOT=/workspace \
  -v /data/unitree_ros:/workspace/assets/unitree_ros:ro \
  -v /data/h-map:/workspace/Tasks:ro \
  -v "$PWD/artifacts:/app/artifacts" \
  egg-waffle-g1d:isaac5.1
```

镜像必须能通过：

```bash
python -c "import torch; assert torch.cuda.is_available()"
python -c "import isaaclab"
```

#### Step 3 — 跑本地 CPU 验收

在 GPU 机器上同样先跑：

```bash
bash scripts/run_local_ci.sh
```

预期：全部测试 PASS；缺少 torch 时仅可选 `Torch→ONNX` 测试 skip，CPU 验收仍 PASS。

#### Step 4 — 核对资产挂载

```bash
ls -l /workspace/assets/unitree_ros/robots/g1_d_description/g1_d_with_dex1_1.urdf
find /workspace/assets/unitree_ros/robots/g1_d_description -name '*.STL' -o -name '*.stl' | wc -l   # 应为 71
ls -l /workspace/Tasks/humanoid/h-map/examples/lab_3x6/assets/scenes/lab_shop.usda
python -c "from runtime.config import load_robot_config; load_robot_config(require_assets=True); print('assets ok')"
```

#### Step 5 — 跑 30 秒严格 GPU 冒烟

```bash
bash scripts/smoke_test_gpu.sh --gpus 1 --num-envs 4
```

该脚本会强制：

- `torch.cuda.is_available() == True`
- `import isaaclab` 成功
- 可见 GPU 数 `>= --gpus`
- 真实 Isaac 4-env reset + 20 步物理静置 + Clean Reset `|f_ee| < 1.0 N` + 10 步物理步进
- 4-env、`--env-backend isaac --headless --no-video` 的训练步
- 任一失败立即 `exit 2`，**不会**回退 CPU/BaseTaskEnv。

#### Step 6 — 跑全量流水线并回传

远端的真实 runtime 需要实现 `ISAAC_RUNTIME` 工厂。约定为：

```text
# 内置工厂：runtime.isaac_runtime:build_runtime
factory() -> (
    Supervisor, BaseRobot, StationServices, QualityOracle,
    force_injector,  # 25 N / 100 N 真实接触力注入，返回 SafetyDecision
    fault_injector,  # product_dropped 等物理故障注入，fault_injector(kind, count)
)
```

内置工厂从环境变量加载实验室内核，必须提供：

```bash
export EGG_WAFFLE_ENV_FACTORY="your_isaac_module:build_env"
export EGG_WAFFLE_ANNOUNCE_CALLBACK="your_station_module:announce"
export EGG_WAFFLE_COMPLETE_CALLBACK="your_station_module:complete"
export EGG_WAFFLE_DISPOSE_CALLBACK="your_station_module:dispose"
export EGG_WAFFLE_IMAGE_PROVIDER="your_camera_module:capture"
# Gate 2 必需：
export EGG_WAFFLE_FORCE_INJECTOR="your_test_module:inject_force"
export EGG_WAFFLE_FAULT_INJECTOR="your_test_module:inject_fault"
```

其中 `Supervisor` 应使用 `Supervisor.for_isaac(...)` 构建，Stage 2/3/4 使用 `PolicyRunner` 加载训练后的 ONNX。`force_injector`/`fault_injector` 是 `gpu_isaac` Gate 2 的硬性要求，不能用 Mock 代替。

```bash
export ISAAC_RUNTIME="runtime.isaac_runtime:build_runtime"
bash scripts/run_remote_pipeline.sh --gpus 5 --isaac-runtime "$ISAAC_RUNTIME"
```

流水线顺序：

1. 严格 30 s GPU 冒烟；
2. 5 个技能训练（默认一个技能一张 GPU）；
3. Phase 2 `handoff_buffer.npz` 串联微调；
4. **`eval_gates.py --mode gpu_isaac`**；
5. 仅当 `gate_report.json.passed` 且 `release_eligible=true` 时才打包；
6. 回传 `release_bundle.tar.gz`。

回传后核对：

```bash
tar -tzf release_bundle.tar.gz | head
tar -xOf release_bundle.tar.gz artifacts/acceptance/gate_report.json | \
  python -c "import json,sys; r=json.load(sys.stdin); assert r['passed'] and r['mode']=='gpu_isaac'"
sha256sum release_bundle.tar.gz
```

---

## 5. 训练与导出

### 5.1 严格后端

```bash
# 真实 G1-D / Isaac（远端唯一发布路径）
python -m train.train_skill \
  --skill "S1-1:grasp_carry_cup" \
  --env-backend isaac --headless --no-video \
  --total-steps 2000000 --num-envs 64

# 仅本地 CPU 调试；显式选择 mock，不是静默 fallback
python -m train.train_skill \
  --skill "S1-1:grasp_carry_cup" \
  --env-backend mock --total-steps 4096 --num-envs 8
```

`--env-backend isaac` 缺 CUDA、缺 Isaac Lab、缺任务注册、缺 gravity/Clean Reset 元数据时都会非零退出。

### 5.2 PPO 正确性

- Rollout 使用 `train/ppo.py::RolloutBuffer`，严格执行 **step-before**：`obs/history/privileged/action/logp/value` 在 `env.step()` 前入 buffer。
- 动作使用 `SquashedNormal`，`log_prob` 带 tanh 变换的 Jacobian，保证采样边界与 logprob 一致。
- GAE、value bootstrap、DDP 与 `clip_grad_norm` 保持。
- 训练输出：`policy.onnx + policy_meta.json + policy_state.pt + handoff_buffer.npz`。

### 5.3 Phase 2

```bash
python -m train.finetune_chained \
  --handoff artifacts/policies/S1-1_grasp_carry_cup/handoff_buffer.npz \
  --skill "S1-2:pour_and_return" \
  --init-from artifacts/policies/S1-1_grasp_carry_cup/policy_state.pt \
  --env-backend isaac --headless --no-video \
  --only-success
```

---

## 6. Gate 验收：CPU Mock 与 GPU Isaac 严格分离

```bash
# 本地 CPU，仅用于开发；release_eligible=false
python eval/eval_gates.py --mode cpu_mock --policy-root /tmp/g1d_policies

# 远端发布唯一门控；release_eligible=true
python eval/eval_gates.py \
  --mode gpu_isaac \
  --policy-root artifacts/policies \
  --isaac-runtime "$ISAAC_RUNTIME"
```

- Gate 1 **只加载** `policy_root` 下由 `policy_meta.json` 标识的 5 个 `policy.onnx`；绝不新建随机 NumPy 策略。
- CPU 模式 Gate 2/3 用 Mock；GPU 模式必须提供 Isaac runtime 工厂，并执行真实 Clean Reset、F/T 与订单。
- `release_eligible=false` 的报告永远不能打包发布。

---

## 7. StationServices / QualityOracle

机器人本体只保留物理接口；场站业务被抽出：

```text
runtime/station_services.py
├── StationServices
│   ├── MockStationServices
│   ├── IsaacStationServices  (需要 announce/complete 回调)
│   └── RealStationServices   (需要 vendor 回调，fail-closed)
└── QualityOracle
    ├── MockQualityOracle
    ├── IsaacQualityOracle    (image_provider + VLM，禁止无图伪装)
    └── RealQualityOracle
```

Supervisor 不再调用 `set_stage/query_quality/call_customer/complete_order` 等 MockRobot 专属方法。Stage 3/4 的品质判定来自 `QualityOracle`。

---

## 8. 目录结构

```text
egg-waffle-agentic-robot/
├── configs/
│   ├── robot_and_station.yaml     # G1-D 19 DoF / lab_shop / 资产路径 / 工艺参数
│   ├── train_dr.yaml              # num_envs / Isaac 任务 / 域随机化 / 课程
│   ├── acceptance_criteria.yaml   # 72/63/19 契约与 Gate 阈值
│   └── brain_config.yaml
├── hal/
│   ├── spec.py                    # G1-D 19 DoF 唯一契约
│   ├── base_robot.py
│   ├── mock_robot.py
│   ├── isaac_robot.py             # AppLauncher/Articulation/ContactSensor/Clean Reset
│   └── real_robot_stub.py
├── runtime/
│   ├── types.py
│   ├── safety_reflex.py
│   ├── policy_runner.py
│   ├── primitives.py
│   ├── vlm_client.py
│   ├── recovery_memory.py
│   ├── order_service.py
│   ├── supervisor.py
│   ├── station_services.py        # 新：StationServices / QualityOracle
│   ├── config.py                  # 新：严格 YAML/资产路径加载
│   ├── isaac_runtime.py           # 新：gpu_isaac runtime 工厂
│   └── __main__.py
├── stages/
│   ├── stage2_fetch/
│   ├── stage3_cook/
│   └── stage4_pack/
├── train/
│   ├── rma_policy.py
│   ├── ppo.py                     # 新：RolloutBuffer + SquashedNormal
│   ├── train_skill.py
│   ├── finetune_chained.py
│   ├── env_health_check.py
│   ├── isaac_smoke.py             # 新：4-env Clean Reset + 10 步
│   ├── rewards/base_reward.py
│   ├── envs/base_task_env.py
│   ├── envs/skill_envs.py
│   └── envs/isaac_vector_env.py   # 新：严格 Isaac 向量环境
├── eval/
│   ├── eval_gates.py              # cpu_mock / gpu_isaac
│   └── render_offline_mp4.py
├── scripts/
│   ├── run_local_ci.sh
│   ├── smoke_test_gpu.sh
│   └── run_remote_pipeline.sh
├── docker/{Dockerfile,README.md}
├── tests/
├── requirements.txt
├── requirements-gpu.txt
└── README.md
```

---

## 9. 当前验收

```text
bash scripts/run_local_ci.sh
28 passed (local .venv with torch); 27 passed + 1 optional skip on torch-free CPU CI
LOCAL CPU CI: 100% PASS
```

新增覆盖：

- G1-D 19 DoF 名称/顺序/切片；
- MockRobot 不再含 `set_stage/query_quality/call_customer/complete_order`；
- PPO step-before 缓存；
- `--env-backend isaac` 缺 CUDA/Isaac 必须非零退出；
- Gate 1 只从训练产物加载 ONNX；
- `Torch→ONNX→PolicyRunner`（安装了 torch 时执行）。

---

## 10. 安全与接入声明

- 真机 `RealRobotStub` 继续 fail-closed；不能用软件假数据代替 F/T 与安全继电器。
- 任何 Isaac runtime 缺失、资产缺失、重力未开启、Clean Reset 失败、Gate 未通过，都必须非零退出。
- 不要把 token、Deploy Key 私钥、API Key 写入仓库或 Docker 镜像；远端使用环境变量/挂载密钥。
- A100/H100 或新驱动环境统一 `--headless --no-video`；视觉质检需要相机时单独开启 `--no-video=false`，不要用无图 VLM 伪装视觉验收。
