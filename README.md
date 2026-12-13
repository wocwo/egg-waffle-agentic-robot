# Egg-Waffle Agentic Robot (`egg-waffle-agentic-robot`)

面向**鸡蛋仔人形机器人 Demo（方案 A：固定站位、腰部转向、双臂协同、末端夹爪+专用夹具、头部视觉）**的端到端具身智能训练与部署仓库，本体对齐 **Unitree G1-D 旗舰版 + Dex1-1 二指平行夹爪** 与 **`lab_shop.usda`** 仿真场景。

本仓库采用**“本地纯 CPU 验接口 + 远端多卡一键训练与验收”**的解耦设计：
- **底层小脑（System 1）**：5 个核心强接触操作技能使用 **Asymmetric PPO + 16 步 RMA 历史编码器** 在 Isaac Lab 中多卡并行训练，训练完成后自动导出轻量 `ONNX` + `policy_meta.json`（部署端零训练框架依赖）。
- **安全反射壳（System 0）**：`SafetyReflex` 三模式保护（`FREE_MOVE` > 20 N 沿 `+f_vec` 柔顺退离至 < 2 N；`CONTROLLED_CONTACT` 允许 < 45 N；`95 N` 硬件急停底线）。
- **上层总控与子智能体（System 2）**：`Global Supervisor`（订单防抖、黑板状态机、不合格品清理重做、连续失败 2 次暂停转人工）+ Stage 2/3/4 局部 `Sub-Agent`（支持 `rule | vlm | hybrid` 模式，带 3 道本地安全护栏与 >5s 超时降级）。

### 统一本体与接口契约（Unitree G1-D + Dex1-1）
- `obs_dim = 72` | `history_shape = (16, 63)` | `action_dim = 19` | `fingerprint = ac3b3a5ab5f53ec9`
- **19 维动作顺序**：`[lift_sync (LZ_mt+LZ_it), torso_pitch (Yaw_Joint), torso_yaw (torso_Joint), left_arm(7), right_arm(7), left_gripper, right_gripper]`，固定轮式底座 `AGV_link`。

---

## 一、远端宿主机硬件与驱动要求

| 阶段 / 档位 | 推荐 GPU 型号 | 推荐卡数 | 单卡显存 | 宿主机配置建议 | 预计总耗时 | 说明 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **冒烟体检（必跑）** | RTX 4090 / L40S / A100 | 1 张 | ~4–6 GB | ≥ 8 核 / 32 GB RAM | **5–10 分钟** | 4 并行环境校验资产路径、关节名与零穿模静置 |
| **V1 标准训练（推荐）** | **RTX 4090 (24G) / L40S (48G)** | **5 张**（每技能 1 卡） | 10–16 GB | ≥ 64 核 / 256 GB RAM | **3–5 小时** | 5 技能并行预训 + Phase 2 串联微调 + Gate 1–3 验收 |
| **V1 高准确率冲刺** | **RTX 4090 / L40S / A100** | **8 张** | 10–16 GB | ≥ 64 核 / 256 GB RAM | **8–12 小时** | 5 技能 × 3 Seed 赛马，自动挑选最优 ONNX |
| **V1 最低保底** | RTX 4090 (24G) | 1 张 | 10–16 GB | ≥ 12 核 / 64 GB RAM | **10–14 小时** | 5 个技能单卡串行排队执行 |

- **操作系统**：Ubuntu 22.04 LTS（x86_64）
- **NVIDIA 驱动**：强烈建议使用 **535.x 或 550.x 稳定版**。⚠️ 请避开 `595.80` 驱动（实测在 Isaac Sim 5.1.0 无头渲染下会触发 `librtx.scenedb.plugin.so` 段错误崩溃）。
- **显卡与调度说明**：
  - 优先推荐 **L40S / RTX 4090**（自带 RT Core，兼顾物理仿真吞吐与后续渲染）；若使用 **A100 / H100**，V1 训练与评测默认使用 `--headless --no-video` + 离线 3D 渲染出片，可正常运行。
  - Isaac Lab 单技能在单卡 2048–4096 并行环境下已接近吞吐饱和，默认采用 **“1 卡 1 技能”** 并行，无需单技能跨卡 DDP。

---

## 二、软件环境准备（优先复用现有 Isaac Sim 5.1.0 + Isaac Lab）

### 方式 A：复用原机已装好的 Isaac Sim 5.1.0 + Isaac Lab（默认/推荐）

**无需重装 Docker、无需重装 Isaac Sim、无需重装 Isaac Lab。** 直接激活原项目已验证的 Isaac Lab Python 环境，仅补装本项目轻量推理/评测依赖：

```bash
# 1. 激活原项目已经能跑 Isaac Lab 的 Python 环境
conda activate <your-existing-isaaclab-env>

# 2. 克隆本项目（Public HTTPS）
git clone https://github.com/wocwo/egg-waffle-agentic-robot.git
cd egg-waffle-agentic-robot

# 3. 仅补装轻量推理/评测/渲染依赖
pip install -r requirements.txt   onnx onnxruntime-gpu trimesh "imageio[ffmpeg]" pyyaml scipy pytest tensorboard openai
```

默认已内置：
- `train/envs/isaac_g1d_factory.py::make_isaac_g1d_env` 默认 G1-D 场景工厂；
- `runtime/isaac_default_callbacks.py` 默认叫号/消单/废品清理、仿真质量门控、外力/故障注入；
- 默认 `no_video=True`，**不初始化 RTX Camera / Replicator**，训练与评测走 `--headless --no-video` + 离线 3D 网格渲染，天然规避 Driver `595.80` 等高版本驱动的无头 RTX 渲染崩溃；
- 默认资产路径复用原机 G1-D URDF（71 STL）与 `lab_shop.usda`，路径不同时只需设 `EGG_WAFFLE_ASSETS_ROOT`，无需改代码。

### 安装后 10 秒环境校验（必须看到 `ALL ENV CHECKS PASSED!`）

```bash
python -c "
import torch, onnx, onnxruntime, trimesh, isaaclab
assert torch.cuda.is_available(), 'CUDA 不可用!'
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda)
print('GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print('ONNXRuntime providers:', onnxruntime.get_available_providers())
print('ALL ENV CHECKS PASSED!')
"
```

### 方式 B：全新 Conda 裸装（仅当原环境不存在时）

```bash
# 1. 创建 Python 3.10 环境
conda create -n egg_waffle python=3.10 -y
conda activate egg_waffle

# 2. 安装 PyTorch（CUDA 12.x）
pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121

# 3. 通过 pip 安装 Isaac Sim 5.1.0
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com

# 4. 拉取并安装 Isaac Lab 2.1.0
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && ./isaaclab.sh --install

# 5. 安装项目依赖
pip install -r requirements.txt   onnx onnxruntime-gpu trimesh "imageio[ffmpeg]" pyyaml scipy pytest tensorboard openai
```

### 方式 C：Docker 官方镜像（备用参考方案，不是默认路径）

仅在宿主机无法复用现有 Isaac 环境时使用。仓库 `docker/Dockerfile` 作为备用定义保留：

```bash
# 官方 Isaac Sim 5.1.0 镜像（约 15 GB）
docker pull nvcr.io/nvidia/isaac-sim:5.1.0

docker run --name egg-waffle-gpu -it --gpus all --network=host \
  -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" \
  -v /path/to/workspace:/workspace \
  nvcr.io/nvidia/isaac-sim:5.1.0 bash

# 容器内安装 Isaac Lab 2.1.0 与项目依赖
cd /workspace && git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && ./isaaclab.sh --install
cd /workspace/egg-waffle-agentic-robot
pip install -r requirements.txt -r requirements-gpu.txt -r requirements-render.txt
```

也可直接构建仓库备用镜像：

```bash
docker build -f docker/Dockerfile -t egg-waffle-g1d:isaac5.1 .
```

---

## 三、Unitree G1-D 与工位仿真资产准备

远端服务器需挂载以下两份仿真资产（默认路径写入 `configs/robot_and_station.yaml`，如实际目录不同，可通过环境变量 `EGG_WAFFLE_ASSETS_ROOT` 重定向根目录）：

1. **宇树 G1-D 旗舰版 + Dex1-1 官方模型**：
   - 默认路径：`/workspace/assets/unitree_ros/robots/g1_d_description/g1_d_with_dex1_1.urdf`（含配套 **71 个官方 STL 网格**）
   - 物理对齐说明：加载时将 `Dex1_finger_link_{1,2}` 碰撞体替换为解析硅胶指垫（`dex1_silicone_pad_friction: 1.25`），防止凸包指蹼顶飞炉具。
2. **厨房工位场景**：
   - 默认路径：`/workspace/Tasks/humanoid/h-map/examples/lab_3x6/assets/scenes/lab_shop.usda`
   - 包含 `E1 / E2` 鸡蛋仔炉、`W1–W3` 华夫炉（`/Model/Base` 与 `/Model/Lid`）、`ServingCounter_01`、`SauceBottles_01`、`CoolingRack_01` 等工位资产。

仓库内也提供了打包好的资产：`assets/assets_g1d_labshop.tar.gz`（21 MB，含 G1-D URDF + 71 STL + `lab_shop.usda`）。解压到 `/workspace`：

```bash
tar -xzf assets/assets_g1d_labshop.tar.gz -C /workspace
```

如资产位于其他路径，运行前先导出：
```bash
export EGG_WAFFLE_ASSETS_ROOT="/your/actual/assets/root"
```

资产包说明与 SHA256：[assets/README.md](assets/README.md)

---

## 四、拿到代码后的完整执行步骤（按序推进）

### Step 1：公开 HTTPS 克隆并安装依赖

本仓库为 **Public** 公开仓库，直接使用公开 HTTPS 克隆：

```bash
git clone https://github.com/wocwo/egg-waffle-agentic-robot.git
cd egg-waffle-agentic-robot
pip install -r requirements.txt -r requirements-gpu.txt -r requirements-render.txt
```

### Step 2：运行 5 秒 CPU 契约自检

```bash
bash scripts/run_local_ci.sh
```
**预期结果**：输出 `tests=34 passed=34 ... LOCAL CPU CI: 100% PASS`（此步仅验证契约与 Mock 逻辑，CPU Gate 默认标记 `release_eligible=false`）。

### Step 3：直接运行（默认已内置，无需回调环境变量）

默认路径已经内置，**不需要设置任何 `EGG_WAFFLE_*` 回调变量**：

- 默认场景工厂：`train/envs/isaac_g1d_factory.py::make_isaac_g1d_env`
- 默认场站回调：`runtime/isaac_default_callbacks.py`（叫号、消单、废品清理复位）
- 默认质量门控：仿真真值 `SimulationQualityOracle`（`no_video` 下不依赖 RTX 相机）
- 默认 Gate 2 注入器：真实任务外力/故障 hook 的封装，缺失时直接报错，不回退 Mock

只有路径与模型需要覆盖时才设变量：

```bash
# 资产路径不同才需要
export EGG_WAFFLE_ASSETS_ROOT="/your/actual/assets/root"

# 可选：接入真实 VLM 多模态自愈时才需要
export OPENAI_API_KEY="your_key"
export VLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export VLM_MODEL="qwen3-vl-plus"
```

> `run_local_ci.sh` 的预期输出为 `tests=34 passed=34 ... LOCAL CPU CI: 100% PASS`（默认 19 DoF 契约 + Mock 验收，`release_eligible=false`）。

### Step 4：运行 30 秒 GPU 冒烟与物理体检（必跑！）

**切勿跳过此步直接全量训练！**

```bash
bash scripts/smoke_test_gpu.sh
```
脚本将强制检查 CUDA、`isaaclab`、GPU 数量，并以 `--env-backend isaac --headless --no-video` 拉起 4 个真实 Isaac 环境执行 `reset` + 20 步物理静置（校验真实重力开启且 `|f_ee| < 1.0 N`）+ 10 步物理步进。
> **止损规则**：若冒烟报错（非零退出），**请立即停手**，将完整终端报错发回维护者排查。

### Step 5：一键启动全自动多卡训练、串联微调与验收管线

冒烟通过后，按服务器实际空闲的 GPU 编号启动（以 5 卡 `0,1,2,3,4` 为例；单卡传 `--gpus 0`）：

```bash
bash scripts/run_remote_pipeline.sh --gpus 0,1,2,3,4
```

脚本自动顺序执行 4 个阶段：
1. **Phase 1 并行预训练**：5 个核心操作技能（`S1-1: grasp_carry_cup`、`S1-2: pour_and_return`、`S1-3: bimanual_flip`、`S1-4: demold_waffle`、`S1-5: bimanual_box_pack`）并导出 `ONNX` + `policy_meta.json`。
2. **Phase 2 串联交接微调（`train/finetune_chained.py`）**：采集上游终态池 `handoff_buffer.npz` 微调下游，消除策略拼接断层。
3. **Phase 3 严格 `gpu_isaac` Gate 1–3 验收（`eval/eval_gates.py`）**：真实加载训练出的 `policy.onnx` 验收单技能扰动、安全反射与端到端全流程（仅 `gpu_isaac` 全绿且 `release_eligible=true` 才允许打包）。
4. **Phase 4 离线 3D 出片与打包**：调用 `eval/render_offline_mp4.py` 离线渲染验收视频，并打包全部产物。

---

## 五、跑完后需要回传的交付物

请核对并回传打包好的 `release_bundle.tar.gz`，确认包含：
- [ ] **5 个部署权重包**：`S1-1` ~ `S1-5` 各自的 `policy.onnx` + `policy_meta.json`
- [ ] **定量验收报告**：`gate_report.json`（`mode=gpu_isaac`、`release_eligible=true`、Gate 1–3 全 `PASS`）及训练日志
- [ ] **离线验收视频**：`eval/render_offline_mp4.py` 导出的 MP4（或 PNG 序列）
- [ ] **大脑与恢复轨迹**：`paeb_trace.jsonl`

> 如中途某阶段 FAIL，无需手动改超参或奖励函数，直接将失败阶段终端日志、`gate_report.json` 和 `paeb_trace.jsonl` 发回即可。

---

## 六、仓库目录结构速查

```text
egg-waffle-agentic-robot/
├── configs/      # 唯一配置源：robot_and_station.yaml (G1-D) / train_dr.yaml / acceptance_criteria.yaml / brain_config.yaml
├── hal/          # 硬件抽象层与契约源（spec.py, base_robot.py, isaac_robot.py, mock_robot.py, real_robot_stub.py）
├── train/        # 仅远端 GPU 使用：Asymmetric PPO + RMA、4 层奖励基类、5 技能环境、串联微调、Isaac 冒烟、默认 G1-D 工厂
├── runtime/      # 仿真评测 & 真机部署共用（零训练框架依赖）：SafetyReflex、ONNX 推理、原语、VLM 护栏、Supervisor、默认回调
├── stages/       # Stage 2/3/4 阶段作用域 Sub-Agent（局部 Prompt 与验收门控）
├── eval/         # Gate 1–3 自动化门控验收与离线 3D 渲染出片
├── tests/        # 本地纯 CPU 单元测试（34 项）
├── scripts/      # run_local_ci.sh / smoke_test_gpu.sh / run_remote_pipeline.sh
└── docker/       # Isaac Lab 2.1.0 / Isaac Sim 5.1.0 CUDA 容器定义
```
