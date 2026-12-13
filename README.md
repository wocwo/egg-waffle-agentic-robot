# Egg-Waffle Agentic Robot (`egg-waffle-agentic-robot`)

面向**鸡蛋仔人形机器人 Demo（方案 A：固定站位、腰部转向、双臂协同、末端夹爪 + 专用夹具、头部视觉）**的端到端具身智能训练与部署仓库，本体对齐 **Unitree G1-D 旗舰版 + Dex1-1 二指平行夹爪** 与 **`lab_shop.usda`** 仿真场景。

本仓库采用**“本地纯 CPU 验契约 + 远端全新裸机装环境 + 多卡一键训练/验收”**的设计：

- **底层小脑（System 1）**：5 个强接触技能用 **Asymmetric PPO + 16 步 RMA 历史编码器** 在 Isaac Lab 训练，自动导出 ONNX + `policy_meta.json`，部署端零训练框架依赖。
- **安全反射壳（System 0）**：`SafetyReflex` 三模式（FREE_MOVE > 20 N 柔顺退离至 < 2 N；CONTROLLED_CONTACT < 45 N；95 N 硬件急停）。
- **上层总控（System 2）**：Global Supervisor（防抖、状态机、不合格清理重做、连续失败 2 次暂停转人工）+ Stage 2/3/4 Sub-Agent（`rule | vlm | hybrid`，3 道本地护栏，>5 s 超时降级）。

## 统一契约（Unitree G1-D + Dex1-1，零变更）

```text
obs_dim       = 72
history_shape = (16, 63)
action_dim    = 19
fingerprint   = ac3b3a5ab5f53ec9
```

19 维动作顺序：

```text
[lift_sync (LZ_mt+LZ_it), torso_pitch (Yaw_Joint), torso_yaw (torso_Joint),
 left_arm(7), right_arm(7), left_gripper, right_gripper]
```

固定轮式底座：`AGV_link`。

---

## 一、宿主机基线

| 项目 | 要求 |
|---|---|
| 操作系统 | Ubuntu 22.04 LTS（x86_64） |
| GPU 驱动 | NVIDIA Driver **535.x / 550.x 稳定版**；⚠️ **避开 595.80**（Isaac Sim 5.1.0 无头 RTX 渲染会触发 `librtx.scenedb.plugin.so` 段错误） |
| CUDA | 12.x |
| GPU | **推荐 5 × RTX 4090 24G / L40S 48G**（1 卡 1 技能）；单卡 4090 可跑串行保底 |
| CPU / 内存 | 每卡 ≥ 8–12 核，32–64 GB RAM；5 卡节点建议 ≥ 64 核 / 256 GB |
| 仿真版本 | **Isaac Sim 5.1.0 + Isaac Lab 2.1.0** |
| Python | 3.10 |
| PyTorch | CUDA 12.x，推荐 `torch==2.5.1` / `torchvision==0.20.1` |

无头说明：默认 **`--headless --no-video`**，不初始化 RTX Camera/Replicator；验收视频由 `eval/render_offline_mp4.py` 离线 3D 网格渲染生成。A100/H100 或高版本驱动也走同一路径，规避无头 RTX 崩溃。

---

## 二、克隆仓库与内置资产包

仓库为 **Public**，直接公开 HTTPS 克隆：

```bash
git clone https://github.com/wocwo/egg-waffle-agentic-robot.git
cd egg-waffle-agentic-robot
```

仓库内置：

```text
assets/assets_g1d_labshop.tar.gz        约 21 MB
```

包含：

- `assets/unitree_ros/robots/g1_d_description/g1_d_with_dex1_1.urdf`
- 上述目录内 **71 个官方 STL 网格**
- `Tasks/humanoid/h-map/examples/lab_3x6/assets/scenes/lab_shop.usda`

该压缩包**仅包含仿真模型与场景资产，不包含 Isaac Sim / Isaac Lab 环境**，也不会安装 CUDA、PyTorch 或 Isaac 运行时。

### Docker 模式解压

```bash
mkdir -p ~/egg_waffle_ws
tar -xzf egg-waffle-agentic-robot/assets/assets_g1d_labshop.tar.gz -C ~/egg_waffle_ws
```

解压后目录为：

```text
~/egg_waffle_ws/assets/...
~/egg_waffle_ws/Tasks/...
```

容器启动时把 `~/egg_waffle_ws` 挂载到 `/workspace`，即可匹配默认路径：

```text
/workspace/assets/unitree_ros/robots/g1_d_description/g1_d_with_dex1_1.urdf
/workspace/Tasks/humanoid/h-map/examples/lab_3x6/assets/scenes/lab_shop.usda
```

### Conda / 无根目录权限模式解压

解压到自定义目录（不要依赖 `/workspace` 写权限）：

```bash
mkdir -p ~/egg_waffle_assets
tar -xzf egg-waffle-agentic-robot/assets/assets_g1d_labshop.tar.gz -C ~/egg_waffle_assets
export EGG_WAFFLE_ASSETS_ROOT="$HOME/egg_waffle_assets"
```

`EGG_WAFFLE_ASSETS_ROOT` 会把配置中的 `/workspace` 前缀重定向到该目录，无需改代码。

---

## 三、全新裸机环境安装（二选一）

### 方式 A：Docker 官方 Isaac Sim 5.1.0（推荐）

适用于全新 Ubuntu 22.04 裸机，需已安装 Docker 与 `nvidia-container-toolkit`。

```bash
# 0. 宿主机准备仓库与资产
git clone https://github.com/wocwo/egg-waffle-agentic-robot.git
mkdir -p ~/egg_waffle_ws
tar -xzf egg-waffle-agentic-robot/assets/assets_g1d_labshop.tar.gz -C ~/egg_waffle_ws

# 1. 拉取官方 Isaac Sim 5.1.0 镜像（约 15 GB）
docker pull nvcr.io/nvidia/isaac-sim:5.1.0

# 2. 启动容器：资产目录挂到 /workspace，仓库挂到 /workspace/egg-waffle-agentic-robot
docker run --name egg-waffle-gpu -it --gpus all --network=host \
  -e "ACCEPT_EULA=Y" -e "PRIVACY_CONSENT=Y" \
  -v ~/egg_waffle_ws:/workspace \
  -v ~/egg-waffle-agentic-robot:/workspace/egg-waffle-agentic-robot \
  nvcr.io/nvidia/isaac-sim:5.1.0 bash

# 3. 容器内安装 Isaac Lab 2.1.0
cd /workspace
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install

# 4. 将 Isaac Sim 自带 Python 加入 PATH
export PATH="/isaac-sim/kit/python/bin:$PATH"

# 5. 安装项目依赖（使用 Isaac Sim 自带 Python）
cd /workspace/egg-waffle-agentic-robot
/isaac-sim/python.sh -m pip install \
  -r requirements.txt -r requirements-gpu.txt -r requirements-render.txt
```

> 如果不想把仓库挂载到容器内，也可以在容器内重新 `git clone` 仓库；资产默认路径仍是 `/workspace/assets` 与 `/workspace/Tasks`。

### 方式 B：Conda 裸装（无 Docker 权限）

```bash
# 0. 宿主机准备仓库与资产
git clone https://github.com/wocwo/egg-waffle-agentic-robot.git
mkdir -p ~/egg_waffle_assets
tar -xzf egg-waffle-agentic-robot/assets/assets_g1d_labshop.tar.gz -C ~/egg_waffle_assets

# 1. 创建 Python 3.10 环境
conda create -n egg_waffle python=3.10 -y
conda activate egg_waffle

# 2. PyTorch CUDA 12.x
pip install torch==2.5.1 torchvision==0.20.1 \
  --index-url https://download.pytorch.org/whl/cu121

# 3. Isaac Sim 5.1.0（pip 安装）
pip install "isaacsim[all,extscache]==5.1.0" \
  --extra-index-url https://pypi.nvidia.com

# 4. Isaac Lab 2.1.0
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
./isaaclab.sh --install
cd ..

# 5. 项目依赖
cd egg-waffle-agentic-robot
pip install -r requirements.txt -r requirements-gpu.txt -r requirements-render.txt

# 6. 资产根目录（无 /workspace 权限时必须设置）
export EGG_WAFFLE_ASSETS_ROOT="$HOME/egg_waffle_assets"
```

---

## 四、安装后 10 秒环境校验

Docker 模式使用 `/isaac-sim/python.sh`；Conda 模式使用 `python`。必须看到 `ALL ENV CHECKS PASSED!`：

```bash
# Docker:
/isaac-sim/python.sh -c "
import torch, onnx, onnxruntime, trimesh, isaaclab
assert torch.cuda.is_available(), 'CUDA 不可用!'
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda)
print('GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print('ONNXRuntime providers:', onnxruntime.get_available_providers())
print('ALL ENV CHECKS PASSED!')
"

# Conda:
python -c "
import torch, onnx, onnxruntime, trimesh, isaaclab
assert torch.cuda.is_available(), 'CUDA 不可用!'
print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda)
print('GPUs:', torch.cuda.device_count(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])
print('ONNXRuntime providers:', onnxruntime.get_available_providers())
print('ALL ENV CHECKS PASSED!')
"
```

默认已内置 G1-D 场景工厂与场站回调，**不需要设置任何 `EGG_WAFFLE_*` 回调环境变量**；只有资产路径不在默认目录时才设置 `EGG_WAFFLE_ASSETS_ROOT`。真实 VLM 模式才需要 `OPENAI_API_KEY` / `VLM_BASE_URL` / `VLM_MODEL`。

---

## 五、执行流程（local → smoke → pipeline）

### Step 1：5 秒 CPU 契约自检

```bash
bash scripts/run_local_ci.sh
```

预期：

```text
tests=34 passed=34 failures=0 errors=0 skipped=0
LOCAL CPU CI: 100% PASS
```

此步只验证 19 DoF 契约与 Mock 逻辑，CPU Gate 的 `release_eligible=false`。

### Step 2：30 秒 GPU 冒烟体检（必跑）

```bash
bash scripts/smoke_test_gpu.sh
```

脚本强制检查：

- `torch.cuda.is_available() == True`
- `import isaaclab` 成功
- 可见 GPU 数满足要求
- 4 个真实 Isaac 环境 `reset` + 20 步物理静置 + `|f_ee| < 1.0 N` Clean Reset + 10 步物理步进
- 训练步强制 `--env-backend isaac --headless --no-video`

> 冒烟失败（非零退出）请**立即停手**，不要继续全量训练；把完整终端日志发回维护者。

### Step 3：一键多卡训练、微调、Gate 与离线出片

5 卡：

```bash
bash scripts/run_remote_pipeline.sh --gpus 0,1,2,3,4
```

单卡：

```bash
bash scripts/run_remote_pipeline.sh --gpus 0
```

流水线阶段：

1. **Phase 1**：S1-1 ~ S1-5 五个技能训练，导出 `policy.onnx` + `policy_meta.json`。
2. **Phase 2**：`handoff_buffer.npz` 串联微调。
3. **Phase 3**：`gpu_isaac` Gate 1–3，真实加载训练 ONNX；仅 `release_eligible=true` 才允许打包。
4. **Phase 4**：`eval/render_offline_mp4.py` 离线 3D 渲染，并打包 `release_bundle.tar.gz`。

默认 no-video、headless，不依赖 RTX 相机；离线渲染走 PIL 3D 网格投影。

---

## 六、回传清单

回传 `release_bundle.tar.gz`，核对：

- [ ] **5 个部署权重包**：S1-1 ~ S1-5 各自 `policy.onnx` + `policy_meta.json`
- [ ] **定量验收报告**：`gate_report.json`，`mode=gpu_isaac`、`release_eligible=true`、Gate 1–3 全 PASS
- [ ] **训练日志**：`artifacts/logs/` 或 `artifacts/policies/*/train_summary.json`
- [ ] **离线验收视频/帧**：`artifacts/offline/preview.mp4` 或 `preview_frames/`
- [ ] **恢复轨迹**：`artifacts/paeb_trace.jsonl`

任何阶段 FAIL，无需手改超参，直接回传失败阶段日志、`gate_report.json`、`paeb_trace.jsonl`。

---

## 七、仓库结构

```text
egg-waffle-agentic-robot/
├── assets/        # 内置 G1-D + lab_shop 资产包（约 21 MB）与说明
├── configs/       # G1-D / 训练 DR / 验收阈值 / VLM 配置
├── hal/           # 契约源、Mock、Isaac 适配、真机 fail-closed stub
├── train/         # PPO/RMA、5 技能环境、Isaac 默认工厂、串联微调、冒烟
├── runtime/       # SafetyReflex、ONNX runner、StationServices、Supervisor、默认回调
├── stages/        # Stage 2/3/4 局部 Sub-Agent 与 Prompt
├── eval/          # Gate 1–3 与离线 3D 渲染
├── tests/         # 34 项纯 CPU 测试
├── scripts/       # run_local_ci.sh / smoke_test_gpu.sh / run_remote_pipeline.sh
└── docker/        # 备用 Isaac Lab / Isaac Sim CUDA 容器定义
```

资产包路径：[assets/assets_g1d_labshop.tar.gz](assets/assets_g1d_labshop.tar.gz)

资产说明与 SHA256：[assets/README.md](assets/README.md)
