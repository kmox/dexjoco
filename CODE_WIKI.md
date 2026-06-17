# DexJoCo Code Wiki

> 基于 MuJoCo 的面向任务灵巧操作 Benchmark 与工具链的完整代码说明。

- 项目主页：https://dexjoco.github.io
- 代码仓库：https://github.com/bytedance/dexjoco
- 许可证：MIT（`openpi/` 为 Apache-2.0；第三方资产保留各自许可）

---

## 1. 项目概述

**DexJoCo** 是一套面向任务的灵巧操作（Dexterous Manipulation）Benchmark 与工具链，主要由以下几个子系统组成：

| 子系统 | 用途 | 典型运行环境 |
| --- | --- | --- |
| `dexjoco/` | 核心仿真环境、任务配置、演示数据采集/重播 | `dexjoco` conda env |
| `openpi/` | π0.5 策略训练、归一化、推理、WebSocket 服务 | `openpi` conda env |
| `dexjoco-data-converter/` | 将 DexJoCo 原始演示转换为 LeRobot / Zarr 数据集 | `dexjoco-dc` conda env |
| `teleoperation/` | 遥操作硬件桥接（Vive Tracker / Rokoko / GeoRT 手部重定向） | 物理机器人环境 |
| `configs/` | 评估与随机化策略配置（`rand_obj` / `rand_full` / `multi_task` / `ipad_reasoning`） | - |
| `scripts/` | 顶层环境冒烟测试、模型评估、数据采集/重播脚本 | - |
| `docs/` | 自定义策略集成文档、参考实现（LeRobot / Diffusion Policy） | - |

**定位：** 一个完整的 “仿真 → 数据采集 → 训练 → 评估” 闭环，用于研究语言条件下灵巧操作策略的泛化能力。

**典型任务（11 个）：**

- 双手任务：`bimanual_assembly`, `bimanual_hanoi`, `bimanual_microwave_cook`, `bimanual_photograph`, `bimanual_unlock_ipad`
- 单手任务：`click_mouse`, `fold_glasses`, `hammer_nail`, `pick_bucket`, `pinch_tongs`, `water_plant`

**评估随机化协议：**

| 模式 | 对象放置 | 相机 | 光照 | 桌面纹理 |
| --- | --- | --- | --- | --- |
| `rand_obj` | ✔ | - | - | - |
| `rand_full` | ✔ | ✔ | ✔ | ✔ |
| `multi_task` | 统一 state/action/camera 维度（action 44 / state 46） | - | - | - |
| `ipad_reasoning` | 语言推理 + 数字密码解锁（专用 prompt） | - | - | - |

---

## 2. 目录结构总览

```text
/
├── configs/                            # 评估配置 YAML
│   ├── ipad_reasoning/                 # iPad 推理任务
│   ├── multi_task/                     # 多任务融合
│   ├── rand_full/                      # 强随机化
│   └── rand_obj/                       # 基础随机化
├── dexjoco/
│   ├── dexjoco/                        # 核心包 (1)
│   │   ├── data/                       # Zarr 存储 / 视频 / depth
│   │   ├── sim/                        # MuJoCo 包装 + envs
│   │   │   ├── controllers/            # Cartesian 操作空间
│   │   │   └── envs/                   # 11 个具体任务环境
│   │   │       └── xmls/               # MJCF / URDF 资产
│   │   └── tasks/                      # 任务配置 + policy/teleop 包装
│   ├── dexjoco_openpi_client/          # OpenPI 客户端
│   ├── README.md
│   └── pyproject.toml
├── dexjoco-data-converter/             # 数据转换工具
│   ├── configs/                        # 数据集选择 / slice / instruction YAML
│   ├── scripts/                        # 诊断工具
│   └── src/dexjoco_data_converter/
│       ├── to_lerobot/                 # 输出 LeRobot 格式
│       └── to_zarr/                    # 输出 Zarr replay buffer
├── docs/
│   ├── pics/                           # 任务截图
│   └── reference_code/                 # LeRobot / DP 参考实现
├── openpi/                             # 来自 Physical Intelligence openpi (π0.5)
│   ├── assets/                         # 每个任务的 norm_stats.json
│   ├── packages/openpi-client/         # 策略客户端（共享基础协议）
│   ├── scripts/                        # train / serve / convert / compute_norm_stats
│   ├── src/openpi/                     # models / policies / training / serving / shared
│   └── config.yaml                     # 数据集/ckpt/预训练路径配置
├── teleoperation/
│   ├── GeoRT/                          # Geometry-aware Retargeting (非商用)
│   ├── rokoko/                         # Rokoko mocap 桥
│   ├── vive_bridge/                    # Vive Tracker 位姿桥
│   ├── README.md
│   └── Teleoperation_System_Tutorial.pdf
├── scripts/                            # 顶层冒烟测试与评估脚本
├── environment-dexjoco.yaml            # dexjoco conda env
├── README.md
└── LICENSE
```

---

## 3. `dexjoco/` 核心包详解

### 3.1. 包入口与关键文件

- [dexjoco/pyproject.toml](file:///workspace/dexjoco/pyproject.toml)：以可编辑方式安装 `dexjoco` 与 `dexjoco_openpi_client`。
- [environment-dexjoco.yaml](file:///workspace/environment-dexjoco.yaml)：dexjoco 运行时 conda env（Python 3.11, mujoco 3.4, gymnasium 1.0, zarr<3）。

### 3.2. `dexjoco.tasks`：任务注册表

关键模块：

| 文件 | 作用 |
| --- | --- |
| [`dexjoco/dexjoco/tasks/mappings.py`](file:///workspace/dexjoco/dexjoco/tasks/mappings.py) | `CONFIG_MAPPING: dict[str, TaskConfigBase]`，按名称查询 11 个任务 |
| [`dexjoco/dexjoco/tasks/config.py`](file:///workspace/dexjoco/dexjoco/tasks/config.py) | 抽象基类 `TaskConfigBase`，声明 `get_environment` / `process_demos` |
| `dexjoco/dexjoco/tasks/*/config.py` | 每个任务对应一个 `TaskConfig`，内部调用 `BimanualTeleopConfig` 或 `SingleArmTeleopConfig` 装配 MuJoCo 环境 |

**`TaskConfigBase` 抽象签名：**

```python
class TaskConfigBase(ABC):
    proprio_keys: list[str] | None = None

    @abstractmethod
    def get_environment(self, policy_mode=False, render_mode="human", randomize=False, **kwargs):
        """创建一个 gymnasium 环境；同时可选择 teleop 或 policy wrapper。"""

    @abstractmethod
    def process_demos(self, demo):
        """处理采集到的 demo，供重播与数据管道使用。"""
```

### 3.3. `dexjoco.sim`：MuJoCo 环境封装

| 文件 | 作用 |
| --- | --- |
| [`dexjoco/dexjoco/sim/mujoco_gym_env.py`](file:///workspace/dexjoco/dexjoco/sim/mujoco_gym_env.py) | `MujocoGymEnv`：最低层 MuJoCo Gym 环境，负责初始化 `mjModel`/`mjData`，渲染，步进。`control_dt=0.02`（50Hz），内部 physics step 默认更小。 |
| `dexjoco/dexjoco/sim/controllers/opspace.py` | 操作空间（Operational Space）笛卡尔控制器，将 TCP 目标位姿转换为关节指令。 |
| `dexjoco/dexjoco/sim/envs/*_env.py` | 每个任务的特殊化环境：加载特定 `xmls/*.xml`，定义 `proprio_keys`、奖励/终止条件、物体随机化逻辑。 |

**`MujocoGymEnv` 典型用法：**

```python
import mujoco
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
# step 内部按 control_dt/physics_dt 做子步积分
```

### 3.4. `dexjoco.tasks`：Wrappers 与适配器

| 文件 | 作用 |
| --- | --- |
| [`dexjoco/dexjoco/tasks/policy_wrappers.py`](file:///workspace/dexjoco/dexjoco/tasks/policy_wrappers.py) | `SingleArmPolicyWrapper` (23 维) / `DualArmPolicyWrapper` (46 维)：把 policy 输出映射为任务可理解的 action 结构（右手 pose7 + hand16，或双手 dict） |
| [`dexjoco/dexjoco/tasks/obs_adapters.py`](file:///workspace/dexjoco/dexjoco/tasks/obs_adapters.py) | `DexjocoObsAdapter`：把 env observation 中的 state 展平为 `{"state": flat, "images": {...}}`，供采集或策略训练。 |
| `dexjoco/dexjoco/tasks/sim_teleop.py` | `BimanualTeleopConfig` / `SingleArmTeleopConfig`：把遥操作输入转换成 MuJoCo 可执行动作。 |

**动作维度布局：**

- 单手：`[tcp_pose(7), allegro_hand(16)]` → 共 23
- 双手：右手 `[tcp_pose(7), allegro_hand(16)]` + 左手同 → 共 46（policy 模式）
  或记录为 `{"right": 23, "left": 23}`（原始 teleop 模式）

### 3.5. `dexjoco.data`：Zarr episode 存储

| 文件 | 作用 |
| --- | --- |
| [`dexjoco/dexjoco/data/episode_store.py`](file:///workspace/dexjoco/dexjoco/data/episode_store.py) | `ZarrEpisodeStore`：追加式 episode 存储。`root/data/` 存放多维数组，`root/meta/episode_ends` 以累加整数记录 episode 边界。 |
| `dexjoco/dexjoco/data/video_writer.py` | 视频写入（front / wrist / ego 等相机）。 |
| `dexjoco/dexjoco/data/depth_capture.py` | 可选深度图写入（`replay_demos_zarr.py --save_depth`）。 |

**原始数据集目录结构：**

```text
<out_dir>/<exp_name>_demo_<idx>_<timestamp>/
├── replay.zarr/
│   ├── data/
│   │   ├── action          # 23 或 46 维 quaternion 动作
│   │   ├── action_rotvec   # 22 或 44 维 rotvec 动作（用于 OpenPI 训练）
│   │   ├── state           # 关节 + 物体 + 桌高的完整 proprio
│   │   └── timestamp
│   └── meta/episode_ends
└── videos/<camera_key>.mp4, <camera_key>_depth.mp4
```

---

## 4. `dexjoco_openpi_client/`：评估客户端

### 4.1. 关键文件

| 文件 | 作用 |
| --- | --- |
| [`dexjoco/dexjoco_openpi_client/dexjoco_openpi_env.py`](file:///workspace/dexjoco/dexjoco_openpi_client/dexjoco_openpi_env.py) | `DexJoCoOpenPIEnv`：桥接 DexJoCo 仿真与 OpenPI 客户端；完成 **rotvec ↔ quaternion** 转换、**相机映射**、**prompt 注入**、**state 切片/补齐至 46 维**。 |
| [`dexjoco/dexjoco_openpi_client/eval_dexjoco_openpi.py`](file:///workspace/dexjoco/dexjoco_openpi_client/eval_dexjoco_openpi.py) | 主评估循环：多进程 WebSocket 策略推理、动作 chunk 插值、视频记录、成功率统计。 |
| [`dexjoco/dexjoco_openpi_client/cli/evaluate.py`](file:///workspace/dexjoco/dexjoco_openpi_client/cli/evaluate.py) | CLI 入口；被 `dexjoco-openpi-eval` 命令调用；会清除可能干扰 localhost 的 `http_proxy` 变量。 |

### 4.2. 运行流程

1. 评估 CLI 读取 `configs/*/*.yaml` 中的 `env_name`、`camera_mapping`、`prompt`、可选 `password`。
2. `DexJoCoOpenPIEnv` 通过 `CONFIG_MAPPING[env_name]().get_environment(policy_mode=True, ...)` 创建 policy 模式下的 MuJoCo 环境。
3. 每个 episode：`reset → obs → image + state + prompt → WebSocket 发送至 `serve_policy.py` → 接收 action chunk → 按 `replan_ratio` 插值 → `env.step` → 记录视频、success。
4. 输出目录下生成 `videos/*.mp4`、统计文件。

### 4.3. 关键数据结构

```python
@dataclass
class Observation:
    obs: dict        # {"state": np.array, "<camera_key>": image(H,W,3) ...}
    timestamp: int

@dataclass
class Action:
    action: np.ndarray  # 22 (单手) 或 44 (双手) 维 rotvec 动作；或 30-step horizon chunk
    timestamp: int
```

**动作插值：** 推理服务返回的是时间长度为 action_horizon=30 的 chunk，客户端每 `replan_ratio` 比例请求一次新的 chunk，并在相邻两次推理之间做 **SE(3) 测地线插值**（通过 `scipy.spatial.transform.Rotation` 实现），而手关节部分线性插值。

---

## 5. `openpi/`：π0.5 训练与推理框架

OpenPI 来源于 [Physical Intelligence](https://github.com/Physical-Intelligence/openpi)，本仓库将其作为 DexJoCo 的训练/推理后端。

### 5.1. 顶层配置 [`openpi/config.yaml`](file:///workspace/openpi/config.yaml)

包含：

```yaml
pretrained_model_path:         "<path>/pi0_base/params"
pretrained_model_action_dim_44_path: "<path>/pi0_base_action_dim_44/params"
dataset_root:                  "<datasets>/lerobot/..."
ckpts_root:                    "<checkpoints>/pi0_ckpts"
rand_full_ckpts_root:          "<checkpoints>/pi0_rand_full_ckpts"
wandb_enabled:                 true
batch_size:                    256
single_arm_steps:              100000
dual_arm_steps:                150000
```

### 5.2. `src/openpi/training`：训练管线

| 文件 | 作用 |
| --- | --- |
| [`openpi/src/openpi/training/dexjoco_configs.py`](file:///workspace/openpi/src/openpi/training/dexjoco_configs.py) | `DexJoCoConfig(name, checkpoint_base_dir, data_root, single_arm, base_img_name, ...)`：**每个任务一个配置项**。包含 `make_single_arm_config`, `make_dual_arm_config`, `get_dexjoco_configs`。 |
| `openpi/src/openpi/training/config.py` | 通用训练配置；`SingleArmDataConfig` / `DualArmDataConfig` 定义 LeRobot 数据读取、相机字段、prompt schema。 |
| `openpi/src/openpi/training/data_loader.py` | 基于 `datasets` + LeRobot 视频解码器，构建可迭代的 `(image, state, action, prompt)` batch。 |
| `openpi/src/openpi/training/checkpoints.py` | 与 `orbax-checkpoint` 配合的 ckpt 保存/恢复。 |
| `openpi/src/openpi/training/optimizer.py` | AdamW + 余弦退火 warmup/decay。 |
| `openpi/src/openpi/training/sharding.py` | JAX 多 GPU 分片规则。 |
| `openpi/src/openpi/training/weight_loaders.py` | 加载预训练 `pi05_base` 或 `pi05_base_action_dim_44` 权重到当前模型。 |

**单/双手训练流程：**

1. 从 `dataset_root/<task>/` 读取 LeRobot 数据集。
2. 针对单手任务：`state[:23]`，`action=action_rotvec(22)`，相机 `{front, wrist}`。
3. 针对双手任务：`state[:46]`，`action=action_rotvec(44)`，相机 `{ego, wrist_left, wrist_right}`。
4. 基于 `pi0_config.Pi0Config(pi05=True, action_horizon=30, paligemma_variant="gemma_2b_lora", action_expert_variant="gemma_300m_lora")` 构建模型。
5. 冻结主体，微调 LoRA（Gemma 2B 视觉语言 backbone + Gemma 300M 动作专家）。
6. 每 `save_interval` 步保存 checkpoint；默认 `wandb` 记录。

### 5.3. `src/openpi/models`：模型实现

| 模块 | 作用 |
| --- | --- |
| `models/pi0.py` + `pi0_config.py` | π0 主模型组装：图像 tokenizer（SigLIP/ViT）+ 语言模型（Gemma）+ 动作专家（Gemma 300M）+ FSQ 动作 tokenizer。 |
| `models/gemma.py` / `tokenizer.py` | Gemma JAX 实现；SentencePiece tokenizer。 |
| `models/siglip.py` / `vit.py` | 视觉 encoder。 |
| `models/utils/fsq_tokenizer.py` | Finite-State Quantization，把连续动作离散为离散 tokens（可重建）。 |
| `models_pytorch/` | PyTorch 复刻版（用于在无 JAX 环境下推理/评估）。 |

### 5.4. `src/openpi/policies`：策略接口

| 文件 | 作用 |
| --- | --- |
| [`openpi/src/openpi/policies/policy.py`](file:///workspace/openpi/src/openpi/policies/policy.py) | `Policy(BasePolicy)`：封装 JAX/PyTorch 推理 + transforms 输入预处理。`infer(obs)` 返回一个 `{"action": np.ndarray}`。 |
| `policies/single_arm_policy.py` | `make_single_arm_policy`：绑定单手 state 切片、图像归一化、提示格式化。 |
| `policies/dual_arm_policy.py` | 双手对应实现。 |
| `policies/aloha_policy.py`, `droid_policy.py` | 其他下游基准数据集的策略实现（Aloha / DROID）。 |

### 5.5. `src/openpi/serving`：WebSocket 推理服务

| 文件 | 作用 |
| --- | --- |
| [`openpi/src/openpi/serving/websocket_policy_server.py`](file:///workspace/openpi/src/openpi/serving/websocket_policy_server.py) | `WebsocketPolicyServer`：`asyncio` 实现；msgpack 打包 numpy；`0.0.0.0:<port>` 监听。连接建立即发送 metadata，随后接收 msgpack 帧 → `policy.infer(obs)` → 回写动作 chunk。 |

### 5.6. `packages/openpi-client`：共享客户端协议

- `src/openpi_client/base_policy.py`：统一策略接口（供 dexjoco 与 openpi 共用）。
- `src/openpi_client/websocket_client_policy.py`：WebSocket 客户端实现。
- `src/openpi_client/msgpack_numpy.py`：numpy 数组在 msgpack 中的 pack/unpack。
- `src/openpi_client/image_tools.py`：图像 resize / 归一化 / uint8↔float 转换。
- `src/openpi_client/action_chunk_broker.py`：管理 action chunk 队列与时间戳对齐。

### 5.7. `scripts/`：常用脚本

| 脚本 | 作用 |
| --- | --- |
| `scripts/train.py` | 主训练入口：接收 config 名称 + wandb/多卡参数。 |
| `scripts/serve_policy.py` | 加载 ckpt，启动 WebSocketPolicyServer；`--port`, `policy.config`, `policy.dir`。 |
| `scripts/compute_norm_stats.py` | 对任务数据集计算 state/action 均值方差，写入 `assets/<task>/local_repo/norm_stats.json`。 |
| `scripts/compute_norm_stats.bash` | 为全部 11 任务 + rand_full 并行计算。 |
| `scripts/convert_to_action_dim_44_model.py` | 把预训练 pi0.5 base 的 action head 扩展到 44 维（双手训练需要）。 |
| `scripts/launch_tmux_train.py` | 多任务/多 GPU tmux 并行训练启动器。 |

---

## 6. `dexjoco-data-converter/`：原始演示→数据集

### 6.1. 包结构

- [`dexjoco-data-converter/README.md`](file:///workspace/dexjoco-data-converter/README.md)：详尽 CLI 与 YAML 配置手册。
- `src/dexjoco_data_converter/to_lerobot/`：输出到 LeRobot 格式。
- `src/dexjoco_data_converter/to_zarr/`：输出到 Zarr replay buffer（Diffusion Policy 可直接消费）。
- `src/dexjoco_data_converter/episode_common.py`：从 `replay.zarr` 读取 `action` / `action_rotvec` / `state` / `timestamp`，并对视频进行解码与重写。
- `src/dexjoco_data_converter/process_protocol.py`：job 描述，选择字段、slice、skip-static-frames 等。
- `src/dexjoco_data_converter/cli.py`：注册 6 个命令 (`single-lerobot`, `single-zarr`, `batch-lerobot`, `batch-zarr`, `merge-lerobot`, `merge-zarr`)。
- `configs/`：对应 `rand_obj`/`rand_full`/`multi_task` 三套 YAML：
  - `dataset_paths.yaml`：每个任务对应 raw dataset 的路径
  - `language_instructions.yaml`：每个任务对应英文自然语言指令
  - `selected_data.yaml`：选择 `action_rotvec` 作为 action、`state` 作为 state，并指定 `{camera_out_key: video_stem}` 映射
  - `slice_config.yaml`：常见用法 `{state: [null, 23]}` 或 `[null, 46]`，用于去除物体/桌高等 privileged 信息

### 6.2. 典型命令（单手 rand_obj）

```bash
dexjoco-dc-batch-lerobot \
    --output ./converted_datasets/lerobot/rand_obj \
    --dataset-paths-cfg-path dexjoco-data-converter/configs/rand_obj/dataset_paths.yaml \
    --language-instruction-cfg-path dexjoco-data-converter/configs/rand_obj/language_instructions.yaml \
    --selected-data-cfg-path dexjoco-data-converter/configs/rand_obj/selected_data.yaml \
    --slice-cfg-path dexjoco-data-converter/configs/rand_obj/slice_config.yaml \
    --num-workers 6
```

### 6.3. multi-task 模式

`multi_task` 将单手与双手数据统一为 `action=44`，`state=46`；单手数据集被 **补零** 至 44/46；左手相机槽（wrist2）与 base 槽由 raw 视频的 front/wrist 复制填充（在 `selected_data.yaml` 中通过映射两行到同一 raw stem 实现）。

---

## 7. `teleoperation/`：遥操作硬件桥接

DexJoCo 遥操作的数据流向：

```
Rokoko Smartsuit Pro / Gloves  →  rokoko_mocap.py
      ↓ (手部关键点 / 身体根位姿)
  GeoRT (Geometry-aware Retargeting)
      ↓ (Allegro 关节 + Franka TCP 位姿)
  Vive Tracker (桌面物体 / 手基位置)
      ↓
  DexJoCo MuJoCo Viewer 实时驱动环境
      ↓ 记录 episode
  Zarr + videos
      ↓
  dexjoco-data-converter → LeRobot/Zarr
      ↓
  openpi/scripts/train.py → π0.5 policy
```

| 目录 | 作用 |
| --- | --- |
| `teleoperation/vive_bridge/` | 读取 Vive Tracker 的 6DoF 位姿，并转发给环境（通常用于标定物体/基准）。`send_vive_pose.py` |
| `teleoperation/rokoko/` | Rokoko mocap 客户端：采集身体 + 左右手关键点流。`rokoko_mocap.py` / `rokoko_mocap_bimanual.py` |
| `teleoperation/GeoRT/` | GeoRT 重定向：把手部关键点映射到 Allegro Hand 关节角；含 PyTorch 模型 + checkpoints（非商用许可）。 |
| `teleoperation/README.md` + `Teleoperation_System_Tutorial.pdf` | 搭建与标定手册。 |

---

## 8. `configs/`：评估配置

### 8.1. 文件位置与内容结构

```text
configs/
├── rand_obj/          # 11 个 YAML，每个任务一条
├── rand_full/         # 同上，多了 random_camera / texture 扰动
├── multi_task/        # 统一 state 46 + action 44 + 统一相机命名 base/wrist1/wrist2
└── ipad_reasoning/    # bimanual_unlock_ipad + 数字密码 + prompt 变体
```

每个 YAML 形如：

```yaml
env_name: water_plant
camera_mapping:
  base: front
  wrist: wrist
prompt: "Grasp the watering can and apply water to the plant."
robot_type: single_arm
```

`ipad_reasoning` 额外包含：

```yaml
password: [4, 2]   # 或其它数字序列
```

它被 `DexJoCoOpenPIEnv` 转发给 `bimanual_unlock_ipad` 任务环境，用于控制虚拟 iPad 键盘输入。

### 8.2. 评估随机化逻辑

- `rand_obj`：对象初始位姿随机 + 桌高随机。由 `get_environment(randomize=False)` + 数据采集时的对象随机化实现。
- `rand_full`：在 `rand_obj` 基础上，env 运行时通过 `camera_mapping.base = "random_camera"` 等切换相机/纹理/光照。
- `randomize_dynamics`：启用 MuJoCo 物理参数扰动（摩擦、阻尼等），用于评估鲁棒性。

---

## 9. 顶层脚本与集成入口

| 脚本 | 作用 |
| --- | --- |
| [`scripts/test_envs.py`](file:///workspace/scripts/test_envs.py) | 对所有 11 个任务执行 `reset→step(zero_action)` 循环，确认环境能稳定运行。 |
| `scripts/test_headless_envs.py` | headless 模式下（`MUJOCO_GL=egl`）跑一遍并记录渲染视频，用于 CI 验证。 |
| `scripts/record_demos_zarr.py` | 打开 MuJoCo viewer + teleop wrapper；按任务采集 Zarr + videos demo。 |
| `scripts/replay_demos_zarr.py` | 读取 demo，通过 policy 接口重放 action；可随机化相机/光照/纹理生成变体。 |
| `scripts/evaluate_pi05.bash` / `scripts/serve_pi05.bash` | 启动 `openpi/scripts/serve_policy.py` + `dexjoco-openpi-eval` 的便捷脚本。 |

---

## 10. 关键依赖关系图

```text
user
  └── scripts/evaluate_pi05.bash
       ├── openpi/scripts/serve_policy.py  (conda env openpi)
       │     └── openpi/src/openpi/policies/policy.py (JAX + orbax ckpt)
       │           └── openpi/src/openpi/serving/websocket_policy_server.py
       │                 └── openpi/packages/openpi-client (base_policy / msgpack_numpy)
       └── dexjoco-openpi-eval             (conda env dexjoco)
             └── dexjoco/dexjoco_openpi_client/eval_dexjoco_openpi.py
                   ├── dexjoco_openpi_client/dexjoco_openpi_env.py
                   │     └── dexjoco/dexjoco/tasks/mappings.py (CONFIG_MAPPING)
                   │           └── dexjoco/dexjoco/sim/envs/*_env.py
                   │                 └── mujoco.MjModel/MjData
                   └── openpi/packages/openpi-client/websocket_client_policy.py
                         └── (WebSocket ↔ serve_policy)
```

```text
训练数据流：
  teleoperation → scripts/record_demos_zarr.py → raw Zarr demo
      → dexjoco-data-converter (to_lerobot / to_zarr) → LeRobot dataset
      → openpi/scripts/compute_norm_stats.py → norm_stats.json
      → openpi/scripts/train.py → orbax checkpoints
      → openpi/scripts/serve_policy.py + dexjoco-openpi-eval → 评估指标 / 视频
```

**核心第三方技术栈：**

- **MuJoCo 3.4.0**：物理仿真、headless EGL 渲染。
- **gymnasium 1.0.0**：环境接口（`step / reset / render`）。
- **JAX 0.5.3 + Flax 0.10.2 + Orbax Checkpoint**：π0.5 训练。
- **PyTorch 2.7.1**：在 `models_pytorch` 与 `diffusion_policy` 参考实现中使用。
- **HuggingFace `datasets` + LeRobot dataset 约定**：训练数据格式。
- **Zarr <3 + numcodecs**：原始与重播 demo 的存储。
- **imageio-ffmpeg**：视频编解码；`av` 底层库。

---

## 11. 环境搭建与运行方式

### 11.1. DexJoCo 运行时（评估/采集/重播）

```bash
conda env create -f environment-dexjoco.yaml
conda activate dexjoco
# 会以 editable 方式安装 dexjoco 与 openpi-client
# 注意：仅安装评估所需的内容，不包含 JAX/训练依赖
```

**环境测试：**

```bash
python scripts/test_envs.py
# headless
export MUJOCO_GL=egl
python scripts/test_headless_envs.py
```

**采集演示：**

```bash
python scripts/record_demos_zarr.py \
    --exp_name water_plant \
    --successes_needed 20 \
    --randomize True \
    --out_dir ./demos
```

**重播演示（生成 rand_full 变体）：**

```bash
python scripts/replay_demos_zarr.py \
    --exp_name water_plant \
    --input_dir ./demos \
    --out_dir ./replay_output \
    --randomize True \
    --restore_state True
```

### 11.2. 数据转换（LeRobot / Zarr）

```bash
bash dexjoco-data-converter/install.bash
conda activate dexjoco-dc

# 批量转成 LeRobot（用于 OpenPI 训练）
dexjoco-dc-batch-lerobot \
    --output ./converted_datasets/lerobot/rand_obj \
    --dataset-paths-cfg-path dexjoco-data-converter/configs/rand_obj/dataset_paths.yaml \
    --language-instruction-cfg-path dexjoco-data-converter/configs/rand_obj/language_instructions.yaml \
    --selected-data-cfg-path dexjoco-data-converter/configs/rand_obj/selected_data.yaml \
    --slice-cfg-path dexjoco-data-converter/configs/rand_obj/slice_config.yaml \
    --num-workers 6
```

### 11.3. OpenPI 训练 / 推理

```bash
cd openpi
bash install.bash
conda activate openpi
# 会安装 JAX/Flax/Orbax/datasets 等重度依赖
```

**预处理：**

```bash
# 扩展动作维度到 44（双手训练）
python scripts/convert_to_action_dim_44_model.py \
    --input-path ../checkpoints/pi05_base \
    --output-path ../checkpoints/pi05_base_action_dim_44

# 为每个任务计算归一化统计
bash scripts/compute_norm_stats.bash
```

**训练单个任务：**

```bash
python scripts/train.py water_plant
# 多任务 / 多 GPU：
python scripts/launch_tmux_train.py \
    --config-names bimanual_assembly hammer_nail \
    --gpus 0,1 2,3
```

**启动 WebSocket 策略服务：**

```bash
python scripts/serve_policy.py --port=8000 policy:checkpoint \
    --policy.config water_plant \
    --policy.dir ../checkpoints/pi05_ckpts/water_plant/<exp_name>/<step>
```

**评估：**

```bash
conda activate dexjoco
dexjoco-openpi-eval \
    --config=./configs/rand_obj/water_plant.yaml \
    --seed=0 --port=8000
# rand_full:
dexjoco-openpi-eval --config=./configs/rand_full/water_plant.yaml \
    --seed=0 --port=8000 --rand-full
# multi-task:
dexjoco-openpi-eval --config=./configs/multi_task/water_plant.yaml \
    --seed=0 --port=8000 --pad-state-dim46
# ipad reasoning:
dexjoco-openpi-eval --config=./configs/ipad_reasoning/2+2.yaml \
    --seed=0 --port=8000 --output ./outputs/ipad_2plus2
```

---

## 12. 核心数据结构与 action/state 布局

### 12.1. State 与 Action 维度

| 模式 | state 维度 | action 维度（quaternion） | action 维度（rotvec） |
| --- | --- | --- | --- |
| single-arm | 23（7 tcp + 16 hand） | 23 | 22 |
| dual-arm | 46（7+7 tcp + 16+16 hand） | 46 | 44 |
| multi-task (统一) | 46（单手补零至 46） | - | 44（单手补零至 44） |

### 12.2. 采集与训练路径上的转换

1. `DexJoCo env` 输出：`state(>=23/46)`（含物体位姿等 privileged 信息）+ 原始 quaternion `action(23/46)`。
2. `DexjocoObsAdapter`：把 state 展平为 `{"state": flat}`。
3. `record_demos_zarr.py`：同时保存 `action`（quaternion）与 `action_rotvec`（由 quaternion → rotvec 预转换得到）。
4. `dexjoco-data-converter`：通过 `slice_config.yaml` 切除 privileged 部分，写为 LeRobot `observation.state` / `action`（rotvec）。
5. `openpi`：按 rotvec 训练并输出 22/44 维 action chunk；评估时由 `DexJoCoOpenPIEnv` 再转回 quaternion 与环境通信。

### 12.3. OpenPI 观察/动作变换管线

```text
输入 obs:
  {"state": (S,), "<base_img>": (H,W,3), ..., "prompt": str}
        │
        ▼ transforms.compose (input):
  1) resize / center-crop 图像 → (224,224,3) 或 (320,240,3)
  2) uint8 → float32, /255
  3) state 应用 norm_stats：(state - mean) / std
  4) prompt 经 SentencePiece → int 序列
        │
        ▼ model.sample_actions (JAX / PyTorch)
  输出 action tokens → FSQ 反量化 → action_horizon × action_dim
        │
        ▼ transforms.compose (output):
  unnorm → (H, action_dim)
        │
        ▼ 返回给 dexjoco-openpi-eval
  按时间戳插值后 → 转为 quaternion → DexJoCo env.step
```

---

## 13. 自定义策略集成（docs/custom_policy_integration）

DexJoCo 并不仅限于 OpenPI。任何满足以下协议的策略都可以接入：

1. **观察字段**：policy 接收一个 `dict`，包含：
   - `state`: `(23,)` 或 `(46,)` float 数组
   - `images/<camera>`: `(H, W, 3)` uint8 图像，至少包含 `base`（与 `wrist*`）
   - `prompt`: 文本字符串

2. **动作字段**：policy 输出一个 `dict`，至少包含：
   - `action`: `(action_horizon, 22)` 或 `(action_horizon, 44)` 的 rotvec 动作 chunk
3. **服务端/客户端形式**：
   - 按 `openpi/packages/openpi-client/src/openpi_client/base_policy.py` 的接口实现 `BasePolicy.infer(obs)`。
   - 或通过 `WebsocketPolicyServer`/`WebsocketClientPolicy` 远程调用。

参考实现见：

- `docs/reference_code/dexjoco_lerobot_client/`：LeRobot `async_inference` 风格客户端。
- `docs/reference_code/dexjoco_dp_eval/`：Diffusion Policy 评估参考。

---

## 14. 开发常用入口速查

| 要做什么 | 关键文件 / 命令 |
| --- | --- |
| 新增一个任务 | 新增 `dexjoco/dexjoco/sim/envs/xxx_env.py` + `dexjoco/dexjoco/tasks/xxx/config.py`，在 [`dexjoco/dexjoco/tasks/mappings.py`](file:///workspace/dexjoco/dexjoco/tasks/mappings.py) 的 `CONFIG_MAPPING` 中登记。 |
| 新增一个评估配置 | 在 `configs/<mode>/xxx.yaml` 新增；字段：`env_name`, `camera_mapping`, `prompt`, `robot_type`。 |
| 调试环境 | `python scripts/test_envs.py` / `python scripts/test_headless_envs.py` |
| 采集数据 | `python scripts/record_demos_zarr.py --exp_name <name>` |
| 转换数据 | `dexjoco-dc-batch-lerobot ...` 或 `dexjoco-dc-merge-lerobot ...` |
| 训练 | `cd openpi && conda activate openpi && python scripts/train.py <config_name>` |
| 启动推理服务 | `cd openpi && python scripts/serve_policy.py --port=8000 policy:checkpoint --policy.config <name> --policy.dir <path>` |
| 评估 | `conda activate dexjoco && dexjoco-openpi-eval --config=<path>.yaml --seed=0 --port=8000` |
| 新增随机化 | 修改对应 `*_env.py` 的 `reset()` 中对象/相机/光照初始化；或在 `tasks/*/config.py` 的 `get_environment(randomize=...)` 中开关。 |

---

## 15. 术语表

| 术语 | 含义 |
| --- | --- |
| **MuJoCo / MJCF** | Multi-Joint dynamics with Contact；仿真引擎与 XML 场景描述格式。 |
| **TCP** | Tool Center Point，末端执行器坐标系（这里指 Franka / 机械臂末端）。 |
| **Operational Space** | 笛卡尔（位姿）空间控制器，区别于关节空间控制器。 |
| **rotvec vs quaternion** | 欧拉向量 vs 单位四元数；DexJoCo 在仿真侧使用 quaternion，训练/推理侧使用 rotvec，客户端负责双向转换。 |
| **LeRobot dataset** | HuggingFace `datasets` 约定的 episode 式 schema，字段形如 `observation.state`, `observation.images.*`, `action`, `prompt`。 |
| **Zarr replay buffer** | 多维分块压缩数组；用于 DexJoCo 原始 demo 与 Diffusion Policy 输入。 |
| **π0.5 / Pi0** | Physical Intelligence 开源的视觉-语言-动作大模型；本仓库微调训练后端。 |
| **LoRA** | Low-Rank Adaptation；训练时只微调低秩矩阵，主体参数冻结。 |
| **FSQ** | Finite-State Quantization；把连续动作映射为离散 tokens，用于 LLM 生成。 |
| **rand_obj / rand_full** | 对象位姿随机化 / 再加相机-光照-纹理随机化两种评估协议。 |
| **privileged state** | 训练时不应使用的物体/环境信息（物体位姿、桌高等），通常用 slice 去除。 |
| **action chunk / horizon** | 策略一次推理输出未来 H 步动作序列，用于抗延迟与稳定控制。 |

---

## 16. 常见问题与注意事项

1. **两个 conda env**：`dexjoco` 与 `openpi` 不能混用（JAX/NumPy 版本冲突），评估/训练分别激活对应环境。
2. **`MUJOCO_GL=egl`**：headless 渲染（例如服务器）必须设置，否则 `mujoco.Renderer` 会失败。
3. **Proxy 变量**：`dexjoco-openpi-eval` 的 CLI 入口会主动清除 `http_proxy` 等变量，避免 localhost WebSocket 被代理误抓；自定义脚本应保持此行为。
4. **privileged state 剔除**：数据转换阶段务必通过 `slice_config.yaml` 限制 `state` 的维度；多任务场景补齐到 46 维。
5. **动作维度 22/44 差异**：单/双手预训练 checkpoint 是两份；双手训练前必须先 `convert_to_action_dim_44_model.py`。
6. **相机字段一致性**：`selected_data.yaml` 中的相机输出键需与 [`openpi/src/openpi/training/dexjoco_configs.py`](file:///workspace/openpi/src/openpi/training/dexjoco_configs.py) 中的 `base_img_name`, `wrist_left_img_name`, `wrist_right_img_name` 一致；否则训练时找不到图像键。
7. **rand_full 评估的可复现性**：评估命令的 `--seed` 与 env 内部 random state 是独立的；同一 seed 下对象随机化结果固定，但视觉随机化还依赖于 env 自身 `np.random` 的使用。

---

## 17. 参考链接

- **DexJoCo Homepage**：<https://dexjoco.github.io>
- **OpenPI (Physical Intelligence)**：<https://github.com/Physical-Intelligence/openpi>
- **MuJoCo docs**：<https://mujoco.readthedocs.io/>
- **LeRobot**：<https://github.com/huggingface/lerobot>
- **arXiv (DexJoCo paper)**：<https://arxiv.org/abs/2605.16257>
