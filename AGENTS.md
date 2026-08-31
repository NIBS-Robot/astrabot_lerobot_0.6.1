# AGENTS.md

本文件帮助 AI 编码代理快速理解并高效修改本仓库 —— LeRobot v0.6.1 的 **Astrabot 定制分支**（Hugging Face 机器人学习库 + 双臂人形机器人 Astrabot / EVT 1.1 / xr1 接入）。

## 项目概览

除上游 LeRobot 能力（数据采集、训练、评测、多种策略/世界模型）外，本分支新增两块定制内容：

- `src/lerobot/robots/astrabot/` — Astrabot 机器人接入（ROS2 原生）。观测/动作的精确契约（键名、维度、时序、rotation_6d 格式）见 [`astrabot_obs_action_api.md`](src/lerobot/robots/astrabot/astrabot_obs_action_api.md)。
- `src/lerobot/async_inference/` — gRPC 策略服务器 / 机器人客户端（`policy_server.py`、`robot_client.py`），配套启动脚本 `policy_server.sh`（离线、监听 0.0.0.0:8080）与 `robot_client.sh`（连接远端服务器、加载 smolvla 策略）。

## 常用命令

```bash
# 安装（开发模式 + dev 依赖）
pip install -e ".[dev]"
# 按需选择 extras: lerobot[dataset] / lerobot[training] / lerobot[hardware] / lerobot[test]

# 运行测试（注意: 当前 tests/ 不完整，见"陷阱"一节）
pytest tests/ -x -q

# Lint / 格式化（ruff: line-length=110、双引号、google docstring、isort）
ruff check src/ tests/
ruff format --check src/ tests/
ruff format src/ tests/

# 安全扫描（配置在 pyproject.toml [tool.bandit]）
bandit -r src/ -c pyproject.toml

# 类型检查（mypy 按模块渐进启用，见 pyproject.toml [tool.mypy]）
mypy src/lerobot
```

## 架构要点

### 标准 LeRobot 分层（`src/lerobot/`）
- `configs/` — draccus dataclass 配置；`robots/` — 硬件抽象（`Robot` 基类 + 工厂）；`policies/` — 策略实现；`datasets/` — LeRobotDataset（parquet + MP4）；`envs/` — 仿真环境；`scripts/` — CLI 入口（`lerobot-train` / `lerobot-eval` / `lerobot-record` 等）。
- **工厂注册**：机器人/相机/策略通过 `@XxxConfig.register_subclass("name")` 注册到 draccus `ChoiceRegistry`；实例化走 `make_robot_from_config`（显式 elif 链）或通用回退 `make_device_from_device_class`（由配置类名反推设备类名并导入）。

### 定制模块
- **`robots/astrabot/`**：`Astrabot(Robot)` 通过 `AstrabotRobotController`（rclpy）连接真实 ROS2 —— 订阅 `/joint_states`、查询 `base_link→{left,right}_tcp_link` TF、发布 `/reference/pose`（JSON、xyzw 四元数）与夹爪 Float64 话题。观测 = 34 维标量状态 + 3 路相机（ZED 头 + 双腕 USB）；动作 = 每臂 10 维 `[x, y, z, rot6d(6), gripper]`。
- **`async_inference/`**：`PolicyServer` 加载策略、通过 gRPC 接收流式观测并返回带时间戳的动作块；`RobotClient` 驱动真实机器人。gRPC 服务定义在 `transport/services.proto`，配置与观测经 pickle 序列化；支持策略列表见 `async_inference/constants.py` 的 `SUPPORTED_POLICIES`。

## 关键约定与陷阱

1. **astrabot 硬依赖 ROS2**：`Astrabot.__init__` 即执行 `AstrabotRobotController.setup()`（阻塞等待 TF，最长 10s），无 ROS2 环境的测试/离线代码会抛异常。`is_connected` 只反映相机状态，不代表 ROS2 连接。
2. **注册时机陷阱**：`robots/__init__.py` 与 `robot_client.py` 均未导入 `lerobot.robots.astrabot`，`@RobotConfig.register_subclass("astrabot")` 仅在显式导入时生效，实例化依赖 `make_device_from_device_class` 回退路径。新增机器人类型需同时：注册子类 + 确保模块被导入（`robots/__init__.py` 或 `robot_client.py`）。
3. **`_motors_ft` 必须用标量特征**：LeRobot 的 `hw_to_dataset_features` 会静默丢弃向量特征，故 astrabot 观测逐分量展开成 34 个标量（见 `astrabot.py` 注释）。
4. **rotation_6d 约定**：ee 位姿统一为 9 维 `[x, y, z, rot6d(6)]`（**非四元数**）；仅 `/reference/pose` 用 xyzw 四元数（`send_action` 内 Gram-Schmidt 转换）。状态向量顺序必须与 `astrabot_obs_action_api.md` 一致。
5. **时序一致性**：相机 / data_buffer / recorder 均为 15Hz（67ms），control 状态 100Hz、动作发布 200Hz；各处 FPS 不一致会丢帧。
6. **相机别名左右互换**：`left_wrist` 用 `/dev/r_arm_cam`、`right_wrist` 用 `/dev/l_arm_cam`（采集管线中别名含义相反），换机器需核对 udev 软链接。
7. **测试套件不完整**：当前 `tests/` 快照缺失 `tests/mocks/`、`tests/fixtures/`、`tests/utils.py`，`pytest` 在收集阶段即失败（`test_control_robot.py` 等 import 缺失模块）。修复前不要依赖测试套件通过。
8. **代码风格**：ruff `line-length=110`、双引号、google docstring、isort（`known-first-party = ["lerobot"]`）；re-export 用 `# noqa: F401`、gRPC 方法名用 `# noqa: N802`、`pickle.loads` / `torch.load` 用 `# nosec`。`async_inference` 中 pickle/gRPC 序列化是全链路依赖点，改动需谨慎。
9. **离线运行**：`policy_server.sh` 设置 `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`，服务器需能本地加载已下载模型；`robot_client.sh` 中的 `--verify_robot_cameras` 不是 `RobotClientConfig` 字段，存在配置不一致隐患。

## 相关文档

- [`astrabot_obs_action_api.md`](src/lerobot/robots/astrabot/astrabot_obs_action_api.md) — Astrabot 观测/动作/时序的权威契约（键名、维度、rotation_6d、夹爪阈值、FPS）。
- [README.md](README.md) — 上游 LeRobot 用法（训练/评测/数据集等 CLI 示例）。
