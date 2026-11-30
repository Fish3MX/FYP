# OpenUAV 任务重构

目标顺序改为：先证明飞控闭环，再制作带碰撞的空地，最后接入 AI 场景生成。旧 `runs/` 只作历史记录，不作为验收证据。

## 阶段 1：飞控基线（当前）

使用 `ModernCityMap.sh -settings=.../settings/30001/settings.json` 启动时，运行 `python scripts/flight_control_smoke.py`（默认 RPC 端口为 30001；其他配置可用 `--port` 覆盖）。脚本只在 API 控制前调用一次 `simSetVehiclePose`，将 `Drone_1` 放在 NED `z=-8`，随后执行解锁、起飞、固定航点和位置/碰撞采样。每次运行写入新的 `runs/flight_control_smoke_<UTC>/result.json`。

通过条件：状态为 `passed`，到达误差小于 1 m，且全过程没有碰撞。失败时先根据 JSON 判断是连接、初始化、航点超时还是碰撞，不进入后续阶段。

## 阶段 2：最小带碰撞空地

在 Unreal 中只制作平面、`Drone_1` 和必要光照/相机，先验证地面 collision 和初始位姿。复用阶段 1 脚本，不同时引入动态目标或 LLM。

## 阶段 3：资产生成验证

使用已确认的 `Cube/Sphere/Cylinder/Cone/Plane`，通过独立场景规格生成 1 个目标和 2～3 个障碍物；生成物先设 `physics_enabled=False`。先验证 `simSpawnObject`、`simGetObjectPose` 和相机，再复用阶段 1 航点。

## 阶段 4：LLM 场景闭环

自然语言任务 → JSON 场景规格 → 规格校验 → 动态生成 → 目标可见性 → 固定航点闭环。LLM 只负责生成规格，不直接调用 AirSim。
