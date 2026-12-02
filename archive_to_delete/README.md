# 待删除归档

本目录保存已经被当前主流程替代的旧脚本，仅用于短期回溯。

当前运行入口：

```text
python scripts/main.py --spec scenarios/fire_rescue_demo.json --port 30001
```

当前闭环模块：`scripts/main.py`、`scripts/task_spec.py`、`src/scene_occupancy.py`、`scripts/scene_builder.py`、`scripts/navigation_task.py`、`src/pipeline.py`。

确认新入口稳定后，可以整体删除本目录。归档文件不应被新的运行代码导入。
