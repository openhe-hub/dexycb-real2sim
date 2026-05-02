# dexycb_pipeline

DexYCB RGBD 视频 → 7-DOF 机器手 EE pose 离线 pipeline。

设计文档：`~/.claude/plans/plan-misty-bird.md`
源映射来自 `agent/tiago/hand_teleop_ui/server.py`（IP 论文 appendix I 三点法）。

## 在 nyu-127 上跑

```bash
cd ~/zhewen/robo/dexycb_pipeline

# Phase 0: GT 路径
.venv/bin/python -m dexycb_pipeline.scripts.extract_pose \
    --session 20200709-subject-01/20200709_141754 \
    --camera 836212060125 \
    --source gt \
    --dex-ycb-dir ~/zhewen/robo/dex-ycb-data \
    --config configs/default.yaml \
    --out outputs/

# 单测
.venv/bin/python -m pytest tests/ -v
```

## 输出 schema

每 `(session, camera, source)` 一个 H5：`outputs/{session_id}_{serial}_{source}.h5`。
完整字段见 `dexycb_pipeline/writer.py` 文件头。
