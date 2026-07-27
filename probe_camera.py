"""
第一步：探测机器人自带相机是否真的能出图，并打印 obs 的真实键名。

不同机器人 / 不同 OmniGibson 版本，相机 obs 的键名不一样
(Turtlebot 一般是 robot0:eyes:Camera:0::rgb，Fetch/R1 又不同)，
所以先跑这个把键名打出来，别猜。

用法:
    python probe_camera.py
成功标志: 打印出 rgb 的 shape，并在同目录存出 probe_rgb.png
"""

import os

# 服务器没接显示器 / 只走 RDP 时，必须无头模式
os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")

import numpy as np
from PIL import Image

import omnigibson as og

CFG = {
    "env": {"action_frequency": 30, "physics_frequency": 120},
    "scene": {
        "type": "InteractiveTraversableScene",
        "scene_model": "Rs_int",
    },
    "robots": [
        {
            "type": "Turtlebot",
            "obs_modalities": ["rgb"],          # 关键：要 rgb，不是 proprio
            "action_normalize": True,
            "controller_config": {
                "base": {"name": "DifferentialDriveController"},
            },
            "sensor_config": {
                "VisionSensor": {
                    "sensor_kwargs": {"image_height": 480, "image_width": 640},
                },
            },
        }
    ],
}


def to_numpy(x):
    """obs 里可能是 torch.Tensor(新版) 或 np.ndarray(旧版)，统一成 numpy。"""
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def zero_action(env):
    """这个版本的 action_space 是 gym Dict(按机器人名分组)，不是扁平 Box。"""
    space = env.action_space
    if isinstance(space, dict) or hasattr(space, "spaces"):
        return {k: np.zeros(v.shape, dtype=np.float32)
                for k, v in space.spaces.items()}
    return np.zeros(space.shape, dtype=np.float32)


def main():
    env = og.Environment(configs=CFG)

    # 让物理稳定几步，否则第一帧可能是空的
    env.reset()
    noop = zero_action(env)
    for _ in range(10):
        env.step(noop)

    obs, _ = env.get_obs()

    print("\n" + "=" * 60)
    print("obs 顶层键:", list(obs.keys()))
    for robot_name, robot_obs in obs.items():
        if not isinstance(robot_obs, dict):
            continue
        print(f"\n[{robot_name}] 的子键:")
        for k, v in robot_obs.items():
            shape = getattr(v, "shape", None)
            dtype = getattr(v, "dtype", None)
            print(f"    {k}    shape={shape} dtype={dtype}")
    print("=" * 60 + "\n")

    # 找出第一个 rgb 键并存图
    rgb_key = None
    for k in obs["robot0"]:
        if k.endswith("::rgb"):
            rgb_key = k
            break

    if rgb_key is None:
        print("没找到 ::rgb 键 —— 相机没挂上，检查 obs_modalities 配置")
        env.close()
        return

    rgb = to_numpy(obs["robot0"][rgb_key])
    print(f"相机键名: {rgb_key}")
    print(f"图像 shape={rgb.shape} dtype={rgb.dtype} "
          f"min={rgb.min()} max={rgb.max()}")

    if rgb.max() == 0:
        print("警告: 整张图全黑。渲染器可能没真正工作，或者场景灯光没加载。")

    Image.fromarray(rgb[:, :, :3].astype(np.uint8)).save("probe_rgb.png")
    print("已保存 probe_rgb.png —— 用 RDP 打开看一眼，确认是真实视角画面")

    env.close()


if __name__ == "__main__":
    main()
