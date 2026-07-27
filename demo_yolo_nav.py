"""
YOLO detection -> 3D target position -> navigate to it -> annotated video

Per frame: read RGB + depth, run YOLO, unproject the target class to world
coords, fuse across frames, then steer the base toward it. Renders a video
with the detection boxes, the fused target estimate, and a top-down minimap.

Usage:
    python demo_yolo_nav.py --steps 600 --target chair
    python demo_yolo_nav.py --steps 600 --target refrigerator,chair --fps 20

Note on video length: env action_frequency is 30 Hz, so N steps is N/30
seconds of sim time. 600 steps written at 20 fps plays back as 30 s.

Output:
    nav_out/navigation.mp4   annotated video
    nav_out/nav_log.csv      per-step state, robot pose, target estimate
"""

import argparse
import csv
import os
from collections import deque
from pathlib import Path

os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")

import numpy as np


def build_cfg(robot_type, scene_model, height, width):
    if robot_type in ("Turtlebot", "Locobot"):
        base_ctrl = {"name": "DifferentialDriveController"}
    else:
        base_ctrl = {"name": "JointController", "use_delta_commands": False}

    return {
        "env": {"action_frequency": 30, "physics_frequency": 120},
        "scene": {
            "type": "InteractiveTraversableScene",
            "scene_model": scene_model,
        },
        "robots": [
            {
                "type": robot_type,
                # depth_linear is metric depth; plain 'depth' is normalized
                "obs_modalities": ["rgb", "depth_linear"],
                "action_normalize": True,
                "controller_config": {"base": base_ctrl},
                "sensor_config": {
                    "VisionSensor": {
                        "sensor_kwargs": {
                            "image_height": height,
                            "image_width": width,
                        },
                    },
                },
            }
        ],
    }


# ------------------------------------------------------------ obs helpers


def to_numpy(x):
    return x.cpu().numpy() if hasattr(x, "cpu") else np.asarray(x)


def walk_obs(obs, prefix=()):
    for k, v in obs.items():
        path = prefix + (k,)
        if isinstance(v, dict):
            yield from walk_obs(v, path)
        else:
            yield path, v


def get_nested(obs, path):
    cur = obs
    for k in path:
        cur = cur[k]
    return cur


def find_obs_paths(obs):
    """Obs keys are auto-generated per run (robot_hwofna/...:eyes:Camera:0),
    so locate them by leaf name instead of hardcoding."""
    found = {}
    for path, _ in walk_obs(obs):
        leaf = path[-1]
        if leaf == "rgb" or leaf.endswith("::rgb"):
            found.setdefault("rgb", path)
        elif leaf == "depth_linear" or leaf.endswith("::depth_linear"):
            found.setdefault("depth", path)
    return found


def get_vision_sensor(env):
    for name, sensor in (getattr(env.robots[0], "sensors", {}) or {}).items():
        if "rgb" in (getattr(sensor, "modalities", None) or ()):
            return name, sensor
    return None, None


# ------------------------------------------------------------- 3D geometry


def get_intrinsics(sensor, width, height):
    K = getattr(sensor, "intrinsic_matrix", None)
    if K is not None:
        K = to_numpy(K)
        if K.shape == (3, 3) and K[0, 0] > 0:
            return float(K[0, 0]), float(K[1, 1]), \
                float(K[0, 2]), float(K[1, 2])
    fov = np.deg2rad(60.0)
    fx = (width / 2.0) / np.tan(fov / 2.0)
    print("intrinsics: FALLBACK 60deg FOV -- positions may be biased")
    return fx, fx, width / 2.0, height / 2.0


def quat_to_matrix(q):
    x, y, z, w = [float(v) for v in q]
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1.0 - (yy + zz), xy - wz,         xz + wy],
        [xy + wz,         1.0 - (xx + zz), yz - wx],
        [xz - wy,         yz + wx,         1.0 - (xx + yy)],
    ])


def quat_to_yaw(q):
    x, y, z, w = [float(v) for v in q]
    return np.arctan2(2.0 * (w * z + x * y),
                      1.0 - 2.0 * (y * y + z * z))


def unproject(u, v, depth, fx, fy, cx, cy, cam_pos, cam_rot):
    """USD cameras look down -Z with +Y up, image rows run down."""
    x_cam = (u - cx) * depth / fx
    y_cam = -(v - cy) * depth / fy
    return cam_pos + cam_rot @ np.array([x_cam, y_cam, -depth])


def sample_depth(depth_img, x1, y1, x2, y2):
    """Median of valid depths in the central half of the box. The exact
    center often lands on a gap or thin edge; zeros mean 'no return'."""
    h, w = depth_img.shape[:2]
    bw, bh = x2 - x1, y2 - y1
    px1, px2 = int(max(0, x1 + bw * .25)), int(min(w, x2 - bw * .25))
    py1, py2 = int(max(0, y1 + bh * .25)), int(min(h, y2 - bh * .25))
    if px2 <= px1 or py2 <= py1:
        px1, px2 = int(max(0, x1)), int(min(w, x2))
        py1, py2 = int(max(0, y1)), int(min(h, y2))
    if px2 <= px1 or py2 <= py1:
        return None
    patch = depth_img[py1:py2, px1:px2].astype(np.float64).ravel()
    patch = patch[np.isfinite(patch) & (patch > 1e-3)]
    return float(np.median(patch)) if patch.size else None


def clearance_sectors(depth_img):
    """Nearest obstacle in the left / center / right thirds of the view.

    Returns three 10th-percentile depths (percentile not min, so one stray
    pixel cannot stop the robot). A single center number says *that* the way
    is blocked but not which way is open, which is what left the robot
    turning into the same wall every time.

    Row band is deliberately narrow (40-78% of height): a level camera at
    ~0.5 m sees the floor in the lower rows at ~1.2 m and below, which would
    otherwise read as a permanent obstacle.
    """
    h, w = depth_img.shape[:2]
    band = depth_img[int(h * .40):int(h * .78), :]
    edges = (0, int(w / 3), int(2 * w / 3), w)
    out = []
    for i in range(3):
        vals = band[:, edges[i]:edges[i + 1]].astype(np.float64).ravel()
        vals = vals[np.isfinite(vals) & (vals > 1e-3)]
        out.append(float(np.percentile(vals, 10)) if vals.size else np.inf)
    return out          # image order: [left, center, right]


class Avoider:
    """Reactive avoidance: engage on a blocked center, turn toward the side
    that is actually open, and hold that choice.

    Three things the previous scalar check got wrong:
      - it always turned counterclockwise, so a wall on the left was
        answered by turning further into it;
      - one threshold meant `blocked` flickered on and off frame by frame,
        so the robot chattered instead of clearing the obstacle;
      - it was only consulted while approaching, so the search state drove
        straight into furniture.
    Hysteresis (engage < stop, release > clear) plus a minimum hold on the
    chosen direction fixes the first two; the caller consulting `active` in
    every driving state fixes the third.
    """

    def __init__(self, stop=0.55, clear=0.85, min_hold=25, max_hold=90,
                 backup_at=0.32, stuck_window=45, stuck_eps=0.04):
        self.stop = stop
        self.clear = clear
        self.min_hold = min_hold
        # Hard cap on one maneuver. Without it a sensor reading that never
        # satisfies the release test latches the avoider on forever and the
        # robot spins in place for the rest of the run.
        self.max_hold = max_hold
        self.backup_at = backup_at
        self.active = False
        self.too_close = False
        self.direction = 1.0
        self.held = 0
        self.engaged = 0
        self.steps_active = 0
        self.forced = 0
        # flipped after a forced release so the retry tries the other way
        self.flip_next = False
        self.sectors = (np.inf, np.inf, np.inf)
        self._trail = deque(maxlen=stuck_window)
        self.stuck_window = stuck_window
        self.stuck_eps = stuck_eps
        self.stuck = False

    def _side_blocked(self, left, right):
        """Side threshold is one number used by BOTH engage and release.
        Engaging at 0.33 but demanding 0.55 to release is what made the
        maneuver unescapable next to a wall."""
        return min(left, right) < self.stop * 0.6

    def _note_pose(self, pos):
        """Physically wedged? Compare against the oldest pose in the window
        rather than the previous step: this base moves ~0.5 cm per step, so a
        step-to-step test cannot tell creeping from stuck."""
        if pos is None:
            return
        self._trail.append(np.asarray(pos[:2], dtype=float).copy())
        if len(self._trail) < self.stuck_window:
            self.stuck = False
            return
        first = self._trail[0]
        spread = max(float(np.linalg.norm(p - first)) for p in self._trail)
        self.stuck = spread < self.stuck_eps

    def update(self, sectors, near_goal=False, pos=None):
        """near_goal suppresses engagement: within stopping range the thing
        filling the view IS the target, and avoiding it means never
        arriving."""
        self.sectors = tuple(sectors)
        left, center, right = sectors
        self._note_pose(pos)

        if self.active:
            self.held += 1
            self.steps_active += 1
            cleared = center > self.clear and not self._side_blocked(left, right)
            if cleared and self.held >= self.min_hold:
                self.active = False
                self.held = 0
            elif self.held >= self.max_hold:
                # Give up on this attempt and re-evaluate from scratch. The
                # retry picks the opposite direction, which breaks the
                # symmetric deadlock of steering into the same corner twice.
                self.active = False
                self.held = 0
                self.forced += 1
                self.flip_next = True
                self._trail.clear()
        elif not near_goal and (center < self.stop
                                or self._side_blocked(left, right)):
            self.active = True
            self.engaged += 1
            self.held = 0
            self.steps_active += 1
            # image-left is the robot's left, which is +yaw (counterclockwise)
            self.direction = 1.0 if left > right else -1.0
            if self.flip_next:
                self.direction = -self.direction
                self.flip_next = False

        # back out when the bumper-range is breached OR when the base has
        # stopped moving despite steering -- turning does not free a robot
        # whose footprint is already against the obstacle
        self.too_close = self.active and (center < self.backup_at or self.stuck)
        return self.active

    def label(self):
        l, c, r = self.sectors
        def f(v):
            return "inf" if not np.isfinite(v) else f"{v:.2f}"
        tag = ""
        if self.active:
            tag = "  AVOID" + ("<" if self.direction > 0 else ">")
            tag += f" {self.held}/{self.max_hold}"
            if self.too_close:
                tag += " back" + (" stuck" if self.stuck else "")
        return f"clr {f(l)}/{f(c)}/{f(r)}" + tag


# ---------------------------------------------------------------- control


def zero_action(env):
    space = env.action_space
    if isinstance(space, dict) or hasattr(space, "spaces"):
        return {k: np.zeros(v.shape, dtype=np.float32)
                for k, v in space.spaces.items()}
    return np.zeros(space.shape, dtype=np.float32)


def wheel_action(env, left, right):
    act = zero_action(env)
    if isinstance(act, dict):
        for a in act.values():
            if a.shape[0] >= 2:
                a[0], a[1] = left, right
        return act
    act[0], act[1] = left, right
    return act


def robot_pose(env):
    pos, quat = env.robots[0].get_position_orientation()
    return to_numpy(pos).astype(float), quat_to_yaw(to_numpy(quat))


def probe_command(env, a, b, mag, steps):
    """Apply (a,b)*mag for a while, report (forward_distance, yaw_change)."""
    pos0, yaw0 = robot_pose(env)
    for _ in range(steps):
        env.step(wheel_action(env, a * mag, b * mag))
    pos1, yaw1 = robot_pose(env)
    dyaw = float(np.arctan2(np.sin(yaw1 - yaw0), np.cos(yaw1 - yaw0)))
    moved = pos1[:2] - pos0[:2]
    heading = np.array([np.cos(yaw0), np.sin(yaw0)])
    return float(moved @ heading), dyaw


class BaseModel:
    """Learns, by measurement, which action layout the base controller uses.

    A DifferentialDriveController's two action dims are NOT always
    (left_wheel, right_wheel) -- in some versions they are
    (linear_vel, angular_vel). Under the wheel reading, (+m,+m) drives
    forward; under the twist reading it barely translates and mostly spins.
    Guessing wrong leaves the robot stuck at a fixed range forever, which
    is exactly the failure this replaces. So probe both and keep whichever
    actually moved the base.
    """

    def __init__(self, env, mag=0.3, steps=20):
        same_fwd, same_yaw = probe_command(env, 1, 1, mag, steps)
        opp_fwd, opp_yaw = probe_command(env, 1, -1, mag, steps)

        print(f"base probe: (+,+) -> fwd={same_fwd:+.3f}m "
              f"yaw={np.degrees(same_yaw):+.1f}deg")
        print(f"            (+,-) -> fwd={opp_fwd:+.3f}m "
              f"yaw={np.degrees(opp_yaw):+.1f}deg")

        if abs(same_fwd) >= abs(opp_fwd):
            self.layout = "wheels"      # (+,+) translates -> left/right
            self.fwd_cmd = (1.0, 1.0) if same_fwd > 0 else (-1.0, -1.0)
            self.turn_cmd = (1.0, -1.0) if opp_yaw > 0 else (-1.0, 1.0)
            fwd_gain, yaw_gain = abs(same_fwd), abs(opp_yaw)
        else:
            self.layout = "twist"       # (+,-) translates -> lin/ang
            self.fwd_cmd = (1.0, 0.0) if opp_fwd > 0 else (-1.0, 0.0)
            self.turn_cmd = (0.0, 1.0) if same_yaw > 0 else (0.0, -1.0)
            fwd_gain, yaw_gain = abs(opp_fwd), abs(same_yaw)

        self.fwd_per_step = fwd_gain / steps
        self.yaw_per_step = yaw_gain / steps
        print(f"            layout={self.layout}  "
              f"fwd_cmd={self.fwd_cmd}  turn_cmd={self.turn_cmd}")
        print(f"            ~{self.fwd_per_step*100:.2f} cm/step, "
              f"~{np.degrees(self.yaw_per_step):.2f} deg/step")

        if self.fwd_per_step < 1e-4:
            print("  WARNING: base does not translate under either layout; "
                  "navigation cannot make progress")

    def forward(self, env, speed):
        a, b = self.fwd_cmd
        return wheel_action(env, a * speed, b * speed)

    def backward(self, env, speed):
        """Reverse out of a corner. Turning in place does not help once the
        robot is close enough that its own footprint is against the wall."""
        a, b = self.fwd_cmd
        return wheel_action(env, -a * speed, -b * speed)

    def turn(self, env, speed, direction):
        """direction > 0 turns counterclockwise (increasing yaw)."""
        a, b = self.turn_cmd
        s = speed * (1.0 if direction > 0 else -1.0)
        return wheel_action(env, a * s, b * s)

    def arc(self, env, speed, trim):
        """Forward with a steering bias. Only meaningful for the wheel
        layout; for a twist base, blend linear and angular instead."""
        if self.layout == "wheels":
            a, b = self.fwd_cmd
            return wheel_action(env, a * speed * (1 - trim),
                                b * speed * (1 + trim))
        fa, fb = self.fwd_cmd
        ta, tb = self.turn_cmd
        return wheel_action(env,
                            fa * speed + ta * speed * trim,
                            fb * speed + tb * speed * trim)


# NOTE: a TargetTracker class used to live here -- it median-filtered a window
# of unprojected 3D points into one "stable" target position. It was removed
# with the switch to image-space servoing (see BoxLock / servo_action): the
# filtering hid depth outliers but could not fix them, and steering at a fused
# world point meant the robot sometimes drove at a place where nothing was.


# --------------------------------------------------------------- overlay


def draw_minimap(cv2, canvas, trail, target, robot_pos, yaw, visited=(),
                 size=150):
    """Top-down view in the corner. The video alone cannot show whether the
    robot is actually converging on the target -- this can."""
    H, W = canvas.shape[:2]
    ox, oy = W - size - 8, H - size - 8
    cv2.rectangle(canvas, (ox, oy), (ox + size, oy + size), (28, 28, 28), -1)
    cv2.rectangle(canvas, (ox, oy), (ox + size, oy + size), (90, 90, 90), 1)

    pts = [np.asarray(p[:2], dtype=float) for p in trail]
    if target is not None:
        pts.append(np.asarray(target[:2], dtype=float))
    pts.extend(np.asarray(v[:2], dtype=float) for v in visited)
    if not pts:
        return
    arr = np.array(pts)
    lo, hi = arr.min(axis=0), arr.max(axis=0)
    center = (lo + hi) / 2.0
    span = max(float((hi - lo).max()), 4.0) * 1.3
    scale = (size - 16) / span

    def to_px(p):
        d = (np.asarray(p[:2], dtype=float) - center) * scale
        # negate y so +y world points up on screen
        return int(ox + size / 2 + d[0]), int(oy + size / 2 - d[1])

    if len(trail) > 1:
        cv2.polylines(canvas, [np.array([to_px(p) for p in trail], np.int32)],
                      False, (110, 200, 110), 1)
    for v in visited:                       # objects already reached
        cv2.circle(canvas, to_px(v), 4, (120, 120, 120), 1)
    if target is not None:
        tx, ty = to_px(target)
        cv2.drawMarker(canvas, (tx, ty), (0, 220, 255),
                       cv2.MARKER_TILTED_CROSS, 13, 2)
    rx, ry = to_px(robot_pos)
    cv2.circle(canvas, (rx, ry), 4, (255, 170, 60), -1)
    cv2.line(canvas, (rx, ry),
             (int(rx + 13 * np.cos(yaw)), int(ry - 13 * np.sin(yaw))),
             (255, 170, 60), 2)
    cv2.putText(canvas, f"{span:.0f}m", (ox + 5, oy + size - 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, (150, 150, 150), 1)


def draw_hud(cv2, canvas, lines, color=(255, 255, 255)):
    for i, text in enumerate(lines):
        y = 20 + i * 18
        cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, color, 1, cv2.LINE_AA)


# ------------------------------------------------------------------- main


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="Turtlebot")
    ap.add_argument("--scene", default="Rs_int")
    ap.add_argument("--steps", type=int, default=600,
                    help="600 steps @20fps = 30s of video (20s sim time)")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.45)
    ap.add_argument("--target", default="chair",
                    help="COCO class(es) to seek, comma separated; the "
                         "robot advances to the next one after arriving")
    ap.add_argument("--stop-dist", type=float, default=0.9,
                    help="arrive when the box depth drops below this (meters)")
    ap.add_argument("--arrive-fill", type=float, default=0.85,
                    help="FALLBACK arrival threshold, used ONLY when the box "
                         "has no depth at all. Whenever depth is available it "
                         "decides alone -- box size is not a range measure "
                         "(a chair at 1.4 m can already fill 90%% of frame)")
    ap.add_argument("--arrive-frames", type=int, default=4,
                    help="consecutive confirming frames before declaring "
                         "arrival; debounces single bad depth samples")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--fps", type=int, default=20)
    ap.add_argument("--speed", type=float, default=0.9,
                    help="forward command magnitude, normalized [0,1]. The "
                         "measured gain is only ~0.5 cm/step at 0.3, so "
                         "keep this high or the robot barely moves")
    ap.add_argument("--turn-speed", type=float, default=0.22,
                    help="turn command magnitude while approaching; lowered "
                         "from 0.3 because the base yaws ~2.3 deg/step, "
                         "which reads as shaking on video")
    ap.add_argument("--search-turn-speed", type=float, default=0.16,
                    help="slower spin while searching, so YOLO gets more "
                         "frames per degree swept")
    ap.add_argument("--look-arc", type=float, default=70.0,
                    help="degrees swept between pauses while searching; "
                         "smaller = more stops, better detection odds")
    ap.add_argument("--look-steps", type=int, default=10,
                    help="steps held still at each pause so YOLO gets "
                         "settled frames")
    ap.add_argument("--close-grace", type=int, default=25,
                    help="after the box disappears, keep treating it as the "
                         "goal for this many steps. Covers the case where the "
                         "target is lost because it FILLS the view, which "
                         "would otherwise make the goal look like an obstacle")
    ap.add_argument("--lost-limit", type=int, default=150,
                    help="give up on a target after this many approach steps "
                         "without a fix, instead of spinning forever")
    ap.add_argument("--stop-clearance", type=float, default=0.55,
                    help="engage avoidance when the way ahead is closer "
                         "than this (meters)")
    ap.add_argument("--clear-clearance", type=float, default=0.85,
                    help="release avoidance once the way ahead opens past "
                         "this; the gap to --stop-clearance is the "
                         "hysteresis that stops direction chattering")
    ap.add_argument("--max-avoid-steps", type=int, default=90,
                    help="hard cap on one avoidance maneuver; on expiry the "
                         "robot retries in the opposite direction. Prevents "
                         "a latched avoider from spinning for the whole run")
    ap.add_argument("--save-dir", default="nav_out")
    return ap.parse_args()


def open_writer(cv2, path_noext, fps, W, H):
    """mp4v first; fall back to MJPG/AVI since some builds lack the mp4
    encoder and would otherwise write a 0-byte file silently."""
    p = Path(f"{path_noext}.mp4")
    w = cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (W, H))
    if w.isOpened():
        return w, p
    print("mp4v writer failed, falling back to MJPG/AVI")
    p = Path(f"{path_noext}.avi")
    return cv2.VideoWriter(str(p), cv2.VideoWriter_fourcc(*"MJPG"),
                           fps, (W, H)), p


def setup(args):
    """Bring up YOLO + the env, resolve obs paths and intrinsics.
    Returns None if the camera or depth stream is missing."""
    from ultralytics import YOLO
    model = YOLO(args.weights)
    print(f"YOLO loaded: {args.weights}  num_classes={len(model.names)}")

    import omnigibson as og
    env = og.Environment(configs=build_cfg(
        args.robot, args.scene, args.height, args.width))
    env.reset()
    for _ in range(10):
        env.step(zero_action(env))

    obs, _ = env.get_obs()
    paths = find_obs_paths(obs)
    print("\n--- obs tree ---")
    for path, v in walk_obs(obs):
        print(f"  {'/'.join(path)}    {to_numpy(v).shape}")
    print("--- end ---\n")

    if "rgb" not in paths or "depth" not in paths:
        print("missing rgb or depth_linear in obs; see tree above")
        env.close()
        return None

    H, W = to_numpy(get_nested(obs, paths["rgb"])).shape[:2]
    sensor_name, sensor = get_vision_sensor(env)
    if sensor is None:
        print("could not locate the vision sensor")
        env.close()
        return None

    fx, fy, cx, cy = get_intrinsics(sensor, W, H)
    print(f"sensor: {sensor_name}  fx={fx:.1f} fy={fy:.1f} "
          f"cx={cx:.1f} cy={cy:.1f}")
    return dict(model=model, env=env, paths=paths, sensor=sensor,
                W=W, H=H, K=(fx, fy, cx, cy))


def detect_boxes(ctx, obs, target_cls, conf):
    """All detections this frame as plain dicts, plus the raw depth image.

    Each target box carries its own depth and (for display only) the
    unprojected world point. Control uses the BOX, not the world point --
    see servo_action for why.
    """
    rgb = to_numpy(get_nested(obs, ctx["paths"]["rgb"]))[:, :, :3]
    depth = to_numpy(get_nested(obs, ctx["paths"]["depth"]))
    if depth.ndim == 3:
        depth = depth[:, :, 0]

    r = ctx["model"].predict(rgb[:, :, ::-1], conf=conf, verbose=False)[0]
    canvas = r.plot()

    pos, quat = ctx["sensor"].get_position_orientation()
    cam_pos = to_numpy(pos).astype(float)
    cam_rot = quat_to_matrix(to_numpy(quat))
    fx, fy, cx, cy = ctx["K"]

    out = []
    for box in r.boxes:
        name = ctx["model"].names[int(box.cls.item())]
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
        b = {"xyxy": [x1, y1, x2, y2], "cls": name,
             "conf": float(box.conf.item()),
             "is_target": name == target_cls,
             "u": (x1 + x2) / 2.0, "v": (y1 + y2) / 2.0,
             "w": x2 - x1, "h": y2 - y1, "d": None, "p": None}
        if b["is_target"]:
            b["d"] = sample_depth(depth, x1, y1, x2, y2)
            if b["d"] is not None:
                b["p"] = [float(z) for z in
                          unproject(b["u"], b["v"], b["d"],
                                    fx, fy, cx, cy, cam_pos, cam_rot)]
        out.append(b)
    return out, depth, canvas


class BoxLock:
    """Locks onto ONE detected box and follows it across frames.

    Replaces the previous world-coordinate approach. That version
    unprojected the box to a 3D point every frame, median-filtered a window
    of those points, and steered at the result -- so a depth sample landing
    on a doorway, or an estimate drifting into a wall, sent the robot at a
    place where nothing was. Here the box IS the target: association is by
    image-space proximity, and if the box disappears the lock simply expires.

    Association uses centre distance scaled by box size rather than IoU:
    boxes grow steadily as the robot closes in, and IoU between a small
    far box and a large near one is low even when they are plainly the
    same chair.
    """

    def __init__(self, max_miss=12, gate=0.45):
        self.box = None
        self.miss = 0
        self.max_miss = max_miss
        self.gate = gate            # fraction of box diagonal
        self.age = 0

    @staticmethod
    def _dist(a, b):
        d = np.hypot(a["u"] - b["u"], a["v"] - b["v"])
        diag = max(1.0, np.hypot(b["w"], b["h"]))
        return d / diag

    def update(self, boxes):
        """Returns the locked box, or None. Feed only eligible target boxes."""
        if not boxes:
            self.miss += 1
            if self.miss > self.max_miss:
                self.box = None
                self.age = 0
            return self.box

        if self.box is None:
            self.box = max(boxes, key=lambda b: b["conf"])
            self.miss = 0
            self.age = 1
            return self.box

        near = [b for b in boxes if self._dist(b, self.box) < self.gate]
        if near:
            self.box = min(near, key=lambda b: self._dist(b, self.box))
            self.miss = 0
            self.age += 1
        else:
            self.miss += 1
            if self.miss > self.max_miss:
                # lock expired: adopt the best available instead of steering
                # at a stale box
                self.box = max(boxes, key=lambda b: b["conf"])
                self.miss = 0
                self.age = 1
        return self.box

    def drop(self):
        self.box = None
        self.miss = 0
        self.age = 0

    @property
    def locked(self):
        return self.box is not None and self.miss == 0


class Searcher:
    """Bounded sweep-and-look, instead of spinning continuously.

    The old search state counted STEPS: 240 steps at the measured
    ~2.33 deg/step is about 1.5 full revolutions of unbroken rotation, and
    then it reset and did it again -- the "spinning constantly" behaviour.
    Two changes fix it:

      - budget in RADIANS actually turned (read from the robot's yaw), so one
        lap means one lap regardless of the base's gain;
      - stop and hold still every `look_arc`, because YOLO needs a few settled
        frames to detect anything. Sweeping past a chair without pausing is
        how the robot misses targets it walked right by.

    After a full lap finds nothing, rotating more cannot help -- the view is
    the same. So it drives to a new spot and sweeps again from there.
    """

    def __init__(self, look_arc=np.deg2rad(70), look_steps=10,
                 max_laps=1.0, relocate_steps=70):
        self.look_arc = look_arc
        self.look_steps = look_steps
        self.max_laps = max_laps
        self.relocate_steps = relocate_steps
        self.direction = 1.0
        self.reset()

    def reset(self, sectors=None):
        self.total = 0.0
        self.since_look = 0.0
        self.prev_yaw = None
        self.look_hold = self.look_steps      # look BEFORE turning
        self.relocating = 0
        self.laps = 0
        if sectors is not None:
            left, _, right = sectors
            lv = left if np.isfinite(left) else 1e3
            rv = right if np.isfinite(right) else 1e3
            self.direction = 1.0 if lv >= rv else -1.0

    def update(self, yaw):
        """Returns "look", "sweep" or "relocate" for this step."""
        if self.prev_yaw is not None:
            d = float(np.arctan2(np.sin(yaw - self.prev_yaw),
                                 np.cos(yaw - self.prev_yaw)))
            self.total += abs(d)
            self.since_look += abs(d)
        self.prev_yaw = yaw

        if self.relocating > 0:
            self.relocating -= 1
            if self.relocating == 0:          # arrived somewhere new: re-sweep
                self.total = 0.0
                self.since_look = 0.0
                self.look_hold = self.look_steps
            return "relocate"

        if self.look_hold > 0:
            self.look_hold -= 1
            return "look"

        if self.since_look >= self.look_arc:
            self.since_look = 0.0
            self.look_hold = self.look_steps
            return "look"

        if self.total >= 2 * np.pi * self.max_laps:
            self.laps += 1
            self.relocating = self.relocate_steps
            return "relocate"

        return "sweep"

    @property
    def swept_deg(self):
        return float(np.degrees(self.total))


def eligible_boxes(boxes, visited, radius=1.0):
    """Target boxes that are not an object already reached.

    Blacklisting still needs a world position -- two chairs look identical
    in image space -- but it is only a FILTER here. Boxes with no depth are
    kept: an unmeasurable box is still a valid thing to drive toward, and
    dropping them was one reason the robot ignored targets in plain sight.
    """
    out = []
    for b in boxes:
        if not b["is_target"]:
            continue
        p = b.get("p")
        if p is not None and any(
                np.hypot(p[0] - v[0], p[1] - v[1]) < radius for v in visited):
            continue
        out.append(b)
    return out


def avoid_action(env, base, avoider, turn_speed, speed):
    """Drive the avoidance maneuver.

    Must TRANSLATE while turning. Routing a twist base through base.turn()
    commands angular velocity only, so the robot pirouettes with the
    obstacle still dead ahead and never escapes -- that is a spin-in-place
    bug, not avoidance. base.arc() drives both channels on either layout.

    Exception: when wedged (or when the base has stopped moving), reverse
    first. Steering cannot free a footprint that is already in contact.
    """
    if avoider.too_close:
        return base.backward(env, speed * 0.6)
    # positive trim = +yaw = turn left, matching Avoider.direction
    return base.arc(env, speed * 0.45, 0.9 * avoider.direction)


# Image-space thresholds, as a fraction of frame width off-centre.
# Same hysteresis idea as before (enter > exit) so the sign cannot flip
# frame to frame, which is what produced the left-right shimmy.
SERVO_ENTER = 0.20      # start turning in place beyond this offset
SERVO_EXIT = 0.07       # stop turning once inside this
SERVO_DEADBAND = 0.035  # inside this, drive straight and ignore the error


def box_offset(box, width):
    """Signed horizontal error of the box centre, in frame widths.
    Positive means the box is LEFT of centre, matching +yaw."""
    return (width / 2.0 - box["u"]) / float(width)


def box_fill(box, height):
    """How much of the frame height the box spans -- the visual stand-in for
    range. A box that fills the frame is close, whatever the depth says."""
    return box["h"] / float(height)


class Arrival:
    """Debounced arrival test. Metric depth decides; box fill is only a
    fallback for boxes with no depth at all.

    Two earlier versions got this wrong in opposite directions:
      - "fill >= 0.55 OR depth <= 0.9" let the fill branch fire on step 1,
        because a chair a few metres off already spans half the frame;
      - adding a hard fill ceiling ahead of the depth test moved the problem
        rather than fixing it: a chair at 1.38 m filling 92% of the frame was
        called reached, because the ceiling outranked a valid depth reading.
    Box size simply is not a range measurement. When depth exists, use it.

    Requires `need` consecutive confirming frames and a minimum lock age, so
    one bad depth sample or a first-frame detection cannot end the approach.
    """

    def __init__(self, stop_dist=0.9, fill_fallback=0.85, need=4, min_age=6):
        self.stop_dist = stop_dist
        self.fill_fallback = fill_fallback
        self.need = need
        self.min_age = min_age
        self.hits = 0
        self.reason = ""

    def reset(self):
        self.hits = 0
        self.reason = ""

    def update(self, fill, depth_m, lock_age):
        """Valid depth WINS outright. The fill tests only apply when depth is
        missing.

        An earlier version checked a hard fill ceiling first, so a chair at
        1.38 m whose box already spanned 92% of the frame was declared
        reached -- the ceiling was meant to rescue the no-depth case but it
        overrode perfectly good depth. Box size is a poor range proxy: a
        tall chair close to the camera fills the frame long before the robot
        is next to it.
        """
        if lock_age < self.min_age:
            self.hits = 0
            return False
        if depth_m is not None:
            hit, why = depth_m <= self.stop_dist, f"depth {depth_m:.2f}m"
        else:
            hit, why = fill >= self.fill_fallback, f"fill {fill:.0%} (no depth)"
        if hit:
            self.hits += 1
            self.reason = why
        else:
            self.hits = 0
        return self.hits >= self.need


def lost_at_close_range(last_depth, last_fill, sectors, stop_dist,
                        within_grace):
    """True when the detector lost a target the robot had almost reached.

    Close up, a chair overflows the frame and YOLO stops reporting it: the box
    vanishes at exactly the moment arrival should be declared. Worse, losing
    the box also drops `depth_m`, which is what suppresses avoidance near the
    goal -- so the chair immediately reads as an obstacle and the robot backs
    away, re-detects it, and repeats. That loop is why a run could sit in
    `approach` for 600 steps and end on the stall watchdog instead of
    arriving.

    Treat "box just disappeared AND something is right in front AND we were
    nearly there" as arrival. The clearance reading is the independent
    confirmation that the object is genuinely there and not merely lost.
    """
    if not within_grace:
        return False
    center = sectors[1] if len(sectors) > 1 else np.inf
    obstacle_ahead = np.isfinite(center) and center <= stop_dist + 0.25
    was_nearly_there = ((last_depth is not None
                         and last_depth <= stop_dist + 0.6)
                        or last_fill >= 0.55)
    return obstacle_ahead and was_nearly_there


def servo_action(env, base, box, depth_m, W, H, stop_dist, arrive_fill,
                 avoider, turn_speed, speed, turning=False, arrival=None,
                 lock_age=0):
    """Drive toward the locked BOX using image-space visual servoing.

    Returns (action, state, turning).

    Why not the previous world-coordinate controller: it unprojected the box
    to a 3D point, median-filtered a window of those points, and steered at
    the result. Every stage could fail independently -- a depth sample on a
    doorway, an estimate drifting into a wall, a target blacklisted by
    proximity -- and when it did the robot drove confidently at a place where
    nothing was. Here the error signal is the box's own position in frame, so
    it cannot point anywhere the object isn't.

    Arrival is delegated to `Arrival`, which prefers metric depth and only
    falls back to box fill when depth is unavailable -- see that class for
    why the two are not interchangeable.
    """
    if avoider.active:
        return (avoid_action(env, base, avoider, turn_speed, speed),
                "approach", False)

    fill = box_fill(box, H)
    if arrival is not None:
        if arrival.update(fill, depth_m, lock_age):
            return zero_action(env), "arrived", False
    elif depth_m is not None and depth_m <= stop_dist:
        return zero_action(env), "arrived", False

    off = box_offset(box, W)
    err = abs(off)
    turning = err > (SERVO_EXIT if turning else SERVO_ENTER)

    if turning:
        gain = float(np.clip(err / SERVO_ENTER, 0.35, 1.0))
        return (base.turn(env, turn_speed * gain,
                          1.0 if off > 0 else -1.0),
                "approach", True)

    trim = 0.0 if err < SERVO_DEADBAND else \
        float(np.clip(off / SERVO_ENTER, -1, 1)) * 0.30
    # Slow down near the stop distance, not near some box size: keyed to depth
    # so the robot keeps full speed across the room and eases in over the last
    # metre. Falls back to fill only when depth is missing.
    if depth_m is not None:
        creep = float(np.clip((depth_m - stop_dist) / 0.8, 0.35, 1.0))
    else:
        creep = float(np.clip(1.0 - fill / 0.9, 0.35, 1.0))
    return base.arc(env, speed * creep, trim), "approach", False


def main():
    import cv2
    args = parse_args()
    targets = [t.strip() for t in args.target.split(",") if t.strip()]
    if not targets:
        print("no --target given")
        return

    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = setup(args)
    if ctx is None:
        return
    env = ctx["env"]

    base = BaseModel(env)

    writer, video_path = open_writer(
        cv2, out_dir / "navigation", args.fps, ctx["W"], ctx["H"])
    csv_f = open(out_dir / "nav_log.csv", "w", newline="",
                 encoding="utf-8-sig")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["step", "state", "target_cls", "robot_x", "robot_y",
                    "yaw_deg", "target_x", "target_y", "target_z",
                    "depth_m", "box_off", "box_fill", "blocked",
                    "clr_left", "clr_center", "clr_right", "avoid_dir",
                    "avoid_held", "stuck"])

    avoider = Avoider(stop=args.stop_clearance,
                      clear=max(args.clear_clearance,
                                args.stop_clearance + 0.1),
                      max_hold=args.max_avoid_steps)
    lock = BoxLock()
    arrival = Arrival(stop_dist=args.stop_dist,
                      fill_fallback=args.arrive_fill,
                      need=args.arrive_frames)
    trail = deque(maxlen=2000)
    target_idx = 0
    state = "search"
    searcher = Searcher(look_arc=np.deg2rad(args.look_arc),
                        look_steps=args.look_steps)
    search_mode = "look"
    arrived_hold = 0
    misses = 0
    # consecutive approach steps with no usable fix; bounds the reacquire spin
    lost_steps = 0
    # last good measurement, so a target that vanishes because it FILLS the
    # frame is still recognised as reached rather than treated as an obstacle
    last_depth = None
    last_fill = 0.0
    last_est = None
    # latched turn state for the hysteresis in choose_action
    turning = False
    # stall watchdog: if the box stops growing the target is unreachable
    # (blocked by furniture, or behind glass), so give up rather than
    # pushing against it for the rest of the run
    best_fill = 0.0
    stalled = 0
    give_up = []
    reached = 0
    # world positions already visited, so the robot seeks a NEW instance
    # instead of re-arriving at the object it is already parked next to
    visited = []
    # Scale the stall test to what this base can actually do. Measured
    # fwd_per_step is ~0.005 m on a twist-layout Turtlebot, so require only
    # ~a third of the theoretical gain over the window before calling it
    # stuck, and give it a long enough window to also cover turning.
    stall_limit = 250
    # Box fill grows roughly in inverse proportion to range, so require only a
    # small absolute gain per window -- at 3 m a 250-step approach (~1.2 m on
    # this base) grows the box by a few percent of frame height, not tens.
    fill_eps = 0.01
    print(f"stall watchdog: {stall_limit} steps without the box growing "
          f"{fill_eps:.0%} of frame height -> give up\n")

    # Sense-decide-act: detect against the obs already returned by the
    # previous env.step() rather than also calling get_obs(), which would
    # trigger a second render pass every step.
    obs, _ = env.get_obs()

    try:
        for step in range(args.steps):
            # cycle through the requested classes rather than running out:
            # keeps the robot exploring for the whole clip
            target_cls = targets[target_idx % len(targets)]

            robot_pos, yaw = robot_pose(env)
            trail.append(robot_pos.copy())

            boxes, depth, canvas = detect_boxes(
                ctx, obs, target_cls, args.conf)
            box = lock.update(eligible_boxes(boxes, visited))
            have_fix = lock.locked

            # Depth of the locked box: used for arrival and display only, NOT
            # for steering. Steering comes from the box position in frame.
            depth_m = box["d"] if box is not None else None
            rng = depth_m
            off = box_offset(box, ctx["W"]) if box is not None else 0.0
            fill = box_fill(box, ctx["H"]) if box is not None else 0.0
            est = np.array(box["p"]) if (box is not None
                                         and box.get("p")) else None

            # Update avoidance after the range is known: close to the goal
            # the obstacle in front of the camera IS the goal.
            # Suppress avoidance only when genuinely close to the goal. Keyed
            # to depth, not box fill -- a chair a few metres away already
            # fills half the frame, and suppressing avoidance that early
            # means driving into whatever is between here and there.
            # Suppression must survive a brief loss of the box. Keying it to
            # the CURRENT frame meant that the moment the target filled the
            # view and YOLO dropped it, depth_m went None, suppression
            # switched off, and the goal itself became an obstacle to back
            # away from. Fall back to the last good measurement for a few
            # frames.
            near_goal = (
                (depth_m is not None and depth_m <= args.stop_dist + 0.35)
                or (depth_m is None and fill >= args.arrive_fill - 0.1)
                or (state == "approach" and lost_steps <= args.close_grace
                    and last_depth is not None
                    and last_depth <= args.stop_dist + 0.6))
            blocked = avoider.update(clearance_sectors(depth), near_goal,
                                     pos=robot_pos)

            # remember the last usable measurement for the grace window
            if have_fix:
                if depth_m is not None:
                    last_depth = depth_m
                last_fill = fill
                if est is not None:
                    last_est = est.copy()

            # --- state machine: search -> approach -> arrived -----------
            if state == "arrived":
                arrived_hold += 1
                action = zero_action(env)
                # pause to show the arrival, then go hunt the next object
                if arrived_hold > args.fps:
                    target_idx += 1
                    state = "search"
                    arrived_hold = stalled = lost_steps = 0
                    best_fill = 0.0
                    lock.drop()
                    arrival.reset()
                    last_depth, last_fill, last_est = None, 0.0, None
                    # sweep from wherever it is parked, toward the open side
                    searcher.reset(avoider.sectors)

            elif state == "search":
                if have_fix:
                    state = "approach"
                    action = zero_action(env)
                    print(f"[step {step:4d}] found {target_cls} after "
                          f"{searcher.swept_deg:.0f}deg swept")
                else:
                    mode = searcher.update(yaw)
                    search_mode = mode
                    if mode == "look":
                        # hold still: YOLO needs settled frames, and a
                        # constantly-rotating camera reads as aimless on video
                        action = zero_action(env)
                    elif mode == "relocate":
                        # a full lap saw nothing; more rotation shows the same
                        # view, so move somewhere else (avoider steers)
                        action = (avoid_action(env, base, avoider,
                                               args.turn_speed, args.speed)
                                  if blocked
                                  else base.forward(env, args.speed))
                    else:
                        action = base.turn(env, args.search_turn_speed,
                                           searcher.direction)

            else:   # approach
                if not have_fix:
                    # Lost sight of it; spin to reacquire -- but BOUNDED.
                    # The stall watchdog below only advances while rng is
                    # known, so an unbounded reacquire spin is invisible to
                    # it and the robot rotates for the rest of the run
                    # (observed: 700+ steps pinned in approach).
                    lost_steps += 1
                    if lost_at_close_range(last_depth, last_fill,
                                           avoider.sectors, args.stop_dist,
                                           lost_steps <= args.close_grace):
                        # It did not vanish, it filled the frame. Count it.
                        state = "arrived"
                        arrived_hold = 0
                        reached += 1
                        mark = last_est if last_est is not None else \
                            np.array([robot_pos[0], robot_pos[1], 0.0])
                        visited.append(np.asarray(mark, dtype=float).copy())
                        d_txt = f"{last_depth:.2f}m" if last_depth else "n/a"
                        print(f"[step {step:4d}] ARRIVED #{reached} at "
                              f"{target_cls}  (box lost at close range; "
                              f"last depth={d_txt}, clearance="
                              f"{avoider.sectors[1]:.2f}m)")
                        lost_steps = stalled = 0
                        arrival.reset()
                        lock.drop()
                        action = zero_action(env)
                    elif lost_steps > args.lost_limit:
                        print(f"[step {step:4d}] LOST {target_cls} for "
                              f"{lost_steps} steps -- back to search")
                        if est is not None:
                            visited.append(est.copy())
                        target_idx += 1
                        state = "search"
                        lost_steps = stalled = 0
                        best_fill = 0.0
                        lock.drop()
                        arrival.reset()
                        last_depth, last_fill, last_est = None, 0.0, None
                        searcher.reset(avoider.sectors)
                        action = zero_action(env)
                    else:
                        # pause first, then sweep: the target usually
                        # reappears within a few frames, and spinning
                        # immediately throws the view away
                        action = (zero_action(env) if lost_steps <= 8
                                  else base.turn(env, args.search_turn_speed,
                                                 1.0))
                else:
                    lost_steps = 0
                    action, state, turning = servo_action(
                        env, base, box, depth_m, ctx["W"], ctx["H"],
                        args.stop_dist, args.arrive_fill, avoider,
                        args.turn_speed, args.speed, turning,
                        arrival=arrival, lock_age=lock.age)
                    if state == "arrived":
                        arrived_hold = 0
                        reached += 1
                        # Blacklist by world position so the next search goes
                        # after a DIFFERENT instance. Falls back to the robot's
                        # own pose when the box had no usable depth -- without
                        # some marker the robot re-locks the chair it is
                        # parked against.
                        mark = est if est is not None else \
                            np.array([robot_pos[0], robot_pos[1], 0.0])
                        visited.append(np.asarray(mark, dtype=float).copy())
                        d_txt = f"{depth_m:.2f}m" if depth_m else "n/a"
                        print(f"[step {step:4d}] ARRIVED #{reached} at "
                              f"{target_cls}  depth={d_txt}  fill={fill:.0%}"
                              f"  ({arrival.reason})")
                        arrival.reset()

                    # Watchdog: count steps without meaningful progress.
                    # Thresholds are derived from the measured forward gain
                    # rather than fixed -- this base only manages ~0.5 cm
                    # per step, so a fixed 3cm/120step rule fires while the
                    # robot is still genuinely closing in.
                    # Detouring around an obstacle legitimately increases
                    # range, so avoid steps count at a discount rather than
                    # not at all: exempting them entirely means a latched
                    # avoider can never trip the watchdog, which is how a
                    # run spends 400 steps going nowhere without giving up.
                    # Progress is now measured as the box GROWING in frame,
                    # not as range shrinking. Fill is available on every
                    # frame the box is seen, whereas depth often is not, so
                    # the watchdog no longer goes blind exactly when the
                    # robot is stuck.
                    if state == "approach":
                        if not avoider.active and fill > best_fill + fill_eps:
                            best_fill = fill
                            stalled = 0
                        elif avoider.active:
                            stalled += 0.25
                        else:
                            stalled += 1
                        if stalled > stall_limit:
                            print(f"[step {step:4d}] STALLED at "
                                  f"{target_cls} fill={fill:.0%} -- "
                                  f"unreachable, moving on")
                            give_up.append((target_cls, fill))
                            # blacklist it too, or the next search locks
                            # straight back onto the same unreachable object
                            mark = est if est is not None else \
                                np.array([robot_pos[0], robot_pos[1], 0.0])
                            visited.append(np.asarray(mark, dtype=float).copy())
                            target_idx += 1
                            state = "search"
                            stalled = lost_steps = 0
                            best_fill = 0.0
                            lock.drop()
                            arrival.reset()
                            last_depth, last_fill, last_est = None, 0.0, None
                            searcher.reset(avoider.sectors)

            hud = [f"step {step}  state={state}  seeking={target_cls}"
                   f"  found={reached}"]
            if have_fix:
                d_txt = f"{depth_m:.2f}m" if depth_m is not None else "d?"
                hud.append(f"box off={off:+.2f}  fill={fill:.0%}  {d_txt}")
            elif state == "search":
                hud.append(f"{search_mode}  swept={searcher.swept_deg:.0f}deg")
            else:
                hud.append(f"lost {lost_steps}/{args.lost_limit}")
            hud.append(avoider.label())
            draw_hud(cv2, canvas, hud,
                     color=(80, 220, 80) if state == "arrived"
                     else (255, 255, 255))
            draw_minimap(cv2, canvas, trail, est, robot_pos, yaw, visited)
            writer.write(canvas)

            csv_w.writerow([
                step, state, target_cls, f"{robot_pos[0]:.3f}",
                f"{robot_pos[1]:.3f}", f"{np.degrees(yaw):.1f}",
                f"{est[0]:.3f}" if est is not None else "",
                f"{est[1]:.3f}" if est is not None else "",
                f"{est[2]:.3f}" if est is not None else "",
                f"{depth_m:.3f}" if depth_m is not None else "",
                f"{off:+.4f}" if have_fix else "",
                f"{fill:.4f}" if have_fix else "",
                int(blocked),
                *[f"{v:.3f}" if np.isfinite(v) else ""
                  for v in avoider.sectors],
                ("L" if avoider.direction > 0 else "R") if blocked else "",
                avoider.held if blocked else "",
                int(avoider.stuck),
            ])

            obs, _, _, _, _ = env.step(action)

            if step % 20 == 0:
                f_txt = f"{fill:.0%}" if have_fix else "?"
                print(f"[step {step:4d}] state={state:9s} "
                      f"target={target_cls:12s} fill={f_txt}")
    finally:
        writer.release()
        csv_f.close()
        env.close()

    print("\n" + "=" * 56)
    print(f"objects reached: {reached}")
    for i, v in enumerate(visited, 1):
        print(f"  #{i} at ({v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f})")
    if give_up:
        for cls, f in give_up:
            print(f"  gave up on {cls} at fill={f:.0%} (no progress)")
    print(f"avoidance maneuvers: {avoider.engaged}  "
          f"({avoider.steps_active} steps active, "
          f"{avoider.forced} hit the {avoider.max_hold}-step cap)")
    if avoider.engaged and avoider.steps_active > args.steps * 0.5:
        print("  NOTE: over half the run was spent avoiding -- clearance "
              "thresholds are likely too conservative for this scene "
              "(try --stop-clearance 0.45)")
    dist = sum(float(np.linalg.norm(trail[i][:2] - trail[i - 1][:2]))
               for i in range(1, len(trail)))
    print(f"distance travelled: {dist:.2f} m")
    print("control: image-space visual servoing on the detection box")
    print(f"\nvideo: {video_path}")
    print(f"csv  : {out_dir / 'nav_log.csv'}")


if __name__ == "__main__":
    main()
