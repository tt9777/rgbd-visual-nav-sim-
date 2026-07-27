"""Showreel video: scene -> YOLO -> RGB-D 3D -> motion -> obstacle avoidance.

Two passes, on purpose:

  record   run the sim ONCE, save raw rgb/depth frames + per-frame state
  compose  build the mp4 from that recording

Splitting them means the 3-minute Isaac Sim startup is paid once while you
iterate on titles, layout and pacing in seconds. It also lets the composer
pick segments by what ACTUALLY happened (the frames where avoidance really
engaged), instead of hoping a fixed step range caught it.

Usage:
    # full run: record, then compose
    python make_demo_video.py --steps 900 --target chair --duration 45

    # re-cut the video without touching the sim
    python make_demo_video.py --compose-only --duration 50

Output:
    demo_out/showreel.mp4
    demo_out/rec/          raw frames + state.json (reusable)
"""

import argparse
import importlib.util
import json
import os
import shutil
import sys
from collections import deque
from pathlib import Path

os.environ.setdefault("OMNIGIBSON_HEADLESS", "1")

import numpy as np

HERE = Path(__file__).resolve().parent
CANVAS_W, CANVAS_H = 1280, 720


def load_nav():
    """Reuse the navigation logic instead of forking it: Avoider, BaseModel,
    BoxLock and the geometry helpers are already debugged."""
    path = HERE / "demo_yolo_nav.py"
    if not path.exists():
        sys.exit(f"missing {path}; this script builds on it")
    spec = importlib.util.spec_from_file_location("nav_impl", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


nav = load_nav()


# ---------------------------------------------------------------- text (CJK)

_FONT_CANDIDATES = [
    r"C:\Windows\Fonts\msyh.ttc",       # 微软雅黑
    r"C:\Windows\Fonts\msyhbd.ttc",
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\Deng.ttf",
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
]


class Text:
    """Chinese labels need PIL: cv2.putText cannot render CJK glyphs at all
    (it draws '????'). Falls back to romanized labels if no CJK font exists
    so the video is still usable on a bare machine."""

    def __init__(self):
        self.ok = False
        self._cache = {}
        self._path = None
        try:
            from PIL import ImageFont            # noqa: F401
            for p in _FONT_CANDIDATES:
                if Path(p).exists():
                    self._path = p
                    self.ok = True
                    break
        except ImportError:
            pass
        if not self.ok:
            print("WARNING: no CJK font found -- falling back to ASCII labels")

    def font(self, size, bold=False):
        from PIL import ImageFont
        key = (size, bold)
        if key not in self._cache:
            path = self._path
            if bold and path and "msyh.ttc" in path:
                bd = path.replace("msyh.ttc", "msyhbd.ttc")
                if Path(bd).exists():
                    path = bd
            self._cache[key] = ImageFont.truetype(path, size)
        return self._cache[key]

    def measure(self, s, size, bold=False):
        if not self.ok:
            return int(len(s) * size * 0.55), size
        f = self.font(size, bold)
        box = f.getbbox(s)
        return box[2] - box[0], box[3] - box[1]

    def draw(self, canvas, ops):
        """ops: list of (x, y, string, size, color_bgr, bold, shadow).
        Batched through one BGR->PIL->BGR round trip; converting per string
        would dominate the render time."""
        ops = [o for o in ops if o[2]]
        if not ops:
            return canvas
        if not self.ok:
            import cv2
            for x, y, s, size, color, bold, shadow in ops:
                ascii_s = s.encode("ascii", "replace").decode()
                if shadow:
                    cv2.putText(canvas, ascii_s, (x, y + size),
                                cv2.FONT_HERSHEY_SIMPLEX, size / 30.0,
                                (0, 0, 0), 3, cv2.LINE_AA)
                cv2.putText(canvas, ascii_s, (x, y + size),
                            cv2.FONT_HERSHEY_SIMPLEX, size / 30.0,
                            color, 1, cv2.LINE_AA)
            return canvas

        from PIL import Image, ImageDraw
        img = Image.fromarray(canvas[:, :, ::-1])
        d = ImageDraw.Draw(img)
        for x, y, s, size, color, bold, shadow in ops:
            f = self.font(size, bold)
            rgb = (color[2], color[1], color[0])
            if shadow:
                for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                    d.text((x + dx, y + dy), s, font=f, fill=(0, 0, 0))
            d.text((x, y), s, font=f, fill=rgb)
        return np.asarray(img)[:, :, ::-1].copy()


TXT = Text()

L = {
    "ch1_t": "室内场景与移动机器人",
    "ch1_s": "OmniGibson 交互式场景 · Turtlebot 差速底盘",
    "ch2_t": "依次寻找并靠近椅子",
    "ch2_s": "机器人视角 · YOLO 检测 · 逐个到达",
    "scene": "场景",
    "robot": "机器人",
    "sensor": "传感器",
    "rgbd": "RGB-D 相机 640×480",
    "range": "距目标",
    "searching": "搜索中",
    "approaching": "接近中",
    "avoiding": "绕行中",
    "arrived": "已到达",
    "reached": "已到达目标",
    "minimap": "俯视图",
}

ASCII_L = {
    "ch1_t": "Indoor Scene & Mobile Robot",
    "ch1_s": "OmniGibson interactive scene / Turtlebot",
    "ch2_t": "Seeking Chairs One by One",
    "ch2_s": "Robot view / YOLO detection / reaching each in turn",
    "scene": "scene", "robot": "robot", "sensor": "sensor",
    "rgbd": "RGB-D camera 640x480", "range": "range",
    "searching": "SEARCHING", "approaching": "APPROACHING",
    "avoiding": "DETOURING", "arrived": "ARRIVED",
    "reached": "reached", "minimap": "top-down",
}

if not TXT.ok:
    L = ASCII_L


# ------------------------------------------------------------------ palette

C_BG = (22, 22, 26)
C_PANEL = (34, 34, 40)
C_EDGE = (80, 80, 92)
C_TEXT = (238, 238, 242)
C_DIM = (150, 150, 160)
C_ACCENT = (70, 190, 255)      # amber, BGR
C_OK = (90, 220, 120)
C_WARN = (60, 190, 255)
C_BAD = (80, 90, 245)
C_TRAIL = (120, 210, 130)


# ------------------------------------------------------------ camera helper

def matrix_to_quat(R):
    """3x3 rotation -> (x,y,z,w)."""
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    return np.array([x, y, z, w])


def look_at_quat(eye, target, up=(0, 0, 1)):
    """USD cameras look down -Z with +Y up, so build the basis accordingly."""
    eye = np.asarray(eye, float)
    f = np.asarray(target, float) - eye
    n = np.linalg.norm(f)
    if n < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    f /= n
    z = -f
    up = np.asarray(up, float)
    x = np.cross(up, z)
    if np.linalg.norm(x) < 1e-6:          # looking straight down
        x = np.cross(np.array([0.0, 1.0, 0.0]), z)
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return matrix_to_quat(np.column_stack([x, y, z]))


def grab_viewer_camera(og, pos, target, tries=3):
    """Third-person frame from the sim viewer camera.

    Chapter 1 has to SHOW the robot, which the robot's own eye camera
    obviously cannot. Returns None if this build exposes no usable viewer
    camera, and the caller falls back to the onboard view.
    """
    cam = getattr(og.sim, "viewer_camera", None)
    if cam is None:
        return None
    try:
        if "rgb" not in (getattr(cam, "modalities", None) or ()):
            cam.add_modality("rgb")
        cam.set_position_orientation(
            position=np.asarray(pos, dtype=np.float32),
            orientation=look_at_quat(pos, target).astype(np.float32))
        for _ in range(tries):
            og.sim.render()
        obs = cam.get_obs()
        if isinstance(obs, tuple):
            obs = obs[0]
        rgb = obs.get("rgb") if isinstance(obs, dict) else None
        if rgb is None:
            return None
        return nav.to_numpy(rgb)[:, :, :3].copy()
    except Exception as e:                          # noqa: BLE001
        print(f"  viewer camera unavailable ({type(e).__name__}: {e})")
        return None


# --------------------------------------------------------------- record pass

def save_frame(rec_dir, idx, rgb):
    """RGB only. Depth is still used live for avoidance and the arrival test,
    but it is no longer written to disk -- the video does not display it, and
    the depth PNGs were the bulk of the recording size."""
    import cv2
    cv2.imwrite(str(rec_dir / f"rgb_{idx:05d}.jpg"),
                rgb[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92])


def record(args, out_dir):
    import cv2                                    # noqa: F401
    rec = out_dir / "rec"
    if rec.exists():
        shutil.rmtree(rec)
    rec.mkdir(parents=True)

    ctx = nav.setup(args)
    if ctx is None:
        sys.exit("setup failed; see the obs tree above")
    env = ctx["env"]
    meta = {"orbit": [], "frames": [], "W": ctx["W"], "H": ctx["H"],
            "K": list(ctx["K"]), "targets": args.target}

    # ---- chapter 1 source: orbit the robot with the viewer camera --------
    import omnigibson as og
    robot_pos, _ = nav.robot_pose(env)
    n_orbit = args.orbit_frames
    print(f"\ncapturing {n_orbit} third-person orbit frames...")
    got = 0
    for i in range(n_orbit):
        # EXACTLY one revolution over the whole chapter, eased in and out.
        # Sampling a fixed frame count from a loop that keeps spinning makes
        # the camera whip around repeatedly; the point of this chapter is to
        # let the viewer see the room once, calmly.
        t = i / max(1, n_orbit - 1)
        # ease-in-out: d/dt = 1 - cos(2*pi*t), zero at both ends and fastest
        # in the middle. (With 4*pi it also hits zero at t=0.5, which stalls
        # the camera halfway through the lap.)
        eased = t - np.sin(2 * np.pi * t) / (2 * np.pi)
        ang = 2 * np.pi * eased * args.orbit_turns
        radius, height = 3.1, 1.9
        eye = robot_pos + np.array([radius * np.cos(ang),
                                    radius * np.sin(ang), height])
        img = grab_viewer_camera(og, eye, robot_pos + np.array([0, 0, 0.25]))
        if img is None:
            print("  no viewer camera; chapter 1 will use the onboard view")
            break
        cv2.imwrite(str(rec / f"orb_{i:05d}.jpg"), img[:, :, ::-1],
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        meta["orbit"].append({"i": i, "h": img.shape[0], "w": img.shape[1]})
        got += 1
    print(f"  orbit frames captured: {got}")

    # ---- nav run ---------------------------------------------------------
    base = nav.BaseModel(env)
    avoider = nav.Avoider(stop=args.stop_clearance,
                          clear=max(args.clear_clearance,
                                    args.stop_clearance + 0.1),
                          max_hold=args.max_avoid_steps)
    lock = nav.BoxLock()
    arrival = nav.Arrival(stop_dist=args.stop_dist,
                          fill_fallback=args.arrive_fill,
                          need=args.arrive_frames)
    targets = [t.strip() for t in args.target.split(",") if t.strip()]
    trail, visited, give_up = [], [], []
    target_idx = 0
    state = "search"
    arrived_hold = misses = reached = 0
    searcher = nav.Searcher(look_arc=np.deg2rad(args.look_arc),
                            look_steps=args.look_steps)
    search_mode = "look"
    lost_steps = 0
    turning = False
    best_fill, stalled = 0.0, 0
    last_depth, last_fill, last_est = None, 0.0, None
    stall_limit = 250
    fill_eps = 0.01

    obs, _ = env.get_obs()
    print(f"\nrecording {args.steps} nav steps...")
    try:
        for step in range(args.steps):
            target_cls = targets[target_idx % len(targets)]
            robot_pos, yaw = nav.robot_pose(env)
            trail.append([float(robot_pos[0]), float(robot_pos[1])])

            rgb = nav.to_numpy(
                nav.get_nested(obs, ctx["paths"]["rgb"]))[:, :, :3]
            depth = nav.to_numpy(nav.get_nested(obs, ctx["paths"]["depth"]))
            if depth.ndim == 3:
                depth = depth[:, :, 0]

            # Same detection + box-lock path as demo_yolo_nav, so the video
            # shows exactly the behaviour that script produces.
            boxes, depth, _ = nav.detect_boxes(ctx, obs, target_cls, args.conf)
            for b in boxes:                    # composer draws from "uv"
                b["uv"] = [b["u"], b["v"]]
            box = lock.update(nav.eligible_boxes(boxes, visited))
            have_fix = lock.locked

            depth_m = box["d"] if box is not None else None
            rng = depth_m
            off = nav.box_offset(box, ctx["W"]) if box is not None else 0.0
            fill = nav.box_fill(box, ctx["H"]) if box is not None else 0.0
            est = np.array(box["p"]) if (box is not None
                                         and box.get("p")) else None
            raw_p = est

            # depth-keyed, not fill-keyed (see demo_yolo_nav): a chair metres
            # away already fills half the frame
            # suppression survives a brief loss of the box (see demo_yolo_nav):
            # otherwise the goal becomes an obstacle the instant it fills the
            # view and YOLO drops it
            near_goal = (
                (depth_m is not None and depth_m <= args.stop_dist + 0.35)
                or (depth_m is None and fill >= args.arrive_fill - 0.1)
                or (state == "approach" and lost_steps <= args.close_grace
                    and last_depth is not None
                    and last_depth <= args.stop_dist + 0.6))
            sectors = nav.clearance_sectors(depth)
            blocked = avoider.update(sectors, near_goal, pos=robot_pos)

            if have_fix:
                if depth_m is not None:
                    last_depth = depth_m
                last_fill = fill
                if est is not None:
                    last_est = est.copy()

            just_arrived = False
            if state == "arrived":
                arrived_hold += 1
                action = nav.zero_action(env)
                if arrived_hold > 30:
                    target_idx += 1
                    state = "search"
                    arrived_hold = stalled = lost_steps = 0
                    best_fill = 0.0
                    lock.drop()
                    arrival.reset()
                    last_depth, last_fill, last_est = None, 0.0, None
                    searcher.reset(avoider.sectors)
            elif state == "search":
                if have_fix:
                    state = "approach"
                    search_mode = "look"
                    action = nav.zero_action(env)
                else:
                    search_mode = searcher.update(yaw)
                    if search_mode == "look":
                        action = nav.zero_action(env)
                    elif search_mode == "relocate":
                        action = (nav.avoid_action(env, base, avoider,
                                                   args.turn_speed,
                                                   args.speed)
                                  if blocked
                                  else base.forward(env, args.speed))
                    else:
                        action = base.turn(env, args.search_turn_speed,
                                           searcher.direction)
            else:
                if not have_fix:
                    # bounded reacquire spin (see demo_yolo_nav): unbounded,
                    # this pins the run in approach for hundreds of steps
                    lost_steps += 1
                    if nav.lost_at_close_range(
                            last_depth, last_fill, avoider.sectors,
                            args.stop_dist, lost_steps <= args.close_grace):
                        # lost because it FILLS the frame -> that is arrival
                        state = "arrived"
                        arrived_hold = 0
                        reached += 1
                        just_arrived = True
                        mark = last_est if last_est is not None else \
                            np.array([robot_pos[0], robot_pos[1], 0.0])
                        visited.append(np.asarray(mark, dtype=float).copy())
                        d_txt = f"{last_depth:.2f}m" if last_depth else "n/a"
                        print(f"  [step {step:4d}] ARRIVED #{reached} "
                              f"{target_cls} (box lost close in; last "
                              f"depth={d_txt})")
                        lost_steps = stalled = 0
                        arrival.reset()
                        lock.drop()
                        action = nav.zero_action(env)
                    elif lost_steps > args.lost_limit:
                        print(f"  [step {step:4d}] LOST {target_cls} -- "
                              f"back to search")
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
                        action = nav.zero_action(env)
                    else:
                        action = (nav.zero_action(env) if lost_steps <= 8
                                  else base.turn(env, args.search_turn_speed,
                                                 1.0))
                else:
                    lost_steps = 0
                    action, state, turning = nav.servo_action(
                        env, base, box, depth_m, ctx["W"], ctx["H"],
                        args.stop_dist, args.arrive_fill, avoider,
                        args.turn_speed, args.speed, turning,
                        arrival=arrival, lock_age=lock.age)
                    if state == "arrived":
                        arrived_hold = 0
                        reached += 1
                        just_arrived = True
                        mark = est if est is not None else \
                            np.array([robot_pos[0], robot_pos[1], 0.0])
                        visited.append(np.asarray(mark, dtype=float).copy())
                        d_txt = f"{depth_m:.2f}m" if depth_m else "n/a"
                        print(f"  [step {step:4d}] ARRIVED #{reached} "
                              f"{target_cls} depth={d_txt} fill={fill:.0%} "
                              f"({arrival.reason})")
                        arrival.reset()
                    if state == "approach":
                        if not avoider.active and fill > best_fill + fill_eps:
                            best_fill = fill
                            stalled = 0
                        elif avoider.active:
                            stalled += 0.25
                        else:
                            stalled += 1
                        if stalled > stall_limit:
                            print(f"  [step {step:4d}] STALLED, moving on")
                            give_up.append([target_cls, fill])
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

            save_frame(rec, step, rgb)
            meta["frames"].append({
                "step": step, "state": state, "target_cls": target_cls,
                "robot": [float(robot_pos[0]), float(robot_pos[1])],
                "yaw": float(yaw), "boxes": boxes,
                "est": [float(v) for v in est] if est is not None else None,
                "raw": [float(v) for v in raw_p] if raw_p is not None else None,
                # rng is the locked box's depth (display only). bearing is
                # derived from the box offset so the HUD still shows an angle,
                # but control uses box_off/box_fill directly.
                "rng": rng,
                "bearing": (float(np.arctan2(off * 2.0 * ctx["K"][0]
                                             / ctx["W"], 1.0))
                            if have_fix else None),
                "box_off": float(off) if have_fix else None,
                "box_fill": float(fill) if have_fix else None,
                "locked": bool(have_fix),
                "sectors": [None if not np.isfinite(s) else float(s)
                            for s in sectors],
                "blocked": bool(blocked), "avoid_dir": float(avoider.direction),
                "avoid_held": int(avoider.held),
                "too_close": bool(avoider.too_close),
                "stuck": bool(avoider.stuck),
                "reached": reached, "just_arrived": just_arrived,
                "trail_len": len(trail),
            })

            obs, _, _, _, _ = env.step(action)
            if step % 50 == 0:
                print(f"  [step {step:4d}] state={state:9s} "
                      f"reached={reached} avoid={int(blocked)}")
    finally:
        meta["trail"] = trail
        meta["visited"] = [[float(v) for v in x] for x in visited]
        meta["summary"] = {
            "reached": reached, "engaged": avoider.engaged,
            "steps_active": avoider.steps_active, "forced": avoider.forced,
            "give_up": give_up,
        }
        (rec / "state.json").write_text(
            json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        env.close()
    print(f"\nrecording written to {rec}")
    return rec


# -------------------------------------------------------------- compose pass

def panel(cv2, canvas, x, y, w, h, title=None, accent=C_EDGE):
    cv2.rectangle(canvas, (x, y), (x + w, y + h), C_PANEL, -1)
    cv2.rectangle(canvas, (x, y), (x + w, y + h), accent, 1)
    ops = []
    if title:
        ops.append((x + 8, y + 5, title, 15, C_DIM, False, False))
    return ops


def fit(cv2, img, w, h):
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = max(1, int(iw * s)), max(1, int(ih * s))
    out = np.full((h, w, 3), C_PANEL, np.uint8)
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    out[oy:oy + nh, ox:ox + nw] = r
    return out, s, ox, oy


def draw_boxes(cv2, img, boxes, scale, ox, oy, only_target=False):
    ops = []
    for b in boxes:
        if only_target and not b["is_target"]:
            continue
        x1, y1, x2, y2 = [v * scale for v in b["xyxy"]]
        x1, y1 = int(x1 + ox), int(y1 + oy)
        x2, y2 = int(x2 + ox), int(y2 + oy)
        col = C_ACCENT if b["is_target"] else (150, 150, 158)
        th = 2 if b["is_target"] else 1
        cv2.rectangle(img, (x1, y1), (x2, y2), col, th)
        label = f"{b['cls']} {b['conf']:.2f}"
        tw, _ = TXT.measure(label, 14)
        cv2.rectangle(img, (x1, max(0, y1 - 19)),
                      (x1 + tw + 8, max(0, y1 - 19) + 18), col, -1)
        ops.append((x1 + 4, max(0, y1 - 19) + 1, label, 14,
                    (20, 20, 24), False, False))
    return ops


def minimap(cv2, canvas, x, y, size, trail, est, robot, yaw, visited):
    cv2.rectangle(canvas, (x, y), (x + size, y + size), (28, 28, 32), -1)
    cv2.rectangle(canvas, (x, y), (x + size, y + size), C_EDGE, 1)
    pts = [np.asarray(p[:2], float) for p in trail]
    if est is not None:
        pts.append(np.asarray(est[:2], float))
    pts.extend(np.asarray(v[:2], float) for v in visited)
    pts.append(np.asarray(robot[:2], float))
    if not pts:
        return []
    arr = np.array(pts)
    lo, hi = arr.min(axis=0), arr.max(axis=0)
    center = (lo + hi) / 2
    span = max(float((hi - lo).max()), 4.0) * 1.35
    scale = (size - 22) / span

    def to_px(p):
        d = (np.asarray(p[:2], float) - center) * scale
        return int(x + size / 2 + d[0]), int(y + size / 2 - d[1])

    for gx in range(1, 4):
        gv = x + size * gx // 4
        cv2.line(canvas, (gv, y + 1), (gv, y + size - 1), (40, 40, 46), 1)
        gh = y + size * gx // 4
        cv2.line(canvas, (x + 1, gh), (x + size - 1, gh), (40, 40, 46), 1)
    if len(trail) > 1:
        cv2.polylines(canvas, [np.array([to_px(p) for p in trail], np.int32)],
                      False, C_TRAIL, 2)
    for v in visited:
        px = to_px(v)
        cv2.circle(canvas, px, 6, C_OK, 2)
        cv2.line(canvas, (px[0] - 3, px[1]), (px[0] + 3, px[1]), C_OK, 1)
    if est is not None:
        cv2.drawMarker(canvas, to_px(est), C_WARN,
                       cv2.MARKER_TILTED_CROSS, 15, 2)
    rx, ry = to_px(robot)
    cv2.circle(canvas, (rx, ry), 5, (255, 175, 70), -1)
    cv2.line(canvas, (rx, ry),
             (int(rx + 16 * np.cos(yaw)), int(ry - 16 * np.sin(yaw))),
             (255, 175, 70), 2)
    return [(x + 6, y + size - 20, f"{span:.1f} m", 13, C_DIM, False, False)]


def state_chip(cv2, canvas, x, y, meta):
    """Search / approach / detour / arrived. Avoidance is still shown -- it
    is part of the behaviour, it just no longer gets its own chapter or the
    clearance-bar readout."""
    st, col = L["searching"], C_DIM
    if meta["state"] == "arrived":
        st, col = L["arrived"], C_OK
    elif meta["blocked"]:
        st, col = L["avoiding"], C_WARN
    elif meta["state"] == "approach":
        st, col = L["approaching"], C_ACCENT
    tw, th = TXT.measure(st, 17, True)
    cv2.rectangle(canvas, (x, y), (x + tw + 20, y + th + 14), (44, 44, 52), -1)
    cv2.rectangle(canvas, (x, y), (x + tw + 20, y + th + 14), col, 2)
    return [(x + 10, y + 5, st, 17, col, True, False)], x + tw + 20


def lower_third(cv2, canvas, title, sub, alpha=0.82):
    h = 74
    y = CANVAS_H - h - 16
    strip = canvas[y:y + h, 0:CANVAS_W].copy()
    overlay = np.full_like(strip, (18, 18, 22))
    canvas[y:y + h, 0:CANVAS_W] = cv2.addWeighted(
        overlay, alpha, strip, 1 - alpha, 0)
    cv2.rectangle(canvas, (0, y), (5, y + h), C_ACCENT, -1)
    return [(20, y + 10, title, 24, C_TEXT, True, False),
            (20, y + 44, sub, 16, C_DIM, False, False)]


def progress_bar(cv2, canvas, frac, chapters, cur):
    y = CANVAS_H - 8
    cv2.rectangle(canvas, (0, y), (CANVAS_W, CANVAS_H), (30, 30, 36), -1)
    cv2.rectangle(canvas, (0, y), (int(CANVAS_W * frac), CANVAS_H),
                  C_ACCENT, -1)
    ops = []
    n = len(chapters)
    for i in range(1, n):
        gx = int(CANVAS_W * i / n)
        cv2.line(canvas, (gx, y), (gx, CANVAS_H), (18, 18, 22), 2)
    return ops


def title_card(cv2, idx, total, title, sub):
    canvas = np.full((CANVAS_H, CANVAS_W, 3), C_BG, np.uint8)
    cv2.rectangle(canvas, (0, CANVAS_H // 2 - 90),
                  (CANVAS_W, CANVAS_H // 2 + 90), (28, 28, 34), -1)
    cv2.rectangle(canvas, (140, CANVAS_H // 2 - 90),
                  (146, CANVAS_H // 2 + 90), C_ACCENT, -1)
    num = f"{idx:02d} / {total:02d}"
    ops = [(180, CANVAS_H // 2 - 68, num, 18, C_ACCENT, False, False),
           (180, CANVAS_H // 2 - 34, title, 40, C_TEXT, True, False),
           (180, CANVAS_H // 2 + 26, sub, 19, C_DIM, False, False)]
    return TXT.draw(canvas, ops)


def compose_frame(cv2, kind, rgb, dep, m, meta_all, frac, chapters, ch_i):
    """One output frame. `kind` selects the layout emphasis per chapter."""
    canvas = np.full((CANVAS_H, CANVAS_W, 3), C_BG, np.uint8)
    ops = []
    trail_pts = meta_all["trail"][:max(1, m["trail_len"])]
    visited = meta_all["visited"][:m["reached"]] if m["reached"] else []

    if kind == "scene":
        img, s, ox, oy = fit(cv2, rgb, CANVAS_W - 40, CANVAS_H - 150)
        canvas[24:24 + img.shape[0], 20:20 + img.shape[1]] = img
        ops += [(30, 34, L["scene"] + " · Rs_int", 16, C_TEXT, False, True),
                (30, 58, L["robot"] + " · Turtlebot", 16, C_TEXT, False, True),
                (30, 82, L["sensor"] + " · " + L["rgbd"], 16, C_DIM,
                 False, True)]

    else:   # "seek": find a chair, drive to it, repeat
        big_w = CANVAS_W - 320
        img, s, ox, oy = fit(cv2, rgb, big_w, CANVAS_H - 150)
        ops += draw_boxes(cv2, img, m["boxes"], s, ox, oy)
        canvas[24:24 + img.shape[0], 20:20 + img.shape[1]] = img

        px = CANVAS_W - 288
        chip_ops, _ = state_chip(cv2, canvas, px, 24, m)
        ops += chip_ops
        yy = 88
        n_t = sum(1 for b in m["boxes"] if b["is_target"])
        ops.append((px, yy, f"{m['target_cls']}: {n_t}", 18, C_ACCENT,
                    False, False))
        yy += 28
        if m["rng"] is not None:
            ops.append((px, yy, f"{L['range']}  {m['rng']:.2f} m", 18,
                        C_TEXT, False, False))
            yy += 28
        ops.append((px, yy, f"{L['reached']}  {m['reached']}", 18,
                    C_OK if m["reached"] else C_DIM, False, False))

        # Trail only: it is the one overlay that shows the robot is visiting
        # different chairs rather than circling one. The clearance bars, the
        # box-offset/fill readouts and the depth panel are gone -- they
        # explained mechanism, and this cut is meant to show behaviour.
        mm = 260
        mm_top = yy + 60
        ops.append((px, mm_top - 20, L["minimap"], 15, C_DIM, False, False))
        ops += minimap(cv2, canvas, px, mm_top, mm, trail_pts, m["est"],
                       m["robot"], m["yaw"], visited)

        if m["just_arrived"]:
            cv2.rectangle(canvas, (20, 24),
                          (20 + img.shape[1], 24 + img.shape[0]), C_OK, 4)

    title, sub = chapters[ch_i]["title"], chapters[ch_i]["sub"]
    ops += lower_third(cv2, canvas, title, sub)
    ops += progress_bar(cv2, canvas, frac, chapters, ch_i)
    return TXT.draw(canvas, ops)


def pick(idxs, n, keep=None):
    """Choose n indices from idxs.

    `keep` marks the indices that carry the point of the chapter (e.g. the
    frames where avoidance is actually engaged). When the candidate span is
    longer than the chapter, an even stride would spend most of the runtime
    on the padding around those frames, so bias the sampling: take a
    contiguous window that contains all of `keep` and grow it outward only
    as far as the budget allows. This keeps playback continuous -- sampling
    only the interesting frames would jump-cut.
    """
    if not idxs:
        return []
    if keep:
        ks = sorted(set(keep) & set(idxs))
        if ks:
            lo, hi = idxs.index(ks[0]), idxs.index(ks[-1])
            # Trim to a window around the core. This runs whether the span is
            # longer OR shorter than the budget: if it is shorter, padding by
            # repeating the tail would hold on a post-arrival frame where
            # nothing is being avoided. Slowing down over the real footage is
            # the right answer instead (see the ratio below).
            spare = max(0, n - (hi - lo + 1))
            lo = max(0, lo - spare // 2)
            hi = min(len(idxs) - 1, hi + spare - spare // 2)
            idxs = idxs[lo:hi + 1]
    # Even resampling handles both directions: it subsamples when there is
    # more footage than budget, and spreads repeats evenly (slow motion) when
    # there is less -- never freezing on a single trailing frame.
    sel = np.linspace(0, len(idxs) - 1, n).round().astype(int)
    return [idxs[i] for i in sel]


def seek_window(F, arrivals, fps, budget):
    """Pick one contiguous stretch of the run containing as many arrivals as
    possible, so the chapter shows several complete find-and-reach cycles.

    Returns indices into F. Playing a contiguous window (rather than sampling
    across the whole run) keeps the motion continuous; centring it on the
    arrivals guarantees the payoff is inside the clip rather than cut off.
    """
    if not F:
        return []
    if not arrivals:
        # nothing was reached: show the middle of the run rather than the
        # very start, which is mostly the initial sweep
        start = min(len(F) - 1, int(fps * 2))
        return list(range(start, min(len(F), start + budget)))

    # slide over arrivals, keeping the window that covers the most of them
    best, best_n = (arrivals[0], arrivals[0]), 0
    for i, a in enumerate(arrivals):
        j = i
        while j + 1 < len(arrivals) and arrivals[j + 1] - a <= budget:
            j += 1
        if j - i + 1 > best_n:
            best_n, best = j - i + 1, (a, arrivals[j])
    lo, hi = best
    lo = max(0, lo - int(fps * 2.0))          # lead-in: show the search
    hi = min(len(F) - 1, hi + int(fps * 1.0))  # hold on the last arrival
    span = hi - lo + 1
    if span < budget:                          # grow toward the run's end
        hi = min(len(F) - 1, lo + budget - 1)
        lo = max(0, hi - budget + 1)
    return list(range(lo, hi + 1))


def plan_chapters(meta, fps, duration):
    """Choose which recorded frames each chapter shows, from what actually
    happened in the run rather than fixed step numbers."""
    F = meta["frames"]
    n_orbit = len(meta["orbit"])
    arr = [i for i, m in enumerate(F) if m["just_arrived"]]

    # Two chapters: see the room, then watch it seek and reach chairs in turn.
    #
    # The seek chapter is ONE CONTINUOUS RUN of frames, not a sampled set.
    # Detect/approach/avoid used to be separate chapters cut from different
    # parts of the run, which is why the result felt disjointed -- the same
    # drive appeared three times from three angles. Playing a single stretch
    # that contains the arrivals reads as one coherent task.
    weights = [0.22, 0.78]
    total = int(round(duration * fps))
    card = int(round(fps * 0.9))
    body = total - 2 * card
    lens = [max(fps, int(round(body * w))) for w in weights]

    seek = seek_window(F, arr, fps, lens[1])
    chapters = [
        {"title": L["ch1_t"], "sub": L["ch1_s"], "kind": "scene",
         "src": ("orbit", list(range(n_orbit))), "n": lens[0]},
        {"title": L["ch2_t"], "sub": L["ch2_s"], "kind": "seek",
         "src": ("nav", seek), "n": lens[1], "keep": arr},
    ]
    # fall back to any nav frame rather than emitting an empty chapter
    for ch in chapters:
        where, idxs = ch["src"]
        if not idxs:
            print(f"  NOTE: no frames matched '{ch['kind']}'; "
                  f"falling back to the whole run")
            ch["src"] = ("nav", list(range(len(F))))
    return chapters, card


def compose(out_dir, fps, duration):
    import cv2
    rec = out_dir / "rec"
    sf = rec / "state.json"
    if not sf.exists():
        sys.exit(f"no recording at {rec}; run without --compose-only first")
    meta = json.loads(sf.read_text(encoding="utf-8"))
    meta.setdefault("stop_clearance", 0.55)
    F = meta["frames"]
    if not F:
        sys.exit("recording has no frames")

    chapters, card = plan_chapters(meta, fps, duration)
    path = out_dir / "showreel.mp4"
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps,
                        (CANVAS_W, CANVAS_H))
    if not w.isOpened():
        path = out_dir / "showreel.avi"
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps,
                            (CANVAS_W, CANVAS_H))
        if not w.isOpened():
            sys.exit("no usable video encoder (tried mp4v and MJPG)")

    planned = sum(ch["n"] for ch in chapters) + card * len(chapters)
    written = 0
    for ci, ch in enumerate(chapters):
        tc = title_card(cv2, ci + 1, len(chapters), ch["title"], ch["sub"])
        for _ in range(card):
            w.write(tc)
            written += 1
        where, idxs = ch["src"]
        sel = pick(idxs, ch["n"], ch.get("keep"))
        print(f"  ch{ci+1} {ch['kind']:<8s} {len(sel):4d} frames "
              f"({len(sel)/fps:4.1f}s) from {len(idxs)} candidates")
        for k in sel:
            if where == "orbit":
                img = cv2.imread(str(rec / f"orb_{k:05d}.jpg"))
                if img is None:
                    continue
                m = dict(F[0])
                m["boxes"] = []
                rgb = img[:, :, ::-1]
            else:
                m = F[k]
                img = cv2.imread(str(rec / f"rgb_{m['step']:05d}.jpg"))
                if img is None:
                    continue
                rgb = img[:, :, ::-1]
            # No depth image is loaded any more: the cut shows RGB only, and
            # the depth PNGs were most of the recording's size on disk.
            frame = compose_frame(cv2, ch["kind"], np.ascontiguousarray(rgb),
                                  None, m, meta, written / max(1, planned),
                                  chapters, ci)
            w.write(frame)
            written += 1
    w.release()
    print(f"\nvideo: {path}   {written} frames @ {fps}fps = "
          f"{written/fps:.1f}s")
    s = meta.get("summary", {})
    if s:
        print(f"run: reached={s.get('reached')} "
              f"avoid_engaged={s.get('engaged')} "
              f"avoid_steps={s.get('steps_active')}")
    return path


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="Turtlebot")
    ap.add_argument("--scene", default="Rs_int")
    ap.add_argument("--steps", type=int, default=900,
                    help="sim steps to record; more gives the composer more "
                         "material to cut from")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--target", default="chair")
    ap.add_argument("--stop-dist", type=float, default=0.9)
    ap.add_argument("--arrive-fill", type=float, default=0.85,
                    help="FALLBACK arrival threshold used ONLY when the box "
                         "has no depth; whenever depth exists it decides")
    ap.add_argument("--arrive-frames", type=int, default=4,
                    help="consecutive confirming frames before arrival")
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--speed", type=float, default=0.9)
    ap.add_argument("--turn-speed", type=float, default=0.22,
                    help="lower = less visible shaking while approaching")
    ap.add_argument("--search-turn-speed", type=float, default=0.16,
                    help="slower spin while searching, so YOLO gets more "
                         "frames per degree swept")
    ap.add_argument("--lost-limit", type=int, default=150,
                    help="give up on a target after this many approach steps "
                         "without a fix, instead of spinning forever")
    ap.add_argument("--close-grace", type=int, default=25,
                    help="steps after the box disappears during which it is "
                         "still treated as the goal (covers a target lost "
                         "because it fills the view)")
    ap.add_argument("--look-arc", type=float, default=70.0,
                    help="degrees swept between pauses while searching")
    ap.add_argument("--look-steps", type=int, default=10,
                    help="steps held still at each search pause")
    ap.add_argument("--stop-clearance", type=float, default=0.55)
    ap.add_argument("--clear-clearance", type=float, default=0.85)
    ap.add_argument("--max-avoid-steps", type=int, default=90)
    ap.add_argument("--orbit-frames", type=int, default=170,
                    help="third-person frames circling the robot (chapter 1). "
                         "Should be >= the chapter length in frames so the "
                         "orbit plays 1:1 instead of being subsampled")
    ap.add_argument("--orbit-turns", type=float, default=1.0,
                    help="revolutions around the robot in chapter 1; 1.0 is "
                         "one calm lap")
    ap.add_argument("--duration", type=float, default=45.0,
                    help="target video length in seconds (30-60)")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--save-dir", default="demo_out")
    ap.add_argument("--compose-only", action="store_true",
                    help="rebuild the video from an existing recording")
    return ap.parse_args()


def main():
    args = parse_args()
    if not 10 <= args.duration <= 180:
        sys.exit("--duration should be between 10 and 180 seconds")
    out_dir = Path(args.save_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.compose_only:
        record(args, out_dir)
        sf = out_dir / "rec" / "state.json"
        meta = json.loads(sf.read_text(encoding="utf-8"))
        meta["stop_clearance"] = args.stop_clearance
        sf.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    compose(out_dir, args.fps, args.duration)


if __name__ == "__main__":
    main()
