#!/usr/bin/env python3
"""Real-time live demo of the trained JEPA + Tangent-Alignment policy on macOS/Linux.

Loads a checkpoint from ./runs (default: runs/platonic_intact.pt), runs the
policy in closed loop inside LIBERO / MuJoCo, and renders the live scene
(agentview + wrist camera) in an OpenCV window with wall-clock pacing.

If runs/side_head.pt (or --side-head) exists, the frozen-backbone Object
Position & Motion side-head is also run on every frame and its predicted
object positions / velocity vectors (cm, cm/s) are overlaid on the agentview.

Window keys:
    Q / ESC   quit
    R         restart current episode
    N         next task in the suite
    SPACE / P pause / resume
    T         toggle between --prompt and --alt-prompt (counterfactual demo)
    O         toggle Object Position & Motion side-head overlay
    - / =     slower / faster (target simulator FPS)

Example (macOS, jepa env):
    /Users/dan/miniconda3/envs/jepa/bin/python live_jepa.py \
        --suite libero_goal --task 0 --mode platonic_intact

Counterfactual reversal example:
    /Users/dan/miniconda3/envs/jepa/bin/python live_jepa.py \
        --suite libero_goal --task 2 \
        --prompt "push the plate to the front of the stove" \
        --alt-prompt "pull the plate back from the stove"
"""

from __future__ import annotations

import argparse
import glob
import importlib
import importlib.util
import os
import re
import sys
import time
from collections import deque
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent


def configure_environment() -> None:
    """Set LIBERO / MuJoCo env vars before mujoco, robosuite or libero load."""
    if "MUJOCO_GL" not in os.environ:
        # EGL does not exist on macOS; GLFW works for offscreen rendering.
        os.environ["MUJOCO_GL"] = "glfw" if sys.platform == "darwin" else "egl"

    if "LIBERO_HOME" not in os.environ:
        for candidate in (
            PROJECT_ROOT / "LIBERO-master",
            PROJECT_ROOT.parent / "LIBERO-master",
            Path.home() / "robot" / "LIBERO-master",
        ):
            if (candidate / "libero").is_dir():
                os.environ["LIBERO_HOME"] = str(candidate)
                break

    if "LIBERO_CONFIG_PATH" not in os.environ and "LIBERO_HOME" in os.environ:
        config_dir = Path(os.environ["LIBERO_HOME"]) / "libero"
        if (config_dir / "config.yaml").is_file():
            os.environ["LIBERO_CONFIG_PATH"] = str(config_dir)
        else:
            # Avoid LIBERO's interactive prompt when no config exists yet.
            local_cfg = PROJECT_ROOT / ".libero_cfg"
            local_cfg.mkdir(parents=True, exist_ok=True)
            cfg_file = local_cfg / "config.yaml"
            if not cfg_file.is_file():
                root = Path(os.environ["LIBERO_HOME"]) / "libero" / "libero"
                cfg_file.write_text(
                    "\n".join(
                        [
                            f"benchmark_root: {root}",
                            f"bddl_files: {root / 'bddl_files'}",
                            f"init_states: {root / 'init_files'}",
                            f"assets: {root / 'assets'}",
                            f"datasets: {Path(os.environ['LIBERO_HOME']) / 'libero' / 'datasets'}",
                        ]
                    )
                    + "\n"
                )
            os.environ["LIBERO_CONFIG_PATH"] = str(local_cfg)

    for path in (PROJECT_ROOT / "src", PROJECT_ROOT, Path(os.environ.get("LIBERO_HOME", ""))):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    # Some minimal conda envs (e.g. the `jepa` env) do not have transformers
    # installed, but sibling py3.12 envs may provide it. Append as fallback.
    _ensure_optional_ml_deps()


def _ensure_optional_ml_deps() -> None:
    if importlib.util.find_spec("transformers") is not None:
        return
    major, minor = sys.version_info.major, sys.version_info.minor
    envs_dir = Path(sys.prefix).parent
    candidates: list[tuple[tuple[int, ...], Path]] = []
    for sp in glob.glob(str(envs_dir / "*" / "lib" / f"python{major}.{minor}" / "site-packages")):
        sp_path = Path(sp).resolve()
        if not all((sp_path / name).is_dir() for name in ("transformers", "tokenizers", "safetensors")):
            continue
        versions = []
        for dist in sp_path.glob("transformers-*.dist-info"):
            m = re.search(r"transformers-([0-9][^-]*)\.dist-info", dist.name)
            if m:
                versions.append(tuple(int(x) for x in re.findall(r"\d+", m.group(1))))
        candidates.append((max(versions) if versions else (), sp_path))
    candidates.sort(key=lambda item: item[0], reverse=True)
    for _, sp_path in candidates:
        sys.path.append(str(sp_path))
        try:
            importlib.import_module("transformers")
            return
        except Exception:
            sys.path.remove(str(sp_path))
            for mod_name in [m for m in sys.modules if m.split(".")[0] in ("transformers", "tokenizers", "safetensors")]:
                sys.modules.pop(mod_name, None)
    raise ImportError(
        "transformers/tokenizers/safetensors not found in this environment or sibling "
        f"python{major}.{minor} conda envs. Install transformers into the active env."
    )


configure_environment()

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from libero.libero import benchmark, get_libero_path  # noqa: E402
from libero.libero.envs import OffScreenRenderEnv  # noqa: E402

from dataset import SigLIPEmbedder, extract_proprio_from_env_obs  # noqa: E402
from eval_offline import load_trained_model  # noqa: E402
from object_side_head import load_side_head, predict_objects_from_obs  # noqa: E402

SUITES = ("libero_goal", "libero_spatial", "libero_object", "libero_10")
MAX_STEPS = {
    "libero_spatial": 230,
    "libero_object": 230,
    "libero_goal": 230,
    "libero_10": 320,
}
MODES = ("platonic_intact", "frame_align", "visual_intact")
WINDOW_NAME = "JEPA live"


def load_task_init_states(suite, index):
    """LIBERO calls torch.load() on NumPy-pickled init states.

    PyTorch >= 2.6 defaults to weights_only=True and rejects those files, so we
    temporarily restore the old behavior for this call only.
    """
    original_load = torch.load

    def load_with_weights_only_false(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = load_with_weights_only_false
    try:
        return suite.get_task_init_states(index)
    finally:
        torch.load = original_load


def reset_env_done(env) -> None:
    cur = env
    for _ in range(6):
        if hasattr(cur, "timestep"):
            cur.timestep = 0
        if hasattr(cur, "done"):
            cur.done = False
        if hasattr(cur, "env"):
            cur = cur.env
        else:
            break


def rotate_libero_rgb(rgb: np.ndarray, camera_name: str) -> np.ndarray:
    """Make LIBERO camera frames upright for human display."""
    if camera_name == "agentview":
        return np.ascontiguousarray(rgb[::-1, ::-1])
    return np.ascontiguousarray(rgb)


def put_text(image, text, org, color=(255, 255, 255), scale=0.52, thickness=1):
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(image, text, org, font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, org, font, scale, color, thickness, cv2.LINE_AA)


class LiveJEPA:
    def __init__(self, args):
        self.args = args
        self.runs_dir = Path(args.runs_dir).expanduser()
        if args.checkpoint:
            self.checkpoint_path = Path(args.checkpoint).expanduser()
        else:
            self.checkpoint_path = self.runs_dir / f"{args.mode}.pt"
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {self.checkpoint_path}")

        if args.device == "auto":
            device_name = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            device_name = args.device
        self.device = torch.device(device_name)

        self.model, payload = load_trained_model(self.checkpoint_path, self.device)
        self.mode = str(payload.get("mode") or args.mode)
        if self.mode not in ("platonic_intact", "frame_align"):
            raise ValueError(
                f"mode={self.mode!r} is not supported for live text-conditioned rollout. "
                "Use platonic_intact or frame_align."
            )
        if self.mode not in MODES:
            raise ValueError(f"Unknown mode: {self.mode}")

        self.p_mean = np.asarray(
            payload["proprio_mean"].cpu() if torch.is_tensor(payload["proprio_mean"]) else payload["proprio_mean"],
            dtype=np.float32,
        )
        self.p_std = np.asarray(
            payload["proprio_std"].cpu() if torch.is_tensor(payload["proprio_std"]) else payload["proprio_std"],
            dtype=np.float32,
        )

        self.siglip = SigLIPEmbedder(device=str(self.device))
        self.replan_every = int(args.replan_every)
        self.settle_steps = int(args.settle_steps)
        self.display_size = int(args.display_size)
        self.fps = float(args.fps)
        self.suite_name = args.suite
        self.suite = benchmark.get_benchmark_dict()[self.suite_name]()
        self.task_index = -1
        self.task = None
        self.initial_states = None
        self.env = None

        self.episodes_done = 0
        self.task_episodes = 0
        self.task_successes = 0
        self.executed_buffer: list[np.ndarray] = []
        self.last_latency_ms = 0.0
        self.e_base = None
        self.e_alt = None
        self.use_alt_prompt = False
        self.current_prompt = ""

        # Optional frozen-backbone object position / motion side-head overlay.
        self.side_head = None
        self.side_head_enabled = False
        self.last_side_head = None
        self.agentview_cam_id = None
        self.side_head_every = max(1, int(args.side_head_every))
        self.side_head_threshold = float(args.side_head_threshold)
        self.side_head_max_slots = int(args.side_head_max_slots)
        self.side_head_arrow_seconds = float(args.side_head_arrow_seconds)
        self.side_head_palette_bgr = [
            (80, 255, 80),
            (60, 200, 255),
            (255, 180, 60),
            (255, 80, 255),
            (60, 255, 255),
            (120, 120, 255),
            (255, 220, 140),
            (160, 255, 120),
        ]
        if not args.no_side_head and args.side_head:
            side_head_path = Path(args.side_head).expanduser()
            if side_head_path.is_file():
                try:
                    self.side_head, side_payload = load_side_head(str(side_head_path), self.device)
                    self.side_head_enabled = True
                    slots = side_payload.get("config", {}).get("num_slots", "?")
                    print(f"side-head: loaded {side_head_path} (slots={slots}, threshold={self.side_head_threshold})")
                except Exception as exc:
                    print(f"[side-head] failed to load {side_head_path}: {exc}")
            else:
                print(f"[side-head] checkpoint not found: {side_head_path} (overlay disabled)")

        self.set_task(int(args.task))

    def set_task(self, index: int) -> None:
        index %= self.suite.n_tasks
        task = self.suite.get_task(index)
        if self.env is not None:
            self.env.close()
        self.task_index = index
        self.task = task
        self.initial_states = load_task_init_states(self.suite, index)

        bddl_file = os.path.join(
            get_libero_path("bddl_files"), task.problem_folder, task.bddl_file
        )
        # Policy was trained/evaluated at 128x128; keep same resolution for fidelity.
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl_file,
            camera_heights=128,
            camera_widths=128,
        )
        self.env.seed(0)
        self.env.reset()
        reset_env_done(self.env)
        try:
            self.agentview_cam_id = self.env.sim.model.camera_name2id("agentview")
        except Exception:
            self.agentview_cam_id = None
        self.last_side_head = None

        self.base_prompt = (self.args.prompt or task.language).strip()
        self.alt_prompt = self.args.alt_prompt.strip() if self.args.alt_prompt else None
        self.use_alt_prompt = False
        self.current_prompt = self.base_prompt
        with torch.no_grad():
            self.e_base = self.siglip.encode_texts([self.base_prompt]).to(self.device)
            self.e_alt = (
                self.siglip.encode_texts([self.alt_prompt]).to(self.device)
                if self.alt_prompt
                else None
            )

        self.task_episodes = 0
        self.task_successes = 0
        print(
            f"[task {index + 1}/{self.suite.n_tasks}] {task.name}  "
            f"(suite={self.suite_name}, init_states={len(self.initial_states)}, "
            f"max_steps={self.args.max_steps or MAX_STEPS[self.suite_name]})"
        )
        print(f"  prompt:     {self.base_prompt}")
        if self.alt_prompt:
            print(f"  alt prompt: {self.alt_prompt}")

    def reset_episode(self, init_index: int):
        try:
            self.env.seed(0)
        except (AttributeError, TypeError):
            pass
        self.env.reset()
        reset_env_done(self.env)
        state = self.initial_states[init_index % len(self.initial_states)]
        obs = self.env.set_init_state(state)
        reset_env_done(self.env)
        for _ in range(self.settle_steps):
            obs, _, _, _ = self.env.step(np.zeros(7, dtype=np.float64))
            reset_env_done(self.env)
        self.executed_buffer = []
        self.last_side_head = None
        return obs

    def _current_text_emb(self):
        if self.use_alt_prompt and self.e_alt is not None:
            return self.e_alt
        return self.e_base

    def toggle_prompt(self) -> None:
        if self.alt_prompt is None:
            print("[info] no --alt-prompt provided; T has no effect")
            return
        self.use_alt_prompt = not self.use_alt_prompt
        self.current_prompt = self.alt_prompt if self.use_alt_prompt else self.base_prompt
        print(f"[prompt] {self.current_prompt}")

    def _update_side_head(self, obs) -> None:
        if not self.side_head_enabled or self.side_head is None:
            self.last_side_head = None
            return
        try:
            self.last_side_head = predict_objects_from_obs(
                self.model,
                self.side_head,
                self.p_mean,
                self.p_std,
                obs["agentview_image"],
                obs["robot0_eye_in_hand_image"],
                extract_proprio_from_env_obs(obs),
                self.device,
            )
        except Exception as exc:
            print(f"[side-head] inference failed: {exc}")
            self.side_head_enabled = False
            self.last_side_head = None

    def _project_world_to_display(self, point_m):
        """Project a world-frame point (meters) to upright agentview display pixels."""
        if self.env is None or self.agentview_cam_id is None:
            return None
        try:
            cam_pos = np.asarray(
                self.env.sim.data.cam_xpos[self.agentview_cam_id], dtype=np.float64
            )
            cam_mat = np.asarray(
                self.env.sim.data.cam_xmat[self.agentview_cam_id], dtype=np.float64
            ).reshape(3, 3)
            fovy = float(np.deg2rad(self.env.sim.model.cam_fovy[self.agentview_cam_id]))
        except Exception:
            return None
        loc = cam_mat.T @ (np.asarray(point_m, dtype=np.float64) - cam_pos)
        if loc[2] >= -1e-4:
            return None
        focal = 0.5 * 128.0 / np.tan(fovy * 0.5)
        # MuJoCo's camera local +X maps to image-left for LIBERO's upright
        # agentview convention (the raw obs is rotated 180 deg for display).
        u = 64.0 - (loc[0] / -loc[2]) * focal
        v = 64.0 - (loc[1] / -loc[2]) * focal
        scale = float(self.display_size) / 128.0
        x = int(round(u * scale))
        y = int(round(v * scale))
        if not (0 <= x < self.display_size and 0 <= y < self.display_size):
            return None
        return x, y

    def _draw_side_head_overlay(self, image_bgr: np.ndarray) -> None:
        if not self.side_head_enabled or self.last_side_head is None:
            return
        pred = self.last_side_head
        order = pred.get("order")
        if order is None or len(order) == 0:
            return
        pos_cm = pred["pos_cm"]
        vel_cms = pred["vel_cms"]
        presence = pred["presence_prob"]
        drawn = 0
        size = image_bgr.shape[1]
        radius = max(4, int(round(5.0 * size / 384.0)))
        for slot in order:
            if drawn >= self.side_head_max_slots:
                break
            conf = float(presence[slot])
            if conf < self.side_head_threshold:
                continue
            p_m = np.asarray(pos_cm[slot], dtype=np.float64) / 100.0
            v_mps = np.asarray(vel_cms[slot], dtype=np.float64) / 100.0
            xy0 = self._project_world_to_display(p_m)
            if xy0 is None:
                continue
            color = self.side_head_palette_bgr[drawn % len(self.side_head_palette_bgr)]
            cv2.circle(image_bgr, xy0, radius, color, 2, cv2.LINE_AA)
            cv2.circle(image_bgr, xy0, max(1, radius // 2), color, -1, cv2.LINE_AA)
            if float(np.linalg.norm(v_mps)) > 0.005:  # > 0.5 cm/s
                p_next = p_m + v_mps * self.side_head_arrow_seconds
                xy1 = self._project_world_to_display(p_next)
                if xy1 is not None and xy1 != xy0:
                    cv2.arrowedLine(
                        image_bgr, xy0, xy1, color, 2, cv2.LINE_AA, tipLength=0.25
                    )
            label = f"#{drawn + 1}:{conf:.2f}"
            tx = min(max(4, xy0[0] + radius + 3), max(4, size - 74))
            ty = min(max(15, xy0[1] - radius - 4), max(15, image_bgr.shape[0] - 4))
            put_text(image_bgr, label, (tx, ty), color, scale=0.45, thickness=1)
            drawn += 1
        if drawn > 0:
            put_text(
                image_bgr,
                f"side-head pos(cm) / vel(cm/s), arrows={self.side_head_arrow_seconds:g}s",
                (8, image_bgr.shape[0] - 7),
                (235, 235, 235),
                scale=0.42,
                thickness=1,
            )

    def toggle_side_head(self) -> None:
        if self.side_head is None:
            print("[info] side-head not loaded")
            return
        self.side_head_enabled = not self.side_head_enabled
        if not self.side_head_enabled:
            self.last_side_head = None
        print(f"side-head overlay: {'ON' if self.side_head_enabled else 'OFF'}")

    def _predict_chunk(self, obs) -> np.ndarray:
        av = np.transpose(obs["agentview_image"], (2, 0, 1))[None].astype(np.uint8, copy=False)
        wr = np.transpose(obs["robot0_eye_in_hand_image"], (2, 0, 1))[None].astype(np.uint8, copy=False)
        pr_raw = extract_proprio_from_env_obs(obs)
        pr_norm = ((pr_raw - self.p_mean) / self.p_std)[None].astype(np.float32, copy=False)

        if self.executed_buffer:
            recent = np.stack(self.executed_buffer[-5:], axis=0)
            prev_chunk = np.zeros((5, 7), dtype=np.float32)
            prev_chunk[-len(recent) :] = recent
            prev_chunk = prev_chunk.reshape(1, 35)
        else:
            prev_chunk = np.zeros((1, 35), dtype=np.float32)

        av_t = torch.from_numpy(np.ascontiguousarray(av)).to(self.device)
        wr_t = torch.from_numpy(np.ascontiguousarray(wr)).to(self.device)
        pr_t = torch.from_numpy(np.ascontiguousarray(pr_norm)).to(self.device)
        pa_t = torch.from_numpy(prev_chunk).to(self.device)
        e_txt = self._current_text_emb()

        t0 = time.perf_counter()
        with torch.no_grad():
            act_chunk, _, _ = self.model.act_direct(
                av_t,
                wr_t,
                pr_t,
                pa_t,
                mode=self.mode,
                e_siglip=e_txt,
            )
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elif self.device.type == "mps":
            torch.mps.synchronize()
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return act_chunk[0].float().cpu().numpy()

    def _overlay_lines(
        self,
        *,
        init_index,
        step,
        max_steps,
        paused,
        plan_left,
        last_action,
        episode_over,
        fps_actual,
    ) -> list[tuple[str, tuple[int, int, int]]]:
        if episode_over == "SUCCESS":
            status, status_color = episode_over, (90, 255, 130)
        elif episode_over is not None:
            status, status_color = episode_over, (90, 160, 255)
        elif paused:
            status, status_color = "PAUSED", (0, 220, 255)
        else:
            status, status_color = "RUNNING", (255, 255, 255)

        lines: list[tuple[str, tuple[int, int, int]]] = [
            (
                f"[{self.task_index + 1}/{self.suite.n_tasks}] {self.task.name}  "
                f"({self.suite_name}, mode={self.mode})",
                (255, 255, 255),
            ),
            (
                f"episode {self.episodes_done + 1}  init {init_index}  "
                f"task {self.task_successes}/{self.task_episodes}  step {step}/{max_steps}  "
                f"status {status}  plan {plan_left}/{self.replan_every}  "
                f"exec {fps_actual:4.1f} fps  target {self.fps:g} fps  "
                f"plan {self.last_latency_ms:5.1f} ms",
                status_color,
            ),
        ]
        tag = "alt" if self.use_alt_prompt and self.e_alt is not None else "base"
        prompt = self.current_prompt
        if len(prompt) > 82:
            prompt = prompt[:79] + "..."
        lines.append((f"prompt [{tag}]: {prompt}", (190, 225, 255)))
        if last_action is not None:
            a = last_action
            lines.append(
                (
                    f"action: dx {a[0]:+.3f}  dy {a[1]:+.3f}  dz {a[2]:+.3f}  "
                    f"rx {a[3]:+.3f}  ry {a[4]:+.3f}  rz {a[5]:+.3f}  grip {a[6]:+.2f}",
                    (215, 215, 215),
                )
            )
        else:
            lines.append(("action: --", (150, 150, 150)))

        if self.side_head is not None:
            if self.last_side_head is not None:
                pred = self.last_side_head
                order = pred["order"]
                prob = pred["presence_prob"]
                active = [
                    int(s) for s in order
                    if float(prob[s]) >= self.side_head_threshold
                ][: self.side_head_max_slots]
                if active:
                    s0 = active[0]
                    p = pred["pos_cm"][s0]
                    v = pred["vel_cms"][s0]
                    lines.append(
                        (
                            f"side-head: {len(active)} obj | #1 pos=({p[0]:+.1f},{p[1]:+.1f},{p[2]:+.1f})cm "
                            f"vel=({v[0]:+.1f},{v[1]:+.1f},{v[2]:+.1f})cm/s",
                            (140, 255, 220),
                        )
                    )
                else:
                    lines.append(("side-head: no objects above threshold", (150, 210, 210)))
            else:
                lines.append(("side-head: waiting for inference...", (150, 210, 210)))

        key_help = "Q/ESC quit   R reset   N next task   SPACE pause   -/= speed"
        if self.alt_prompt:
            key_help += "   T toggle prompt"
        if self.side_head is not None:
            key_help += "   O side-head"
        lines.append((key_help, (165, 165, 165)))
        return lines

    def make_frame(self, obs, lines) -> np.ndarray:
        agentview = rotate_libero_rgb(obs["agentview_image"], "agentview")
        wristview = rotate_libero_rgb(obs["robot0_eye_in_hand_image"], "robot0_eye_in_hand")
        agent_bgr = cv2.cvtColor(agentview, cv2.COLOR_RGB2BGR)
        wrist_bgr = cv2.cvtColor(wristview, cv2.COLOR_RGB2BGR)
        if (agent_bgr.shape[1], agent_bgr.shape[0]) != (self.display_size, self.display_size):
            size = (self.display_size, self.display_size)
            agent_bgr = cv2.resize(agent_bgr, size, interpolation=cv2.INTER_NEAREST)
            wrist_bgr = cv2.resize(wrist_bgr, size, interpolation=cv2.INTER_NEAREST)
        self._draw_side_head_overlay(agent_bgr)
        gap = 4
        top = np.hstack(
            [
                agent_bgr,
                np.full((agent_bgr.shape[0], gap, 3), 120, dtype=np.uint8),
                wrist_bgr,
            ]
        )
        put_text(top, "scene (agentview)", (10, 24))
        put_text(top, "wrist camera", (agent_bgr.shape[1] + gap + 10, 24))
        bar_height = 28 * len(lines) + 14
        bar = np.full((bar_height, top.shape[1], 3), 24, dtype=np.uint8)
        for row, (text, color) in enumerate(lines):
            put_text(bar, text, (10, 28 + row * 28), color)
        return np.vstack([top, bar])

    def _handle_keys(self, key: int) -> str | None:
        if key in (ord("q"), ord("Q"), 27):
            return "quit"
        if key in (ord("r"), ord("R")):
            return "reset"
        if key in (ord("n"), ord("N")):
            return "next"
        if key in (ord("p"), ord("P"), 32):
            return "pause"
        if key in (ord("t"), ord("T")):
            return "toggle"
        if key in (ord("o"), ord("O")):
            return "toggle_overlay"
        if key in (ord("-"), ord("_")):
            self.fps = max(2.0, self.fps - 5.0)
            print(f"target speed: {self.fps:g} fps")
            return "speed"
        if key in (ord("="), ord("+")):
            self.fps = min(60.0, self.fps + 5.0)
            print(f"target speed: {self.fps:g} fps")
            return "speed"
        return None

    def _pump_events(self, delay_ms: float) -> int:
        if self.args.headless:
            return 255
        return cv2.waitKey(max(1, int(delay_ms))) & 0xFF

    def run(self) -> None:
        print(f"checkpoint: {self.checkpoint_path}")
        print(f"mode:       {self.mode}")
        print(f"device:     {self.device}")
        if self.side_head is not None:
            print(f"side-head:  {self.args.side_head}")
        print("keys: Q/ESC quit | R reset | N next task | SPACE pause | -/= speed | T toggle prompt | O side-head")
        window_ready = False
        target_episodes = int(self.args.episodes)
        init_index = int(self.args.init_state)

        while True:
            if not self.args.headless and not window_ready:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
                window_ready = True
            obs = self.reset_episode(init_index)
            if self.side_head_enabled:
                self._update_side_head(obs)
            max_steps = int(self.args.max_steps) or MAX_STEPS[self.suite_name]
            step = 0
            actions = deque()
            plan_left = 0
            last_action = None
            paused = False
            episode_over = None
            step_times = deque(maxlen=30)
            restart_cmd = None

            while episode_over is None:
                frame_start = time.perf_counter()
                if len(step_times) >= 2 and step_times[-1] > step_times[0]:
                    fps_actual = (len(step_times) - 1) / (step_times[-1] - step_times[0])
                else:
                    fps_actual = 0.0
                if not self.args.headless:
                    lines = self._overlay_lines(
                        init_index=init_index,
                        step=step,
                        max_steps=max_steps,
                        paused=paused,
                        plan_left=plan_left,
                        last_action=last_action,
                        episode_over=None,
                        fps_actual=fps_actual,
                    )
                    cv2.imshow(WINDOW_NAME, self.make_frame(obs, lines))

                if paused:
                    key = self._pump_events(30)
                    cmd = self._handle_keys(key)
                    if cmd == "pause":
                        paused = False
                    elif cmd == "quit":
                        return self._finish(window_ready)
                    elif cmd == "toggle":
                        self.toggle_prompt()
                        actions.clear()
                        plan_left = 0
                    elif cmd == "toggle_overlay":
                        self.toggle_side_head()
                        if self.side_head_enabled:
                            self._update_side_head(obs)
                    elif cmd in ("reset", "next"):
                        restart_cmd = cmd
                        break
                    continue

                if not actions:
                    predicted = self._predict_chunk(obs)
                    for row in predicted[: self.replan_every]:
                        actions.append(row.astype(np.float64))
                    plan_left = len(actions)
                action = actions.popleft()
                plan_left = len(actions)
                last_action = action
                self.executed_buffer.append(action.astype(np.float32))
                reset_env_done(self.env)
                obs, _, _, _ = self.env.step(action)
                step += 1
                step_times.append(time.perf_counter())
                if self.side_head_enabled and step % self.side_head_every == 0:
                    self._update_side_head(obs)
                if self.env.check_success():
                    episode_over = "SUCCESS"
                elif step >= max_steps:
                    episode_over = "TIMEOUT"

                elapsed = time.perf_counter() - frame_start
                remain_ms = max(1, int((1.0 / max(self.fps, 0.1) - elapsed) * 1000))
                key = self._pump_events(remain_ms)
                cmd = self._handle_keys(key)
                if cmd == "pause":
                    paused = True
                elif cmd == "quit":
                    return self._finish(window_ready)
                elif cmd == "toggle":
                    self.toggle_prompt()
                    actions.clear()
                    plan_left = 0
                elif cmd == "toggle_overlay":
                    self.toggle_side_head()
                    if self.side_head_enabled:
                        self._update_side_head(obs)
                elif cmd in ("reset", "next"):
                    restart_cmd = cmd
                    break

            if restart_cmd == "next":
                self.set_task((self.task_index + 1) % self.suite.n_tasks)
                init_index = 0
                continue
            if restart_cmd == "reset":
                continue

            self.task_episodes += 1
            if episode_over == "SUCCESS":
                self.task_successes += 1
            self.episodes_done += 1
            print(
                f"episode {self.episodes_done}: {episode_over} in {step} steps "
                f"(task success {self.task_successes}/{self.task_episodes})"
            )

            final_cmd = None
            if not self.args.headless:
                if self.side_head_enabled:
                    self._update_side_head(obs)
                fps_actual = (
                    (len(step_times) - 1) / (step_times[-1] - step_times[0])
                    if len(step_times) >= 2 and step_times[-1] > step_times[0]
                    else 0.0
                )
                lines = self._overlay_lines(
                    init_index=init_index,
                    step=step,
                    max_steps=max_steps,
                    paused=False,
                    plan_left=plan_left,
                    last_action=last_action,
                    episode_over=episode_over,
                    fps_actual=fps_actual,
                )
                cv2.imshow(WINDOW_NAME, self.make_frame(obs, lines))
                hold_until = time.perf_counter() + float(self.args.hold_seconds)
                while time.perf_counter() < hold_until:
                    key = cv2.waitKey(30) & 0xFF
                    cmd = self._handle_keys(key)
                    if cmd in ("quit", "reset", "next"):
                        final_cmd = cmd
                        break
                cv2.waitKey(1)
            if final_cmd == "quit":
                break
            if final_cmd == "next":
                self.set_task((self.task_index + 1) % self.suite.n_tasks)
                init_index = 0
                continue
            if final_cmd == "reset":
                continue
            if target_episodes > 0 and self.episodes_done >= target_episodes:
                break
            init_index = (init_index + 1) % len(self.initial_states)
        self._finish(window_ready)

    def _finish(self, window_ready: bool) -> None:
        if window_ready:
            cv2.destroyAllWindows()
            cv2.waitKey(1)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--runs-dir", type=str, default=str(PROJECT_ROOT / "runs"))
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="checkpoint path (default: <runs-dir>/<mode>.pt)",
    )
    parser.add_argument("--mode", choices=list(MODES), default="platonic_intact")
    parser.add_argument("--suite", choices=list(SUITES), default="libero_goal")
    parser.add_argument("--task", type=int, default=0, help="0-based task index")
    parser.add_argument("--prompt", type=str, default=None, help="override language prompt")
    parser.add_argument("--alt-prompt", type=str, default=None, help="alternate prompt toggled with T")
    parser.add_argument("--init-state", type=int, default=0, help="initial state index")
    parser.add_argument("--max-steps", type=int, default=0, help="0 = suite default")
    parser.add_argument("--episodes", type=int, default=0, help="0 = run until quit")
    parser.add_argument("--fps", type=float, default=20.0, help="target real-time simulator Hz")
    parser.add_argument("--replan-every", type=int, default=5, choices=[1, 2, 3, 4, 5])
    parser.add_argument("--settle-steps", type=int, default=3)
    parser.add_argument(
        "--display-size", type=int, default=384, help="per-camera display size in pixels"
    )
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--hold-seconds", type=float, default=1.2)
    parser.add_argument("--headless", action="store_true", help="no window/key input (testing)")
    parser.add_argument("--list-tasks", action="store_true")
    parser.add_argument(
        "--side-head",
        type=str,
        default=str(PROJECT_ROOT / "runs" / "side_head.pt"),
        help="object position/motion side-head checkpoint (empty string disables)",
    )
    parser.add_argument("--no-side-head", action="store_true", help="disable side-head overlay")
    parser.add_argument(
        "--side-head-every",
        type=int,
        default=2,
        help="run side-head every N environment steps",
    )
    parser.add_argument(
        "--side-head-threshold",
        type=float,
        default=0.5,
        help="minimum slot presence probability to draw",
    )
    parser.add_argument(
        "--side-head-max-slots",
        type=int,
        default=6,
        help="maximum number of object slots drawn per frame",
    )
    parser.add_argument(
        "--side-head-arrow-seconds",
        type=float,
        default=0.5,
        help="velocity arrow time length in seconds",
    )
    return parser.parse_args(argv)


def main():
    args = parse_args()
    if args.list_tasks:
        suite = benchmark.get_benchmark_dict()[args.suite]()
        for index in range(suite.n_tasks):
            print(f"{index:2d}  {suite.get_task(index).name}")
        return
    demo = LiveJEPA(args)
    demo.run()


if __name__ == "__main__":
    main()
