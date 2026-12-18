"""In-memory multi-stride 4-suite LIBERO dataset + frozen SigLIP text embedder."""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from transformers import AutoModel, AutoProcessor


SUITES = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]

# Strictly HELD-OUT test adverbs (NEVER used anywhere in dataset.py or train.py!):
#   Fast unseen:   "rapidly", "hurry", "swiftly", "hastily"
#   Slow unseen:   "gently", "carefully", "cautiously", "delicately"
#   Steady unseen: "steadily, not too slow"
SEEN_SLOW_PREFIXES = ["slowly ", "slow down and "]
SEEN_FAST_PREFIXES = ["quickly ", "fast, "]


def discover_libero_hdf5s(
    extra_data_root: str = "./data",
) -> dict[str, list[str]]:
    search_roots = [
        "./data/libero",
        "./data/libero_suites",
        extra_data_root,
    ]
    by_suite: dict[str, dict[str, str]] = {s: {} for s in SUITES}
    for root in search_roots:
        for s in SUITES:
            pattern = os.path.join(root, s, "*.hdf5")
            for path in sorted(glob.glob(pattern)):
                by_suite[s][os.path.basename(path)] = path
    return {s: [by_suite[s][k] for k in sorted(by_suite[s])] for s in SUITES}


def extract_proprio_from_hdf5_obs(obs_grp: Any) -> np.ndarray:
    """12-D proprioception matching live OffScreenRenderEnv: [ee_pos(3), gripper_qpos(2), joint_pos(7)]."""
    ee_pos = obs_grp["ee_pos"][:].astype(np.float32)          # [L, 3]
    grip = obs_grp["gripper_states"][:].astype(np.float32)    # [L, 2]
    joints = obs_grp["joint_states"][:].astype(np.float32)    # [L, 7]
    return np.concatenate([ee_pos, grip, joints], axis=-1)    # [L, 12]


def extract_proprio_from_env_obs(obs: dict[str, np.ndarray]) -> np.ndarray:
    """Exact matching 12-D proprioception from live LIBERO OffScreenRenderEnv."""
    ee_pos = np.asarray(obs["robot0_eef_pos"], dtype=np.float32).reshape(3)
    grip = np.asarray(obs["robot0_gripper_qpos"], dtype=np.float32).reshape(2)
    joints = np.asarray(obs["robot0_joint_pos"], dtype=np.float32).reshape(7)
    return np.concatenate([ee_pos, grip, joints], axis=-1)


class SigLIPEmbedder:
    """Precomputes frozen SigLIP text features (zero hand-written templates)."""

    def __init__(
        self,
        model_dir: str = "google/siglip-base-patch16-224",
        device: str = "cuda",
    ) -> None:
        self.device = device
        local_cache = "./models/siglip-base-patch16-224"
        if model_dir == "google/siglip-base-patch16-224" and os.path.isdir(local_cache):
            model_dir = local_cache
        self._fallback_tok = None
        try:
            self.processor = AutoProcessor.from_pretrained(model_dir)
        except Exception:
            # Lighter fallback when sentencepiece is unavailable: use tokenizer.json directly.
            from tokenizers import Tokenizer

            self.processor = None
            self._fallback_tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
            self._fallback_pad_id = 1  # "</s>" padding token in SigLIP
            self._fallback_max_len = 64
        self.model = AutoModel.from_pretrained(model_dir).to(device).eval()
        self._cache: dict[str, torch.Tensor] = {}

    def _tokenize_fallback(self, texts: list[str]) -> dict[str, torch.Tensor]:
        # Match SiglipProcessor(text=..., padding="max_length", truncation=True):
        # it returns only `input_ids` (no attention_mask) padded with "</s>" to 64.
        ids_list = []
        for text in texts:
            ids = self._fallback_tok.encode(text).ids
            if len(ids) > self._fallback_max_len:
                ids = ids[: self._fallback_max_len - 1] + ids[-1:]
            pad_len = self._fallback_max_len - len(ids)
            ids_list.append(ids + [self._fallback_pad_id] * pad_len)
        return {
            "input_ids": torch.tensor(ids_list, dtype=torch.long, device=self.device),
        }

    @torch.no_grad()
    def encode_texts(self, texts: list[str], batch_size: int = 64) -> torch.Tensor:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            unique_missing = sorted(set(missing))
            for i in range(0, len(unique_missing), batch_size):
                chunk = unique_missing[i : i + batch_size]
                if self.processor is not None:
                    inp = self.processor(
                        text=chunk, padding="max_length", truncation=True, return_tensors="pt"
                    ).to(self.device)
                else:
                    inp = self._tokenize_fallback(chunk)
                out = self.model.get_text_features(**inp)
                if not torch.is_tensor(out):
                    out = out.pooler_output if getattr(out, "pooler_output", None) is not None else out.last_hidden_state[..., -1, :]
                feats = F.normalize(out.float(), dim=-1).cpu()
                for t, f in zip(chunk, feats):
                    self._cache[t] = f
        return torch.stack([self._cache[t] for t in texts], dim=0)


@dataclass
class EpisodeRecord:
    suite: str
    task_id: int
    global_task_id: int
    hdf5_path: str
    demo_key: str
    instruction: str
    agentview: np.ndarray  # [L, 3, 128, 128] uint8
    wrist: np.ndarray      # [L, 3, 128, 128] uint8
    proprio: np.ndarray    # [L, 12] float32 (normalized)
    actions: np.ndarray    # [L, 7] float32


class LiberoMultiStrideDataset(Dataset):
    """Multi-stride 4-suite LIBERO dataset for INTACT + SADL + Tangent-Space Grounding."""

    def __init__(
        self,
        episodes: list[EpisodeRecord],
        text_emb_map: dict[str, torch.Tensor],
        window_frames: int = 6,
        chunk_steps: int = 5,
        goal_horizon_chunks: int = 5,
        enable_tempo_aug: bool = True,
        samples_per_epoch: int = 48000,
        is_val: bool = False,
    ) -> None:
        self.episodes = episodes
        self.text_emb_map = text_emb_map
        self.window_frames = window_frames
        self.chunk_steps = chunk_steps
        self.goal_horizon_chunks = goal_horizon_chunks
        self.enable_tempo_aug = enable_tempo_aug and (not is_val)
        self.samples_per_epoch = samples_per_epoch
        self.is_val = is_val

    def __len__(self) -> int:
        return len(self.episodes) * 8 if self.is_val else self.samples_per_epoch

    @staticmethod
    def _resample_action_chunk(
        actions: np.ndarray, start: int, stride: int, chunk_steps: int = 5
    ) -> np.ndarray:
        """Construct a 5-tick OSC_POSE delta action chunk spanning `stride` demo steps.

        In robosuite OSC_POSE (`control_delta=True`), dims 0..5 are per-tick spatial/angular
        velocity deltas, so resampling `stride` demo ticks into `chunk_steps` control ticks
        scales velocity by `stride / chunk_steps` (preserving integrated spatial displacement)
        while preserving binary gripper command dim 6.
        """
        length = len(actions)
        if stride == chunk_steps:
            idxs = np.clip(np.arange(start, start + chunk_steps), 0, length - 1)
            return actions[idxs].astype(np.float32)

        # Continuous interpolation of integrated trajectory over [start, start + stride]
        t_src = np.linspace(start, min(start + stride, length - 1), num=chunk_steps + 1)
        out = np.zeros((chunk_steps, actions.shape[1]), dtype=np.float32)
        scale = float(stride) / float(chunk_steps)
        for k in range(chunk_steps):
            idx = int(np.clip(round(0.5 * (t_src[k] + t_src[k + 1])), 0, length - 1))
            out[k, :6] = np.clip(actions[idx, :6] * scale, -1.0, 1.0)
            out[k, 6] = actions[idx, 6]
        return out

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.is_val:
            ep = self.episodes[index % len(self.episodes)]
            rng_seed = index * 9973 + 17
            rng = np.random.RandomState(rng_seed)
            stride = self.chunk_steps
            text_key = ep.instruction
        else:
            ep = self.episodes[np.random.randint(0, len(self.episodes))]
            rng = np.random
            u = rng.rand()
            if (not self.enable_tempo_aug) or u < 0.70:
                stride = 5
                text_key = ep.instruction
            elif u < 0.85:
                stride = 2
                pref = SEEN_SLOW_PREFIXES[rng.randint(0, len(SEEN_SLOW_PREFIXES))]
                text_key = pref + ep.instruction
            else:
                stride = 8
                pref = SEEN_FAST_PREFIXES[rng.randint(0, len(SEEN_FAST_PREFIXES))]
                text_key = pref + ep.instruction

        L = len(ep.actions)
        T = self.window_frames
        max_start = max(1, L - (T - 1) * stride - 1)
        t0 = int(rng.randint(0, max_start))

        frame_idxs = [min(t0 + k * stride, L - 1) for k in range(T)]
        # Subgoal / terminal goal horizon (e.g. 25–45 demo steps ahead, or episode end)
        goal_offset = self.goal_horizon_chunks * stride
        goal_idx = min(frame_idxs[0] + goal_offset + int(rng.randint(0, 15)), L - 1)

        av_seq = ep.agentview[frame_idxs]   # [T, 3, 128, 128] uint8
        wr_seq = ep.wrist[frame_idxs]       # [T, 3, 128, 128] uint8
        pr_seq = ep.proprio[frame_idxs]     # [T, 12] float32

        av_goal = ep.agentview[goal_idx]
        wr_goal = ep.wrist[goal_idx]
        pr_goal = ep.proprio[goal_idx]

        act_chunks = []
        prev_chunks = []
        rev_chunks = []
        for fi in frame_idxs:
            chunk = self._resample_action_chunk(ep.actions, fi, stride, self.chunk_steps)
            act_chunks.append(chunk.reshape(-1))

            # Causal previous action chunk (raw-zero padded before episode start t=0!)
            if fi - stride >= 0:
                p_chunk = self._resample_action_chunk(ep.actions, fi - stride, stride, self.chunk_steps)
            else:
                p_chunk = np.zeros((self.chunk_steps, 7), dtype=np.float32)
                avail = min(fi, self.chunk_steps)
                if avail > 0:
                    scale = float(stride) / float(self.chunk_steps)
                    p_chunk[-avail:] = ep.actions[fi - avail : fi]
                    p_chunk[-avail:, :6] = np.clip(p_chunk[-avail:, :6] * scale, -1.0, 1.0)
            prev_chunks.append(p_chunk.reshape(-1))

            # Time-reversed physical chunk at state_{fi+stride} -> state_{fi}
            r_chunk = chunk[::-1].copy()
            r_chunk[:, :6] = -r_chunk[:, :6]
            r_chunk[:, 6] = -r_chunk[:, 6]
            rev_chunks.append(r_chunk.reshape(-1))

        return {
            "agentview": torch.from_numpy(av_seq),
            "wrist": torch.from_numpy(wr_seq),
            "proprio": torch.from_numpy(pr_seq),
            "goal_agentview": torch.from_numpy(av_goal),
            "goal_wrist": torch.from_numpy(wr_goal),
            "goal_proprio": torch.from_numpy(pr_goal),
            "action": torch.from_numpy(np.stack(act_chunks, axis=0)),         # [T, 35]
            "prev_action": torch.from_numpy(np.stack(prev_chunks, axis=0)),   # [T, 35]
            "rev_action": torch.from_numpy(np.stack(rev_chunks, axis=0)),     # [T, 35]
            "text_emb": self.text_emb_map[text_key],                          # [768]
            "base_text_emb": self.text_emb_map[ep.instruction],               # [768]
            "stride": torch.tensor(float(stride), dtype=torch.float32),
            "task_id": torch.tensor(ep.global_task_id, dtype=torch.long),
        }


def load_four_suite_corpus(
    siglip: SigLIPEmbedder,
    train_demos_per_task: int = 20,
    val_demos_per_task: int = 4,
    extra_data_root: str = "./data",
) -> dict[str, Any]:
    """Load 40 LIBERO tasks (Spatial, Object, Goal, 10) into RAM and normalize proprio."""
    by_suite = discover_libero_hdf5s(extra_data_root=extra_data_root)
    raw_train: list[EpisodeRecord] = []
    raw_val: list[EpisodeRecord] = []
    all_instructions: list[str] = []
    task_catalog: list[dict[str, Any]] = []

    global_tid = 0
    all_proprio_rows = []

    for suite in SUITES:
        files = by_suite[suite]
        if len(files) != 10:
            raise RuntimeError(f"Expected 10 HDF5 files for {suite}, found {len(files)}")
        for local_tid, fpath in enumerate(files):
            with h5py.File(fpath, "r") as hf:
                pinfo = json.loads(hf["data"].attrs["problem_info"])
                instruction = str(pinfo["language_instruction"]).strip()
                demo_keys = sorted(
                    list(hf["data"].keys()),
                    key=lambda k: int(k.split("_")[-1]),
                )
                selected = demo_keys[: train_demos_per_task + val_demos_per_task]
                for di, dk in enumerate(selected):
                    grp = hf["data"][dk]
                    # Store channels-first [L, 3, 128, 128] uint8 for zero-copy GPU transfer
                    av = np.transpose(grp["obs/agentview_rgb"][:], (0, 3, 1, 2)).copy()
                    wr = np.transpose(grp["obs/eye_in_hand_rgb"][:], (0, 3, 1, 2)).copy()
                    pr = extract_proprio_from_hdf5_obs(grp["obs"])
                    ac = grp["actions"][:].astype(np.float32)

                    rec = EpisodeRecord(
                        suite=suite,
                        task_id=local_tid,
                        global_task_id=global_tid,
                        hdf5_path=fpath,
                        demo_key=dk,
                        instruction=instruction,
                        agentview=av,
                        wrist=wr,
                        proprio=pr,
                        actions=ac,
                    )
                    if di < train_demos_per_task:
                        raw_train.append(rec)
                        all_proprio_rows.append(pr)
                    else:
                        raw_val.append(rec)

            all_instructions.append(instruction)
            task_catalog.append(
                {
                    "global_task_id": global_tid,
                    "suite": suite,
                    "local_task_id": local_tid,
                    "hdf5_path": fpath,
                    "instruction": instruction,
                }
            )
            global_tid += 1

    cat_pr = np.concatenate(all_proprio_rows, axis=0)
    proprio_mean = cat_pr.mean(axis=0).astype(np.float32)
    proprio_std = np.clip(cat_pr.std(axis=0), 1e-4, None).astype(np.float32)

    for rec in raw_train + raw_val:
        rec.proprio = ((rec.proprio - proprio_mean) / proprio_std).astype(np.float32)

    # Precompute all base & seen-tempo text embeddings once
    texts_to_encode = []
    for ins in all_instructions:
        texts_to_encode.append(ins)
        for p in SEEN_SLOW_PREFIXES + SEEN_FAST_PREFIXES:
            texts_to_encode.append(p + ins)
    embs = siglip.encode_texts(texts_to_encode)
    text_emb_map = {t: e for t, e in zip(texts_to_encode, embs)}
    # Corpus mean computed strictly from training instructions (zero external templates!)
    base_embs = torch.stack([text_emb_map[ins] for ins in all_instructions], dim=0)
    text_mean = base_embs.mean(dim=0).float()

    return {
        "train_episodes": raw_train,
        "val_episodes": raw_val,
        "task_catalog": task_catalog,
        "text_emb_map": text_emb_map,
        "proprio_mean": proprio_mean,
        "proprio_std": proprio_std,
        "text_mean": text_mean,
    }
