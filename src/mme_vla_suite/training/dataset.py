import os
import json
import logging
import numpy as np
from omegaconf import DictConfig
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import random
import re

from openpi.training import config as _config
from openpi.training.data_loader import Dataset
from mme_vla_suite.shared.mem_buffer import MemoryBuffer, MemoryBufferRecurrent
from mme_vla_suite.shared.bounded_retention import coverage_indices
import pickle

random.seed(0)
logger = logging.getLogger(__name__)


def load_vector_file(vector_path: str, step_idx: int) -> tuple[dict, int]:
    with open(vector_path, "rb") as f:
        return np.load(f, allow_pickle=True).item(), step_idx


class SampleDataset(Dataset):
    def __init__(self, dataset_path: str):
        self.dataset_path = dataset_path
        self.stats = json.load(open(os.path.join(self.dataset_path, "meta", "stats.json")))
        index_path = os.environ.get("MME_CAUSAL_INDEX_MAP")
        self.index_map = None if not index_path else np.load(index_path, mmap_mode="r")
        if self.index_map is not None:
            if self.index_map.ndim != 1 or self.index_map.dtype != np.int32:
                raise ValueError("The sample index map must be a one-dimensional int32 array")
            if len(self.index_map) and (self.index_map.min() < 0 or self.index_map.max() >= self.stats["execution_samples"]):
                raise ValueError("The sample index map exceeds the training dataset")

    def __len__(self):
        if self.index_map is not None:
            return len(self.index_map)
        if "execution_samples" in self.stats:
            return self.stats["execution_samples"]
        else:
            return self.stats["total_samples"]

    def __getitem__(self, idx):
        if self.index_map is not None:
            idx = int(self.index_map[idx])
        with open(os.path.join(self.dataset_path, "data", f"{idx}.pkl"), "rb") as f:
            return pickle.load(f)


class RoboMMEDataset(Dataset):
    def __init__(
        self,
        dataset_path: str,
        data_config: _config.DataConfig,
        history_config: DictConfig | None,
        action_horizon: int,
        compute_norm_stats: bool = False,
    ):
        self.history_config = history_config

        self.action_horizon = action_horizon
        self.dataset = SampleDataset(dataset_path)
        self.feature_dir = Path(self.dataset.dataset_path) / "features"
        self.records_cache = None
        if self.history_config is not None and self.history_config.get("structured_memory") is not None:
            from mme_vla_suite.symbolic_memory.cache import SymbolicMemoryCache

            options = self.history_config.structured_memory
            if int(options.get("schema", 4)) != 4:
                raise ValueError("Only the record schema 4 (see mme_vla_suite.symbolic_memory.interface) is supported")
            self.records_cache = SymbolicMemoryCache(Path(dataset_path) / options.cache_file)  # symbolic-memory snapshots

        if self.history_config is not None:
            self.img_emb_dim = self.history_config.memory_feature.img.input_dim
            self.pos_emb_dim = self.history_config.memory_feature.pos.input_dim
            self.state_emb_dim = self.history_config.memory_feature.state.input_dim
            self.num_views = self.history_config.num_views
            self.streaming_obs_horizon = self.history_config.streaming_obs_horizon

            if self.history_config.representation_type == "perceptual":
                self.mem_buffer = MemoryBuffer(
                    num_views=self.num_views,
                    img_emb_dim=self.img_emb_dim,
                    pos_emb_dim=self.pos_emb_dim,
                    state_emb_dim=self.state_emb_dim,
                    token_drop_stride=self.streaming_obs_horizon // 2,
                )
                if self.history_config.perceptual_memory.type in {"learned_compression", "bounded_coverage"}:
                    self.learned_feature_dir = (
                        Path(self.dataset.dataset_path) / self.history_config.perceptual_memory.feature_subdir
                    )
                    metadata_path = self.learned_feature_dir / "metadata.json"
                    if not metadata_path.exists():
                        raise FileNotFoundError(
                            f"Missing learned-compression metadata {metadata_path}. Run "
                            "scripts/precompute_token_compressor.py before VLA training."
                        )
                    learned_metadata = json.loads(metadata_path.read_text())
                    available_tokens = learned_metadata.get(
                        "exported_tokens",
                        learned_metadata["compressor_config"]["max_tokens"],
                    )
                    required_tokens = max(
                        self.history_config.perceptual_memory.recent_tokens_per_image,
                        self.history_config.perceptual_memory.history_tokens_per_image,
                    )
                    if available_tokens < required_tokens:
                        raise ValueError(
                            "Precomputed learned features do not contain enough prefix tokens: "
                            f"available={available_tokens}, required={required_tokens}."
                        )
            elif self.history_config.representation_type == "recurrent":
                self.mem_buffer = MemoryBufferRecurrent(
                    num_views=self.num_views,
                    img_emb_dim=self.img_emb_dim,
                    pos_emb_dim=self.pos_emb_dim,
                    state_emb_dim=self.state_emb_dim,
                    input_obs_horizon=self.streaming_obs_horizon,
                    max_recur_steps=self.history_config.recurrent_memory.max_recur_steps,
                    max_video_steps=self.history_config.recurrent_memory.max_pretraj_steps,
                )
            else:
                # symbolic memory does not need mem_buffer
                self.mem_buffer = None
        else:
            logger.info("=== Do not use history ===")

        self.compute_norm_stats = compute_norm_stats

        if not compute_norm_stats:
            self.state_norm_stats = data_config.norm_stats["state"]
            self.use_quantiles = data_config.use_quantile_norm

    def _gather_history_feat(self, indices_to_load: list[int], epis_idx: int):
        history_feats = {}
        history_paths = []
        for idx in indices_to_load:
            history_feats[idx] = {}
            history_paths.append(os.path.join(self.feature_dir, f"episode_{epis_idx}", f"token_emb_{idx}.npy"))

        if self.history_config.representation_type == "recurrent":
            # load_vector_fn = load_vector_file_lru4096 if self.use_lru else load_vector_file
            load_vector_fn = load_vector_file
            max_workers = min(48, max(4, len(history_paths)))
        else:
            # load_vector_fn = load_vector_file_lru1024 if self.use_lru else load_vector_file
            load_vector_fn = load_vector_file
            max_workers = min(36, max(4, len(history_paths)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_path = {
                executor.submit(load_vector_fn, path, idx): path for path, idx in zip(history_paths, indices_to_load)
            }
            for future in as_completed(future_to_path):
                np_dict, idx = future.result()
                history_feats[idx] = np_dict
        return history_feats

    def _gather_learned_history_feat(self, indices_to_load: list[int], epis_idx: int):
        history_feats = {}
        history_paths = []
        for idx in indices_to_load:
            path = self.learned_feature_dir / f"episode_{epis_idx}" / f"token_emb_{idx}.npy"
            if not path.exists():
                raise FileNotFoundError(
                    f"Missing learned-compression feature {path}. Run "
                    "scripts/precompute_token_compressor.py before VLA training."
                )
            history_paths.append(path)

        max_workers = min(36, max(4, len(history_paths)))
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(load_vector_file, path, idx): idx for path, idx in zip(history_paths, indices_to_load)
            }
            for future in as_completed(futures):
                payload, idx = future.result()
                history_feats[idx] = payload
        return history_feats

    def prepare_token_drop(self, epis_idx, step_idx):
        token_budget = self.history_config.budget
        kept_indices = json.load(open(os.path.join(self.feature_dir, f"episode_{epis_idx}", "kept_indices.json")))

        return self.mem_buffer.prepare_token_dropping(
            step_idx, token_budget, self._gather_history_feat, kept_indices=kept_indices, epis_idx=epis_idx
        )

    def prepare_frame_sampling(self, epis_idx, step_idx):
        token_per_image = self.history_config.token_per_image
        token_budget = self.history_config.budget

        return self.mem_buffer.prepare_frame_sampling(
            step_idx, token_budget, token_per_image, self._gather_history_feat, epis_idx=epis_idx
        )

    def prepare_event_protected_sampling(self, epis_idx, step_idx):
        token_budget = self.history_config.budget
        event_config = self.history_config.perceptual_memory
        with open(os.path.join(self.feature_dir, f"episode_{epis_idx}", "kept_indices.json")) as f:
            ranked_event_indices = json.load(f)

        return self.mem_buffer.prepare_event_protected_sampling(
            step_idx,
            token_budget,
            self._gather_history_feat,
            ranked_event_indices=ranked_event_indices,
            anchor_frames=event_config.anchor_frames,
            anchor_tokens_per_image=event_config.anchor_tokens_per_image,
            recent_frames=event_config.recent_frames,
            recent_tokens_per_image=event_config.recent_tokens_per_image,
            history_frames=event_config.history_frames,
            history_tokens_per_image=event_config.history_tokens_per_image,
            epis_idx=epis_idx,
        )

    def prepare_learned_compression_sampling(self, epis_idx, step_idx):
        memory_config = self.history_config.perceptual_memory
        return self.mem_buffer.prepare_learned_compression_sampling(
            step_idx,
            self.history_config.budget,
            self._gather_learned_history_feat,
            recent_frames=memory_config.recent_frames,
            recent_tokens_per_image=memory_config.recent_tokens_per_image,
            history_frames=memory_config.history_frames,
            history_tokens_per_image=memory_config.history_tokens_per_image,
            time_encoding=memory_config.get("time_encoding", "absolute"),
            temporal_base=memory_config.get("temporal_base", 10_000.0),
            age_base=memory_config.get("age_base", None),
            epis_idx=epis_idx,
        )

    def prepare_bounded_coverage_sampling(self, epis_idx, step_idx):
        memory_config = self.history_config.perceptual_memory
        capacity = int(memory_config.coverage_frames)
        tokens_per_image = int(memory_config.history_tokens_per_image)
        if capacity * tokens_per_image * self.num_views != self.history_config.budget:
            raise ValueError("Coverage frames must fill exactly the token budget.")
        indices = coverage_indices(step_idx, capacity)
        features = self._gather_learned_history_feat(list(indices), epis_idx)
        # GPS-VLA disables policy-side state memory; do not persist it.
        for payload in features.values():
            payload["state_emb"] = np.zeros(self.state_emb_dim, dtype=np.float32)
        return self.mem_buffer._prepare_learned_compression_sampling(
            features,
            [(frame_idx, tokens_per_image) for frame_idx in indices],
            self.history_config.budget,
            current_step_idx=step_idx,
            time_encoding=memory_config.get("time_encoding", "absolute"),
            temporal_base=memory_config.get("temporal_base", 10_000.0),
            age_base=memory_config.get("age_base", None),
        )

    def prepare_token_recurrent(self, epis_idx, step_idx, exec_start_idx):
        self.mem_buffer.exec_start_idx = exec_start_idx

        return self.mem_buffer.prepare_token_recurrent(
            step_idx, exec_start_idx, self._gather_history_feat, epis_idx=epis_idx
        )

    def __len__(self):
        return len(self.dataset)

    def _normalize_state(self, state):
        if self.compute_norm_stats:
            return state
        else:
            if self.use_quantiles:
                return (state - self.state_norm_stats.q01) / (
                    self.state_norm_stats.q99 - self.state_norm_stats.q01 + 1e-6
                ) * 2.0 - 1.0
            else:
                return (state - self.state_norm_stats.mean) / (self.state_norm_stats.std + 1e-6)

    def _truncated_gaussian_noise(self, max_val: int, std: float = None) -> int:
        """Generate truncated Gaussian noise centered at 0, clamped to [-max_val, max_val]."""
        if std is None:
            std = max_val / 2.5  # ~95% of samples within range before clamping
        noise = random.gauss(0, std)
        noise = max(-max_val, min(max_val, noise))  # clamp to [-max_val, max_val]
        return int(round(noise))

    def add_grounding_augmentation(self, subgoal: str, noise_range: int = 8) -> str:
        if not subgoal:
            return subgoal

        matches = re.findall(r"at <(\d+), (\d+)>", subgoal)

        if len(matches) == 0 or len(matches) > 1:
            return subgoal

        x, y = matches[0]
        x = int(x)
        y = int(y)
        noise_x = self._truncated_gaussian_noise(noise_range)
        noise_y = self._truncated_gaussian_noise(noise_range)

        new_subgoal = subgoal.replace(f"at <{x}, {y}>", f"at <{x + noise_x}, {y + noise_y}>")
        return new_subgoal

    def __getitem__(self, idx):
        data = self.dataset[idx]
        if self.records_cache is not None:
            from mme_vla_suite.symbolic_memory.runtime import pack

            data.update(pack(*self.records_cache.get(int(np.asarray(data["epis_idx"]).item()),
                                                    int(np.asarray(data["step_idx"]).item()))))
        # Repacking expects every declared optional history key, including legacy keys.
        for name in (
            "static_image_emb",
            "static_pos_emb",
            "static_state_emb",
            "static_mask",
            "recur_image_emb",
            "recur_pos_emb",
            "recur_state_emb",
            "recur_mask",
        ):
            data.setdefault(name, None)

        data["actions"] = data["actions"][: self.action_horizon]

        # During online evaluation, the ground-truth subgoal may change earlier than when it was recorded.
        # To make the model robust to this temporal shift and avoid train/test distribution mismatch,
        # we randomly sample from either subgoal or subgoal_online (early change).
        auxiliary_config = (
            self.history_config.perceptual_memory.get("auxiliary_subgoal", {})
            if self.history_config is not None and self.history_config.representation_type == "perceptual"
            else {}
        )
        uses_subgoal_teacher = bool(auxiliary_config.get("enabled", False))
        if (
            self.history_config is not None
            and (
                (
                    self.history_config.representation_type == "symbolic"
                    and self.history_config.symbolic_memory.type in ["simple_subgoal", "grounded_subgoal"]
                )
                or uses_subgoal_teacher
            )
            and random.random() < 0.5
        ):
            data["simple_subgoal"] = data["simple_subgoal_online"]
            data["grounded_subgoal"] = data["grounded_subgoal_online"]
        data.pop("simple_subgoal_online")
        data.pop("grounded_subgoal_online")

        if self.history_config is not None and self.history_config.representation_type == "symbolic":
            data["grounded_subgoal"] = self.add_grounding_augmentation(data["grounded_subgoal"], noise_range=8)
            data["simple_subgoal"] = self.add_grounding_augmentation(data["simple_subgoal"], noise_range=8)

        if self.history_config is not None:
            # use history
            epis_idx = data["epis_idx"].item()
            step_idx = data["step_idx"].item()
            exec_start_idx = data["exec_start_idx"].item()

            if self.history_config.representation_type == "perceptual":
                if self.history_config.perceptual_memory.type == "token_dropping":
                    (
                        static_img_emb,
                        static_pos_emb,
                        static_state_emb,
                        static_mask,  # >=64
                    ) = self.prepare_token_drop(epis_idx, step_idx)
                elif self.history_config.perceptual_memory.type == "event_protected":
                    (
                        static_img_emb,
                        static_pos_emb,
                        static_state_emb,
                        static_mask,
                    ) = self.prepare_event_protected_sampling(epis_idx, step_idx)
                elif self.history_config.perceptual_memory.type == "learned_compression":
                    (
                        static_img_emb,
                        static_pos_emb,
                        static_state_emb,
                        static_mask,
                    ) = self.prepare_learned_compression_sampling(epis_idx, step_idx)
                elif self.history_config.perceptual_memory.type == "bounded_coverage":
                    (
                        static_img_emb,
                        static_pos_emb,
                        static_state_emb,
                        static_mask,
                    ) = self.prepare_bounded_coverage_sampling(epis_idx, step_idx)
                else:
                    (
                        static_img_emb,
                        static_pos_emb,
                        static_state_emb,
                        static_mask,  # slow >=64, mid >=16,fast >=4
                    ) = self.prepare_frame_sampling(epis_idx, step_idx)

                data["static_image_emb"] = static_img_emb
                data["static_pos_emb"] = static_pos_emb
                data["static_state_emb"] = self._normalize_state(static_state_emb)
                data["static_mask"] = static_mask

            elif self.history_config.representation_type == "recurrent":
                recur_img_emb, recur_pos_emb, recur_state_emb, recur_mask = self.prepare_token_recurrent(
                    epis_idx, step_idx, exec_start_idx
                )

                data["recur_image_emb"] = recur_img_emb
                data["recur_pos_emb"] = recur_pos_emb
                data["recur_state_emb"] = self._normalize_state(recur_state_emb)
                data["recur_mask"] = recur_mask  # 1 ~ max_exec_steps

            elif self.history_config.representation_type in ("symbolic", "structured"):
                pass
            else:
                raise ValueError(f"Not supported representation type: {self.history_config.representation_type}")

        for key in [
            "static_image_emb",
            "static_pos_emb",
            "static_state_emb",
            "static_mask",
            "recur_image_emb",
            "recur_pos_emb",
            "recur_state_emb",
            "recur_mask",
            "simple_subgoal",
            "grounded_subgoal",
            "prompt",
        ]:
            if key not in data:
                data[key] = None

        return data
