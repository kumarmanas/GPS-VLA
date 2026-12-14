from collections.abc import Sequence
import time
from typing import Any, TypeAlias

import jax
import jax.numpy as jnp
import numpy as np
from typing_extensions import override

from openpi import transforms as _transforms
from openpi.shared import array_typing as at
from openpi.shared import nnx_utils

from mme_vla_suite.models.integration.history_observation import HistAugObservation
from mme_vla_suite.models.integration.history_pi0 import HistoryPi0
from mme_vla_suite.shared.mem_buffer import MemoryBuffer, MemoryBufferRecurrent
from mme_vla_suite.shared.bounded_retention import BoundedCoverageBuffer

class MME_VLA_Policy:
    def __init__(
        self,
        model: HistoryPi0,
        *,
        seed: int = 42,
        transforms: Sequence[_transforms.DataTransformFn] = (),
        output_transforms: Sequence[_transforms.DataTransformFn] = (),
        sample_kwargs: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        norm_stats: dict[str, _transforms.NormStats] | None = None,
        use_quantiles: bool = False,
    ):
        self._model = model
        self._seed = seed
        self._input_transform = _transforms.compose(transforms)
        self._output_transform = _transforms.compose(output_transforms)
        self._sample_kwargs = sample_kwargs or {}
        self._metadata = metadata or {}

        self._sample_actions = nnx_utils.module_jit(model.sample_actions)
        self._vision_encode = nnx_utils.module_jit(model.vision_encode)
        
        
        self.config = model.history_config
        self._fact_runtime = None
        if self.config is not None and self.config.get("structured_memory") is not None:  # symbolic memory
            from mme_vla_suite.symbolic_memory.runtime import SymbolicMemoryRuntime

            self._fact_runtime = SymbolicMemoryRuntime(blank=bool(self.config.structured_memory.get("blank", False))
                                               or not bool(self.config.structured_memory.get("records_at_inference", True)),
                                               records_mode=str(self.config.structured_memory.get("records_mode", "full")))
        self.mem_buffer = None
        self._learned_compressor_runtime = None
        
        self.state_norm_stats = norm_stats['state']
        self.use_quantiles = use_quantiles
        
        self.reset()
        
    
    def _prepare_mem_buffer(self):
        if self.config is None or self.config.representation_type in ("symbolic", "structured"):
            self.mem_buffer = None
        elif self.config.representation_type == "recurrent":
            self.mem_buffer = MemoryBufferRecurrent(
                num_views=self.config.num_views,
                img_emb_dim=self.config.memory_feature.img.input_dim,
                pos_emb_dim=self.config.memory_feature.pos.input_dim,
                state_emb_dim=self.config.memory_feature.state.input_dim,
                input_obs_horizon=self.config.streaming_obs_horizon,
                max_recur_steps=self.config.recurrent_memory.max_recur_steps,
                max_video_steps=self.config.recurrent_memory.max_pretraj_steps,
                prepare_buffer=True, vision_enc_fn=self._vision_encode,
            )
        else:
            learned_compress_fn = None
            if self.config.perceptual_memory.type in {"learned_compression", "bounded_coverage"}:
                from mme_vla_suite.models.compression import LearnedTokenCompressorRuntime

                if self._learned_compressor_runtime is None:
                    self._learned_compressor_runtime = LearnedTokenCompressorRuntime(
                        self.config.perceptual_memory.compressor_checkpoint
                    )
                required_tokens = max(
                    self.config.perceptual_memory.recent_tokens_per_image,
                    self.config.perceptual_memory.history_tokens_per_image,
                )
                if self._learned_compressor_runtime.max_tokens < required_tokens:
                    raise ValueError(
                        "Learned compressor does not provide enough prefix tokens: "
                        f"checkpoint={self._learned_compressor_runtime.max_tokens}, "
                        f"required={required_tokens}."
                    )
                learned_compress_fn = self._learned_compressor_runtime
            if self.config.perceptual_memory.type == "bounded_coverage":
                self.mem_buffer = BoundedCoverageBuffer(
                    num_views=self.config.num_views,
                    img_emb_dim=self.config.memory_feature.img.input_dim,
                    pos_emb_dim=self.config.memory_feature.pos.input_dim,
                    state_emb_dim=self.config.memory_feature.state.input_dim,
                    capacity=int(self.config.perceptual_memory.coverage_frames),
                    tokens_per_image=int(self.config.perceptual_memory.history_tokens_per_image),
                    vision_enc_fn=self._vision_encode,
                    learned_compress_fn=learned_compress_fn,
                )
                return
            self.mem_buffer = MemoryBuffer(
                num_views=self.config.num_views,
                img_emb_dim=self.config.memory_feature.img.input_dim,
                pos_emb_dim=self.config.memory_feature.pos.input_dim,
                state_emb_dim=self.config.memory_feature.state.input_dim,
                compute_token_drop_score = self.config.perceptual_memory.type in {
                    "token_dropping",
                    "event_protected",
                },
                token_drop_stride=self.config.streaming_obs_horizon // 2,
                prepare_buffer=True, vision_enc_fn=self._vision_encode,
                learned_compress_fn=learned_compress_fn,
            )

    @override
    def infer(self, obs: dict) -> dict:
        if self.config is not None and self.config.representation_type not in ("symbolic", "structured"):
            assert len(self.mem_buffer._history_feats) > 0, \
                "history feats is empty, add buffer first"
                                        
        inputs = jax.tree.map(lambda x: x, obs)
        fact_trace = None
        if self._fact_runtime is not None:
            packed, fact_trace = self._fact_runtime.infer_inputs(obs)
            inputs.update(packed)
        for key in ("memory_episode", "memory_prefix_frame", "memory_exec_start", "memory_updates", "memory_active_entities",
                    "memory_evidence_features", "memory_evidence_crops"):
            inputs.pop(key, None)  # recognizer protocol fields are consumed above, never model inputs
        inputs = self._prepare_history(inputs)
        inputs = self._input_transform(inputs)
        observation = HistAugObservation.from_dict(
            jax.tree.map(lambda x: jnp.asarray(x)[np.newaxis, ...], inputs)
        )
        self._rng, sample_rng = jax.random.split(self._rng)
    
        start_time = time.monotonic()
        outputs = {
            "state": observation.state,
            "actions": self._sample_actions(sample_rng, observation, **self._sample_kwargs),
        }
        model_time = time.monotonic() - start_time
        outputs = jax.tree.map(lambda x: np.asarray(x[0, ...]), outputs)      
        outputs = self._output_transform(outputs)
        outputs["infer_time_ms"] = model_time * 1000
        if fact_trace is not None:
            outputs["memory_trace"] = fact_trace
        
        return outputs
    
    @override
    def reset(self) -> None:
        if self._fact_runtime is not None:
            self._fact_runtime.reset()
        del self.mem_buffer
        self._prepare_mem_buffer()
        self.step_idx = -1  
        self.exec_start_idx = 0
        self._rng = jax.random.key(self._seed)
            
    
    def add_buffer(self, obs: dict) -> None:
        if self.mem_buffer is None:
            return
        images = obs["images"]
        states = obs["state"]
        if obs.get("exec_start_idx", 0) > 0: # has video
            self.exec_start_idx = obs["exec_start_idx"]
        
        step_idx_list = list(range(self.step_idx+1, self.step_idx + len(images) + 1))
        self.mem_buffer.add_buffer(images, states, step_idx_list)
        self.step_idx += len(images)

    def _normalize_state(self, state):
        if self.use_quantiles:
            return (state - self.state_norm_stats.q01) / (self.state_norm_stats.q99 - self.state_norm_stats.q01 + 1e-6) * 2.0 - 1.0
        else:
            return (state - self.state_norm_stats.mean) / (self.state_norm_stats.std + 1e-6)

    def _prepare_history(self, inputs: dict) -> dict:
        if self.config is None or self.config.representation_type in ("symbolic", "structured"):
            return inputs

        if self.config.representation_type == "recurrent":
            history_feats_gather_fn = self.mem_buffer.default_history_feats_gather_fn
            recur_image_emb, recur_pos_emb, recur_state_emb, recur_mask = \
                self.mem_buffer.prepare_token_recurrent(
                    self.step_idx, self.exec_start_idx, history_feats_gather_fn)
            inputs["recur_image_emb"] = recur_image_emb
            inputs["recur_pos_emb"] = recur_pos_emb
            inputs["recur_state_emb"] = self._normalize_state(recur_state_emb)
            inputs["recur_mask"] = recur_mask
        elif self.config.representation_type == "perceptual":
            history_feats_gather_fn = (
                self.mem_buffer.default_history_feats_gather_fn
                if self.config.perceptual_memory.type != "bounded_coverage" else None
            )
            token_budget = self.config.budget
            
            if self.config.perceptual_memory.type == "token_dropping":
                static_image_emb, static_pos_emb, static_state_emb, static_mask = \
                    self.mem_buffer.prepare_token_dropping(
                        self.step_idx, token_budget, history_feats_gather_fn)
            elif self.config.perceptual_memory.type == "event_protected":
                event_config = self.config.perceptual_memory
                static_image_emb, static_pos_emb, static_state_emb, static_mask = \
                    self.mem_buffer.prepare_event_protected_sampling(
                        self.step_idx,
                        token_budget,
                        history_feats_gather_fn,
                        anchor_frames=event_config.anchor_frames,
                        anchor_tokens_per_image=event_config.anchor_tokens_per_image,
                        recent_frames=event_config.recent_frames,
                        recent_tokens_per_image=event_config.recent_tokens_per_image,
                        history_frames=event_config.history_frames,
                        history_tokens_per_image=event_config.history_tokens_per_image,
                    )
            elif self.config.perceptual_memory.type == "learned_compression":
                memory_config = self.config.perceptual_memory
                static_image_emb, static_pos_emb, static_state_emb, static_mask = \
                    self.mem_buffer.prepare_learned_compression_sampling(
                        self.step_idx,
                        token_budget,
                        history_feats_gather_fn,
                        recent_frames=memory_config.recent_frames,
                        recent_tokens_per_image=memory_config.recent_tokens_per_image,
                        history_frames=memory_config.history_frames,
                        history_tokens_per_image=memory_config.history_tokens_per_image,
                        time_encoding=memory_config.get("time_encoding", "absolute"),
                        temporal_base=memory_config.get("temporal_base", 10_000.0),
                        age_base=memory_config.get("age_base", None),
                    )
            elif self.config.perceptual_memory.type == "bounded_coverage":
                memory_config = self.config.perceptual_memory
                static_image_emb, static_pos_emb, static_state_emb, static_mask = \
                    self.mem_buffer.prepare_learned_compression_sampling(
                        self.step_idx,
                        token_budget,
                        time_encoding=memory_config.get("time_encoding", "absolute"),
                        temporal_base=memory_config.get("temporal_base", 10_000.0),
                        age_base=memory_config.get("age_base", None),
                    )
            else:
                token_per_image = self.config.token_per_image
                static_image_emb, static_pos_emb, static_state_emb, static_mask = \
                    self.mem_buffer.prepare_frame_sampling(
                        self.step_idx, token_budget, token_per_image, history_feats_gather_fn)
            
            inputs["static_image_emb"] = static_image_emb
            inputs["static_pos_emb"] = static_pos_emb
            inputs["static_state_emb"] = self._normalize_state(static_state_emb)
            inputs["static_mask"] = static_mask
            if bool(self.config.perceptual_memory.get("blank_content", False)):
                # Test-time intervention: the perceptual memory keeps its slots, mask and time
                # stamps but carries no visual or state content. The current camera image still reaches the VLM.
                inputs["static_image_emb"] = static_image_emb * 0
                inputs["static_state_emb"] = inputs["static_state_emb"] * 0
        else:
            raise ValueError(f"Not supported representation type: {self.config.representation_type}")
        
    
        return inputs

    @property
    def metadata(self) -> dict[str, Any]:
        return self._metadata
