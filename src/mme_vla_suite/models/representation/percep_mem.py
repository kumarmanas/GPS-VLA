import flax.nnx as nnx
import jax
import jax.numpy as jnp


import openpi.shared.array_typing as at
from mme_vla_suite.models.representation.mem_encoder import FeatureEncoder
from mme_vla_suite.models.representation.utils import kernel_init_out_proj


class PerceptualMemory(nnx.Module):
    def __init__(
        self,
        config,
        rngs: nnx.Rngs,
        dtype: at.DTypeLike = jnp.float32,
        task_input_dim: int | None = None,
    ):
        self.config = config
        self.dtype = dtype

        self.mem_type = config.perceptual_memory.type
        task_config = config.perceptual_memory.get("task_conditioning", {})
        self.task_conditioning = bool(task_config.get("enabled", False))
        self.task_gate_temperature = float(task_config.get("temperature", 4.0))
        self.stop_gradient_task_context = bool(task_config.get("stop_gradient_context", True))
        temporal_config = config.perceptual_memory.get("temporal_memory", {})
        self.use_temporal_memory = bool(temporal_config.get("enabled", False))
        self.use_subgoal_teacher = bool(temporal_config.get("subgoal_supervision", False))
        self.subgoal_teacher_weight = float(temporal_config.get("subgoal_loss_weight", 1e-4))
        self.subgoal_teacher_context = str(temporal_config.get("teacher_context", "full_prefix"))
        if self.subgoal_teacher_context not in {"full_prefix", "instruction", "reader"}:
            raise ValueError(f"Invalid subgoal teacher context: {self.subgoal_teacher_context}")
        if self.use_temporal_memory or self.use_subgoal_teacher:
            from mme_vla_suite.models.representation.temporal import SubgoalTeacher, TemporalMemory

            if self.use_temporal_memory:
                self.temporal_memory = TemporalMemory(rngs, output_width=config.memory_token_dim)
            if self.use_subgoal_teacher and self.subgoal_teacher_context != "reader":
                if task_input_dim is None:
                    raise ValueError("Subgoal teacher requires the policy prefix width")
                self.subgoal_teacher = SubgoalTeacher(
                    rngs, config.memory_token_dim, task_input_dim,
                    teacher_forcing=bool(temporal_config.get("teacher_forcing", True)),
                )

        self.feature_encoder = FeatureEncoder(
            rngs=rngs,
            dtype=dtype,
            image_input_dim=self.config.memory_feature.img.input_dim,
            pos_input_dim=self.config.memory_feature.pos.input_dim,
            state_input_dim=self.config.memory_feature.state.input_dim,
            pos_output_dim=self.config.memory_feature.pos.hidden_dim,
            state_output_dim=self.config.memory_feature.state.hidden_dim,
            ouput_dim_for_recur=None,
            output_dim_for_percep=self.config.memory_token_dim,
            use_pos_emb=self.config.use_pos_emb,
            use_state_emb=self.config.use_state_emb,
        )

        auxiliary_config = config.perceptual_memory.get("auxiliary_subgoal", {})
        self.use_auxiliary_subgoal = bool(auxiliary_config.get("enabled", False))
        self.auxiliary_subgoal_weight = float(auxiliary_config.get("weight", 0.1))
        if self.use_auxiliary_subgoal:
            if task_input_dim is None:
                raise ValueError("auxiliary_subgoal requires the language embedding width.")
            self.subgoal_projection = nnx.Linear(config.memory_token_dim, task_input_dim, rngs=rngs)

        reader_config = config.perceptual_memory.get("decision_reader", {})
        self.use_decision_reader = bool(reader_config.get("enabled", False))
        self.reader_report_statistics = bool(reader_config.get("report_statistics", False))
        if self.use_decision_reader:
            if task_input_dim is None:
                raise ValueError("decision_reader requires the policy prefix width.")
            from mme_vla_suite.models.compression.policy_compressor import Attention, LayerNorm

            count = int(reader_config.get("tokens", 64))
            depth = int(reader_config.get("depth", 4))
            heads = int(reader_config.get("heads", 8))
            width = config.memory_token_dim
            if min(count, depth, heads) <= 0 or width % heads:
                raise ValueError("Invalid decision_reader dimensions.")
            self.reader_queries = nnx.Param(jax.random.normal(rngs.params(), (count, width)) * 0.02)
            self.reader_state = nnx.Linear(config.memory_feature.state.input_dim, width, rngs=rngs)
            self.reader_prefix = [Attention(width, heads, rngs, context_dim=task_input_dim) for _ in range(depth)]
            self.reader_history = [Attention(width, heads, rngs) for _ in range(depth)]
            self.reader_self = [Attention(width, heads, rngs) for _ in range(depth)]
            self.reader_norm = [LayerNorm(width) for _ in range(depth)]
            self.reader_mlp_in = [nnx.Linear(width, width * 4, rngs=rngs) for _ in range(depth)]
            self.reader_mlp_out = [nnx.Linear(width * 4, width, rngs=rngs) for _ in range(depth)]
            self.reader_to_history = Attention(width, heads, rngs, zero_output=True)

        if self.subgoal_teacher_context == "reader":
            if not self.use_decision_reader or not self.use_subgoal_teacher:
                raise ValueError("Reader supervision requires both reader and subgoal teacher")
            # Initialize AFTER the reader so G/H use identical reader weights
            # with the same seed. A warm start restores all inherited perceptual-memory weights.
            self.subgoal_teacher = SubgoalTeacher(
                rngs, config.memory_token_dim, task_input_dim,
                teacher_forcing=bool(temporal_config.get("teacher_forcing", True)),
            )

        if self.task_conditioning:
            if task_input_dim is None:
                raise ValueError("task_input_dim is required for task-conditioned memory.")
            task_hidden_dim = int(task_config.get("hidden_dim", 256))
            if task_hidden_dim <= 0:
                raise ValueError("task-conditioning hidden_dim must be positive.")
            self.memory_task_key = nnx.Linear(
                self.config.memory_token_dim,
                task_hidden_dim,
                rngs=rngs,
                dtype=dtype,
            )
            self.instruction_task_key = nnx.Linear(
                task_input_dim,
                task_hidden_dim,
                rngs=rngs,
                dtype=dtype,
            )
            self.instruction_task_value = nnx.Linear(
                task_input_dim,
                self.config.memory_token_dim,
                rngs=rngs,
                dtype=dtype,
            )
            self.task_residual = nnx.Linear(
                self.config.memory_token_dim,
                self.config.memory_token_dim,
                rngs=rngs,
                dtype=dtype,
                kernel_init=kernel_init_out_proj,
            )

    def _calibrate_with_task(self, hidden_states, task_tokens, task_mask):
        if task_tokens is None or task_mask is None:
            raise ValueError("Task-conditioned memory requires token-level task embeddings and a mask.")
        if self.stop_gradient_task_context:
            task_tokens = jax.lax.stop_gradient(task_tokens)

        memory_key = self.memory_task_key(hidden_states)
        instruction_key = self.instruction_task_key(task_tokens)
        memory_key = memory_key * jax.lax.rsqrt(jnp.sum(jnp.square(memory_key), axis=-1, keepdims=True) + 1e-6)
        instruction_key = instruction_key * jax.lax.rsqrt(
            jnp.sum(jnp.square(instruction_key), axis=-1, keepdims=True) + 1e-6
        )
        compatibility = self.task_gate_temperature * jnp.einsum(
            "bsh,blh->bsl",
            memory_key,
            instruction_key,
        )
        compatibility = jnp.where(
            task_mask[:, None, :],
            compatibility,
            jnp.finfo(jnp.float32).min,
        )
        task_attention = jax.nn.softmax(compatibility, axis=-1)
        relevance = jax.nn.sigmoid(jnp.max(compatibility, axis=-1, keepdims=True))

        instruction_value = nnx.silu(self.instruction_task_value(task_tokens))
        matched_task = jnp.einsum("bsl,bld->bsd", task_attention, instruction_value)
        residual = self.task_residual(nnx.silu(hidden_states * matched_task))
        return hidden_states + relevance * residual

    def _read_for_decision(self, history, history_mask, decision_tokens, decision_mask, state):
        if decision_tokens is None or decision_mask is None or state is None:
            raise ValueError("decision_reader requires current image, instruction, and state.")
        queries = jnp.broadcast_to(self.reader_queries[None], (history.shape[0], *self.reader_queries.shape))
        state_width = self.config.memory_feature.state.input_dim
        queries = queries + self.reader_state(state[..., :state_width])[:, None, :]
        for prefix_attn, history_attn, self_attn, norm, mlp_in, mlp_out in zip(
            self.reader_prefix,
            self.reader_history,
            self.reader_self,
            self.reader_norm,
            self.reader_mlp_in,
            self.reader_mlp_out,
            strict=True,
        ):
            prefix_delta, _ = prefix_attn(queries, decision_tokens, decision_mask)
            history_delta, _ = history_attn(queries, history, history_mask)
            self_delta, _ = self_attn(queries, queries)
            queries = norm(queries + prefix_delta + history_delta + self_delta)
            queries = norm(queries + mlp_out(nnx.silu(mlp_in(queries))))
        return queries

    def subgoal_alignment_loss(self, memory, memory_mask, target_tokens, target_mask):
        """Cosine alignment used only as a training-time teacher objective."""
        memory_weight = memory_mask[..., None].astype(memory.dtype)
        target_weight = target_mask[..., None].astype(target_tokens.dtype)
        memory_mean = (memory * memory_weight).sum(1) / jnp.maximum(memory_weight.sum(1), 1)
        target_mean = (target_tokens * target_weight).sum(1) / jnp.maximum(target_weight.sum(1), 1)
        prediction = self.subgoal_projection(memory_mean)
        prediction = prediction / jnp.maximum(jnp.linalg.norm(prediction, axis=-1), 1e-6)[:, None]
        target_mean = jax.lax.stop_gradient(
            target_mean / jnp.maximum(jnp.linalg.norm(target_mean, axis=-1), 1e-6)[:, None]
        )
        return 1.0 - jnp.sum(prediction * target_mean, axis=-1)

    def grounded_subgoal_loss(self, memory, memory_mask, prefix, prefix_mask, targets, target_mask,
                              *, reader_tokens=None, reader_mask=None):
        if not self.use_subgoal_teacher:
            raise ValueError("Grounded subgoal supervision is disabled")
        if self.subgoal_teacher_context == "reader":
            if reader_tokens is None or reader_mask is None:
                raise ValueError("Reader supervision requires the action reader's latent tokens")
            memory, memory_mask = reader_tokens, reader_mask
            # The auxiliary head must go through the same reader as the action
            # residual: no direct full-history or image/instruction bypass.
            prefix, prefix_mask = prefix[:, :0], prefix_mask[:, :0]
        return self.subgoal_teacher(memory, memory_mask, jax.lax.stop_gradient(prefix),
                                    prefix_mask, targets, target_mask)

    def __call__(
        self,
        static_image_emb: at.Float[at.Array, "b l d1"],
        static_pos_emb: at.Float[at.Array, "b l d2"],
        static_state_emb: at.Float[at.Array, "b l d3"],
        task_tokens: at.Float[at.Array, "b lt d4"] | None = None,
        task_mask: at.Bool[at.Array, "b lt"] | None = None,
        decision_tokens: at.Float[at.Array, "b ld d5"] | None = None,
        decision_mask: at.Bool[at.Array, "b ld"] | None = None,
        current_state: at.Float[at.Array, "b ds"] | None = None,
        history_mask: at.Bool[at.Array, "b l"] | None = None,
        reader_scale=1.0,
        reader_history=None,
    ):
        # get memory tokens using feature encoder
        assert static_image_emb.shape[1] == self.config.budget

        hidden_states = self.feature_encoder.encode_perceptual_memory(
            static_image_emb, static_pos_emb, static_state_emb
        )
        if self.use_temporal_memory:
            if history_mask is None:
                raise ValueError("Temporal memory requires a history mask")
            hidden_states = self.temporal_memory(hidden_states, history_mask)

        if self.task_conditioning:
            hidden_states = self._calibrate_with_task(hidden_states, task_tokens, task_mask)

        stats = None
        if self.use_decision_reader:
            # Explicit, parameter-free diagnostic intervention. The donor only
            # changes the reader's history; the perceptual memory itself is left intact.
            reader_input, reader_input_mask = hidden_states, history_mask
            if reader_history is not None:
                donor_image, donor_position, donor_state, reader_input_mask = reader_history
                reader_input = self.feature_encoder.encode_perceptual_memory(
                    donor_image, donor_position, donor_state)
                if self.use_temporal_memory:
                    reader_input = self.temporal_memory(reader_input, reader_input_mask)
                if self.task_conditioning:
                    reader_input = self._calibrate_with_task(reader_input, task_tokens, task_mask)
            reader = self._read_for_decision(
                reader_input,
                reader_input_mask,
                decision_tokens,
                decision_mask,
                current_state,
            )
            reader_delta, _ = self.reader_to_history(hidden_states, reader, jnp.ones(reader.shape[:2], dtype=jnp.bool_))
            if self.reader_report_statistics:
                valid = history_mask[..., None].astype(hidden_states.dtype)
                denominator = jnp.maximum(valid.sum() * hidden_states.shape[-1], 1)
                stats = {
                    "reader_latent_rms": jnp.sqrt(jnp.mean(jnp.square(reader))),
                    "reader_delta_rms": jnp.sqrt(jnp.sum(jnp.square(reader_delta) * valid) / denominator),
                    "reader_base_rms": jnp.sqrt(jnp.sum(jnp.square(hidden_states) * valid) / denominator),
                }
            if self.subgoal_teacher_context == "reader":
                stats = {**(stats or {}), "subgoal_reader_tokens": reader,
                         "subgoal_reader_mask": jnp.ones(reader.shape[:2], dtype=jnp.bool_)}
            hidden_states = hidden_states + reader_scale * reader_delta

        return hidden_states, None, stats
