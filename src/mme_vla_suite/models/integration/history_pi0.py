import dataclasses
import logging
import os
from typing import Any

import einops
import flax.nnx as nnx
import flax.nnx.bridge as nnx_bridge
import jax
import jax.numpy as jnp
from typing_extensions import override

from openpi.models.model import Actions
from openpi.models.model import BaseModel
from openpi.models.pi0_config import Pi0Config
from openpi.models.pi0 import posemb_sincos
import openpi.models.siglip as _siglip
import openpi.shared.array_typing as at
import openpi.shared.nnx_utils as nnx_utils

from mme_vla_suite.models.integration.history_observation import (
    HistAugObservation,
    preprocess_observation,
)
from mme_vla_suite.models.integration import history_gemma as _gemma
from mme_vla_suite.models.config.utils import get_history_config


logger = logging.getLogger("history-pi0")



def make_attn_mask(input_mask, mask_ar, mask_na=None):
    """Adapted from pi0.py

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` bool[?B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    mask_na: bool[B, N]
       [[0 0 0 1 1 1 0 0 0 ...]]: The 1s tokens can not attend to the first three 0s.
       this is used for vision tokens not attend to memory tokens, but action tokens can

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: bool[?B, N] mask that's true where previous tokens cannot depend on
        it and false where it shares the same attention mask as the previous token.
    """
    mask_ar = jnp.broadcast_to(mask_ar, input_mask.shape)
    cumsum = jnp.cumsum(mask_ar, axis=1)
    attn_mask = cumsum[:, None, :] <= cumsum[:, :, None]
    valid_mask = input_mask[:, None, :] * input_mask[:, :, None]
    if mask_na is not None:
        mask_na = jnp.broadcast_to(mask_na, input_mask.shape)
        mask_not_attend = jnp.logical_and(
            jnp.logical_or(mask_na[:, None, :], mask_na[:, :, None]),
            einops.repeat(jnp.cumsum(mask_na, axis=1) <= 0, "b k -> b s k", s=mask_na.shape[1]),
        )
        # print(mask_not_attend)
        return jnp.where(mask_not_attend, False, jnp.logical_and(attn_mask, valid_mask))
    else:
        return jnp.logical_and(attn_mask, valid_mask)


@dataclasses.dataclass(frozen=True)
class HistoryPi0Config(Pi0Config):
    # paligemma_variant: _gemma.Variant = "gemma_2b_lora"
    # action_expert_variant: _gemma.Variant = "gemma_300m"
    memory_expert_variant: _gemma.Variant = "gemma_150m"

    use_history: bool = False  # Use history or not
    history_config: str | None = None  # history config
    max_token_len: int = 64

    @override
    def create(self, rng: at.KeyArrayLike) -> "HistoryPi0":
        # Load the history config if it's specified
        if self.history_config is not None:
            loaded_config = get_history_config(self.history_config)
            # Create a new config with the loaded history config
            config_with_loaded_history = dataclasses.replace(self, history_config=loaded_config)

            max_token_len = self.max_token_len
            if loaded_config.representation_type == "symbolic":
                if loaded_config.symbolic_memory.type in ["simple_subgoal", "grounded_subgoal"]:
                    max_token_len *= 2
                else:
                    raise ValueError(f"Not supported symbolic memory type: {loaded_config.symbolic_memory.type}")
                config_with_loaded_history = dataclasses.replace(
                    config_with_loaded_history, max_token_len=max_token_len
                )
                print("symbolic_memory_type: ", loaded_config.symbolic_memory.type)

            print("max_token_len: ", config_with_loaded_history.max_token_len)

            return HistoryPi0(config_with_loaded_history, rngs=nnx.Rngs(rng))
        else:
            return HistoryPi0(self, rngs=nnx.Rngs(rng))

    def inputs_spec(self, *, batch_size: int = 1) -> tuple[HistAugObservation, Actions]:
        if self.use_history and isinstance(self.history_config, str):
            return dataclasses.replace(self, history_config=get_history_config(self.history_config)).inputs_spec(
                batch_size=batch_size)
        base_obs_spec, action_spec = super().inputs_spec(batch_size=batch_size)
        with at.disable_typechecking():
            if not self.use_history:
                observation_spec = base_obs_spec  # basic pi0
            else:
                if self.history_config.representation_type == "structured":
                    from mme_vla_suite.shared.structured_memory import empty_memory

                    observation_spec = HistAugObservation.from_base_obs(
                        base_obs_spec, **{name: jax.ShapeDtypeStruct((batch_size, *value.shape), value.dtype)
                                         for name, value in empty_memory().items()},
                    )
                elif self.history_config.representation_type == "symbolic":
                    observation_spec = HistAugObservation.from_base_obs(
                        base_obs_spec,
                        symbolic_tokenized_prompt=jax.ShapeDtypeStruct([batch_size, self.max_token_len], jnp.int32),
                        symbolic_tokenized_prompt_mask=jax.ShapeDtypeStruct([batch_size, self.max_token_len], bool),
                    )
                elif self.history_config.representation_type == "perceptual":
                    extra_spec = {}
                    if self.history_config.get("structured_memory") is not None:  # symbolic records
                        from mme_vla_suite.shared.structured_memory import empty_memory

                        extra_spec.update({name: jax.ShapeDtypeStruct((batch_size, *value.shape), value.dtype)
                                         for name, value in empty_memory().items()})
                    observation_spec = HistAugObservation.from_base_obs(
                        base_obs_spec,
                        **extra_spec,
                        static_image_emb=jax.ShapeDtypeStruct(
                            [
                                batch_size,
                                self.history_config.budget,
                                self.history_config.memory_feature.img.input_dim,
                            ],
                            jnp.float32,
                        ),
                        static_mask=jax.ShapeDtypeStruct(
                            [batch_size, self.history_config.budget],
                            jnp.bool_,
                        ),
                        static_pos_emb=jax.ShapeDtypeStruct(
                            [
                                batch_size,
                                self.history_config.budget,
                                self.history_config.memory_feature.pos.input_dim,
                            ],
                            jnp.float32,
                        ),
                        static_state_emb=jax.ShapeDtypeStruct(
                            [
                                batch_size,
                                self.history_config.budget,
                                self.history_config.memory_feature.state.input_dim,
                            ],
                            jnp.float32,
                        ),
                        aux_subgoal_tokens=(
                            jax.ShapeDtypeStruct([batch_size, 128], jnp.int32)
                            if self.history_config.perceptual_memory.get("temporal_memory", {}).get("subgoal_supervision", False)
                            else None
                        ),
                        aux_subgoal_mask=(
                            jax.ShapeDtypeStruct([batch_size, 128], jnp.bool_)
                            if self.history_config.perceptual_memory.get("temporal_memory", {}).get("subgoal_supervision", False)
                            else None
                        ),
                    )
                elif self.history_config.representation_type == "recurrent":
                    observation_spec = HistAugObservation.from_base_obs(
                        base_obs_spec,
                        recur_image_emb=jax.ShapeDtypeStruct(
                            [
                                batch_size,
                                self.history_config.recurrent_memory.max_recur_steps,
                                self.history_config.num_views,
                                self.history_config.token_per_image,
                                self.history_config.memory_feature.img.input_dim,
                            ],
                            jnp.float32,
                        ),
                        recur_mask=jax.ShapeDtypeStruct(
                            [
                                batch_size,
                                self.history_config.recurrent_memory.max_recur_steps,
                            ],
                            jnp.bool_,
                        ),
                        recur_pos_emb=jax.ShapeDtypeStruct(
                            [
                                batch_size,
                                self.history_config.recurrent_memory.max_recur_steps,
                                self.history_config.num_views,
                                self.history_config.token_per_image,
                                self.history_config.memory_feature.pos.input_dim,
                            ],
                            jnp.float32,
                        ),
                        recur_state_emb=jax.ShapeDtypeStruct(
                            [
                                batch_size,
                                self.history_config.recurrent_memory.max_recur_steps,
                                self.history_config.memory_feature.state.input_dim,
                            ],
                            jnp.float32,
                        ),
                    )

                else:
                    raise ValueError(f"Not supported representation type: {self.history_config.representation_type}")

        return observation_spec, action_spec

    def get_freeze_filter(self) -> nnx.filterlib.Filter:
        """Returns the freeze filter based on the model config."""
        filters = []
        has_lora = False
        gemma_params_filter = nnx_utils.PathRegex(".*llm.*")
        action_expert_params_filter = nnx_utils.PathRegex(".*llm.*_1.*")
        if "lora" in self.paligemma_variant:
            filters.append(
                gemma_params_filter,
            )
            if "lora" not in self.action_expert_variant:
                # If only freeze gemma params, exclude action expert params.
                filters.append(
                    nnx.Not(action_expert_params_filter),
                )
            has_lora = True
        elif "lora" in self.action_expert_variant:
            filters.append(
                action_expert_params_filter,
            )
            has_lora = True

        if has_lora:
            # If any lora is used, exclude all lora params and mem params
            filters.extend(
                [
                    nnx.Not(nnx_utils.PathRegex(".*lora.*")),
                    nnx.Not(nnx_utils.PathRegex(".*mem.*")),
                ]
            )
            return nnx.Any(nnx.All(*filters), nnx_utils.PathRegex(".*img.*"))
        else:
            return nnx.Any(nnx_utils.PathRegex(".*img.*"))


class HistoryPi0(BaseModel):
    def __init__(self, config: HistoryPi0Config, rngs: nnx.Rngs):
        super().__init__(config.action_dim, config.action_horizon, config.max_token_len)
        self.pi05 = config.pi05
        paligemma_config = _gemma.get_config(config.paligemma_variant)
        action_expert_config = _gemma.get_config(config.action_expert_variant)

        self.config = config
        self.use_history = config.use_history
        self.color_only_train_aug = False

        if self.use_history:
            self.history_config = config.history_config
            self.integration_type = config.history_config.integration_type
            facts = config.history_config.get("structured_memory")
            if facts is not None and int(facts.get("schema", 4)) != 4:
                raise ValueError("Only the record schema 4 (see mme_vla_suite.symbolic_memory.interface) is supported")
            # Symbolic records beside the perceptual memory: Reader tokens join the prefix, not the memory sequence.
            self.has_symbolic_memory = config.history_config.representation_type == "perceptual" and facts is not None
            self.representation_type = config.history_config.representation_type
            if self.representation_type == "perceptual":
                self.color_only_train_aug = bool(
                    config.history_config.perceptual_memory.get("temporal_memory", {}).get("color_only_augmentation", False)
                )
            assert self.integration_type in ["context", "modulation", "expert"]
            assert self.representation_type in ["perceptual", "recurrent", "symbolic", "structured"]

            if self.representation_type == "structured":
                if self.integration_type != "context":
                    raise ValueError("Structured memory requires jointly trained prefix conditioning")
                options = self.history_config.structured_memory
                self.color_only_train_aug = True  # preserve the relationship to cached evidence crops
                from mme_vla_suite.symbolic_memory.reader import ConceptMemoryReader

                self.mem_encoder = ConceptMemoryReader(paligemma_config.width, rngs=rngs)
            elif self.representation_type == "perceptual":
                from mme_vla_suite.models.representation.percep_mem import (
                    PerceptualMemory,
                )

                self.mem_encoder = PerceptualMemory(
                    config=self.history_config,
                    rngs=rngs,
                    dtype=config.dtype,
                    task_input_dim=paligemma_config.width,
                )
                facts = self.history_config.get("structured_memory")
                if self.has_symbolic_memory:
                    # GPS-VLA: the perceptual memory modulates the action expert; the symbolic-memory Reader puts one
                    # prefix token per Writer record next to the images and language.
                    if self.integration_type != "modulation":
                        raise ValueError("Perceptual + symbolic memory requires the modulation integration")
                    from mme_vla_suite.symbolic_memory.reader import ConceptMemoryReader

                    self.concept_reader = ConceptMemoryReader(paligemma_config.width, rngs=rngs)
                    if bool(facts.get("goal_marker", False)):
                        # Goal marker: one learned vector per goal predicate, added to the front-image
                        # tokens under the cell of each executable-frontier goal record (symbolic_memory.reader
                        # .goal_marker_weights), so a correct record points at the image patch the policy must act
                        # on. Zero at init: the model starts exactly as the checkpoint it continues.
                        from mme_vla_suite.symbolic_memory.interface import FIELD_SIZES

                        self.goal_marker = nnx.Embed(FIELD_SIZES[1], paligemma_config.width,
                                                     embedding_init=jax.nn.initializers.zeros, rngs=rngs)
            elif self.representation_type == "recurrent":
                from mme_vla_suite.models.representation.recur_mem import (
                    RecurrentMemory,
                )

                self.mem_encoder = RecurrentMemory(
                    config=self.history_config,
                    rngs=rngs,
                    dtype=config.dtype,
                )
            elif self.representation_type == "symbolic":
                self.integration_type = None  # if symbolic, we only use it as languge input
            else:
                raise ValueError(f"Not supported representation type: {self.representation_type}")

            print(
                f"====== Using History, Representation Type: {self.representation_type} , Integration Type: {self.integration_type} ======"
            )
            if self.representation_type == "perceptual":
                print(f"Perceptual Memory using {self.history_config.perceptual_memory.type} type\n")
            elif self.representation_type == "recurrent":
                print(f"Recurrent Memory using {self.history_config.recurrent_memory.type} type\n")
            else:
                print("\n")

            if self.integration_type == "expert":
                memory_expert_config = _gemma.get_config(config.memory_expert_variant)
                llm = nnx_bridge.ToNNX(
                    _gemma.Module(
                        configs=[
                            memory_expert_config,
                            paligemma_config,
                            action_expert_config,
                        ],
                        embed_dtype=config.dtype,
                        adarms=config.pi05,
                        integration_type=self.integration_type,
                    )
                )
                llm.lazy_init(
                    rngs=rngs,
                    method="init",
                    use_adarms=([False, False, True] if config.pi05 else [False, False, False]),
                    mem_mods=[False, False, False],
                )
            else:
                llm = nnx_bridge.ToNNX(
                    _gemma.Module(
                        configs=[paligemma_config, action_expert_config],
                        embed_dtype=config.dtype,
                        adarms=config.pi05,
                        integration_type=self.integration_type,
                    )
                )
                llm.lazy_init(
                    rngs=rngs,
                    method="init",
                    use_adarms=[False, True] if config.pi05 else [False, False],
                    mem_mods=[False, True] if self.integration_type == "modulation" else [False, False],
                )

        else:
            # safe setting
            self.history_config = self.integration_type = self.representation_type = None

            llm = nnx_bridge.ToNNX(
                _gemma.Module(
                    configs=[paligemma_config, action_expert_config],
                    embed_dtype=config.dtype,
                    adarms=config.pi05,
                    integration_type=self.integration_type,
                )
            )
            llm.lazy_init(
                rngs=rngs,
                method="init",
                use_adarms=[False, True] if config.pi05 else [False, False],
                mem_mods=[False, False],
            )

        img = nnx_bridge.ToNNX(
            _siglip.Module(
                num_classes=paligemma_config.width,
                variant="So400m/14",
                pool_type="none",
                scan=True,
                dtype_mm=config.dtype,
            )
        )
        img.lazy_init(next(iter(config.fake_obs().images.values())), train=False, rngs=rngs)

        self.PaliGemma = nnx.Dict(llm=llm, img=img)
        self.action_in_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)

        if config.pi05:
            self.time_mlp_in = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        else:
            self.state_proj = nnx.Linear(config.action_dim, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_in = nnx.Linear(2 * action_expert_config.width, action_expert_config.width, rngs=rngs)
            self.action_time_mlp_out = nnx.Linear(action_expert_config.width, action_expert_config.width, rngs=rngs)
        self.action_out_proj = nnx.Linear(action_expert_config.width, config.action_dim, rngs=rngs)
        if getattr(self, "has_symbolic_memory", False) and bool(
                (self.history_config.get("structured_memory") or {}).get("goal_cell_loss", False)):
            # Goal-cell auxiliary loss: the action expert's first action-token output must predict
            # the front-image patch under the executable-frontier goal record (training only). The traced
            # evaluations show the record-dependent failures happen with a correct record and a wrong first pick,
            # i.e. the expert does not read the record; this makes reading it part of the training signal.
            from mme_vla_suite.symbolic_memory.reader import PATCHES

            self.goal_cell_head = nnx.Linear(action_expert_config.width, PATCHES, rngs=rngs)
            self.goal_cell_weight = float(self.history_config.structured_memory.get("goal_cell_weight", 0.1))

        # This attribute gets automatically set by model.train() and model.eval().
        self.deterministic = True

    @at.typecheck
    def embed_memory(self, obs: HistAugObservation, decision_tokens=None, decision_mask=None,
                     *, reader_scale=1.0, reader_history=None):
        if self.representation_type == "perceptual":
            task_tokens = None
            task_mask = None
            task_config = self.history_config.perceptual_memory.get("task_conditioning", {})
            if bool(task_config.get("enabled", False)):
                if obs.tokenized_prompt is None or obs.tokenized_prompt_mask is None:
                    raise ValueError("Task-conditioned perceptual memory requires tokenized prompts.")
                task_tokens = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
                task_mask = obs.tokenized_prompt_mask
            static_image_emb, static_state_emb = obs.static_image_emb, obs.static_state_emb
            if bool(self.history_config.perceptual_memory.get("blank_content", False)):
                # Symbolic-memory-only ablation (gps_vla_symbolic_only): the perceptual memory keeps its slots,
                # mask and time stamps but carries no visual or state content, in training and at inference; the same
                # zeroing as the serving flag perceptual_memory.blank_content (policies/policy.py). Default off.
                static_image_emb = jnp.zeros_like(static_image_emb)
                static_state_emb = None if static_state_emb is None else jnp.zeros_like(static_state_emb)
            tokens, _, stats = self.mem_encoder(
                static_image_emb,
                obs.static_pos_emb,
                static_state_emb,
                task_tokens=task_tokens,
                task_mask=task_mask,
                decision_tokens=decision_tokens,
                decision_mask=decision_mask,
                current_state=obs.state,
                history_mask=obs.static_mask,
                reader_scale=reader_scale,
                reader_history=reader_history,
            )
            input_mask = obs.static_mask
            ar_mask = [False] * tokens.shape[1]
            na_mask = [False] * tokens.shape[1]
        elif self.representation_type == "recurrent":
            (tokens, input_mask), _, stats = self.mem_encoder(
                obs.recur_image_emb, obs.recur_mask, obs.recur_pos_emb, obs.recur_state_emb
            )
            ar_mask = [False] * tokens.shape[1]
            na_mask = [False] * tokens.shape[1]
        else:
            tokens = None
            input_mask = None
            ar_mask = None
            na_mask = None
            stats = None
        return tokens, input_mask, ar_mask, na_mask, stats

    @at.typecheck
    def embed_prefix(
        self, obs: HistAugObservation, memory_rng: at.KeyArrayLike | None = None, record_keep=None
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Bool[at.Array, " s"],
        Any | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        na_mask = []

        if self.integration_type == "context" and self.representation_type != "structured":
            (
                mem_tokens,
                mem_input_mask,
                mem_ar_mask,
                mem_na_mask,
                stats,
            ) = self.embed_memory(obs)
            if mem_tokens is not None:
                tokens.append(mem_tokens)
                input_mask.append(mem_input_mask)
                ar_mask += mem_ar_mask
                na_mask += mem_na_mask
        else:
            stats = None

        front_index = None  # position of the front-camera tokens in `tokens` (goal marker)
        # embed images
        for i, name in enumerate(obs.images):
            image_tokens, _ = self.PaliGemma.img(obs.images[name], train=False)

            if name.startswith("base") and front_index is None:
                front_index = len(tokens)
            tokens.append(image_tokens)
            input_mask.append(
                einops.repeat(
                    obs.image_masks[name],
                    "b -> b s",
                    s=image_tokens.shape[1],
                )
            )
            # image tokens attend to each other
            if i == 0:
                ar_mask += [True] + ([False] * (image_tokens.shape[1] - 1))
            else:
                ar_mask += [False] * image_tokens.shape[1]
            na_mask += [True] * image_tokens.shape[1]

        # add language (aka tokenized inputs)
        if self.use_history and self.representation_type == "symbolic":
            tokenized_inputs = self.PaliGemma.llm(obs.symbolic_tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.symbolic_tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
            na_mask += [False] * tokenized_inputs.shape[1]

        elif obs.tokenized_prompt is not None:
            tokenized_inputs = self.PaliGemma.llm(obs.tokenized_prompt, method="embed")
            tokens.append(tokenized_inputs)
            input_mask.append(obs.tokenized_prompt_mask)
            # full attention between image and language inputs
            ar_mask += [False] * tokenized_inputs.shape[1]
            na_mask += [False] * tokenized_inputs.shape[1]

        if self.representation_type == "structured" or getattr(self, "has_symbolic_memory", False):
            from mme_vla_suite.shared.structured_memory import STRUCTURED_FIELDS

            if any(getattr(obs, name) is None for name in STRUCTURED_FIELDS):
                raise ValueError("Structured memory inputs are missing; supply the audited recognizer/cache output")
            full_fact_mask = obs.fact_mask  # before record dropout (goal_cell_target_full_records)
            if memory_rng is not None:
                options = self.history_config.structured_memory
                drop_rng, noise_rng = jax.random.split(jax.random.fold_in(memory_rng, 90))
                keep = jax.random.bernoulli(drop_rng, 1 - float(options.get("record_dropout", 0.15)),
                                            obs.fact_mask.shape)
                numeric = obs.fact_numeric.at[..., 6].add(
                    float(options.get("confidence_noise", 0.1)) * jax.random.normal(noise_rng, obs.fact_mask.shape))
                numeric = numeric.at[..., 6].set(jnp.clip(numeric[..., 6], 0, 1))
                obs = dataclasses.replace(obs, fact_mask=obs.fact_mask & keep, fact_numeric=numeric)
            if int(self.history_config.structured_memory.get("schema", 1)) == 4:  # symbolic memory
                from mme_vla_suite.symbolic_memory.reader import permute_entities
                from mme_vla_suite.symbolic_memory.runtime import unpack

                ids, mask = unpack(obs.fact_token_ids, obs.fact_mask)
                if memory_rng is not None:  # training: entity identifiers are arbitrary labels
                    ids = permute_entities(jax.random.fold_in(memory_rng, 0xEC0), ids)
                options = self.history_config.structured_memory
                record_mask = mask  # the records as written, for record-derived training targets below
                if memory_rng is not None and record_keep is not None:
                    # Training-only ("privileged") records: whole samples lose their records with probability
                    # 1 - record_keep (scripts/train.py ramps it down along record_keep_schedule).
                    from mme_vla_suite.symbolic_memory.reader import drop_records

                    mask = drop_records(jax.random.fold_in(memory_rng, 0x7EC), mask, record_keep)
                if memory_rng is None and not bool(options.get("records_at_inference", True)):
                    mask = jnp.zeros_like(mask)  # the policy acts without any record (no writer at test time)
                reader = self.concept_reader if self.has_symbolic_memory else self.mem_encoder
                memory_tokens, memory_mask = reader(ids, mask)
                if getattr(self, "goal_marker", None) is not None:
                    from mme_vla_suite.symbolic_memory.reader import goal_marker_weights

                    if front_index is None:
                        raise ValueError("The goal marker needs the front camera (base_*) among the images")
                    front = tokens[front_index]
                    weights = goal_marker_weights(ids, mask, front.shape[1])  # [B, R, patches]
                    marker = jnp.einsum("brs,brw->bsw", weights,
                                        self.goal_marker(ids[..., 1]).astype(jnp.float32))  # by goal predicate
                    tokens[front_index] = front + marker.astype(front.dtype)
                    stats = {**(stats or {}), "goal_marker_rms": jnp.sqrt(jnp.mean(jnp.square(
                        self.goal_marker.embedding.value.astype(jnp.float32)))),
                        "goal_marker_marked": jnp.mean(jnp.sum(weights, axis=(1, 2)))}
                if getattr(self, "goal_cell_head", None) is not None and memory_rng is not None:  # training only
                    from mme_vla_suite.symbolic_memory.reader import PATCHES, goal_cell_target

                    from mme_vla_suite.symbolic_memory.interface import RELATION_ID

                    target_mask = record_mask  # the records the policy sees (before any privileged-record drop)
                    if bool(self.history_config.structured_memory.get("goal_cell_target_full_records", False)):
                        # The target comes from the records BEFORE dropout, so
                        # when the frontier goal was dropped from what the policy sees, the action expert must still
                        # locate the goal, from the perceptual memory and the images. Default False.
                        _, target_mask = unpack(obs.fact_token_ids, full_fact_mask)
                    names = tuple(self.history_config.structured_memory.get("goal_cell_predicates", ()) or ())
                    target, valid = goal_cell_target(ids, target_mask, PATCHES, tuple(RELATION_ID[n] for n in names))
                    stats = {**(stats or {}), "goal_cell_target": target, "goal_cell_valid_mask": valid}
                # Scale check: memory-token vs language-token RMS (the Reader mimics Gemma's sqrt(width) scaling).
                rms = lambda x, m: jnp.sqrt(jnp.sum(jnp.square(x.astype(jnp.float32)) * m[..., None])  # noqa: E731
                                            / jnp.maximum(jnp.sum(m) * x.shape[-1], 1))
                stats = {**(stats or {}), "symbolic_token_rms": rms(memory_tokens, memory_mask),
                         "symbolic_text_rms": rms(tokens[-1], obs.tokenized_prompt_mask)}
            tokens.append(memory_tokens.astype(tokens[0].dtype))
            input_mask.append(memory_mask)
            ar_mask += [False] * memory_tokens.shape[1]
            # In this mode, current vision, task language and fact memory share
            # the same prefix attention block. The action suffix stays causal.
            na_mask = [False] * len(ar_mask)

        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)
        ar_mask = jnp.array(ar_mask)
        na_mask = jnp.array(na_mask)

        return tokens, input_mask, ar_mask, na_mask, stats

    @at.typecheck
    def embed_suffix(
        self,
        obs: HistAugObservation,
        noisy_actions: Actions,
        timestep: at.Float[at.Array, " b"],
    ) -> tuple[
        at.Float[at.Array, "b s emb"],
        at.Bool[at.Array, "b s"],
        at.Bool[at.Array, " s"],
        at.Bool[at.Array, " s"],
        at.Float[at.Array, "b emb"] | None,
    ]:
        input_mask = []
        ar_mask = []
        tokens = []
        na_mask = []

        if not self.pi05:
            # add a single state token
            state_token = self.state_proj(obs.state)[:, None, :]
            tokens.append(state_token)
            input_mask.append(jnp.ones((obs.state.shape[0], 1), dtype=jnp.bool_))
            # image/language inputs do not attend to state or actions
            ar_mask += [True]
            na_mask += [False]

        action_tokens = self.action_in_proj(noisy_actions)
        # embed timestep using sine-cosine positional encoding with sensitivity in the range [0, 1]
        time_emb = posemb_sincos(timestep, self.action_in_proj.out_features, min_period=4e-3, max_period=4.0)
        if self.pi05:
            # time MLP (for adaRMS)
            time_emb = self.time_mlp_in(time_emb)
            time_emb = nnx.swish(time_emb)
            time_emb = self.time_mlp_out(time_emb)
            time_emb = nnx.swish(time_emb)
            action_expert_tokens = action_tokens
            adarms_cond = time_emb
        else:
            # mix timestep + action information using an MLP (no adaRMS)
            time_tokens = einops.repeat(time_emb, "b emb -> b s emb", s=self.action_horizon)
            action_time_tokens = jnp.concatenate([action_tokens, time_tokens], axis=-1)
            action_time_tokens = self.action_time_mlp_in(action_time_tokens)
            action_time_tokens = nnx.swish(action_time_tokens)
            action_time_tokens = self.action_time_mlp_out(action_time_tokens)
            action_expert_tokens = action_time_tokens
            adarms_cond = None
        tokens.append(action_expert_tokens)
        input_mask.append(jnp.ones(action_expert_tokens.shape[:2], dtype=jnp.bool_))
        # image/language/state inputs do not attend to action tokens
        ar_mask += [True] + ([False] * (self.action_horizon - 1))
        na_mask += [False] * self.action_horizon
        tokens = jnp.concatenate(tokens, axis=1)
        input_mask = jnp.concatenate(input_mask, axis=1)

        ar_mask = jnp.array(ar_mask)
        na_mask = jnp.array(na_mask)
        return tokens, input_mask, ar_mask, na_mask, adarms_cond

    def compute_loss(
        self,
        rng: at.KeyArrayLike,
        observation: HistAugObservation,
        actions: Actions,
        *,
        train: bool = False,
        aux_loss_scale=1.0,
        record_keep=None,
    ) -> at.Float[at.Array, "*b ah"]:
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        observation = preprocess_observation(
            preprocess_rng, observation, train=train,
            geometric_augmentation=not self.color_only_train_aug,
        )

        batch_shape = actions.shape[:-2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, batch_shape) * 0.999 + 0.001
        time_expanded = time[..., None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions
        # Record dropout and entity permutation use their own random stream (None at inference), so noise, time and
        # augmentation do not depend on them. The derivation is kept as it was when the released models were trained.
        memory_rng = jax.random.split(jax.random.fold_in(rng, 0x3D))[1] if train else None
        # one big forward pass of prefix + suffix at once
        prefix_tokens, prefix_mask, prefix_ar_mask, prefix_na_mask, prefix_stats = self.embed_prefix(
            observation, memory_rng=memory_rng, record_keep=record_keep)
        stats = prefix_stats
        suffix_tokens, suffix_mask, suffix_ar_mask, suffix_na_mask, adarms_cond = self.embed_suffix(
            observation, x_t, time
        )

        if self.integration_type == "expert":
            mem_tokens, mem_input_mask, mem_ar_mask, mem_na_mask, stats = self.embed_memory(observation)
            mem_ar_mask = jnp.array(mem_ar_mask)
            mem_na_mask = jnp.array(mem_na_mask)
            input_mask = jnp.concatenate([mem_input_mask, prefix_mask, suffix_mask], axis=1)
            ar_mask = jnp.concatenate([mem_ar_mask, prefix_ar_mask, suffix_ar_mask], axis=0)
            na_mask = jnp.concatenate([mem_na_mask, prefix_na_mask, suffix_na_mask], axis=0)
        else:
            input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
            ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
            na_mask = jnp.concatenate([prefix_na_mask, suffix_na_mask], axis=0)

        if self.use_history and self.representation_type != "symbolic":
            attn_mask = make_attn_mask(input_mask, ar_mask, na_mask)
        else:
            attn_mask = make_attn_mask(input_mask, ar_mask)

        positions = jnp.cumsum(input_mask, axis=1) - 1

        if self.integration_type == "expert":
            (mem_out, prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [mem_tokens, prefix_tokens, suffix_tokens],
                mask=attn_mask,
                positions=positions,
                adarms_cond=[None, None, adarms_cond],
            )
        elif self.integration_type == "modulation":
            mem_seq, mem_mask, _, _, stats = self.embed_memory(observation, prefix_tokens, prefix_mask)
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens],
                mask=attn_mask,
                positions=positions,
                adarms_cond=[None, adarms_cond],
                mem_seq=[None, mem_seq],
                mem_mask=[None, mem_mask],
            )
        else:
            (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens],
                mask=attn_mask,
                positions=positions,
                adarms_cond=[None, adarms_cond],
            )

        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        action_loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        # embed_memory returns its own stats; the prefix stats (symbolic-record RMS, goal-cell targets) must survive.
        stats = {**(prefix_stats or {}), **(stats or {})}
        if "goal_cell_target" in stats:
            target, valid = stats.pop("goal_cell_target"), stats.pop("goal_cell_valid_mask")
            if train:
                from mme_vla_suite.symbolic_memory.reader import goal_cell_loss

                logits = self.goal_cell_head(suffix_out[:, -self.action_horizon])  # first action token
                cell_nll, cell_stats = goal_cell_loss(logits, target, valid)
                action_loss = action_loss + self.goal_cell_weight * aux_loss_scale * cell_nll[:, None]
                stats = {**stats, **cell_stats}
        if self.integration_type == "modulation" and getattr(self.mem_encoder, "use_subgoal_teacher", False):
            if observation.aux_subgoal_tokens is None or observation.aux_subgoal_mask is None:
                raise ValueError("Training-only subgoal targets are required for the supervised arm")
            if self.mem_encoder.subgoal_teacher_context == "instruction":
                instruction_length = observation.tokenized_prompt.shape[1]
                teacher_prefix = prefix_tokens[:, -instruction_length:]
                teacher_prefix_mask = observation.tokenized_prompt_mask
            else:
                teacher_prefix = prefix_tokens
                teacher_prefix_mask = prefix_mask
            teacher_loss = self.mem_encoder.grounded_subgoal_loss(
                mem_seq, mem_mask, teacher_prefix, teacher_prefix_mask,
                observation.aux_subgoal_tokens, observation.aux_subgoal_mask,
                reader_tokens=(stats or {}).get("subgoal_reader_tokens"),
                reader_mask=(stats or {}).get("subgoal_reader_mask"),
            )
            action_loss = action_loss + self.mem_encoder.subgoal_teacher_weight * aux_loss_scale * teacher_loss[:, None]
            stats = {key: value for key, value in (stats or {}).items()
                     if key not in {"subgoal_reader_tokens", "subgoal_reader_mask"}}
            stats["aux_subgoal_loss"] = jnp.mean(teacher_loss)

        if self.integration_type == "modulation" and getattr(self.mem_encoder, "use_auxiliary_subgoal", False):
            if observation.symbolic_tokenized_prompt is None or observation.symbolic_tokenized_prompt_mask is None:
                raise ValueError("Auxiliary subgoal supervision requires tokenized teacher text.")
            target_tokens = self.PaliGemma.llm(observation.symbolic_tokenized_prompt, method="embed")
            auxiliary_loss = self.mem_encoder.subgoal_alignment_loss(
                mem_seq,
                mem_mask,
                target_tokens,
                observation.symbolic_tokenized_prompt_mask,
            )
            action_loss = action_loss + self.mem_encoder.auxiliary_subgoal_weight * auxiliary_loss[:, None]
            stats = {"aux_subgoal_loss": jnp.mean(auxiliary_loss)}

        return action_loss, stats

    @override
    def sample_actions(
        self,
        rng: at.KeyArrayLike,
        observation: HistAugObservation,
        *,
        num_steps: int | at.Int[at.Array, ""] = 10,
        noise: at.Float[at.Array, "b ah ad"] | None = None,
        reader_scale=1.0,
        reader_history=None,
    ) -> Actions:
        observation = preprocess_observation(None, observation, train=False)
        # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
        # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
        dt = -1.0 / num_steps
        batch_size = observation.state.shape[0]
        if noise is None:
            noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

        if self.integration_type == "expert":
            mem_tokens, mem_input_mask, mem_ar_mask, mem_na_mask, _ = self.embed_memory(observation)
            vlm_tokens, vlm_mask, vlm_ar_mask, vlm_na_mask, _ = self.embed_prefix(observation)
            mem_ar_mask = jnp.array(mem_ar_mask)
            mem_na_mask = jnp.array(mem_na_mask)
            prefix_mask = jnp.concatenate([mem_input_mask, vlm_mask], axis=1)
            prefix_ar_mask = jnp.concatenate([mem_ar_mask, vlm_ar_mask], axis=0)
            prefix_na_mask = jnp.concatenate([mem_na_mask, vlm_na_mask], axis=0)
            prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask, prefix_na_mask)
            positions = jnp.cumsum(prefix_mask, axis=1) - 1
            _, kv_cache = self.PaliGemma.llm(
                [mem_tokens, vlm_tokens, None],
                mask=prefix_attn_mask,
                positions=positions,
            )

        elif self.integration_type == "modulation":
            prefix_tokens, prefix_mask, prefix_ar_mask, _, _ = self.embed_prefix(observation)
            prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
            positions = jnp.cumsum(prefix_mask, axis=1) - 1
            _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)
            mem_seq, mem_mask, _, _, _ = self.embed_memory(
                observation, prefix_tokens, prefix_mask,
                reader_scale=reader_scale, reader_history=reader_history)

        else:
            prefix_tokens, prefix_mask, prefix_ar_mask, prefix_na_mask, _ = self.embed_prefix(observation)
            if self.integration_type == "context":
                prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask, prefix_na_mask)
            else:
                prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
            positions = jnp.cumsum(prefix_mask, axis=1) - 1
            _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

        def step(carry):
            x_t, time = carry
            suffix_tokens, suffix_mask, suffix_ar_mask, _, adarms_cond = self.embed_suffix(
                observation, x_t, jnp.broadcast_to(time, batch_size)
            )
            # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
            # other
            suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
            # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
            # prefix tokens
            prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
            # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
            # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
            full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
            assert full_attn_mask.shape == (
                batch_size,
                suffix_tokens.shape[1],
                prefix_mask.shape[1] + suffix_tokens.shape[1],
            )
            # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
            positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

            if self.integration_type == "expert":
                (mem_out, prefix_out, suffix_out), _ = self.PaliGemma.llm(
                    [None, None, suffix_tokens],
                    mask=full_attn_mask,
                    positions=positions,
                    kv_cache=kv_cache,
                    adarms_cond=[None, None, adarms_cond],
                )
                assert mem_out is None
            elif self.integration_type == "modulation":
                (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                    [None, suffix_tokens],
                    mask=full_attn_mask,
                    positions=positions,
                    kv_cache=kv_cache,
                    adarms_cond=[None, adarms_cond],
                    mem_seq=[None, mem_seq],
                    mem_mask=[None, mem_mask],
                )
            else:
                (prefix_out, suffix_out), _ = self.PaliGemma.llm(
                    [None, suffix_tokens],
                    mask=full_attn_mask,
                    positions=positions,
                    kv_cache=kv_cache,
                    adarms_cond=[None, adarms_cond],
                )

            assert prefix_out is None
            v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

            return x_t + dt * v_t, time + dt

        def cond(carry):
            x_t, time = carry
            # robust to floating-point error
            return time >= -dt / 2

        x_0, _ = jax.lax.while_loop(cond, step, (noise, 1.0))
        return x_0

    def vision_encode(self, images: at.Float[at.Array, "k v 224 224 3"]):
        shape = images.shape
        assert shape[-3:] == (
            224,
            224,
            3,
        ), f"x.shape: {shape}, should be (B, 224, 224, 3)"

        x = einops.rearrange(images, "k v h w c -> (k v) h w c")
        out, _ = self.PaliGemma.img(x, train=False)
        out = einops.rearrange(out, "(k v) p d -> k v p d", k=shape[0], v=shape[1])

        return out
