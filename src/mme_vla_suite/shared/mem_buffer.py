import os
import jax
import jax.numpy as jnp
import einops
import math
import heapq
from copy import deepcopy
import numpy as np
from typing import Callable
import cv2
from collections import defaultdict


from openpi.shared import image_tools
from mme_vla_suite.shared.data_utils import *


def create_dict(indices):
    result = defaultdict(lambda: defaultdict(list)) # {step_idx: {view_idx: [patch_idx]}}
    for step_idx, view_idx, patch_idx in indices:
        result[step_idx][view_idx].append(patch_idx)
    return result


def make_dual_clock_position_embedding(
    position_embedding: np.ndarray,
    *,
    frame_idx: int,
    current_step_idx: int,
    temporal_base: float = 10_000.0,
    age_base=None,
) -> np.ndarray:
    """Replace absolute-only time with absolute phase and logarithmic age.

    PosEmb3D lays out an embedding as [time_sin, time_cos, spatial].
    The dual-clock layout keeps a frequency-spanning half of the absolute
    clock and uses the other half for log(1 + current_step - frame_step).
    Spatial coordinates are preserved exactly. Computing age when memory is
    read keeps offline and streaming memory semantically equivalent.

    ``age_base`` sets the frequency range of the age clock (omega from 1 down
    to 1/age_base). The default (None) reuses ``temporal_base`` (10 000), the
    original dual clock, under which only the highest ~quarter of the age
    channels vary over log-ages of 0-7 (RoboMME episodes are at most ~1300
    steps). A small base (8 in the released configs) spreads the age
    channels over that range instead.
    """
    position = np.asarray(position_embedding, dtype=np.float32)
    if position.ndim < 1 or position.shape[-1] % 6 != 0:
        raise ValueError(
            "Dual-clock position embeddings must have a final dimension divisible by 6; "
            f"got {position.shape}."
        )
    if current_step_idx < frame_idx:
        raise ValueError(
            f"Memory frame {frame_idx} cannot be newer than current step {current_step_idx}."
        )
    if temporal_base <= 1.0:
        raise ValueError("temporal_base must be greater than 1.")
    if age_base is None:
        age_base = temporal_base
    if age_base <= 1.0:
        raise ValueError("age_base must be greater than 1.")

    frequency_width = position.shape[-1] // 6
    if frequency_width < 2 or frequency_width % 2:
        raise ValueError(
            "Dual-clock encoding requires an even temporal frequency width of at least 2; "
            f"got {frequency_width}."
        )
    reduced_width = frequency_width // 2
    absolute_indices = np.linspace(
        0,
        frequency_width - 1,
        reduced_width,
        dtype=np.int32,
    )
    absolute_time = np.concatenate(
        [
            position[..., absolute_indices],
            position[..., frequency_width + absolute_indices],
        ],
        axis=-1,
    )

    age = np.float32(np.log1p(current_step_idx - frame_idx))
    exponent = np.arange(reduced_width, dtype=np.float32) / max(1, reduced_width - 1)
    omega = np.float32(1.0) / np.power(np.float32(age_base), exponent)
    age_phase = age * omega
    relative_time = np.concatenate([np.sin(age_phase), np.cos(age_phase)], axis=-1)
    relative_time = np.broadcast_to(relative_time, absolute_time.shape).astype(np.float32)

    spatial_start = 2 * frequency_width
    return np.concatenate(
        [absolute_time, relative_time, position[..., spatial_start:]],
        axis=-1,
    ).astype(np.float32)


class MemoryBuffer:
    # We use 8x8 tokens each image for token dropping and 4x4 tokens for frame sampling.
    def __init__(
        self,
        num_views: int = 1,  # number of camera views to be used as memory, better use fixed-views
        img_emb_dim: int = 2048,  # the initila image token embedding dimension, siglip is 2048
        pos_emb_dim: int = 768, 
        state_emb_dim: int = 8,
        max_steps: int = 4096,
        compute_token_drop_score: bool = False, # set true when using token dropping
        token_drop_keptsize: int = 2048,   # max number of tokens to be kept in the heap for similarity score calculation
        token_drop_stride: int = 8,        # timestep stride for similarity score calculation, if too close, the difference will be too small
        prepare_buffer: bool = False,      # set true during online evaluation, set false during offline training
        pool_type: str = "mean",           # pooling type for the image tokens, mean or max
        vision_enc_fn: Callable | None = None,   # vision encoding function
        learned_compress_fn: Callable | None = None,
    ):
        self.num_views = num_views
        self.img_emb_dim = img_emb_dim        
        self.pos_emb_dim = pos_emb_dim
        self.state_emb_dim = state_emb_dim

        self.pool_type = pool_type
        self.token_drop_keptsize = token_drop_keptsize
        self.token_drop_stride = token_drop_stride
        self.token_drop_last_frame = -1   
        self.scored_token_heap = []
        self.compute_token_drop_score = compute_token_drop_score
        self.learned_compress_fn = learned_compress_fn
        
        self._history_feats = {}
        
        
        if prepare_buffer:
            # load models in GPUs to provide embeedings
            # used for dataset buliding and evaluation
            from mme_vla_suite.shared.posemb_3d import PosEmb3D
            if vision_enc_fn is None:
                from mme_vla_suite.shared.siglip_tokenizer import SigLipTokenizer
                siglip_tokenizer = SigLipTokenizer()
                self.vision_enc = jax.jit(siglip_tokenizer.__call__)
            else:
                self.vision_enc = vision_enc_fn
            pos_embedder = PosEmb3D(dim=pos_emb_dim)
            # RoboMME-Plus episodes (demonstration + execution budget) can exceed 4096 frames; the sinusoidal values of
            # the first 4096 steps do not depend on the table length.
            ranges = jnp.arange(max(max_steps, int(os.environ.get("ROBOMME_MEMORY_MAX_STEPS", "0"))))
            self.pos_emb_dict = {
                "8x8": np.array(pos_embedder(ranges, 8)),
                "4x4": np.array(pos_embedder(ranges, 4)),
                "2x2": np.array(pos_embedder(ranges, 2)),
            }
        else:
            # used in dataset loading mode
            self.vision_enc = None
            self.pos_emb_dict = None
        
    def add_buffer(
        self,
        images, #: (t v h w 3), np.int8
        states, #: (t d), np.float32
        step_idx_list: list[int],
    ):
        assert self.vision_enc is not None, "encode is not initialized"
        
        t, v, _, _, _ = images.shape
        assert v == self.num_views
        
        image_jnp = jnp.array(
            images.astype(np.float32) / 255.0 * 2.0 - 1.0
        )
        image_jnp = einops.rearrange(image_jnp, "t v h w c -> (t v) h w c")
        image_jnp = image_tools.resize_with_pad(image_jnp, 224, 224)
        image_jnp = einops.rearrange(image_jnp, "(t v) h w c -> t v h w c", t=t, v=v)
        output_emb = self.vision_enc(image_jnp)  # (t, v, 64, 2048)
        
        pooled_emb_8x8 = pool_tokens_to_size(output_emb, 64)  # (t, v, 64, 2048)
        pooled_emb_4x4 = pool_tokens_to_size(output_emb, 16)  # (t, v, 16, 2048)
        pooled_emb_2x2 = pool_tokens_to_size(output_emb, 4)  # (t, v, 4, 2048)
        
        for i, step_idx in enumerate(step_idx_list):
            image_emb_8x8 = jax.device_get(pooled_emb_8x8)[i]  # (v, 64, 2048)
            image_emb_4x4 = jax.device_get(pooled_emb_4x4)[i]  # (v, 16, 2048)
            image_emb_2x2 = jax.device_get(pooled_emb_2x2)[i]  # (v, 4, 2048)
            
            pos_emb_8x8 = self.pos_emb_dict["8x8"][
                step_idx*self.num_views : (step_idx+1)*self.num_views]  # (v, 64, 768)
            pos_emb_4x4 = self.pos_emb_dict["4x4"][
                step_idx*self.num_views : (step_idx+1)*self.num_views]  # (v, 16, 768)
            pos_emb_2x2 = self.pos_emb_dict["2x2"][
                step_idx*self.num_views : (step_idx+1)*self.num_views]  # (v, 4, 768)
            
            token_emb_to_save = {
                "image_pixels": images[i].copy(), # fp32, this is for visualization
                "image_emb_8x8": image_emb_8x8, # bf16
                "image_emb_4x4": image_emb_4x4, # bf16
                "image_emb_2x2": image_emb_2x2, # bf16
                "pos_emb_8x8": pos_emb_8x8, # fp32
                "pos_emb_4x4": pos_emb_4x4, # fp32
                "pos_emb_2x2": pos_emb_2x2, # fp32
                "state_emb": states[i], # fp32
            }
            if self.learned_compress_fn is not None:
                learned_image_emb, learned_pos_emb = self.learned_compress_fn(
                    image_emb_8x8,
                    pos_emb_8x8,
                )
                token_emb_to_save["image_emb_learned"] = learned_image_emb
                token_emb_to_save["pos_emb_learned"] = learned_pos_emb
            assert step_idx not in self._history_feats, f"step_idx {step_idx} already in buffer"
            self._history_feats[step_idx] = token_emb_to_save
            
            if self.compute_token_drop_score:
                self._process_token_drop_score(step_idx)    
            
    
    def get_history_feats(self, step_idx: int, remove_image_pixels: bool = True):
        if remove_image_pixels:
            return {k: v for k, v in self._history_feats[step_idx].items() if k != "image_pixels"}
        return self._history_feats[step_idx]

    
    def _process_token_drop_score(self, step_idx):
        if step_idx == 0: # all tokens in the first frame should be kept, only later frames are considered for token dropping
            for patch_idx in range(64): # 64 patches in 8x8 grid, which is fixed here for now
                for view_idx in range(self.num_views):
                    heapq.heappush(
                        self.scored_token_heap, (1000.0, step_idx, view_idx, patch_idx)
                    )
        
        if step_idx == self.token_drop_last_frame + self.token_drop_stride:
            prev_img = self._history_feats[max(0, self.token_drop_last_frame)]["image_pixels"]
            curr_img = self._history_feats[step_idx]["image_pixels"]
            
            prev_img = prev_img.astype(np.float32) / 255.0 * 2.0 - 1.0
            curr_img = curr_img.astype(np.float32) / 255.0 * 2.0 - 1.0

            prev_img_tokens = einops.rearrange(prev_img, "v (ph h) (pw w) c -> v (ph pw) (h w c)", ph=8, pw=8)
            curr_img_tokens = einops.rearrange(curr_img, "v (ph h) (pw w) c -> v (ph pw) (h w c)", ph=8, pw=8)
            
            for view_idx in range(self.num_views):
                # pixel works better than siglip embedding
                difference = np.abs(prev_img_tokens[view_idx] - curr_img_tokens[view_idx]).mean(axis=-1) 
                for patch_idx in range(64):
                    if difference[patch_idx] < 1e-4:
                        # too similar, skip this patch
                        continue
                    heapq.heappush(
                        self.scored_token_heap,
                        (
                            difference[patch_idx],
                            step_idx,     # timestep index
                            view_idx,     # view index
                            patch_idx,    # patch index
                        ),
                    )
                    if len(self.scored_token_heap) > self.token_drop_keptsize:
                        heapq.heappop(self.scored_token_heap)
            
            self.token_drop_last_frame += self.token_drop_stride
                
    
    def clear(self):
        self.scored_token_heap.clear()
        self.token_drop_last_frame = -1
        self._history_feats.clear()
        
        
    def get_token_dropping_indices(self):
        selected_tokens_heap = deepcopy(self.scored_token_heap)
        kept_indices = []
        while selected_tokens_heap:
            _, buffer_idx, view_idx, patch_idx = heapq.heappop(selected_tokens_heap)
            kept_indices.append((buffer_idx, view_idx, patch_idx))
                
        return kept_indices
    
    @staticmethod
    def filter_token_dropping_indices(kept_indices, step_idx, token_budget, is_sorted=True):
        kept_indices_filtered = [item for item in kept_indices if item[0] <= step_idx]
        kept_indices = kept_indices_filtered[-token_budget:]
        if is_sorted:
            kept_indices = sorted(kept_indices)
        return kept_indices
    
    
    def _prepare_token_dropping(self, history_feats, sorted_kept_indices, token_budget):
        img_emb = np.zeros((token_budget, self.img_emb_dim), dtype=np.float32)
        pos_emb = np.zeros((token_budget, self.pos_emb_dim), dtype=np.float32)
        state_emb = np.zeros((token_budget, self.state_emb_dim), dtype=np.float32)
        mask = np.zeros((token_budget), dtype=np.bool_)

        for idx, (buffer_idx, view_idx, patch_idx) in enumerate(sorted_kept_indices[:token_budget]):
            img_emb[idx] = history_feats[buffer_idx][f"image_emb_8x8"][view_idx][patch_idx]
            pos_emb[idx] = history_feats[buffer_idx][f"pos_emb_8x8"][view_idx][patch_idx]
            state_emb[idx] = history_feats[buffer_idx]["state_emb"]
            mask[idx] = True
        
        # print("effective token length: ", np.sum(mask))
                
        return img_emb, pos_emb, state_emb, mask
    

    def prepare_token_dropping(self, step_idx, token_budget, history_feats_gather_fn, kept_indices=None, *args, **kwargs):
        if kept_indices is None:
            indices_to_load = self.get_token_dropping_indices()
        else:
            indices_to_load = kept_indices
        
        sorted_kept_indices = self.filter_token_dropping_indices(
            indices_to_load, step_idx, token_budget, is_sorted=True)
        
        indices_to_load = sorted(set([item[0] for item in sorted_kept_indices]))
        # print("step_idx: ", step_idx)
        # print(f"indices_to_load (length: {len(indices_to_load)}/{len(sorted_kept_indices)}): {indices_to_load}")
        # self._visualize_token_dropping(sorted_kept_indices, step_idx)
        # import pdb; pdb.set_trace()
        
        history_feats = history_feats_gather_fn(indices_to_load, *args, **kwargs)

        return self._prepare_token_dropping(history_feats, sorted_kept_indices, token_budget)
    
    
    def _visualize_token_dropping(self, kept_indices, step_idx):
        dic = create_dict(sorted(kept_indices))
        images = [self._history_feats[idx]["image_pixels"][0] for idx in range(len(self._history_feats))]
        
        images_anno = []
        for step_idx in dic:
            img_anno = images[step_idx].copy()

            img_anno = cv2.putText(
                img_anno,
                f"{step_idx}",
                (img_anno.shape[1] // 2, img_anno.shape[0] // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0, 0, 255),
                1,
            )
            mask = np.zeros(img_anno.shape[:2], dtype=np.uint8)

            for patch_idx in range(64):
                if patch_idx in dic[step_idx][0]:
                    continue
                h_center = patch_idx // 8 * 32 + 16
                w_center = patch_idx % 8 * 32 + 16
                mask = cv2.rectangle(
                    mask,
                    (w_center - 16, h_center - 16),
                    (w_center + 16, h_center + 16),
                    255,
                    -1,
                )
            img_anno[mask == 255] = (
                img_anno[mask == 255] * 0.3 + np.array([255, 255, 255]) * 0.7
            )
            
            images_anno.append(img_anno)
        
        import imageio, os
        imageio.mimsave(
            os.path.join(
                "debug",
                f"token_drop_anno_step_{step_idx}.mp4",
            ),
            images_anno,
            fps=10,
        )
        
    
    def get_frame_sampling_indices(self, step_idx, token_budget, token_per_image):
        max_size = token_budget // (token_per_image * self.num_views)
        return even_sampling_indices(step_idx, max_size)
    
    
    def _prepare_frame_sampling(self, history_feats, indices_to_load, token_budget, token_per_image):
        spatial_size = str(int(math.sqrt(token_per_image)))
        spatial_key = f"{spatial_size}x{spatial_size}"
        max_size = token_budget // (token_per_image * self.num_views)
        

        sampled_img_emb = self._load_emb(history_feats, indices_to_load, f"image_emb_{spatial_key}")
        sampled_pos_emb = self._load_emb(history_feats, indices_to_load, f"pos_emb_{spatial_key}")
        sampled_state_emb = self._load_emb(history_feats, indices_to_load, "state_emb")
        mask = np.ones((sampled_img_emb.shape[0]), dtype=np.bool_)
                
        # we use right padding to the perceptual memory
        sampled_img_emb, sampled_pos_emb, sampled_state_emb, mask = right_padding_token_emb(
            sampled_img_emb, sampled_pos_emb, sampled_state_emb, mask, max_size
        )
                
        img_emb =  np.reshape(sampled_img_emb, (-1, self.img_emb_dim))
        pos_emb = np.reshape(sampled_pos_emb, (-1, self.pos_emb_dim))
        mask = np.repeat(mask, self.num_views * token_per_image)
        state_emb = np.repeat(sampled_state_emb, self.num_views * token_per_image, axis=0)
        
        # print("effective token length: ", np.sum(mask))
                
        return img_emb, pos_emb, state_emb, mask
            
    
    def prepare_frame_sampling(self, step_idx, token_budget, token_per_image, history_feats_gather_fn,  *args, **kwargs):
        indices_to_load = self.get_frame_sampling_indices(step_idx, token_budget, token_per_image)
        # print("step_idx: ", step_idx, "indices_to_load: ", indices_to_load, "length: ", len(indices_to_load))
        # self._visualize_frame_sampling(indices_to_load, step_idx)
        history_feats = history_feats_gather_fn(indices_to_load, *args, **kwargs)
        return self._prepare_frame_sampling(history_feats, indices_to_load, token_budget, token_per_image)


    @staticmethod
    def _rank_event_frames(ranked_event_indices, step_idx):
        """Aggregate ranked patch changes into a causal frame-level event ranking.

        ranked_event_indices is ordered from weakest to strongest change by
        get_token_dropping_indices. Summing one-based ranks favors frames with
        several strongly changing patches over a single noisy patch.
        """
        frame_scores = defaultdict(int)
        rank = 0
        for frame_idx, _, _ in ranked_event_indices:
            frame_idx = int(frame_idx)
            if 0 <= frame_idx <= step_idx:
                rank += 1
                frame_scores[frame_idx] += rank

        return [
            frame_idx
            for frame_idx, _ in sorted(
                frame_scores.items(),
                key=lambda item: (item[1], item[0]),
                reverse=True,
            )
        ]

    def get_event_protected_frame_specs(
        self,
        step_idx,
        token_budget,
        ranked_event_indices,
        *,
        anchor_frames=4,
        anchor_tokens_per_image=64,
        recent_frames=8,
        recent_tokens_per_image=16,
        history_frames=32,
        history_tokens_per_image=4,
    ):
        """Select event anchors, recent frames, and a long-range history trace.

        A frame occurs in only one tier. Returned (frame, token_count) pairs are
        chronological even though anchors are selected by importance. With one
        view and enough history, the default layout is 4*64 + 8*16 + 32*4.
        """
        tier_budget = self.num_views * (
            anchor_frames * anchor_tokens_per_image
            + recent_frames * recent_tokens_per_image
            + history_frames * history_tokens_per_image
        )
        if tier_budget != token_budget:
            raise ValueError(
                "Event-protected memory tiers must exactly match the token budget: "
                f"tiers={tier_budget}, budget={token_budget}"
            )

        supported_tokens = {4, 16, 64}
        configured_tokens = {
            anchor_tokens_per_image,
            recent_tokens_per_image,
            history_tokens_per_image,
        }
        if not configured_tokens.issubset(supported_tokens):
            raise ValueError(
                "Event-protected memory only supports the precomputed 2x2, 4x4, and 8x8 grids "
                f"(4, 16, or 64 tokens per image); got {sorted(configured_tokens)}"
            )
        if step_idx < 0:
            return []

        available_frames = set(range(step_idx + 1))
        ranked_event_frames = self._rank_event_frames(ranked_event_indices, step_idx)
        anchor_indices = ranked_event_frames[:anchor_frames]

        # Before enough changes have been scored, use evenly spaced landmarks
        # instead of spending the high-resolution tier only on newest frames.
        fallback_count = min(step_idx + 1, max(anchor_frames * 4, anchor_frames))
        fallback_indices = even_sampling_indices(step_idx, fallback_count)
        for frame_idx in fallback_indices:
            if len(anchor_indices) >= anchor_frames:
                break
            if frame_idx not in anchor_indices:
                anchor_indices.append(frame_idx)
        if len(anchor_indices) < anchor_frames:
            for frame_idx in range(step_idx + 1):
                if len(anchor_indices) >= anchor_frames:
                    break
                if frame_idx not in anchor_indices:
                    anchor_indices.append(frame_idx)

        anchor_indices = anchor_indices[:anchor_frames]
        selected = set(anchor_indices)

        recent_indices = []
        for frame_idx in range(step_idx, -1, -1):
            if frame_idx in selected:
                continue
            recent_indices.append(frame_idx)
            selected.add(frame_idx)
            if len(recent_indices) == recent_frames:
                break

        history_candidates = sorted(available_frames - selected)
        if len(history_candidates) <= history_frames:
            history_indices = history_candidates
        else:
            candidate_positions = np.linspace(
                0, len(history_candidates) - 1, history_frames, dtype=np.int32
            )
            history_indices = [history_candidates[position] for position in candidate_positions]

        frame_to_tokens = {
            **{idx: anchor_tokens_per_image for idx in anchor_indices},
            **{idx: recent_tokens_per_image for idx in recent_indices},
            **{idx: history_tokens_per_image for idx in history_indices},
        }
        return sorted(frame_to_tokens.items())

    def _prepare_event_protected_sampling(self, history_feats, frame_specs, token_budget):
        img_emb = np.zeros((token_budget, self.img_emb_dim), dtype=np.float32)
        pos_emb = np.zeros((token_budget, self.pos_emb_dim), dtype=np.float32)
        state_emb = np.zeros((token_budget, self.state_emb_dim), dtype=np.float32)
        mask = np.zeros((token_budget,), dtype=np.bool_)

        cursor = 0
        for frame_idx, tokens_per_image in frame_specs:
            spatial_size = int(math.sqrt(tokens_per_image))
            spatial_key = f"{spatial_size}x{spatial_size}"
            frame_img_emb = np.asarray(
                history_feats[frame_idx][f"image_emb_{spatial_key}"], dtype=np.float32
            ).reshape(-1, self.img_emb_dim)
            frame_pos_emb = np.asarray(
                history_feats[frame_idx][f"pos_emb_{spatial_key}"], dtype=np.float32
            ).reshape(-1, self.pos_emb_dim)
            frame_token_count = self.num_views * tokens_per_image
            if frame_img_emb.shape[0] != frame_token_count or frame_pos_emb.shape[0] != frame_token_count:
                raise ValueError(
                    f"Unexpected {spatial_key} feature shape for frame {frame_idx}: "
                    f"image={frame_img_emb.shape}, position={frame_pos_emb.shape}"
                )

            end = cursor + frame_token_count
            if end > token_budget:
                raise ValueError(
                    f"Event-protected memory exceeded its token budget at frame {frame_idx}: "
                    f"required={end}, budget={token_budget}"
                )
            img_emb[cursor:end] = frame_img_emb
            pos_emb[cursor:end] = frame_pos_emb
            state_emb[cursor:end] = np.repeat(
                np.asarray(history_feats[frame_idx]["state_emb"], dtype=np.float32)[None, :],
                frame_token_count,
                axis=0,
            )
            mask[cursor:end] = True
            cursor = end

        return img_emb, pos_emb, state_emb, mask

    def prepare_event_protected_sampling(
        self,
        step_idx,
        token_budget,
        history_feats_gather_fn,
        *,
        ranked_event_indices=None,
        anchor_frames=4,
        anchor_tokens_per_image=64,
        recent_frames=8,
        recent_tokens_per_image=16,
        history_frames=32,
        history_tokens_per_image=4,
        **gather_kwargs,
    ):
        if ranked_event_indices is None:
            ranked_event_indices = self.get_token_dropping_indices()

        frame_specs = self.get_event_protected_frame_specs(
            step_idx,
            token_budget,
            ranked_event_indices,
            anchor_frames=anchor_frames,
            anchor_tokens_per_image=anchor_tokens_per_image,
            recent_frames=recent_frames,
            recent_tokens_per_image=recent_tokens_per_image,
            history_frames=history_frames,
            history_tokens_per_image=history_tokens_per_image,
        )
        indices_to_load = [frame_idx for frame_idx, _ in frame_specs]
        history_feats = history_feats_gather_fn(indices_to_load, **gather_kwargs)
        return self._prepare_event_protected_sampling(history_feats, frame_specs, token_budget)


    def get_learned_compression_frame_specs(
        self,
        step_idx,
        token_budget,
        *,
        recent_frames=32,
        recent_tokens_per_image=12,
        history_frames=32,
        history_tokens_per_image=4,
    ):
        tier_budget = self.num_views * (
            recent_frames * recent_tokens_per_image
            + history_frames * history_tokens_per_image
        )
        if tier_budget != token_budget:
            raise ValueError(
                "Learned-compression memory tiers must exactly match the token budget: "
                f"tiers={tier_budget}, budget={token_budget}"
            )
        if step_idx < 0:
            return []

        recent_start = max(0, step_idx - recent_frames + 1)
        recent_indices = list(range(recent_start, step_idx + 1))
        history_candidates = list(range(recent_start))
        if len(history_candidates) <= history_frames:
            history_indices = history_candidates
        else:
            positions = np.linspace(
                0,
                len(history_candidates) - 1,
                history_frames,
                dtype=np.int32,
            )
            history_indices = [history_candidates[position] for position in positions]

        frame_to_tokens = {
            **{idx: history_tokens_per_image for idx in history_indices},
            **{idx: recent_tokens_per_image for idx in recent_indices},
        }
        return sorted(frame_to_tokens.items())

    def _prepare_learned_compression_sampling(
        self,
        history_feats,
        frame_specs,
        token_budget,
        *,
        current_step_idx=None,
        time_encoding="absolute",
        temporal_base=10_000.0,
        age_base=None,
    ):
        img_emb = np.zeros((token_budget, self.img_emb_dim), dtype=np.float32)
        pos_emb = np.zeros((token_budget, self.pos_emb_dim), dtype=np.float32)
        state_emb = np.zeros((token_budget, self.state_emb_dim), dtype=np.float32)
        mask = np.zeros((token_budget,), dtype=np.bool_)

        cursor = 0
        for frame_idx, tokens_per_image in frame_specs:
            frame_img_emb = np.asarray(
                history_feats[frame_idx]["image_emb_learned"], dtype=np.float32
            )
            frame_pos_emb = np.asarray(
                history_feats[frame_idx]["pos_emb_learned"], dtype=np.float32
            )
            if frame_img_emb.ndim != 3 or frame_pos_emb.ndim != 3:
                raise ValueError(
                    f"Learned features for frame {frame_idx} must be [views, tokens, dim]; "
                    f"got image={frame_img_emb.shape}, position={frame_pos_emb.shape}."
                )
            if frame_img_emb.shape[0] != self.num_views or frame_pos_emb.shape[0] != self.num_views:
                raise ValueError(
                    f"Learned feature view count mismatch for frame {frame_idx}: "
                    f"image={frame_img_emb.shape}, position={frame_pos_emb.shape}."
                )
            if frame_img_emb.shape[1] < tokens_per_image or frame_pos_emb.shape[1] < tokens_per_image:
                raise ValueError(
                    f"Frame {frame_idx} has fewer learned tokens than requested: "
                    f"requested={tokens_per_image}, image={frame_img_emb.shape}, "
                    f"position={frame_pos_emb.shape}."
                )
            if time_encoding == "dual_clock_log":
                if current_step_idx is None:
                    raise ValueError("dual_clock_log requires current_step_idx.")
                frame_pos_emb = make_dual_clock_position_embedding(
                    frame_pos_emb,
                    frame_idx=frame_idx,
                    current_step_idx=current_step_idx,
                    temporal_base=temporal_base,
                    age_base=age_base,
                )
            elif time_encoding != "absolute":
                raise ValueError(
                    f"Unsupported learned-memory time encoding: {time_encoding}"
                )

            frame_token_count = self.num_views * tokens_per_image
            end = cursor + frame_token_count
            if end > token_budget:
                raise ValueError(
                    f"Learned-compression memory exceeded its token budget at frame {frame_idx}: "
                    f"required={end}, budget={token_budget}"
                )
            img_emb[cursor:end] = frame_img_emb[:, :tokens_per_image].reshape(
                frame_token_count, self.img_emb_dim
            )
            pos_emb[cursor:end] = frame_pos_emb[:, :tokens_per_image].reshape(
                frame_token_count, self.pos_emb_dim
            )
            state_emb[cursor:end] = np.repeat(
                np.asarray(history_feats[frame_idx]["state_emb"], dtype=np.float32)[None, :],
                frame_token_count,
                axis=0,
            )
            mask[cursor:end] = True
            cursor = end

        return img_emb, pos_emb, state_emb, mask

    def prepare_learned_compression_sampling(
        self,
        step_idx,
        token_budget,
        history_feats_gather_fn,
        *,
        recent_frames=32,
        recent_tokens_per_image=12,
        history_frames=32,
        history_tokens_per_image=4,
        time_encoding="absolute",
        temporal_base=10_000.0,
        age_base=None,
        **gather_kwargs,
    ):
        frame_specs = self.get_learned_compression_frame_specs(
            step_idx,
            token_budget,
            recent_frames=recent_frames,
            recent_tokens_per_image=recent_tokens_per_image,
            history_frames=history_frames,
            history_tokens_per_image=history_tokens_per_image,
        )
        indices_to_load = [frame_idx for frame_idx, _ in frame_specs]
        history_feats = history_feats_gather_fn(indices_to_load, **gather_kwargs)
        return self._prepare_learned_compression_sampling(
            history_feats,
            frame_specs,
            token_budget,
            current_step_idx=step_idx,
            time_encoding=time_encoding,
            temporal_base=temporal_base,
            age_base=age_base,
        )


    def _visualize_frame_sampling(self, indices_to_load, step_idx):
        images = [self._history_feats[idx]["image_pixels"][0] for idx in indices_to_load]
        
        import imageio, os
        imageio.mimsave(
            os.path.join(
                "debug",
                f"frame_sampling_step_{step_idx}.mp4",
            ),
            images,
            fps=2,
        )
                
    @staticmethod
    def _load_emb(history_feats: dict, indices_to_load: list[int], key: str):
        return np.stack(
            [history_feats[idx][key] for idx in indices_to_load],
            axis=0,
        )
        
    def default_history_feats_gather_fn(self, indices_to_load, *args, **kwargs):
        return {idx: self._history_feats[idx] for idx in indices_to_load}


class MemoryBufferRecurrent(MemoryBuffer):
    # By default, we use 8x8 tokens each image for recurrent memory.
    def __init__(
        self,
        input_obs_horizon: int = 8, 
        max_recur_steps: int = 64, # max number of recurrent steps for all history 
        max_video_steps: int = 40, # max number of recurrent steps to load for the video-based observations for certain video-conditioned tasks
        *args, **kwargs
    ):
        
        super().__init__(*args, **kwargs)
                
        self.input_obs_horizon = input_obs_horizon
        self.max_recur_steps = max_recur_steps
        self.max_video_steps = max_video_steps

    
    def add_buffer(
        self,
        images, #: (t v h w 3), np.int8
        state, #: (t d), np.float32
        step_idx_list: list[int],
    ):
        assert self.vision_enc is not None, "encode is not initialized"
        
        t, v, _, _, _ = images.shape
        assert v == self.num_views
        
        image_jnp = jnp.array(
            images.astype(np.float32) / 255.0 * 2.0 - 1.0
        )
        image_jnp = einops.rearrange(image_jnp, "t v h w c -> (t v) h w c")
        image_jnp = image_tools.resize_with_pad(image_jnp, 224, 224)
        image_jnp = einops.rearrange(image_jnp, "(t v) h w c -> t v h w c", t=t, v=v)
        output_emb = self.vision_enc(image_jnp)  # (t, v, 64, 2048)
        
        # use 8x8 tokens, since recurrent memory can take more tokens than perceptual memory
        pooled_emb_8x8 = pool_tokens_to_size(output_emb, 64)  # (t, v, 64, 2048)
        
        for i, step_idx in enumerate(step_idx_list):
            image_emb_8x8 = jax.device_get(pooled_emb_8x8)[i]  # (v, 64, 2048)
            
            pos_emb_8x8 = self.pos_emb_dict["8x8"][
                step_idx*self.num_views : (step_idx+1)*self.num_views]  # (v, 64, 768)
            
            token_emb_to_save = { # recurrent memory only uses 8x8
                # "image_pixels": images[i].copy(), # fp32
                "image_emb_8x8": image_emb_8x8,
                "pos_emb_8x8": pos_emb_8x8,
                "state_emb": state[i],
            }
            assert step_idx not in self._history_feats, f"step_idx {step_idx} already in buffer"
            self._history_feats[step_idx] = token_emb_to_save  
    
    
    def get_token_recurrent_indices(self, step_idx, exec_start_idx):
        input_obs_horizon = self.input_obs_horizon
        max_recur_steps = self.max_recur_steps
        max_video_steps = self.max_video_steps
                
        assert step_idx >=0 and step_idx >= exec_start_idx
        
        if exec_start_idx == 0:
            # no videos
            if step_idx < input_obs_horizon:
                indices_to_load = [step_idx]
            else:
                start_idx = step_idx % input_obs_horizon
                indices_to_load = list(range(start_idx, step_idx+1, input_obs_horizon))
                indices_to_load = indices_to_load[-max_recur_steps:]
        else:
            if exec_start_idx <= input_obs_horizon * 2:
                # if too short, use more granular sampling
                video_indices = list(range(0, exec_start_idx, input_obs_horizon//2))
            elif exec_start_idx <= max_video_steps * input_obs_horizon:
                # if not too short, use regular sampling
                video_indices = list(range(0, exec_start_idx, input_obs_horizon))
            else:
                # if too long, use fixed-size sampling
                video_indices = np.linspace(0, exec_start_idx - 1, max_video_steps, dtype=int).tolist()
            
            if step_idx-exec_start_idx < input_obs_horizon:
                rest_indices = [step_idx]
            else:
                start_idx = (step_idx-exec_start_idx) % input_obs_horizon + exec_start_idx
                rest_indices = list(range(start_idx, step_idx+1, input_obs_horizon))
            
            combined_indices = video_indices + rest_indices
            indices_to_load = combined_indices[-max_recur_steps:]
            
        assert len(indices_to_load) > 0 and len(indices_to_load) <= max_recur_steps
            
        return indices_to_load
    
    
    def _prepare_token_recurrent(self, history_feats, indices_to_load, padding=True):        
        recur_image_embs = []
        recur_pos_embs = []
        recur_state_embs = []
        recur_masks = []
        
        for i in indices_to_load:
            recur_image_embs.append(history_feats[i]["image_emb_8x8"])  # (v, p, d)
            recur_pos_embs.append(history_feats[i]["pos_emb_8x8"])  # (v, p, d)
            recur_state_embs.append(history_feats[i]["state_emb"])  # (d)
            recur_masks.append(True)  # (1)
        
        recur_image_emb = np.stack(recur_image_embs, axis=0)
        recur_pos_emb = np.stack(recur_pos_embs, axis=0)
        recur_state_emb = np.stack(recur_state_embs, axis=0)
        recur_mask = np.stack(recur_masks, axis=0)
        
        if padding:
            recur_image_emb, recur_pos_emb, recur_state_emb, recur_mask = left_padding_token_emb(
                recur_image_emb, recur_pos_emb, recur_state_emb, recur_mask, self.max_recur_steps
            )                
        return recur_image_emb, recur_pos_emb, recur_state_emb, recur_mask


    def prepare_token_recurrent(self, step_idx, exec_start_idx,  history_feats_gather_fn,  *args, **kwargs):
        indices_to_load = self.get_token_recurrent_indices(step_idx, exec_start_idx)
        # print("step_idx: ", step_idx, "exec_start_idx: ", exec_start_idx)
        # print(f"indices_to_load ({len(indices_to_load)}): {indices_to_load}")
        assert len(indices_to_load) > 0 and len(indices_to_load) <= self.max_recur_steps
        history_feats = history_feats_gather_fn(indices_to_load, *args, **kwargs)
        # self._visualize_token_recurrent(indices_to_load, step_idx)
        return self._prepare_token_recurrent(history_feats, indices_to_load)

    def _visualize_token_recurrent(self, indices_to_load, step_idx):
        images = [self._history_feats[idx]["image_pixels"][0] for idx in indices_to_load]
        import imageio, os
        imageio.mimsave(
            os.path.join(
                "debug",
                f"token_recurrent_step_{step_idx}.mp4",
            ),
            images,
            fps=2,
        )