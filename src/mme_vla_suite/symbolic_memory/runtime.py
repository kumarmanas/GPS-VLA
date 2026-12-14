"""Policy-server side of the online symbolic memory.

The evaluation client runs the observation-only recognizers (`memory_writer.online.OnlineMemoryClient` with
`scene=True, crops=False`) on every frame and sends their records; this runtime runs the Writer on
them (the same transition as `cache.episode_snapshots`) and packs the rows into the structured-memory
observation fields: the eleven fields of record i are fact_token_ids[i].reshape(-1)[:11].
"""

import numpy as np

from mme_vla_suite.symbolic_memory.cache import snapshot, with_ages
from mme_vla_suite.symbolic_memory.interface import FIELDS, MAX_RECORDS
from mme_vla_suite.symbolic_memory.writer import ConceptMemoryWriter
from mme_vla_suite.shared.structured_memory import empty_memory

SCHEMA = 4  # structured_memory.schema value of the symbolic memory


def pack(ids: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    out = empty_memory()
    flat = out["fact_token_ids"].reshape(out["fact_token_ids"].shape[0], -1)
    flat[:MAX_RECORDS, :len(FIELDS)] = ids
    out["fact_token_ids"] = flat.reshape(out["fact_token_ids"].shape)
    out["fact_mask"][:MAX_RECORDS] = mask
    return out


def unpack(fact_token_ids, fact_mask):
    """Inverse of `pack` for (batched) arrays: -> ids [..., MAX_RECORDS, 11], mask [..., MAX_RECORDS]."""
    lead = fact_token_ids.shape[:-3]
    flat = fact_token_ids.reshape(*lead, fact_token_ids.shape[-3], -1)
    return flat[..., :MAX_RECORDS, :len(FIELDS)], fact_mask[..., :MAX_RECORDS]


class SymbolicMemoryRuntime:
    def __init__(self, blank: bool = False, records_mode: str = "full"):
        self.blank = blank  # evaluation ablation: the policy sees no records (the Writer still runs for the trace)
        self.records_mode = records_mode  # test-time record substitution (symbolic_memory/intervene.py); "full" = plain path
        self.reset()

    def reset(self):
        self.writer = None
        self.episode = None

    def infer_inputs(self, observation: dict) -> tuple[dict, dict]:
        if "memory_episode" not in observation:
            # The client runs no recognizers (CONDITION=none). Only valid when the policy acts without records
            # (structured_memory.records_at_inference: false, e.g. privileged training-time records).
            if not self.blank:
                raise ValueError("The client sent no recognizer records; evaluate with --args.structured-memory --args.symbolic-memory")
            empty = np.zeros((MAX_RECORDS, len(FIELDS)), np.int32)
            return pack(empty, np.zeros(MAX_RECORDS, bool)), {"condition": "symbolic-none", "records": 0}
        episode, frame = observation["memory_episode"], int(observation["memory_prefix_frame"])
        if self.writer is None:
            self.writer = ConceptMemoryWriter(str(observation["prompt"]), int(observation["memory_exec_start"]))
            self.episode = episode
        if episode != self.episode:
            raise ValueError("Reset the policy before switching memory episodes")
        for update in observation["memory_updates"]:
            if update["frame"] > frame:
                raise ValueError("Future recognizer update")
            self.writer.update(update["frame"], update["records"])
        intervention = None
        if self.records_mode == "full":
            stamped = snapshot(self.writer, frame)
        else:
            from mme_vla_suite.symbolic_memory.intervene import apply, snapshot_rows
            rows, intervention = apply(self.records_mode, self.writer, self.writer.rows(frame), episode)
            stamped = snapshot_rows(rows, frame)
        ids, mask = with_ages(stamped, frame)
        seen = np.zeros_like(mask) if self.blank else mask
        return pack(ids * seen[:, None], seen), {"condition": "symbolic-blank" if self.blank else "symbolic", "frame": frame, "records": int(mask.sum()),
                                 "rows": ids[mask].tolist(), "intervention": intervention}
