"""Evaluation-client side of predicted memory: run the writer on every observed frame and send its
updates plus uint8 evidence crops with each policy query.

The writer is the same `MemoryWriter` used to build our training cache, and crops are cut with the same
`crop_uint8`; the policy server finishes preprocessing (`normalize_crops`) and encodes them with its
frozen vision tower. Frame indices count every observed frame of the episode (demonstration frames
first), matching the recorded-episode timestep indices used offline.
"""

import numpy as np

from mme_vla_suite.memory_writer.writer import MemoryWriter, WriterFrame, frame_from_client
from mme_vla_suite.shared.causal_memory import EvidenceRef
from mme_vla_suite.shared.crop_encoder import crop_uint8
from mme_vla_suite.shared.structured_memory import evidence_key



class OnlineMemoryClient:
    def __init__(self, episode: str, instruction: str, exec_start: int, *, goals: bool = False, scene: bool = False,
                 crops: bool = True):
        self.writer = MemoryWriter(episode, instruction, exec_start, goals=goals, scene=scene)
        self.crops = crops  # the symbolic-memory Reader reads no evidence crops
        # Every observed frame of the episode (<= ~2000 x 196 KB). A pick is confirmed at the lift and cites
        # the pre-grasp frame; a policy can hold an object for hundreds of frames before lifting it.
        self.frames: dict[int, np.ndarray] = {}
        self.t = -1
        self.pending_updates: list[dict] = []
        self.pending_crops: dict[str, np.ndarray] = {}

    def add_frame(self, image: np.ndarray, geometry: dict) -> None:
        self.observe(frame_from_client(image, geometry))

    def observe(self, frame: WriterFrame) -> None:
        self.t += 1
        self.frames[self.t] = frame.rgb
        records = self.writer.observe(self.t, frame)
        if not records:
            return
        self.pending_updates.append({"frame": self.t, "records": records})
        if not self.crops:
            return
        frames = self.frames
        for record in records:
            for e in record["evidence"]:
                if e["crop_xyxy"] is None or e["camera"] == "robot_state":
                    continue
                if e["frame"] not in frames:
                    raise ValueError(f"Evidence frame {e['frame']} is no longer buffered")
                self.pending_crops[evidence_key(EvidenceRef(**e))] = crop_uint8(frames[e["frame"]], e["crop_xyxy"])

    def payload(self) -> dict:
        """Fields for the next policy query; updates and crops are sent once."""
        out = {"memory_episode": self.writer.episode, "memory_prefix_frame": self.t,
               "memory_exec_start": self.writer.exec_start,
               "memory_updates": self.pending_updates, "memory_active_entities": list(self.writer.active_entities),
               "memory_evidence_crops": self.pending_crops}
        self.pending_updates, self.pending_crops = [], {}
        return out


class OnlineReferenceClient:
    """Diagnostic reference memory in closed loop (never benchmark-eligible).

    Uses the solver's per-frame `grounded_subgoal_online` text that the benchmark exposes (demonstration
    frames at reset, the current subgoal after each step) and the same segmenting and dating as the
    offline reference stream (`robomme_annotations.segments`, `reference_memory.reference_updates`), so the
    online updates equal the offline ones frame for frame.
    """

    def __init__(self, episode: str, exec_start: int):
        self.episode, self.exec_start = episode, exec_start
        self.texts: list[str] = []
        self.frames: list[np.ndarray] = []
        self.sent = -1

    def add_frame(self, image: np.ndarray, subgoal_text: str) -> None:
        self.texts.append(subgoal_text)
        self.frames.append(np.asarray(image, np.uint8))

    def payload(self) -> dict:
        from mme_vla_suite.shared.reference_memory import active_entities, reference_updates
        from mme_vla_suite.shared.robomme_annotations import segments

        t = len(self.texts) - 1
        demo = [i < self.exec_start for i in range(len(self.texts))]
        segs = segments(self.texts, demo)
        updates = [u for u in reference_updates(self.episode, segs) if self.sent < u["frame"] <= t]
        crops = {}
        for update in updates:
            for record in update["records"]:
                for e in record["evidence"]:
                    if e["crop_xyxy"] is not None and e["camera"] != "robot_state":
                        crops[evidence_key(EvidenceRef(**e))] = crop_uint8(self.frames[e["frame"]], e["crop_xyxy"])
        self.sent = t
        return {"memory_episode": self.episode, "memory_prefix_frame": t, "memory_updates": updates,
                "memory_active_entities": list(active_entities(segs, t)), "memory_evidence_crops": crops}
