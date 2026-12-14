"""Online client == offline writer on a recorded episode (frames, updates, evidence keys, crops)."""
import os
from pathlib import Path

import numpy as np
import pytest

from mme_vla_suite.memory_writer.online import OnlineMemoryClient
from mme_vla_suite.memory_writer.writer import MemoryWriter, frame_from_h5
from mme_vla_suite.shared.causal_memory import EvidenceRef
from mme_vla_suite.shared.crop_encoder import crop_pixels, normalize_crops
from mme_vla_suite.shared.structured_memory import evidence_key

RAW = Path(os.environ.get("ROBOMME_RAW_H5", "data/robomme_data_h5"))


@pytest.mark.skipif(not (RAW / "record_dataset_VideoRepick.h5").exists(), reason="recorded episodes not available")
def test_online_client_matches_offline_writer():
    h5py = pytest.importorskip("h5py")
    with h5py.File(RAW / "record_dataset_VideoRepick.h5", "r") as f:
        group = f["episode_0"]
        n = sum(k.startswith("timestep_") for k in group)
        exec_start = next(t for t in range(n) if not group[f"timestep_{t}/info/is_video_demo"][()])
        instruction = group["setup/task_goal"][()][0].decode()
        offline = MemoryWriter("episode_x", instruction, exec_start)
        online = OnlineMemoryClient("episode_x", instruction, exec_start)
        frames = {}
        sent_updates, sent_crops = [], {}
        for t in range(n):
            frame = frame_from_h5(group, t)
            frames[t] = frame.rgb
            offline.observe(t, frame)
            online.observe(frame)
            if t % 16 == 0 or t == n - 1:
                payload = online.payload()
                assert payload["memory_prefix_frame"] == t
                sent_updates += payload["memory_updates"]
                sent_crops.update(payload["memory_evidence_crops"])
    assert sent_updates == offline.updates and offline.updates
    expected = {evidence_key(EvidenceRef(**e)): crop_pixels(frames[e["frame"]], e["crop_xyxy"])
                for u in offline.updates for r in u["records"] for e in r["evidence"] if e["crop_xyxy"]}
    assert set(sent_crops) == set(expected)
    for key, crop in sent_crops.items():
        np.testing.assert_array_equal(normalize_crops(crop), expected[key])


@pytest.mark.skipif(not (RAW / "record_dataset_VideoPlaceOrder.h5").exists(), reason="recorded episodes not available")
def test_online_reference_client_matches_offline_reference_stream():
    h5py = pytest.importorskip("h5py")
    from mme_vla_suite.memory_writer.online import OnlineReferenceClient
    from mme_vla_suite.shared.reference_memory import reference_updates
    from mme_vla_suite.shared.robomme_annotations import segments

    with h5py.File(RAW / "record_dataset_VideoPlaceOrder.h5", "r") as f:
        group = f["episode_1"]
        n = sum(k.startswith("timestep_") for k in group)
        texts = [group[f"timestep_{t}/info/grounded_subgoal_online"][()].decode() for t in range(n)]
        demo = [bool(group[f"timestep_{t}/info/is_video_demo"][()]) for t in range(n)]
        exec_start = demo.index(False)
        client = OnlineReferenceClient("episode_x", exec_start)
        sent = []
        for t in range(n):
            client.add_frame(group[f"timestep_{t}/obs/front_rgb"][()], texts[t])
            if t >= exec_start and (t - exec_start) % 16 == 0 or t == n - 1:
                sent += client.payload()["memory_updates"]
    offline = reference_updates("episode_x", segments(texts, [t < exec_start for t in range(n)]))
    assert sent == offline and offline
