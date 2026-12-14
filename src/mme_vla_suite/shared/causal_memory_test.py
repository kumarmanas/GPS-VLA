from dataclasses import asdict, replace

import pytest

from mme_vla_suite.shared.causal_memory import EvidenceRef, MemoryRecord, MemoryState, Subgoal, replay_prefix


def record(frame=1, phase="execution", source="predicted", record_id="completion1"):
    return MemoryRecord(record_id, "event", "pick_place", "red_cube", "tray", True, phase, frame, 0.9,
                        (EvidenceRef("ep", frame, phase, "front", source),), confirmed=True)


def test_demo_and_repeated_observations_do_not_increment_progress():
    state = MemoryState("ep")
    goal = Subgoal("pick_place", "red_cube", "tray", 2)
    state.update(1, [record(phase="demonstration", record_id="demo1")])
    assert state.completed_count(goal) == 0
    state.update(2, [record(frame=2)])
    state.update(3, [record(frame=3)])
    assert state.completed_count(goal) == 1
    state.update(4, [record(frame=4, record_id="completion2")])
    assert state.completed_count(goal) == 2


def test_reference_facts_and_future_evidence_are_rejected():
    state = MemoryState("ep")
    with pytest.raises(ValueError, match="Reference"):
        state.update(1, [record(source="reference")])
    with pytest.raises(ValueError, match="Future"):
        state.update(1, [record(frame=2)])
    with pytest.raises(ValueError, match="future"):
        replace(record(), evidence=(EvidenceRef("ep", 2, "execution", "front"),))
    assert state.records == {} and state.frame == -1


def test_reset_and_cross_episode_isolation():
    state = MemoryState("other")
    with pytest.raises(ValueError, match="Cross-episode"):
        state.update(1, [record()])
    assert MemoryState("ep").records == {}


def test_binding_swap_requires_new_record_and_preserves_ambiguity():
    state = MemoryState("ep")
    first = replace(record(), kind="belief", predicate="inside", confirmed=False)
    state.update(1, [first])
    with pytest.raises(ValueError, match="binding"):
        state.update(2, [replace(first, object="other_tray")])
    second = replace(first, record_id="hypothesis2", object="other_tray")
    state.update(2, [second])
    state.update(3, [])  # A missed detection is not deletion.
    assert len(state.select()["records"]) == 2


def test_online_and_prefix_replay_are_identical_and_overflow_is_visible():
    updates = [{"frame": n, "records": [asdict(record(frame=n, record_id=f"event{n}"))]} for n in range(1, 5)]
    online = MemoryState("ep")
    for update in updates[:3]:
        online.update(update["frame"], [MemoryRecord.from_dict(r) for r in update["records"]])
    offline = replay_prefix("ep", updates, 3)
    assert online.select() == offline.select()
    assert len(offline.select(limit=2)["omitted_record_ids"]) == 1
    assert len(offline.records) == 3


def test_reference_snapshot_remains_labeled():
    state = MemoryState("ep", allow_reference=True)
    state.update(1, [record(source="reference")])
    assert state.select()["reference_assisted"] is True
