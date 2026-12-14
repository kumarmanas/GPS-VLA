import types

import flax.nnx as nnx
import jax
import jax.numpy as jnp
import numpy as np

from mme_vla_suite.symbolic_memory.cache import episode_snapshots, with_ages
from mme_vla_suite.symbolic_memory.interface import FIELD_SIZES, FIELDS, MAX_RECORDS, TARGET, ENTITY, recency_bucket, cell
from mme_vla_suite.symbolic_memory.reader import ConceptMemoryReader, permute_entities
from mme_vla_suite.symbolic_memory.runtime import SymbolicMemoryRuntime, pack, unpack
from mme_vla_suite.symbolic_memory.writer import ConceptMemoryWriter, select

UNMASK = "watch the video carefully, then pick up the container hiding the blue cube"


def rec(rid, kind, predicate, subject, obj, value, phase, t, confidence=1.0):
    return {"record_id": rid, "kind": kind, "predicate": predicate, "subject": subject, "object": obj,
            "value": value, "phase": phase, "observed_at": t, "confidence": confidence, "confirmed": kind == "event",
            "evidence": []}


def unmask_updates():
    return [
        {"frame": 35, "records": [rec("hides-blue-d", "belief", "hides", "container", "blue cube", "row 98 col 139",
                                      "demonstration", 35, 0.9),
                                  rec("hides-red-d", "belief", "hides", "container", "red cube", "row 130 col 91",
                                      "demonstration", 35, 0.9)]},
        {"frame": 80, "records": [rec("loc-e1", "grounding", "located at", "container", None, "row 99 col 140",
                                      "execution", 80),
                                  rec("event-e1", "event", "pick up", "container", None, 1, "execution", 80)]},
    ]


def test_selection_and_parameters():
    spec = select("put two red cubes and one green cube into the bin, then press the button to stop")
    assert spec.task == "BinFill" and spec.params["required"] == {"red": 2, "green": 1}
    assert {"holding", "release", "containment", "cycle"} <= spec.concepts  # dependency closure
    assert "inside" not in select("pick up the green cube and place it on the target, then press the button").concepts
    assert select("press the button to stop the cube just as it reaches the target for the third time").params[
        "ordinal"] == 3


def test_interface_encoding():
    assert [recency_bucket(d) for d in (0, -3, 1, 2, 3, 4, 1000, 10**6)] == [0, 0, 1, 2, 2, 3, 10, 15]
    assert cell(0, 0) == (1, 1) and cell(255, 255) == (32, 32) and cell(98, 139) == (13, 18)


def test_goal_binds_the_hiding_container():
    w = ConceptMemoryWriter(UNMASK, exec_start=66)
    w.update(35, unmask_updates()[0]["records"])
    rows = w.rows(70)
    goal = next(r for r in rows if r.type == "goal")
    container = next(e for e in w.entities if e.type == "container" and e.pos == (98.0, 139.0))
    assert goal.entity == container.slot and goal.cell == cell(98, 139) and goal.marks == 2  # frontier
    inside = [r for r in rows if r.type == "belief" and r.relation == "inside"]
    assert len(inside) == 2 and all(r.value == "true" for r in inside)
    w.update(80, unmask_updates()[1]["records"])
    goal = next(r for r in w.rows(81) if r.type == "goal")
    assert goal.marks == 1 and goal.value == "true"  # satisfied by the observed pick
    assert sum(r.relation == "HOLDING_ESTABLISHED" for r in w.rows(81)) == 1


def test_events_recorded_once_and_demonstration_is_not_progress():
    w = ConceptMemoryWriter("pick up the red cube and place it on the target, repeating this action two times, "
                            "then press the button to stop", exec_start=10)
    pick = rec("event-d1", "event", "pick up", "red cube", None, 1, "demonstration", 5)
    w.update(5, [pick])
    assert not any(r.type == "event" for r in w.rows(5))
    e_pick = rec("event-e1", "event", "pick up", "red cube", None, 1, "execution", 20)
    loc = rec("loc-e1", "grounding", "located at", "red cube", None, "row 50 col 60", "execution", 20)
    w.update(20, [e_pick, loc])
    w.update(21, [e_pick, loc])  # the same event again adds nothing
    assert sum(r.relation == "HOLDING_ESTABLISHED" for r in w.rows(22)) == 1


def test_goal_follows_the_container_after_a_swap():
    # The blue cube's container (A) is reported hidden at one place, then the containers swap and the recognizer
    # re-emits the belief where A came to rest; repeated emissions must not pin the goal to the old binding.
    w = ConceptMemoryWriter(UNMASK, exec_start=66)
    for t in (10, 20, 30):
        w.update(t, [rec("hides-blue-d", "belief", "hides", "container", "blue cube", "row 98 col 139",
                         "demonstration", t, 0.9)])
    w.update(50, [rec("hides-blue-d", "belief", "hides", "container", "blue cube", "row 130 col 60",
                      "demonstration", 50, 0.9)])
    goal = next(r for r in w.rows(70) if r.type == "goal")
    assert goal.cell == cell(130, 60)
    inside = {(r.entity, r.target): r for r in w.rows(70) if r.type == "belief" and r.relation == "inside"}
    old = next(r for r in inside.values() if r.marks & 8)  # the excluded earlier binding
    assert old.value == "false" and old.target != goal.entity


def test_highlighted_cubes_get_one_pick_goal_each():
    w = ConceptMemoryWriter("press the button, then pick up every highlighted red cube and put it down, "
                            "then press the button again", exec_start=0)
    for k, (row, col) in enumerate(((60, 40), (60, 120))):
        w.update(5 + k, [rec(f"loc-e{k + 1}", "grounding", "located at", "red cube", None, f"row {row} col {col}",
                             "execution", 5 + k),
                         rec(f"event-e{k + 1}", "event", "highlighted", "red cube", None, 1, "execution", 5 + k, 0.9)])
    w.update(30, [rec("loc-e3", "grounding", "located at", "button", None, "row 200 col 128", "execution", 30),
                  rec("event-e3", "event", "press", "button", None, 1, "execution", 30)])
    picks = [g for g in w.tracker.goals if g.predicate == "pick up"]
    assert len(picks) == 2 and len({g.subject for g in picks}) == 2
    frontier = next(r for r in w.rows(31) if r.type == "goal" and r.marks & 2)
    assert frontier.relation == "holding" and frontier.cell == cell(60, 40)
    # The policy picks the other cube first: the remaining pick goal moves to the cube still on the table.
    w.update(40, [rec("loc-e4", "grounding", "located at", "red cube", None, "row 60 col 120", "execution", 40),
                  rec("event-e4", "event", "pick up", "red cube", None, 1, "execution", 40)])
    w.update(50, [rec("loc-e5", "grounding", "located at", "red cube", None, "row 90 col 120", "execution", 50),
                  rec("event-e5", "event", "put onto", "red cube", "table", 1, "execution", 50)])
    frontier = next(r for r in w.rows(51) if r.type == "goal" and r.marks & 2)
    assert frontier.relation == "holding" and frontier.cell == cell(60, 40)


def test_scene_groundings_do_not_displace_a_tracked_cube():
    w = ConceptMemoryWriter("watch the video carefully, then pick up the cube that was previously picked up",
                            exec_start=40)
    w.update(5, [rec("loc-d1", "grounding", "located at", "red cube", None, "row 100 col 100", "demonstration", 5),
                 rec("event-d1", "event", "pick up", "red cube", None, 1, "demonstration", 5)])
    w.update(9, [rec("loc-d2", "grounding", "located at", "red cube", None, "row 120 col 100", "demonstration", 9),
                 rec("event-d2", "event", "put onto", "red cube", "table", 1, "demonstration", 9)])
    # At the first execution frame the track places the demonstrated cube; a neighbouring cube 24 px away is
    # grounded in the same frame and must become its own entity rather than capture the tracked one.
    w.update(40, [rec("picked-red0-d1-e", "belief", "previously picked", "red cube", None, "row 150 col 60",
                      "execution", 40, 0.9),
                  rec("scene-e-red0", "grounding", "located at", "red cube", None, "row 150 col 84", "execution", 40, 0.9),
                  rec("scene-e-red1", "grounding", "located at", "red cube", None, "row 150 col 60", "execution", 40, 0.9)])
    goal = next(r for r in w.rows(41) if r.type == "goal" and r.marks & 2)
    assert goal.cell == cell(150, 60)
    assert sorted(e.pos for e in w.entities if e.type == "cube") == [(150.0, 60.0), (150.0, 84.0)]


def test_region_entities_keep_their_scene_position():
    w = ConceptMemoryWriter("pick up the red cube and place it on the target, then press the button", exec_start=0)
    w.update(0, [rec("scene-e-target0", "grounding", "located at", "target", None, "row 120 col 200", "execution", 0, 0.9),
                 rec("scene-e-red0", "grounding", "located at", "red cube", None, "row 100 col 50", "execution", 0, 0.9)])
    w.update(20, [rec("loc-e1", "grounding", "located at", "red cube", None, "row 100 col 50", "execution", 20),
                  rec("event-e1", "event", "pick up", "red cube", None, 1, "execution", 20)])
    w.update(40, [rec("loc-e2", "grounding", "located at", "target", None, "row 128 col 212", "execution", 40),
                  rec("event-e2", "event", "put onto", "red cube", "target", 1, "execution", 40)])
    target = next(e for e in w.entities if e.type == "target")
    assert target.pos == (120.0, 200.0) and sum(e.type == "target" for e in w.entities) == 1
    # A later reset-scene grounding with the same recognizer id moves that entity rather than creating another.
    w.update(60, [rec("scene-e-target0", "grounding", "located at", "target", None, "row 150 col 170", "execution", 60, 0.9)])
    assert target.pos == (150.0, 170.0) and sum(e.type == "target" for e in w.entities) == 1


def test_second_press_goal_has_no_cell_when_both_buttons_are_unknown():
    w = ConceptMemoryWriter("first press both buttons on the table, then pick up the container hiding the blue cube",
                            exec_start=0)
    w.update(10, [rec("loc-e1", "grounding", "located at", "button", None, "row 62 col 145", "execution", 10),
                  rec("event-e1", "event", "press", "button", None, 1, "execution", 10)])
    frontier = next(r for r in w.rows(11) if r.type == "goal" and r.marks & 2)
    assert frontier.relation == "activated" and frontier.cell is None


def test_movecube_demonstration_records_the_manner():
    w = ConceptMemoryWriter("watch the video carefully, then move the cube to the target in the same manner",
                            exec_start=30)
    w.update(5, [rec("loc-d1", "grounding", "located at", "cube", None, "row 100 col 100", "demonstration", 5),
                 rec("event-d1", "event", "pick up", "cube", None, 1, "demonstration", 5)])
    w.update(9, [rec("loc-d2", "grounding", "located at", "target", None, "row 120 col 160", "demonstration", 9),
                 rec("event-d2", "event", "put onto", "cube", "target", 1, "demonstration", 9)])
    assert any(r.type == "belief" and r.relation == "manner:grasp_putdown" for r in w.rows(10))


def test_online_runtime_matches_offline_cache():
    updates = unmask_updates()
    frames, stamped = episode_snapshots(updates, UNMASK, 66)
    runtime = SymbolicMemoryRuntime()
    sent = 0
    for t in (66, 70, 80, 95, 130):
        new = [u for u in updates[sent:] if u["frame"] <= t]
        sent += len(new)
        packed, _ = runtime.infer_inputs({"memory_episode": "e", "memory_prefix_frame": t, "memory_exec_start": 66,
                                          "memory_updates": new, "prompt": UNMASK})
        k = int(np.searchsorted(frames, t, side="right")) - 1
        ids, mask = with_ages(stamped[k], t)
        online_ids, online_mask = unpack(packed["fact_token_ids"], packed["fact_mask"])
        np.testing.assert_array_equal(online_ids, ids)
        np.testing.assert_array_equal(online_mask, mask)


def test_pack_round_trip_and_field_ranges():
    frames, stamped = episode_snapshots(unmask_updates(), UNMASK, 66)
    ids, mask = with_ages(stamped[-1], 200)
    packed = pack(ids, mask)
    back_ids, back_mask = unpack(packed["fact_token_ids"], packed["fact_mask"])
    np.testing.assert_array_equal(back_ids, ids)
    assert (ids < np.asarray(FIELD_SIZES)).all() and ids.shape == (MAX_RECORDS, len(FIELDS))


def test_reader_tokens_and_entity_permutation():
    frames, stamped = episode_snapshots(unmask_updates(), UNMASK, 66)
    ids, mask = with_ages(stamped[-1], 200)
    ids, mask = jnp.asarray(ids)[None], jnp.asarray(mask)[None]
    reader = ConceptMemoryReader(64, rngs=nnx.Rngs(0), width=32, mlp=64)
    tokens, out_mask = reader(ids, mask)
    assert tokens.shape == (1, MAX_RECORDS, 64) and bool(jnp.all(tokens[~mask] == 0))
    perm = permute_entities(jax.random.key(1), ids)
    assert bool(jnp.all((perm[..., ENTITY] == 0) == (ids[..., ENTITY] == 0)))  # slot 0 stays fixed
    # A bijection: records about the same entity keep sharing a slot after renaming.
    pairs = {(int(a), int(b)) for a, b in zip(ids[0, :, ENTITY], perm[0, :, ENTITY])}
    assert len({a for a, _ in pairs}) == len(pairs) == len({b for _, b in pairs})
    assert bool(jnp.all(perm[..., [k for k in range(len(FIELDS)) if k not in (ENTITY, TARGET)]]
                        == ids[..., [k for k in range(len(FIELDS)) if k not in (ENTITY, TARGET)]]))
    # Records form a set: permuting record positions permutes the tokens.
    order = jnp.asarray(np.r_[np.random.default_rng(0).permutation(int(mask.sum())), np.arange(int(mask.sum()), MAX_RECORDS)])
    shuffled, _ = reader(ids[:, order], mask[:, order])
    np.testing.assert_allclose(np.asarray(shuffled), np.asarray(tokens[:, order]), atol=1e-4)


# RoboMME-Plus instruction templates (released training set, 2026-10-30): counts beyond six, passes beyond the
# fifth, left-to-right swings, "all containers hiding X cubes", "the object that was picked up", "after the button".
def test_plus_instruction_vocabulary():
    from mme_vla_suite.memory_writer.goals import GoalTracker, plan
    from mme_vla_suite.memory_writer.writer import instruction_entities

    eight = ("pick up the green cube and place it on the target, repeating this pick-and-place action eight times, "
             "then press the button to stop.")
    assert select(eight).params["count"] == 8
    assert [g.predicate for g in plan(eight, [])].count("pick up") == 8
    assert select("press the button to stop the cube just as it reaches the target for the ninth time").params[
        "ordinal"] == 9
    swing = ("pick up the red cube, move it to the left-side target and then to the right-side target, repeating this "
             "left-to-right swing motion four times, then put down the cube and press the button to stop")
    assert select(swing).params["swing_order"] == ["left target", "right target"]
    assert [g.subject for g in plan(swing, [])][1:3] == ["left target", "right target"]
    old = ("pick up the red cube, move it to the top of the right-side target, then move it to the top of the "
           "left-side target, repeating this back and forth motion two times, then put it down and press the button")
    assert select(old).params["swing_order"] == ["right target", "left target"]
    unmask = ("Watch the video carefully, then pick up the container hiding the red cube, followed by all containers "
              "hiding green cubes, and finally the one hiding the blue cube.")
    assert select(unmask).task == "VideoUnmask" and select(unmask).params["targets"] == ["red", "green", "blue"]
    goals = plan(unmask, [])
    assert [(g.subject.split()[2], g.repeat) for g in goals if g.predicate == "pick up"] == [
        ("red", False), ("green", True), ("blue", False)]
    repick = ("watch the video carefully, identify the object that was picked up, then pick up and place down the "
              "same object twice, finally press the button to stop")
    assert select(repick).task == "VideoRepick" and "cube" in instruction_entities(repick)
    assert [g.predicate for g in plan(repick, [])] == ["pick up", "put down", "pick up", "put down", "press (finish)"]
    after = "watch the video carefully, then place the blue cube on the target where it was first placed after the button was pressed"
    assert select(after).params["relation"] == "after"
    assert select(after.replace("after", "before")).params["relation"] == "before"
    highlight = "first press the button, then pick up all highlighted cubes one by one, finally press the button to stop"
    tracker = GoalTracker("t", highlight)
    tracker.start(0)
    tracker.on_event(1, "highlighted", "red cube", None)
    tracker.on_event(2, "press", "button", None)
    assert [g.predicate for g in tracker.goals] == ["press", "pick up", "press"]


def test_repeated_unmask_goal_expands_while_containers_remain():
    from mme_vla_suite.memory_writer.goals import GoalTracker

    text = "Watch the video carefully, then pick up all containers hiding green cubes, and finally the one hiding the red cube."
    left = {"green": 2}
    tracker = GoalTracker("t", text, remaining=lambda color: left.get(color, 0))
    tracker.start(0)
    assert [g.subject for g in tracker.goals] == ["container hiding green cube", "container", "container hiding red cube"]
    left["green"] = 1
    tracker.on_event(5, "pick up", "container", None)  # first green container picked, one more believed covered
    assert [g.predicate for g in tracker.goals][:4] == ["pick up", "put down", "pick up", "put down"]
    assert tracker.goals[2].subject == "container hiding green cube" and tracker.index == 1
    tracker.on_event(6, "put down", "container", None)
    left["green"] = 0
    tracker.on_event(7, "pick up", "container", None)  # second green container: nothing left, move to red
    assert tracker.goals[tracker.index].predicate == "put down" and tracker.goals[-1].subject == "container hiding red cube"
    assert len(tracker.goals) == 5
