"""Recognizer behaviour on synthetic 256 x 256 front images (table colour and object colours as rendered by
RoboMME; a real front-camera extrinsic with the arm at its home pose, which projects outside the image)."""
import numpy as np

from mme_vla_suite.memory_writer.writer import MemoryWriter, WriterFrame

EXTRINSIC = np.array([[0.0, 1.0, 0.0, 0.0],
                      [0.894427, 0.0, -0.447214, -0.089443],
                      [-0.447214, 0.0, -0.894427, 0.491935]], np.float32)
HOME = np.array([-0.0605, 0.0, 0.5211, -3.1416, 0.0, 0.0], np.float32)
OPEN = np.array([0.04, 0.04], np.float32)
TABLE, GREY, BLUE, PURPLE = (234, 137, 80), (150, 150, 150), (30, 30, 200), (170, 60, 220)


def scene(containers=(), cubes=(), rings=()):
    rgb = np.empty((256, 256, 3), np.uint8)
    rgb[:] = TABLE
    for row, col in containers:
        rgb[row - 8:row + 8, col - 8:col + 8] = GREY
    for row, col in cubes:
        rgb[row - 6:row + 6, col - 6:col + 6] = BLUE
    rows, cols = np.ogrid[:256, :256]
    for row, col in rings:
        d2 = (rows - row) ** 2 + (cols - col) ** 2
        rgb[(d2 >= 25) & (d2 <= 81)] = PURPLE
    return WriterFrame(rgb, HOME, OPEN, EXTRINSIC)


def records(writer, t, frame, kind=None, predicate=None, prefix=""):
    return [r for r in writer.observe(t, frame) if (kind is None or r["kind"] == kind)
            and (predicate is None or r["predicate"] == predicate) and r["record_id"].startswith(prefix)]


def test_a_cube_vanishing_under_a_container_binds_to_it():
    w = MemoryWriter("e", "watch the video carefully, then pick up the container hiding the blue cube", 0, scene=True)
    cube = [(120, 80)]
    hides = []
    hides += records(w, 0, scene(cubes=cube), "belief", "hides")
    t = 1
    for _ in range(8):  # the cube is established; two containers appear at rest
        hides += records(w, t, scene([(120, 160), (160, 160)], cube), "belief", "hides")
        t += 1
    for col in range(158, 78, -3):  # container A slides over the cube
        hides += records(w, t, scene([(120, col), (160, 160)], cube if col > 92 else ()), "belief", "hides")
        t += 1
    for _ in range(6):
        hides += records(w, t, scene([(120, 80), (160, 160)]), "belief", "hides")
        t += 1
    assert [(r["object"], r["value"]) for r in hides] == [("blue cube", "row 120 col 80")]


def test_a_resting_container_beside_the_cube_does_not_consume_the_binding():
    # The cube vanishes while the only resting container is 30 px away (not on it); the container that is dropped
    # onto the cube afterwards must still bind (the unmask demonstrations cover the cubes one after another).
    w = MemoryWriter("e", "watch the video carefully, then pick up the container hiding the blue cube", 0, scene=True)
    cube = [(120, 80)]
    hides = []
    t = 0
    for _ in range(10):  # cube and a bystander container at rest
        hides += records(w, t, scene([(120, 110)], cube), "belief", "hides")
        t += 1
    for _ in range(6):  # the cube is covered by a container the detector has not resolved yet
        hides += records(w, t, scene([(120, 110)]), "belief", "hides")
        t += 1
    for _ in range(8):  # the covering container is now detected, resting on the cube's position
        hides += records(w, t, scene([(120, 110), (120, 80)]), "belief", "hides")
        t += 1
    assert [(r["object"], r["value"]) for r in hides] == [("blue cube", "row 120 col 80")]


def test_an_occluded_target_keeps_its_position_and_identity():
    w = MemoryWriter("e", "pick up the red cube and place it on the target", 60, scene=True)
    records(w, 0, scene(rings=[(110, 100), (110, 130)]), "grounding", prefix="scene-")
    for t in range(1, 20):  # a cube covers half of target 0: the visible fragment is not a new position
        frame = scene(rings=[(110, 100), (110, 130)])
        frame.rgb[104:117, 94:101] = BLUE
        assert not records(w, t, frame, "grounding", prefix="scene-")
    for t in range(20, 40):
        assert not records(w, t, scene(rings=[(110, 100), (110, 130)]), "grounding", prefix="scene-")
    out = records(w, 60, scene(rings=[(110, 100), (110, 130)]), "grounding", prefix="scene-")
    assert [(r["record_id"], r["value"]) for r in out] == [("scene-e-target0", "row 110 col 100"),
                                                           ("scene-e-target1", "row 110 col 130")]


def test_target_ids_persist_and_moved_targets_are_regrounded():
    w = MemoryWriter("e", "pick up the red cube and place it on the target", 60, scene=True)
    out = records(w, 0, scene(rings=[(110, 100), (110, 130)]), "grounding", prefix="scene-")
    assert [(r["record_id"], r["value"]) for r in out] == [("scene-d-target0", "row 110 col 100"),
                                                           ("scene-d-target1", "row 110 col 130")]
    moved = []
    for t in range(1, 47):  # target 0 slides down a lane by 40 px, target 1 stays; re-grounded after 7 still frames
        moved += records(w, t, scene(rings=[(110 + min(40, t), 100), (110, 130)]), "grounding", prefix="scene-")
    assert [(r["record_id"], r["value"]) for r in moved] == [("scene-d-target0", "row 150 col 100")]
    for t in range(47, 60):
        assert not records(w, t, scene(rings=[(150, 100), (110, 130)]), "grounding", prefix="scene-")
    out = records(w, 60, scene(rings=[(150, 100), (110, 130)]), "grounding", prefix="scene-")  # the reset keeps ids
    assert [(r["record_id"], r["value"]) for r in out] == [("scene-e-target0", "row 150 col 100"),
                                                           ("scene-e-target1", "row 110 col 130")]
