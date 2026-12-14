"""Causal, observation-only structured-memory writer for RoboMME (the predicted-memory condition).

The writer consumes, frame by frame, exactly what the evaluation client observes: the front RGB
image, the end-effector pose, the gripper opening and the front-camera extrinsic, plus the task
instruction and the index of the first execution frame. It never sees solver subgoals or simulator
state. `observe(t, frame)` returns the records written at frame t; the same object runs offline over
recorded demonstrations and online inside the evaluation client, so cached prefixes and deployed
memory come from one transition function.

Evidence:
- Gripper opening (~0.018 m holding a cube or container, ~0.009 m a peg, ~0 m closed empty) and
  end-effector height give grasps, lifts, releases, button presses and pushes.
- End-effector trajectories give stick paths (PatternLock, RouteStick) and swings between targets.
- Per-frame colour segmentation (see `pixels.py`) tracks cubes, purple targets, neutral containers and
  white highlight discs: which container covered which cube (tracked through swaps), highlighted
  cubes, and a free-moving cube reaching a target.

World axes (fixed by the benchmark, checked on training episodes): +x is the robot's forward, +y its
left. Records follow the reference vocabulary where the observation supports it.
"""

from collections import Counter, deque
from dataclasses import asdict, dataclass
import re

import numpy as np

from scipy import ndimage

from mme_vla_suite.memory_writer.goals import GoalTracker
from mme_vla_suite.memory_writer.pixels import (CUBE_COLORS, Tracker, blobs, color_masks, component_points, crop_box,
                                                cube_blobs, project, ring_fraction, table_points, target_rings)
from mme_vla_suite.shared.causal_memory import EvidenceRef, MemoryRecord

OPEN, HOLD, EMPTY = "open", "hold", "empty"
PEG_WIDTH = 0.013  # holding widths: peg ~0.009, cube/container ~0.018
LIFT = 0.03  # m above the grasp height before a grasp counts as a pick
PRESS_ARMED, PRESS_DEPTH = 0.06, 0.035  # an empty-gripper dip from above PRESS_ARMED to below PRESS_DEPTH
PUSH_TRAVEL = 0.06  # m of low, empty-gripper horizontal travel
MOVING = 0.0015  # m/frame: end-effector speed separating motion from pauses
TELEPORT = 0.03  # m/frame: larger jumps are resets, not motion


@dataclass(frozen=True)
class WriterFrame:
    rgb: np.ndarray  # (256, 256, 3) uint8 front image
    eef: np.ndarray  # (6,) xyz + rpy, world frame
    gripper: np.ndarray  # (2,) finger openings (m)
    extrinsic: np.ndarray  # (3, 4) OpenCV world->camera


def frame_from_h5(episode_group, t: int) -> WriterFrame:
    obs = episode_group[f"timestep_{t}/obs"]
    return WriterFrame(obs["front_rgb"][()], obs["eef_state"][()].astype(np.float32),
                       obs["gripper_state"][()].astype(np.float32), obs["front_camera_extrinsic"][()].astype(np.float32))


def frame_from_client(image: np.ndarray, geometry: dict) -> WriterFrame:
    """From the evaluation client's per-frame geometry (`EnvRunner._frame_geometry`)."""
    return WriterFrame(np.asarray(image, np.uint8), np.asarray(geometry["eef"], np.float32),
                       np.asarray(geometry["gripper"], np.float32), np.asarray(geometry["front_extrinsic"], np.float32))


def instruction_entities(instruction: str) -> tuple[str, ...]:
    text = instruction.lower()
    found = [f"{c} cube" for c in CUBE_COLORS if re.search(rf"\b{c} (?:cube|block)", text)]
    for noun in ("button", "target", "container", "peg", "box", "bin", "stick"):
        if re.search(rf"\b{noun}", text):
            found.append(noun)
    if re.search(r"\b(?:cube|block|object)s?\b", text):  # RoboMME-Plus VideoRepick names its cubes "object"
        found.append("cube")
    return tuple(dict.fromkeys(found))


class MemoryWriter:
    def __init__(self, episode: str, instruction: str, exec_start: int, *, goals: bool = False, scene: bool = False):
        self.episode, self.exec_start = episode, exec_start
        # Optional groundings of the reset scene (targets and cubes at the first demonstration and execution
        # frames), used by the symbolic-memory Writer; off for the earlier predicted-memory streams.
        self.scene = scene
        # Optional subgoal/progress records (memory_writer/goals.py); off for the original predicted memory.
        self.goal_tracker = GoalTracker(episode, instruction) if goals else None
        self.instruction = instruction.lower()
        self.active_entities = instruction_entities(instruction)
        self.stick = "stick" in self.instruction
        self.pattern = self.stick and "pattern" in self.instruction
        self.swing = "right-side target" in self.instruction  # every SwingXtimes paraphrase names it
        self.updates: list[dict] = []
        self.counts: Counter = Counter()
        self.history: deque = deque(maxlen=8)  # (t, frame, masks) for pre-grasp evidence
        self.last_t = -1
        self._reset_motion()
        # Targets keep their track id for the whole episode (VideoPlace* hard episodes slide two targets into each
        # other's lane during the demonstration); ids are spawned in column order at the first reset scene. Rings
        # never coast: a partly occluded ring shifts its centroid, and coasting on that drift loses the target.
        self.target_tracks = Tracker(gate=20, coast=0)
        self.target_area: dict[int, float] = {}  # ring area at spawn: a fragment's centroid is not a new position
        self.target_emitted: dict[int, tuple[float, float]] = {}
        self.target_regions: list[dict] = []
        self.cube_tracks = {c: Tracker(gate=20) for c in CUBE_COLORS}
        self.container_tracks = Tracker(gate=16)
        self.containers_named = "container" in self.instruction
        self.bindings: dict[str, dict] = {}
        self.pending: dict[str, tuple[float, float]] = {}  # vanished cubes awaiting a settled container
        self.picked: dict[tuple, dict] = {}  # (color, track) -> last emitted rest position per phase
        self.highlight_active: dict[tuple, int] = {}
        self.static: dict[str, np.ndarray] | None = None  # neutral/white/object pixels of the first frame
        self.last_release_t = -10**6
        self.phase_start: dict[str, np.ndarray] | None = None

    # ---------------------------------------------------------------- records
    def phase(self, t: int) -> str:
        return "demonstration" if t < self.exec_start else "execution"

    @property
    def targets(self) -> list[tuple[float, float]]:
        return [(tr["row"], tr["col"]) for tr in self.target_tracks.tracks.values()]

    def _evidence(self, t: int, row: float | None, col: float | None) -> EvidenceRef:
        if row is None:
            return EvidenceRef(self.episode, t, self.phase(t), "robot_state", "predicted")
        return EvidenceRef(self.episode, t, self.phase(t), "front", "predicted", crop_box(row, col))

    def _event(self, t, predicate, subject, obj, where, evidence_t=None, *, confidence=1.0, value=None):
        """Confirmed event plus a grounding of where it happened; `where` is (row, col) or None."""
        phase = self.phase(t)
        key = (phase, predicate, subject, obj)
        self.counts[key] += 1
        n = self.counts[key]
        tag = f"{phase[0]}{sum(self.counts[k] for k in self.counts if k[0] == phase)}"
        row, col = where if where is not None else (None, None)
        ev = self._evidence(t if evidence_t is None else evidence_t, row, col)
        records = [MemoryRecord(f"event-{tag}", "event", predicate, subject, obj, n if value is None else value,
                                phase, t, confidence, (ev,), confirmed=True)]
        if where is not None:
            records.append(MemoryRecord(f"loc-{tag}", "grounding", "located at", obj or subject, None,
                                        f"row {int(round(row))} col {int(round(col))}", phase, t, confidence, (ev,)))
        return records

    # ---------------------------------------------------------------- main step
    def observe(self, t: int, frame: WriterFrame) -> list[dict]:
        if t <= self.last_t:
            raise ValueError("Frames must arrive in increasing order")
        records: list[MemoryRecord] = []
        if t == self.exec_start and self.last_t >= 0:
            records += self._end_of_demonstration()
            self._reset_motion()  # the benchmark resets the robot between demonstration and execution
        self.last_t = t
        masks = color_masks(frame.rgb)
        if t in (0, self.exec_start) or self.phase_start is None:
            self.phase_start = masks  # each phase starts from a reset scene (objects at rest)
        if self.static is None:
            # Scene structure present before anything moves (buttons, targets, sticks, robot base).
            self.static = {k: ndimage.binary_dilation(masks[k], iterations=3) for k in ("neutral", "white", "object")}
        self.history.append((t, frame, masks))
        ee_row, ee_col = project(frame.eef[:3], frame.extrinsic)
        records += self._gripper(t, frame, ee_row, ee_col)
        if self.stick:
            records += self._stick(t, frame)
        records += self._scene(t, frame, masks, ee_row, ee_col)
        if self.scene and t in (0, self.exec_start):
            records += self._reset_groundings(t)
        self.prev_eef = frame.eef[:3].astype(np.float64)
        if self.goal_tracker is not None:
            records = self._track_goals(t, records)
        if records:
            out = [asdict(r) for r in records]
            self.updates.append({"frame": t, "records": out})
            return out
        return []

    def _track_goals(self, t, records):
        """Feed demonstration events to the plan, start it at the first execution frame, advance it on events."""
        out = []
        for r in records:
            if r.kind == "event" and r.phase == "demonstration":
                self.goal_tracker.on_demo_event(r.predicate, r.subject, r.object)
        if t == self.exec_start:
            out += self.goal_tracker.start(t)
        for r in records:
            out.append(r)
            if r.kind == "event" and r.phase == "execution":
                out += self.goal_tracker.on_event(t, r.predicate, r.subject, r.object)
        return out

    def _target_grounding(self, t, k, tr):
        phase = self.phase(t)
        self.target_emitted[k] = (tr["row"], tr["col"])
        return MemoryRecord(f"scene-{phase[0]}-target{k}", "grounding", "located at", "target", None,
                            f"row {int(round(tr['row']))} col {int(round(tr['col']))}", phase, t, 0.9,
                            (self._evidence(t, tr["row"], tr["col"]),))

    def _moved_targets(self, t):
        """Re-ground a target whose whole ring came to rest more than 8 px from where it was last reported."""
        out = []
        for k, tr in sorted(self.target_tracks.tracks.items()):
            last = self.target_emitted.get(k)
            if tr["missed"] == 0 and tr["still"] >= 6 and last is not None \
                    and 0.8 <= tr["area"] / self.target_area[k] <= 1.25 \
                    and np.hypot(tr["row"] - last[0], tr["col"] - last[1]) > 8:
                out.append(self._target_grounding(t, k, tr))
        return out

    def _reset_groundings(self, t):
        """Where the targets and the visible cubes are in a reset scene."""
        out, phase = [], self.phase(t)
        for k, tr in sorted(self.target_tracks.tracks.items()):
            if tr["missed"] == 0:
                out.append(self._target_grounding(t, k, tr))
        for color, tracker in self.cube_tracks.items():
            for k, tr in sorted(tracker.tracks.items()):
                if tr["missed"] == 0:
                    out.append(MemoryRecord(f"scene-{phase[0]}-{color}{k}", "grounding", "located at", f"{color} cube",
                                            None, f"row {int(round(tr['row']))} col {int(round(tr['col']))}", phase, t,
                                            0.9, (self._evidence(t, tr["row"], tr["col"]),)))
        return out

    def _reset_motion(self):
        self.widths: deque = deque(maxlen=4)
        self.hold = None
        self.empty = None
        self.prev_eef = None
        self.path = None
        self.swing_state = None

    def _end_of_demonstration(self):
        """A demonstrated peg insertion ends by releasing on the last demonstration frame."""
        h, t = self.hold, self.exec_start - 1
        if h is None or h["subject"] != "peg" or "box" not in self.instruction or t < 0:
            return []
        frame = self.history[-1][1]
        row, col = project(frame.eef[:3], frame.extrinsic)
        return self._event(t, f"insert ({self._insert_side()})", "peg", "box", (row + 6, col))

    def _insert_side(self):
        ys = self.hold["ys"]
        # Inserting into the box's left side moves the peg toward -y (the robot's right), and vice versa.
        return "left" if ys[-1] - ys[0] < 0 else "right"

    # ---------------------------------------------------------------- gripper events
    def _gripper(self, t, frame, ee_row, ee_col):
        width = float(np.mean(frame.gripper))
        self.widths.append(width)
        state = OPEN if width > 0.03 else (EMPTY if width <= 0.004 else HOLD)
        stable = len(self.widths) >= 3 and max(self.widths) - min(self.widths) < 0.0015
        z = float(frame.eef[2])
        out = []
        if self.hold is None and state == HOLD and stable:
            self.hold = self._grasp(t, frame, width, ee_row, ee_col)
        if self.hold is not None:
            h = self.hold
            if state == HOLD:
                h["ys"].append(float(frame.eef[1]))
                if not h["lifted"] and z > h["z0"] + LIFT:
                    h["lifted"] = True
                    out += self._event(t, h["predicate"], h["subject"], None, h["where"], h["evidence_t"])
                out += self._swing(t, frame) if self.swing and h["lifted"] else []
            elif state == OPEN:
                if h["lifted"] or h["subject"] == "peg":
                    out += self._release(t, frame, ee_row, ee_col)
                self.hold = None
                self.swing_state = None
            elif stable:  # closed fully: the object slipped
                self.hold = None
        if state == EMPTY and stable:
            out += self._empty(t, frame, z, ee_row, ee_col)
        elif state != EMPTY:
            if self.empty is not None and self.empty["travel"] > PUSH_TRAVEL:
                out += self._event(t, "push", "cube", "target", self.empty["end"], self.empty["end_t"])
            self.empty = None
        return out

    def _grasp(self, t, frame, width, ee_row, ee_col):
        """What is held: peg by finger width; otherwise the nearest cube colour or neutral blob before closing."""
        earliest = max(self.history[0][0], self.exec_start if t >= self.exec_start else 0)
        evidence_t, _, masks = next((h for h in self.history if h[0] >= max(earliest, t - 6)), self.history[-1])
        hold = {"z0": float(frame.eef[2]), "lifted": False, "evidence_t": evidence_t, "t0": t,
                "where": (ee_row + 6, ee_col), "predicate": "pick up", "ys": deque(maxlen=40)}
        if width < PEG_WIDTH:
            hold["subject"] = "peg"
            if "box" in self.instruction:
                end = self._peg_end(self.phase_start, frame, ee_row + 6, ee_col)
                if end is not None:
                    hold["predicate"] = f"pick up ({end} end)"
            return hold
        tracks = self.container_tracks.tracks
        for color, binding in self.bindings.items():
            tr = tracks[binding["track"]]
            if not binding["closed"] and np.hypot(tr["row"] - ee_row - 6, tr["col"] - ee_col) < 30:
                binding["closed"] = True
                hold["subject"], hold["where"] = "container", (tr["row"], tr["col"])
                return hold
        best = None
        for color in CUBE_COLORS:  # the grasp point sits ~6 px below the projected flange
            for k, tr in self.cube_tracks[color].tracks.items():
                d = float(np.hypot(tr["row"] - ee_row - 6, tr["col"] - ee_col))
                if d < 30 and (best is None or d < best[0]):
                    best = (d, color, k, (tr["row"], tr["col"]))
        if best is None:
            hold["subject"] = "cube" if re.search(r"\b(?:cube|block|object)s?\b", self.instruction) else "object"
        else:
            _, color, k, hold["where"] = best
            hold["subject"], hold["track"] = f"{color} cube", (color, k)
        return hold

    def _peg_end(self, masks, frame, row, col):
        """Which end of the peg is grasped: far (+x, away from the robot base) or near, from the table-plane
        positions of the peg's pixels before the grasp."""
        found = component_points(masks["object"] & (np.arange(256)[:, None] > 30), row, col)
        if found is None or found[0] > 12:
            return None
        _, rows, cols = found
        points = table_points(rows, cols, frame.extrinsic)
        centre = points.mean(axis=0)
        axis = np.linalg.eigh(np.cov(points.T))[1][:, 1]
        axis = axis if axis[0] >= 0 else -axis
        return "far" if float((frame.eef[:2] - centre) @ axis) > 0 else "near"

    def _release(self, t, frame, ee_row, ee_col):
        h = self.hold
        where = (ee_row + 1, ee_col)  # released objects rest ~1 px below the projected flange
        self.last_release_t = t
        if "track" in h:
            # The carried cube is where it was released; drop duplicate tracks spawned around the gripper.
            color, k = h["track"]
            tracker = self.cube_tracks[color]
            for other in [o for o, tr in tracker.tracks.items()
                          if o != k and np.hypot(tr["row"] - where[0], tr["col"] - where[1]) < 20]:
                del tracker.tracks[other]
            if k in tracker.tracks:
                tracker.tracks[k].update(row=where[0], col=where[1], vel=(0.0, 0.0), missed=0, still=0)
            if h["lifted"]:
                tag = self.counts[(self.phase(t), "pick up", h["subject"], None)]
                self.picked[(color, k)] = {"tag": f"{self.phase(t)[0]}{tag}"}
        if h["subject"] == "peg":
            if "box" in self.instruction:
                return self._event(t, f"insert ({self._insert_side()})", "peg", "box", where)
            return self._event(t, "hook with peg", "cube", "target", where)
        if h["subject"] == "container":
            return self._event(t, "put down", "container", None, where)
        near_target = any(np.hypot(r - where[0], c - where[1]) < 12 for r, c in self.targets)
        if near_target:
            return self._event(t, "put onto", h["subject"], "target", where)
        if "bin" in self.instruction:
            return self._event(t, "put into", h["subject"], "bin", where)
        return self._event(t, "put onto", h["subject"], "table", where)

    def _empty(self, t, frame, z, ee_row, ee_col):
        """Closed, empty gripper: count button presses (dips) and pushes (low horizontal travel)."""
        e = self.empty
        if e is None:
            e = self.empty = {"armed": z > PRESS_ARMED, "dip": None, "travel": 0.0, "end": None, "end_t": t}
            return []
        out = []
        if z > PRESS_ARMED:
            e["armed"] = True
        if e["armed"] and z < PRESS_DEPTH:
            if e["dip"] is None or z < e["dip"][0]:
                e["dip"] = (z, (ee_row + 6, ee_col), t)
        if e["dip"] is not None and z > e["dip"][0] + 0.005:
            out += self._event(t, "press", "button", None, e["dip"][1], e["dip"][2])
            e["dip"], e["armed"] = None, False
        if not e["armed"] and e["dip"] is None and z < PRESS_DEPTH and self.prev_eef is not None:
            step = float(np.linalg.norm(frame.eef[:2] - self.prev_eef[:2]))
            if step < TELEPORT:
                e["travel"] += step
                e["end"], e["end_t"] = (ee_row + 6, ee_col), t
        return out

    # ---------------------------------------------------------------- trajectories
    def _speed(self, frame):
        if self.prev_eef is None:
            return None
        step = float(np.linalg.norm(frame.eef[:2] - self.prev_eef[:2]))
        return None if step > TELEPORT else step

    def _stick(self, t, frame):
        """Segment the stick's planar path into moves separated by pauses."""
        speed = self._speed(frame)
        xy = frame.eef[:2].astype(np.float64)
        if speed is None:
            self.path = None
            return []
        p = self.path
        if p is None:
            p = self.path = {"moving": False, "start": xy, "points": [xy], "slow": 0}
        if speed >= MOVING:
            if not p["moving"]:
                p.update(moving=True, start=self.prev_eef[:2].copy(), points=[self.prev_eef[:2].copy()])
            p["points"].append(xy)
            p["slow"] = 0
            return []
        if not p["moving"]:
            return []
        p["slow"] += 1
        p["points"].append(xy)
        if p["slow"] < 2:
            return []
        p["moving"] = False
        points = np.array(p["points"])
        disp = points[-1] - points[0]
        if np.linalg.norm(disp) < 0.03:
            return []
        row, col = project(np.array([*points[-1], frame.eef[2]]), frame.extrinsic)
        if self.pattern:
            return self._event(t, f"move ({direction(disp)})", "stick", None, (row, col))
        v = np.diff(points, axis=0)
        turn = float(np.sum(v[:-1, 0] * v[1:, 1] - v[:-1, 1] * v[1:, 0]))
        rotation = "counterclockwise" if turn > 0 else "clockwise"
        side = "left" if disp[1] > 0 else "right"
        return self._event(t, f"circle stick ({rotation})", "stick", f"{side} target", (row, col))

    def _swing(self, t, frame):
        """While carrying a lifted cube: arrivals above the right/left target (pauses after >5 cm of travel).

        The robot base sits at y = 0, so a target at y < 0 is on the robot's right."""
        speed = self._speed(frame)
        if speed is None:
            return []
        s = self.swing_state
        xy = frame.eef[:2].astype(np.float64)
        if s is None:
            s = self.swing_state = {"anchor": xy, "slow": 0}
        if speed >= MOVING:
            s["slow"] = 0
            return []
        s["slow"] += 1
        if s["slow"] != 2 or np.linalg.norm(xy - s["anchor"]) < 0.05:
            return []
        s["anchor"] = xy
        side = "left" if xy[1] > 0 else "right"
        row, col = project(frame.eef[:3], frame.extrinsic)
        return self._event(t, "move above", f"{side} target", None, (row + 6, col))

    # ---------------------------------------------------------------- scene tracking
    def _scene(self, t, frame, masks, ee_row, ee_col):
        out = []
        holding = self.hold is not None
        near_ee = lambda r, c, radius: np.hypot(r - (ee_row + 6), c - ee_col) < radius  # noqa: E731
        rings = [b for b in target_rings(masks["purple"]) if b.area < 900]
        reset = t in (0, self.exec_start) or not self.target_tracks.tracks
        if reset:
            # New tracks only in a reset scene (the arm is home, nothing occludes a ring), in column order so the
            # ids match the earlier column ranks; targets that the reset scene no longer shows are dropped first,
            # so a ring they used to sit near can start a track of its own.
            matched = self.target_tracks.update(rings, spawn=False)
            for k in [k for k, tr in self.target_tracks.tracks.items() if tr["missed"]]:
                del self.target_tracks.tracks[k]
                self.target_area.pop(k, None)
            used = {id(b) for b in matched.values()}
            for b in sorted(rings, key=lambda b: b.col):
                if id(b) not in used:
                    self.target_area[self.target_tracks.spawn(b)] = float(b.area)
            self.target_regions = []
            for row, col in self.targets:
                rows, cols = np.ogrid[:masks["purple"].shape[0], :masks["purple"].shape[1]]
                region = (rows - row) ** 2 + (cols - col) ** 2 <= 25  # the target's centre (radius 5 px)
                self.target_regions.append({"region": region, "rgb": frame.rgb[region].astype(np.int16),
                                            "busy": False, "row": row, "col": col})
        else:
            self.target_tracks.update(rings, spawn=False)
            if self.scene:
                out += self._moved_targets(t)

        cubes = {c: [b for b in cube_blobs(masks[c]) if b.area < 700 and b.compact] for c in CUBE_COLORS}
        for color, found in cubes.items():
            found = [b for b in found if not (holding and near_ee(b.row, b.col, 30))]
            self.cube_tracks[color].update(found, spawn=not holding)
        out += self._picked_cubes(t)

        if self.containers_named:
            dynamic = masks["neutral"] & ~self.static["neutral"]
            containers = [b for b in blobs(dynamic, 60) if 120 <= b.area <= 900 and b.box[1] > 30 and b.compact
                          and not near_ee(b.row, b.col, 30)]
            self.container_tracks.update(containers)
            out += self._bind_containers(t, holding, near_ee)

        # Highlight discs appearing centred under cubes.
        new_white = masks["white"] & ~self.static["white"]
        for color, found in cubes.items():
            for b in found:
                if near_ee(b.row, b.col, 45) or any(np.hypot(b.row - r, b.col - c) < 14 for r, c in self.targets):
                    continue
                lit = ring_fraction(new_white, b.row, b.col) > 0.35  # a white disc under the cube
                key = (color, int(b.row // 12), int(b.col // 12))
                was = any(abs(k[1] - key[1]) <= 1 and abs(k[2] - key[2]) <= 1 and k[0] == color
                          for k, until in self.highlight_active.items() if until >= t - 3)
                if lit:
                    if not was:
                        out += self._event(t, "highlighted", f"{color} cube", None, (b.row, b.col), confidence=0.9)
                    self.highlight_active[key] = t

        # Something arriving on a target on its own (e.g. a sliding cube), whatever its colour: the target
        # region changes against the reset scene while the arm is elsewhere.
        for target in self.target_regions:
            changed = np.abs(frame.rgb[target["region"]].astype(np.int16) - target["rgb"]).sum(-1) > 60
            fraction = float(changed.mean()) if changed.size else 0.0
            if not target["busy"] and fraction > 0.5:
                target["busy"] = True
                if (not holding and t - self.last_release_t > 30 and not near_ee(target["row"], target["col"], 45)
                        and t not in (0, self.exec_start)):
                    out += self._event(t, "reach target", "cube", "target", (target["row"], target["col"]),
                                       confidence=0.9)
            elif target["busy"] and fraction < 0.15:
                target["busy"] = False
        return out

    def _picked_cubes(self, t):
        """Follow cubes that were picked (e.g. through a shuffle) and record where each comes to rest."""
        out = []
        phase = self.phase(t)
        for (color, k), info in self.picked.items():
            tr = self.cube_tracks[color].tracks.get(k)
            if tr is None or tr["still"] < 3 or (self.hold is not None and self.hold.get("track") == (color, k)):
                continue
            last = info.get(phase)
            if last is None or np.hypot(tr["row"] - last[0], tr["col"] - last[1]) > 5:
                info[phase] = (tr["row"], tr["col"])
                ev = self._evidence(t, tr["row"], tr["col"])
                out.append(MemoryRecord(f"picked-{color}{k}-{info['tag']}-{phase[0]}", "belief", "previously picked",
                                        f"{color} cube", None, f"row {int(round(tr['row']))} col {int(round(tr['col']))}",
                                        phase, t, 0.9, (ev,)))
        return out

    def _bind_containers(self, t, holding, near_ee):
        """A cube that vanishes under a container binds to that container's track."""
        out = []
        tracks = self.container_tracks.tracks
        for color, tracker in self.cube_tracks.items():
            if color in self.bindings or color in self.pending or not tracker.tracks:
                continue
            tr = max(tracker.tracks.values(), key=lambda x: x["seen"])  # the established cube of this colour
            if tr["missed"] == 3 and tr["seen"] >= 5 and not (holding and near_ee(tr["row"], tr["col"], 40)):
                self.pending[color] = (tr["row"], tr["col"])
        for color, (row, col) in list(self.pending.items()):
            nearby = {k: v for k, v in tracks.items() if np.hypot(v["row"] - row, v["col"] - col) < 40}
            if not nearby or any(v["still"] < 3 for v in nearby.values()):
                continue  # wait until the containers that may cover it have come to rest
            best = min(nearby, key=lambda k: np.hypot(nearby[k]["row"] - row, nearby[k]["col"] - col))
            if np.hypot(tracks[best]["row"] - row, tracks[best]["col"] - col) < 22:
                del self.pending[color]
                self.bindings[color] = {"track": best, "closed": False, "emitted": None}
            # else: the resting container nearby is not on the cube (22-40 px); keep waiting for the one that
            # covers it (the unmask demonstrations drop the containers onto the cubes one after another).
        phase = self.phase(t)
        for color, binding in self.bindings.items():
            if binding["closed"]:
                continue
            tr = tracks[binding["track"]]
            if self.cube_tracks[color].tracks and any(c["missed"] == 0 and np.hypot(c["row"] - tr["row"], c["col"] - tr["col"]) < 20
                                                      for c in self.cube_tracks[color].tracks.values()):
                binding["closed"] = True  # uncovered: the binding has been used
                continue
            last = binding["emitted"]
            if tr["still"] >= 3 and (last is None or np.hypot(tr["row"] - last[0], tr["col"] - last[1]) > 5):
                binding["emitted"] = (tr["row"], tr["col"])
                ev = self._evidence(t, tr["row"], tr["col"])
                out.append(MemoryRecord(f"hides-{color}-{phase[0]}", "belief", "hides", "container", f"{color} cube",
                                        f"row {int(round(tr['row']))} col {int(round(tr['col']))}", phase, t, 0.9, (ev,)))
        return out


def direction(disp: np.ndarray) -> str:
    """Eight-way direction name of a planar world displacement (+x forward, +y left)."""
    dx, dy = float(disp[0]), float(disp[1])
    norm = np.hypot(dx, dy)
    parts = []
    if abs(dx) > 0.38 * norm:
        parts.append("forward" if dx > 0 else "backward")
    if abs(dy) > 0.38 * norm:
        parts.append("left" if dy > 0 else "right")
    return "-".join(parts)
