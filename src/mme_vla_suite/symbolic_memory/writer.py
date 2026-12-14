"""The Writer: turns per-frame recognizer outputs into memory records, causal and observation-only.

Recognition backend. The recognizers are the frozen observation-only RoboMME recognizers
(`memory_writer.writer.MemoryWriter`: colour segmentation, gripper opening, end-effector trajectory and camera
projection). The Writer processes their per-frame outputs in four steps:

1. Task-conditioned selection: a fixed instruction parser returns the required concepts, a dependency closure
   adds the concepts they depend on, and parameters are extracted (colours, counts, ordinals, before/after).
   Outputs of unselected concepts never enter memory.
2. Grounding: phrases bind to episode-local entity slots; an occluded entity keeps its last location.
3. Update with four rules: states accumulate log-odds evidence with confirmation and
   retention thresholds; an event is recorded once; a count is the number of distinct completed-unit records
   (one unit entity per completion); progress compares completions with goals, and an ordered step counts
   only after its prerequisites. Demonstration events set bindings and required order, never progress.
4. Serialization to interface rows (goals, beliefs, events, groundings).

Usage: `w = ConceptMemoryWriter(instruction, exec_start)`, then `w.update(t, records)` with the recognizer
records of frame t (any goal records are ignored), and `w.rows(t)` for the memory through frame t.
"""

from collections import defaultdict
from dataclasses import dataclass, field
import re

import numpy as np

from mme_vla_suite.symbolic_memory.interface import (BLOCKED, EXCLUSION, FRONTIER, MAX_ENTITIES, MAX_RECORDS, SATISFIED,
                                            Row, cell)
from mme_vla_suite.memory_writer.goals import NUMBER_RE, NUMBERS, ORDINAL_RE, ORDINALS, GoalTracker, is_repick, swing_order, unmask_targets

COLORS = ("red", "green", "blue", "cyan")  # number and ordinal words: memory_writer.goals (shared with the plan)
GATE = 28.0  # px: a detection within this distance of a same-type entity is that entity
GATE_REGION = 14.0  # px: targets sit 20-30 px apart, so reset-scene target groundings match more tightly
GATE_SEEN = 6.0  # px: an entity already placed by a track this frame is not pulled onto a neighbour's grounding
GATE_EVENT = 40.0  # px: an event's end-effector position names the region it happened at, not its centre

# Concept library with the dependencies used by the dependency closure.
DEPENDS = {
    "grounding": (),
    "holding": ("grounding",),
    "release": ("holding",),
    "containment": ("release",),
    "cycle": ("holding", "release"),
    "swing": ("holding", "region"),
    "region": ("grounding",),
    "activated": ("grounding",),
    "inside": ("grounding",),
    "highlighted": ("grounding",),
    "identity": ("holding",),
    "placement_order": ("release", "activated"),
    "insertion": ("holding", "side", "endpoint"),
    "side": ("grounding",),
    "endpoint": ("grounding",),
    "manner": ("holding",),
    "sequence": ("grounding",),
    "route": ("grounding",),
    "goal": (),
}


@dataclass
class TaskSpec:
    task: str
    concepts: frozenset
    params: dict


def _closure(concepts) -> frozenset:
    out, todo = set(), list(concepts)
    while todo:
        c = todo.pop()
        if c not in out:
            out.add(c)
            todo += DEPENDS[c]
    return frozenset(out)


def select(instruction: str) -> TaskSpec:
    """Concept selection, dependency closure and parameter extraction for the RoboMME instruction templates."""
    text = instruction.lower()
    colors = [c for c in COLORS if re.search(rf"\b{c}\b", text)]
    count = next((NUMBERS[w] for w in re.findall(rf"\b({NUMBER_RE})\b", text)), 1)
    ordinal = next((ORDINALS[w] for w in re.findall(rf"\b({ORDINAL_RE})\b", text)), None)
    params = {"colors": colors, "count": count, "ordinal": ordinal}
    if "into the bin" in text:
        task, concepts = "BinFill", ("cycle", "containment", "activated", "goal")
    elif "place it on the target" in text:
        task, concepts = "PickXtimes", ("cycle", "activated", "goal")
    elif "right-side target" in text:
        task, concepts = "SwingXtimes", ("swing", "release", "activated", "goal")
        params["swing_order"] = [f"{side} target" for side in swing_order(text)]
    elif "stop the cube" in text:
        task, concepts = "StopCube", ("region", "activated", "goal")
    elif "container hiding" in text or "containers hiding" in text:
        swap = "both buttons" in text or "another container" in text and "swap" in text
        task = ("Button" if "press" in text else "Video") + "Unmask"
        concepts = ("inside", "release", "activated", "goal") if "press" in text else ("inside", "release", "goal")
        params["targets"] = [color for color, _ in unmask_targets(text)]
        params["buttons"] = 2 if "both buttons" in text else 1 if "press" in text else 0
    elif "highlight" in text:
        task, concepts = "PickHighlight", ("highlighted", "release", "activated", "goal")
    elif is_repick(text):
        task, concepts = "VideoRepick", ("identity", "cycle", "activated", "goal")
    elif "button was pressed" in text:
        task, concepts = "VideoPlaceButton", ("identity", "placement_order", "goal")
        params["relation"] = "after" if re.search(r"\bafter the button", text) else "before"
    elif "target it was previously placed on" in text:
        task, concepts = "VideoPlaceOrder", ("identity", "placement_order", "goal")
    elif "same manner" in text:
        task, concepts = "MoveCube", ("manner", "release", "goal")
    elif "peg" in text and "box" in text:
        task, concepts = "InsertPeg", ("insertion", "goal")
    elif "pattern" in text:
        task, concepts = "PatternLock", ("sequence", "goal")
    elif "stick" in text:
        task, concepts = "RouteStick", ("route", "goal")
    else:
        task, concepts = "unknown", ("holding", "release", "activated", "goal")
    if task == "BinFill":
        params["required"] = {c: NUMBERS[n] for n, c in re.findall(rf"\b({NUMBER_RE}) (\w+) cubes?", text)}
    # Entities grounded from the reset scene (the instruction's entity phrases this task needs located).
    params["scene"] = {"BinFill": {"cube"}, "PickXtimes": {"cube", "target"}, "SwingXtimes": {"cube", "target"},
                       "StopCube": {"target"}, "PickHighlight": {"cube"}, "VideoRepick": {"cube"},
                       "VideoPlaceButton": {"cube", "target"}, "VideoPlaceOrder": {"cube", "target"},
                       "MoveCube": {"cube", "target"}}.get(task, set())
    return TaskSpec(task, _closure(concepts), params)


# Recognizer output -> library concept that produces it.
def _concept(record: dict) -> str:
    p, k = record["predicate"], record["kind"]
    if k == "grounding":
        return "grounding"
    if p == "hides":
        return "inside"
    if p == "previously picked":
        return "holding"
    if p == "highlighted":
        return "highlighted"
    if p.startswith("pick up"):
        return "holding"
    if p.startswith("put"):
        return "release"
    if p.startswith("press"):
        return "activated"
    if p in ("reach target", "move above"):
        return "region"
    if p.startswith("insert"):
        return "insertion"
    if p in ("hook with peg", "push"):
        return "manner"
    if p.startswith("move ("):
        return "sequence"
    if p.startswith("circle stick"):
        return "route"
    return "unknown"


def _kind(name: str) -> tuple[str, str, str | None]:
    """(role, type, colour) of a physical-referent phrase."""
    n = (name or "").lower()
    color = next((c for c in COLORS if re.search(rf"\b{c}\b", n)), None)
    if n.startswith("container"):
        return "role:container", "container", None
    if "cube" in n or "block" in n:
        return "role:cube", "cube", color
    if n in ("button",):
        return "role:object", "button", None
    if n in ("peg", "stick", "peg endpoint"):
        return "role:object", n, None
    if "target" in n:
        side = "left" if "left" in n else "right" if "right" in n else ""
        return "role:region", f"{side} target".strip(), None
    if n in ("bin", "box", "table"):
        return "role:region", n, None
    if n.startswith("unit") or n.startswith("waypoint"):
        return "role:object", n.split()[0], None
    return "role:object", n or "object", None


SINGLETON = {"bin", "box", "table", "stick", "peg", "peg endpoint", "left target", "right target"}


@dataclass
class Entity:
    slot: int
    role: str
    type: str
    color: str | None
    pos: tuple[float, float] | None = None
    seen: int = 0
    attrs: dict = field(default_factory=dict)


class LogOdds:
    """Log-odds evidence: L_t = clip(2^(-dt/h) L_{t-1} + delta_t sum_j w_j s_j, -B, B), with hysteresis thresholds.

    The update has a similar form to the one in ECoMEM (arXiv 2610.00801). The recognizers emit an output only
    after their own persistence checks, so each output is treated as evidence over the full capped duration
    (delta = delta_max).
    Persistent facts use no decay (h = inf): a missed detection is not evidence against them.
    """
    B, CONFIRM, RETAIN, DELTA_MAX, HALF_LIFE = 4.0, 1.5, 0.75, 1.0, float("inf")

    def __init__(self):
        self.L, self.t, self.status, self.truth = 0.0, None, None, "unknown"

    def update(self, t: int, signals: list[tuple[float, float]]):
        dt = 0 if self.t is None else t - self.t
        decay = 1.0 if self.HALF_LIFE == float("inf") else 2 ** (-dt / self.HALF_LIFE)
        delta = self.DELTA_MAX
        self.L = max(-self.B, min(self.B, decay * self.L + delta * sum(w * s for w, s in signals)))
        self.t = t
        if self.L >= self.CONFIRM or (self.status == "confirmed" and self.truth == "true" and self.L >= self.RETAIN):
            self.status, self.truth = "confirmed", "true"
        elif self.L <= -self.CONFIRM or (self.status == "confirmed" and self.truth == "false" and self.L <= -self.RETAIN):
            self.status, self.truth = "confirmed", "false"
        else:
            self.status, self.truth = "tentative", "unknown"


class ConceptMemoryWriter:
    def __init__(self, instruction: str, exec_start: int):
        self.instruction, self.exec_start = instruction, exec_start
        self.spec = select(instruction)
        self.entities: list[Entity] = []
        self.states: dict[tuple, LogOdds] = {}  # (predicate, subject slot, object slot) -> estimate
        self.state_conf: dict[tuple, float] = {}
        self.exclusions: set[tuple] = set()
        self.beliefs: dict[tuple, int] = {}  # categorical beliefs (predicate, subject, object) -> timestamp
        self.events: list[Row] = []
        self.event_ids: set[str] = set()
        self.held: Entity | None = None
        self.released: Entity | None = None
        self.tracks: dict[str, Entity] = {}
        self.picked_at: int | None = None
        self.swing_seen: list[str] = []
        self.demo_events: list[tuple[str, str, str | None]] = []
        self.demo_picks: list[Entity] = []
        self.demo_places: list[tuple[int, Entity]] = []  # (frame, target entity) of demonstrated placements
        self.demo_press: list[int] = []
        self.waypoints: list[Entity] = []
        self.tracker = GoalTracker("symbolic_memory", instruction, remaining=self._containers_hiding)
        self.started = False
        self.goal_times: dict[int, int] = {}
        self.last_t = -1
        self.lit: list[int] = []  # highlighted cube slots in first-seen order
        self.event_entity: dict[str, int] = {}  # recognizer record id -> entity slot it was grounded to

    # ------------------------------------------------------------------ grounding
    def entity(self, name: str, pos=None, t: int = 0, *, create: bool = True, move: bool = True,
               gate: float = GATE) -> Entity | None:
        """The entity a phrase refers to; `move=False` binds to an existing entity without relocating it (a
        release point or an arrival names the region it happened at, it does not say where its centre is)."""
        role, typ, color = _kind(name)
        same = [e for e in self.entities if e.type == typ and (color is None or e.color in (None, color))]
        if typ in SINGLETON or (typ == "cube" and color is not None and not self._duplicates(typ, color)):
            match = same[0] if same else None
        elif pos is not None and same:
            near = [(self._dist(e.pos, pos), e) for e in same if e.pos is not None]
            near = [x for x in near if x[0] <= gate]
            match = min(near, key=lambda x: x[0])[1] if near else (same[0] if len(same) == 1 and same[0].pos is None
                                                                    else None)
        else:
            match = same[-1] if same else None
        if match is None:
            if not create or len(self.entities) >= MAX_ENTITIES:
                return None
            match = Entity(len(self.entities) + 1, role, typ, color)
            self.entities.append(match)
        if color is not None and match.color is None:
            match.color = color
        if pos is not None and (move or match.pos is None):
            match.pos, match.seen = pos, t
        return match

    def region(self, name: str, pos, t: int) -> Entity | None:
        """The region (target, bin, box, table) an execution or demonstration event happened at: the nearest
        known one within a wide gate, left where the reset scene grounded it; a new one only if none is near."""
        return self.entity(name, pos, t, move=False, gate=GATE_EVENT)

    def _latest(self, name: str) -> Entity | None:
        """The most recently observed entity a phrase refers to (goal objects: the execution scene's target)."""
        role, typ, color = _kind(name)
        same = [e for e in self.entities if e.type == typ and (color is None or e.color in (None, color))]
        return max(same, key=lambda e: (e.seen, e.slot)) if same else None

    def _create(self, name: str, pos, t: int) -> Entity | None:
        if len(self.entities) >= MAX_ENTITIES:
            return None
        role, typ, color = _kind(name)
        e = Entity(len(self.entities) + 1, role, typ, color, pos, t)
        self.entities.append(e)
        return e

    def _ground_scene(self, t: int, items: list[tuple[str, tuple[float, float] | None, str]]):
        """Reset-scene groundings of one frame, assigned jointly per (type, colour).

        Greedy nearest matching let a cube's grounding capture the neighbouring entity that a track belief had
        just placed in the same frame (VideoRepick), and the 28 px gate merged targets 20-30 px apart
        (VideoPlace*). Entities placed this frame match only within GATE_SEEN, regions within GATE_REGION, and
        a recognizer target id (`scene-*-target<k>`) that was bound before moves its entity directly.
        """
        from scipy.optimize import linear_sum_assignment

        groups = defaultdict(list)
        for name, pos, record_id in items:
            role, typ, color = _kind(name)
            track = re.fullmatch(r"scene-[de]-(target\d+)", record_id)
            if track is not None and track.group(1) in self.tracks:
                e = self.tracks[track.group(1)]
                if pos is not None:
                    e.pos, e.seen = pos, t
                continue
            if pos is None or typ in SINGLETON or (typ == "cube" and color is not None
                                                   and not self._duplicates(typ, color)):
                e = self.entity(name, pos, t)
            else:
                groups[(role, typ, color)].append((name, pos, track.group(1) if track else None))
                continue
            if track is not None and e is not None:
                self.tracks[track.group(1)] = e
        for (role, typ, color), group in groups.items():
            cands = [e for e in self.entities if e.type == typ and (color is None or e.color in (None, color))]
            placed = [e for e in cands if e.pos is not None]
            gate = GATE_REGION if role == "role:region" else GATE
            cost = np.full((len(group), len(placed)), 1e6)
            for i, (_, pos, _) in enumerate(group):
                for j, e in enumerate(placed):
                    d = self._dist(e.pos, pos)
                    if d <= (GATE_SEEN if e.seen == t else gate):
                        cost[i, j] = d
            assigned = {}
            if placed:
                for i, j in zip(*linear_sum_assignment(cost)):
                    if cost[i, j] < 1e6:
                        assigned[i] = placed[j]
            for i, (name, pos, track) in enumerate(group):
                e = assigned.get(i)
                if e is None:
                    unplaced = [x for x in cands if x.pos is None and x not in assigned.values()]
                    e = unplaced[0] if len(cands) == 1 and unplaced else self._create(name, pos, t)
                    if e is None:
                        continue
                    assigned[i] = e
                if color is not None and e.color is None:
                    e.color = color
                e.pos, e.seen = pos, t
                if track is not None:
                    self.tracks[track] = e

    def _duplicates(self, typ, color) -> bool:
        # Same-colour cubes can repeat (BinFill, PickHighlight, VideoRepick, ...): identity is by location.
        # In the Unmask tasks each colour is unique and the cube is hidden, so the colour names the entity.
        return not self.spec.task.endswith("Unmask")

    @staticmethod
    def _dist(a, b) -> float:
        return float("inf") if a is None or b is None else ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5

    @staticmethod
    def _pos(record) -> tuple[float, float] | None:
        m = re.fullmatch(r"row (\d+) col (\d+)", str(record.get("value")))
        return (float(m.group(1)), float(m.group(2))) if m else None

    def _scene_name(self, r, records) -> str | None:
        """Reset-scene grounding admitted by task-conditioned selection, or None."""
        typ = _kind(r["subject"])[1]
        if typ not in self.spec.params["scene"]:
            return None
        if typ == "target" and self.spec.task == "SwingXtimes":
            # The two targets: the robot's right-side target appears on the image's left.
            cols = sorted(self._pos(x)[1] for x in records if x["record_id"].startswith(f"scene-{r['phase'][0]}-target"))
            return "right target" if self._pos(r)[1] == cols[0] else "left target"
        return r["subject"]

    def _unit(self, t) -> Entity | None:
        if len(self.entities) >= MAX_ENTITIES:
            return None
        e = Entity(len(self.entities) + 1, "role:object", "unit", None, None, t)
        self.entities.append(e)
        return e

    # ------------------------------------------------------------------ evidence
    def _state(self, predicate, subj: Entity, obj: Entity | None, t, sign: float, confidence: float):
        key = (predicate, subj.slot, obj.slot if obj else 0)
        est = self.states.setdefault(key, LogOdds())
        est.update(t, [(2.0 * confidence, sign)])
        self.state_conf[key] = confidence

    def _event(self, record_id, code, subj: Entity | None, obj: Entity | None, t, confidence=1.0, pos=None):
        if record_id in self.event_ids:  # rule 2: an event is recorded once
            return
        self.event_ids.add(record_id)
        self.events.append(Row("event", code, subj.slot if subj else 0, obj.slot if obj else 0, "true", "confirmed",
                               confidence, t, 0, cell(*pos) if pos else None))

    def update(self, t: int, records: list[dict]):
        if t < self.last_t:
            raise ValueError("Recognizer updates must arrive in frame order")
        self.last_t = t
        records = [r for r in records if r["kind"] != "goal"]
        groundings = {r["record_id"].split("-", 1)[1]: r for r in records if r["kind"] == "grounding"
                      and r["record_id"].startswith("loc-")}
        used = set()
        for r in records:
            if r["kind"] == "grounding":
                continue
            concept = _concept(r)
            tag = r["record_id"].split("-", 1)[1] if "-" in r["record_id"] else None
            g = groundings.get(tag)
            if concept not in self.spec.concepts:
                if g is not None:
                    used.add(id(g))  # its location belongs to an unselected concept
                continue
            if g is not None:
                used.add(id(g))
            self._apply(t, r, g)
        scene = []
        for r in records:  # standalone groundings
            if r["kind"] != "grounding" or id(r) in used:
                continue
            if r["record_id"].startswith("scene-"):
                name = self._scene_name(r, records)
                if name is not None:
                    scene.append((name, self._pos(r), r["record_id"]))
            else:
                self.entity(r["subject"], self._pos(r), t)
        if scene:
            self._ground_scene(t, scene)
        if t >= self.exec_start:
            if not self.started:
                self._start(self.exec_start)
            self.advance(t, records)

    def _apply(self, t, r, g):
        p, phase, conf = r["predicate"], r["phase"], float(r["confidence"])
        demo = phase == "demonstration"
        where = self._pos(g) if g is not None else None
        if p == "hides":  # belief: the container at `value` covers the object cube
            pos = self._pos(r)
            cube = self.entity(r["object"], None, t)
            box = self.entity("container", pos, t)
            if cube is None or box is None:
                return
            for key in [k for k in self.states if k[0] == "inside" and k[1] == cube.slot and k[2] != box.slot]:
                # A cube is under exactly one container: the earlier binding is confirmed false, whatever its
                # accumulated support (repeated emissions had capped it above the new binding's evidence).
                self.states[key].update(t, [(2.0 * LogOdds.B, -1.0)])
                self.exclusions.add(key)
            self._state("inside", cube, box, t, +1.0, conf)
            return
        if p == "previously picked":
            # The recognizer follows a picked cube through shuffles; its track id names the entity.
            track = r["record_id"].split("-")[1]
            e = self.tracks.get(track)
            if e is None:
                last = self.released if self.released is not None and self.released.type == "cube" else None
                e = last or self.entity(r["subject"], self._pos(r), t)
                if e is None:
                    return
                self.tracks[track] = e
            e.pos, e.seen = self._pos(r), t
            if demo:
                e.attrs.setdefault("demo_picked", t)
            return
        if p == "highlighted":
            e = self.entity(r["subject"], where, t)
            if e is not None:
                self._state("highlighted", e, None, t, +1.0, conf)
                self.event_entity[r["record_id"]] = e.slot
                if e.slot not in self.lit:
                    self.lit.append(e.slot)
            return
        if demo:
            self.demo_events.append((p, r["subject"], r["object"]))
            self.tracker.on_demo_event(p, r["subject"], r["object"])
        if p.startswith("pick up"):
            e = self.entity(r["subject"], where, t)
            if e is None:
                return
            if p != "pick up" and e.type == "peg":  # demonstrated grasp end of the peg: endpoint anchor
                end = self.entity("peg endpoint", where, t)
                if end is not None and demo:
                    self.beliefs[("endpoint:far" if "far" in p else "endpoint:near", end.slot, e.slot)] = t
            self.held, self.picked_at = e, t
            if demo:
                self.demo_picks.append(e)
                e.attrs.setdefault("demo_picked", t)
            else:
                self._state("holding", e, None, t, +1.0, conf)
                self._event(r["record_id"], "HOLDING_ESTABLISHED", e, None, t, conf, where)
            return
        if p.startswith("put"):
            held = self.held if self.held is not None and self.held.type == _kind(r["subject"])[1] else None
            e = held or self.entity(r["subject"], None, t)
            dest = self.region(r["object"] or "table", where, t) if r["object"] else None
            if e is not None and where is not None:
                e.pos, e.seen = where, t
            if e is None:
                return
            self.released = e
            if demo:
                if dest is not None:
                    self.demo_places.append((t, dest, e))
                    if self.spec.task == "MoveCube":
                        self.beliefs[("manner:grasp_putdown", e.slot, dest.slot)] = t
                self.held = None
                return
            self._state("holding", e, None, t, -1.0, conf)
            self._event(r["record_id"], "RELEASE_CONFIRMED", e, dest, t, conf, where)
            self._event(r["record_id"] + "/clear", "HOLDING_CLEARED", e, None, t, conf)
            if "containment" in self.spec.concepts and dest is not None and dest.type == "bin":
                self._state("inside", e, dest, t, +1.0, conf)
                self._event(r["record_id"] + "/in", "CONTAINMENT_ESTABLISHED", e, dest, t, conf)
            if "cycle" in self.spec.concepts and self.picked_at is not None:
                unit = self._unit(t)  # rule 3: one completed-unit record per completion
                if unit is not None:
                    self._event(r["record_id"] + "/cycle", "MOTION_CYCLE_COMPLETED", unit, e, t, conf)
            self.held, self.picked_at = None, None
            return
        if p.startswith("press"):
            button = self.entity("button", where, t)
            if button is None:
                return
            if demo:
                self.demo_press.append(t)
                return
            self._state("activated", button, None, t, +1.0, conf)
            self._event(r["record_id"], "CONTROL_ACTIVATED", button, None, t, conf, where)
            return
        if p == "reach target":
            cube, target = self.entity(r["subject"], None, t), self.region("target", where, t)
            if not demo and cube is not None:
                self._event(r["record_id"], "REGION_ENTERED", cube, target, t, conf, where)
            return
        if p == "move above":
            region = self.region(r["subject"], where, t)
            if demo or region is None:
                return
            held = self.held or next((e for e in self.entities if e.type == "cube"), None)
            self._event(r["record_id"], "REGION_ENTERED", held, region, t, conf, where)
            self.swing_seen.append(region.type)
            if self.swing_seen[-2:] == self.spec.params.get("swing_order", ["right target", "left target"]) \
                    and held is not None:
                unit = self._unit(t)  # one back-and-forth cycle
                if unit is not None:
                    self._event(r["record_id"] + "/cycle", "MOTION_CYCLE_COMPLETED", unit, held, t, conf)
            return
        if p.startswith("insert"):
            peg, box = self.entity("peg", None, t), self.entity("box", where, t)
            side = "side:left" if "left" in p else "side:right" if "right" in p else None
            if demo:
                if side and peg is not None:
                    self.beliefs[(side, peg.slot, box.slot if box else 0)] = t
                return
            if peg is not None:
                self._state("inserted", peg, box, t, +1.0, conf)
                self._event(r["record_id"], "INSERTION_ESTABLISHED", peg, box, t, conf, where)
            return
        if p in ("hook with peg", "push"):
            cube = next((e for e in self.entities if e.type == "cube"), None) or self.entity("cube", None, t)
            target = self.region("target", where, t) if where else None
            if cube is not None and demo:
                self.beliefs[("manner:peg_push" if p == "hook with peg" else "manner:gripper_push", cube.slot,
                              target.slot if target else 0)] = t
            elif cube is not None:
                self._event(r["record_id"], "TRANSPORT_ENDED", cube, target, t, conf, where)
            return
        if p.startswith("move ("):  # PatternLock: demonstrated stick positions are ordered waypoints
            stick = self.entity("stick", None, t)
            if demo:
                if self.waypoints and self.waypoints[-1].attrs.get("move") == p and where is not None:
                    self.waypoints[-1].pos, self.waypoints[-1].seen = where, t  # one move split in two segments
                elif len(self.entities) < MAX_ENTITIES and where is not None:
                    w = Entity(len(self.entities) + 1, "role:region", "waypoint", None, where, t,
                               {"index": len(self.waypoints) + 1, "move": p})
                    self.entities.append(w)
                    self.waypoints.append(w)
                return
            w = min(self.waypoints, key=lambda e: self._dist(e.pos, where), default=None) if where else None
            self._event(r["record_id"], "PROCEDURE_MILESTONE_COMPLETED", stick, w, t, conf, where)
            return
        if p.startswith("circle stick"):  # RouteStick: ordered hops around a target, with rotation
            stick = self.entity("stick", None, t)
            target = self.region(r["object"] or "target", where, t)
            rot = "clockwise" if "(clockwise)" in p else "counterclockwise"
            side = "left" if target is not None and target.type.startswith("left") else "right"
            if demo:
                last = self.waypoints[-1].attrs if self.waypoints else {}
                if last.get("route") == f"route:{side}_{rot}" and last.get("target") == (target.slot if target else 0):
                    return  # consecutive identical hops form one step (as in the plan)
                if len(self.entities) < MAX_ENTITIES and target is not None:
                    hop = Entity(len(self.entities) + 1, "role:region", "waypoint", None, target.pos, t,
                                 {"index": len(self.waypoints) + 1, "route": f"route:{side}_{rot}",
                                  "target": target.slot})
                    self.entities.append(hop)
                    self.waypoints.append(hop)
                    self.beliefs[(f"route:{side}_{rot}", hop.slot, target.slot)] = t
                return
            self._event(r["record_id"], "PROCEDURE_MILESTONE_COMPLETED", stick, target, t, conf, where)
            return

    # ------------------------------------------------------------------ goals
    def _containers_hiding(self, color: str) -> int:
        """Containers still believed to cover a cube of this colour and not yet picked up (repeated Unmask goals)."""
        by_slot = {e.slot: e for e in self.entities}
        picked = {ev.entity for ev in self.events if ev.relation == "HOLDING_ESTABLISHED"}
        return len({box for (pred, cube, box), st in self.states.items()
                    if pred == "inside" and st.truth == "true" and box not in picked
                    and by_slot.get(cube) is not None and by_slot[cube].color == color})

    def _start(self, t):
        self.started = True
        self.tracker.start(t)
        self.goal_times = {0: t}

    def advance(self, t, records):
        """Advance goal progress with execution events (rule 4: ordered steps need their prerequisites)."""
        for r in records:
            if r["kind"] == "event" and r["phase"] == "execution" and _concept(r) in self.spec.concepts | {"holding"}:
                before = self.tracker.index
                subject = r["subject"]
                if r["predicate"] == "highlighted" and r["record_id"] in self.event_entity:
                    # One pick goal per highlighted cube instance, not per colour phrase.
                    subject = f"{subject}#{self.event_entity[r['record_id']]}"
                self.tracker.on_event(t, r["predicate"], subject, r["object"])
                if self.tracker.index != before:
                    self.goal_times[before] = t
                    self.goal_times[self.tracker.index] = t

    def _goal_target(self, k, goal) -> tuple[Entity | None, Entity | None, tuple | None]:
        """Subject/object entities of goal k and the subject's target location."""
        task, subject, obj = self.spec.task, goal.subject, goal.object
        e = d = None
        if subject.startswith("container hiding"):
            color = subject.split()[2]
            cube = next((x for x in self.entities if x.type == "cube" and x.color == color), None)
            boxes = [(self.states[k_], x) for x in self.entities if x.type == "container"
                     for k_ in [("inside", cube.slot if cube else -1, x.slot)] if k_ in self.states]
            # The latest supported binding wins: after a swap the earlier one is confirmed false.
            live = [b for b in boxes if b[0].truth == "true"] or boxes
            e = max(live, key=lambda z: (z[0].t, z[0].L))[1] if live else None
        elif subject == "correct cube" or task in ("VideoRepick",) and "cube" in subject:
            e = self.demo_picks[0] if self.demo_picks else None
        elif subject.startswith("highlighted"):
            by_slot = {x.slot: x for x in self.entities}
            picked = {ev.entity for ev in self.events if ev.relation == "HOLDING_ESTABLISHED"}
            slot = int(subject.rsplit("#", 1)[1]) if "#" in subject else None
            if slot is None or slot in picked:  # picked in another order: the next unpicked highlighted cube
                slot = next((s for s in self.lit if s not in picked), slot)
            e = by_slot.get(slot) if slot is not None else None
        elif subject in ("stick",):
            e = self.entity("stick", None, 0, create=False)
            if k < len(self.waypoints):
                d = self.waypoints[k]
        elif subject == "button":
            pressed = {key[1] for key, s in self.states.items() if key[0] == "activated" and s.truth == "true"}
            buttons = [x for x in self.entities if x.type == "button"]
            free = [x for x in buttons if x.slot not in pressed]
            if free:
                e = free[0]
            elif self.spec.params.get("buttons") == 2:
                e = None  # the second button is only grounded when pressed; the pressed one is not the target
            else:
                e = buttons[-1] if buttons else None
        elif "cube" in subject:
            _, _, color = _kind(subject)
            cubes = [x for x in self.entities if x.type == "cube" and (color is None or x.color == color)]
            if task == "BinFill":
                binned = {key[1] for key, s in self.states.items() if key[0] == "inside" and s.truth == "true"}
                cubes = [x for x in cubes if x.slot not in binned] or cubes
            e = (self.held if self.held in cubes else cubes[0]) if cubes else None
        else:
            e = self.entity(subject, None, 0, create=False)
        if obj is not None and d is None:
            if obj == "correct target" and self.demo_places:
                d = self._demonstrated_target()
            else:
                d = self._latest(obj)
        if goal.predicate.startswith("move above"):
            colors = self.spec.params.get("colors") or [None]
            cube = next((x for x in self.entities if x.type == "cube" and x.color == colors[0]), None)
            d, e = self.entity(subject, None, 0, create=False), self.held or cube
        place = d if d is not None and (goal.predicate.startswith(("put", "insert", "move above", "hook", "push",
                                                                     "circle", "move ("))) else e
        return e, d, place.pos if place is not None else None

    def _demonstrated_target(self):
        """VideoPlaceOrder: the ordinal-th demonstrated placement; VideoPlaceButton: right before/after the press."""
        places = [(t, dest) for t, dest, _ in self.demo_places if dest.type == "target"]
        if not places:
            return None
        if self.spec.task == "VideoPlaceOrder":
            n = (self.spec.params.get("ordinal") or 1) - 1
            return places[min(n, len(places) - 1)][1]
        press = self.demo_press[0] if self.demo_press else None
        if press is None:
            return places[-1][1]
        if self.spec.params.get("relation") == "after":
            later = [p for p in places if p[0] > press]
            return (later[0] if later else places[-1])[1]
        earlier = [p for p in places if p[0] < press]
        return (earlier[-1] if earlier else places[0])[1]

    # ------------------------------------------------------------------ serialization
    def _count_goals(self, t) -> list[Row] | None:
        """Goals whose progress is a count, not an order (task parameters vs observed completions)."""
        task = self.spec.task
        pressed = [e for e in self.events if e.relation == "CONTROL_ACTIVATED"]
        if task == "BinFill":
            out, all_done = [], True
            bin_ = self.entity("bin", None, 0, create=False)
            by_slot = {e.slot: e for e in self.entities}
            for color, n in self.spec.params.get("required", {}).items():
                done = [e for e in self.events if e.relation == "CONTAINMENT_ESTABLISHED"
                        and by_slot.get(e.entity) is not None and by_slot[e.entity].color == color]
                binned = {e.entity for e in done}
                free = [e for e in self.entities if e.type == "cube" and e.color == color and e.slot not in binned]
                for k in range(n):
                    ok = k < len(done)
                    all_done &= ok
                    e = by_slot.get(done[k].entity) if ok else (free[0] if free else None)
                    pos = e.pos if e is not None and not ok else (bin_.pos if bin_ is not None else None)
                    out.append(Row("goal", "inside", e.slot if e else 0, bin_.slot if bin_ else 0,
                                   "true" if ok else "unknown", "confirmed" if ok else "tentative", 1.0,
                                   done[k].timestamp if ok else self.exec_start, SATISFIED if ok else FRONTIER,
                                   cell(*pos) if pos else None))
            button = self.entity("button", None, 0, create=False)
            flags = SATISFIED if pressed else FRONTIER if all_done else BLOCKED
            out.append(Row("goal", "activated", button.slot if button else 0, 0, "true" if pressed else "unknown",
                           "confirmed" if pressed else "tentative", 1.0,
                           pressed[0].timestamp if pressed else self.exec_start, flags,
                           cell(*button.pos) if button is not None and button.pos else None))
            return out
        if task == "StopCube":  # press as the cube reaches the target for the ordinal-th time
            entered = [e for e in self.events if e.relation == "REGION_ENTERED"]
            need = (self.spec.params.get("ordinal") or 1) - 1
            button = self.entity("button", None, 0, create=False)
            flags = SATISFIED if pressed else FRONTIER if len(entered) >= need else BLOCKED
            ts = pressed[0].timestamp if pressed else entered[need - 1].timestamp if need and len(entered) >= need \
                else self.exec_start
            return [Row("goal", "activated", button.slot if button else 0, 0, "true" if pressed else "unknown",
                        "confirmed" if pressed else "tentative", 1.0, ts, flags,
                        cell(*button.pos) if button is not None and button.pos else None)]
        return None

    def rows(self, t: int) -> list[Row]:
        if t >= self.exec_start and not self.started:
            self._start(self.exec_start)
        out: list[Row] = []
        counted = self._count_goals(t) if self.started else None
        if counted is not None:
            out += counted
        goals = self.tracker.goals if self.started and counted is None else []
        for k, goal in enumerate(goals):
            e, d, pos = self._goal_target(k, goal)
            done, frontier = k < self.tracker.index, k == self.tracker.index
            flags = SATISFIED if done else FRONTIER if frontier else BLOCKED
            out.append(Row("goal", _goal_predicate(goal.predicate), e.slot if e else 0, d.slot if d else 0,
                           "true" if done else "unknown", "confirmed" if done else "tentative", 1.0,
                           self.goal_times.get(k, self.goal_times.get(0, t)), flags, cell(*pos) if pos else None))
        for (pred, s, o), est in self.states.items():
            if est.status is None:
                continue
            flags = EXCLUSION if (pred, s, o) in self.exclusions else 0
            out.append(Row("belief", pred, s, o, est.truth, est.status, self.state_conf.get((pred, s, o), 1.0),
                           est.t, flags))
        for (pred, s, o), ts in self.beliefs.items():
            out.append(Row("belief", pred, s, o, "true", "confirmed", 1.0, ts))
        for e in self.entities:  # categorical colour attributes bind entities to instruction phrases
            if e.color is not None:
                out.append(Row("belief", f"color:{e.color}", e.slot, 0, "true", "confirmed", 1.0, e.seen))
        events = list(self.events)
        groundings = [Row("grounding", e.role, e.slot, 0, "true", "confirmed", 1.0, e.seen, 0, cell(*e.pos))
                      for e in self.entities if e.pos is not None]
        budget = MAX_RECORDS - len(out) - len(groundings)
        if budget < len(events):  # keep the newest events; counts beyond the budget are not representable
            events = events[len(events) - max(budget, 0):]
        out += events + groundings
        return out[:MAX_RECORDS]


def _goal_predicate(predicate: str) -> str:
    """Goal predicate (memory_writer.goals vocabulary) -> desired grounded concept."""
    if predicate.startswith("pick up"):
        return "holding"
    if predicate.startswith("put"):
        return "release"
    if predicate.startswith("press"):
        return "activated"
    if predicate.startswith("move above"):
        return "occupies_region"
    if predicate.startswith("insert"):
        return "inserted"
    if predicate == "hook with peg":
        return "manner:peg_push"
    if predicate == "push":
        return "manner:gripper_push"
    if predicate.startswith("circle stick"):
        return "procedure_milestone_complete"
    if predicate.startswith("move ("):
        return "procedure_milestone_complete"
    return "unknown"
