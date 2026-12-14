"""Observation-only subgoal/progress tracking for the predicted-memory writer.

Our action-sensitivity exp showed that reference memory helps mainly by telling the policy which
solver subgoal is active (goal records), while object locations and counts are ignored. This module gives
predicted memory the same kind of record without solver information:

- `plan` turns the instruction (and, for video tasks, the writer's own demonstration events) into an
  ordered list of execution subgoals. The rules cover every recorded instruction paraphrase of the 16
  RoboMME tasks.
- `GoalTracker` marks subgoal k "active" from the first execution frame and "done" when the writer
  observes its completing event (grasp-and-lift, release, press, stick move, insertion, ...); the next
  subgoal becomes active at the same frame. Records mirror the reference goal records
  (kind "goal", value "active"/"done", execution phase).

Only the instruction and the writer's observed events are used.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
import re

from mme_vla_suite.shared.causal_memory import EvidenceRef, MemoryRecord

# Number words of the RoboMME and RoboMME-Plus instruction templates (Plus counts go up to eight cycles and ten
# passes; the vocabulary is kept open-ended to twenty).
_UNITS = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve",
          "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen", "twenty")
NUMBERS = {w: i + 1 for i, w in enumerate(_UNITS)} | {"once": 1, "twice": 2}
_ORDINAL_WORDS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth",
                  "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth", "sixteenth", "seventeenth",
                  "eighteenth", "nineteenth", "twentieth")
ORDINALS = {w: i + 1 for i, w in enumerate(_ORDINAL_WORDS)}
NUMBER_RE = "|".join(NUMBERS)
ORDINAL_RE = "|".join(ORDINALS)
COLORS = ("red", "green", "blue", "cyan")


@dataclass
class Goal:
    predicate: str
    subject: str
    object: str | None = None
    completes: tuple[str, ...] = ()  # event predicate prefixes that complete this goal
    repeat: bool = False  # "all containers hiding X cubes": repeated while the tracker reports more of them

    def matches(self, predicate: str) -> bool:
        return any(predicate.startswith(p) for p in self.completes)


def _count(text: str, default: int = 1) -> int:
    m = re.search(rf"\b({NUMBER_RE})\b(?: times)?", text)
    return NUMBERS[m.group(1)] if m else default


def swing_order(text: str) -> tuple[str, str]:
    """Target order of a SwingXtimes instruction: the side named first is visited first (RoboMME names the
    right-side target first; RoboMME-Plus also has left-to-right swings)."""
    text = text.lower()
    left, right = text.find("left-side target"), text.find("right-side target")
    return ("left", "right") if 0 <= left < right else ("right", "left")


def unmask_targets(text: str) -> list[tuple[str, bool]]:
    """(colour, all) per container phrase of an Unmask instruction, in order: 'the container hiding the red cube'
    -> ('red', False), 'all containers hiding green cubes' -> ('green', True)."""
    return [(m.group(2), m.group(1) is not None)
            for m in re.finditer(r"(all containers? )?hiding (?:the )?(\w+) cubes?", text.lower())]


def _color(text: str) -> str:
    return next((c for c in COLORS if re.search(rf"\b{c}\b", text)), "")


def _pick(subject):
    return Goal("pick up", subject, None, ("pick up",))


def _put(subject, obj, predicate="put onto"):
    return Goal(predicate, subject, obj, ("put",))


def _press(qualifier=None):
    return Goal(f"press ({qualifier})" if qualifier else "press", "button", None, ("press",))


def _merge(seq):
    out = []
    for item in seq:
        if not out or item != out[-1]:
            out.append(item)
    return out


def is_repick(text: str) -> bool:
    """VideoRepick: 'the same block that was previously picked up' (RoboMME) or 'identify the object that was
    picked up, then pick up ... the same object' (RoboMME-Plus)."""
    text = text.lower()
    return "previously picked up" in text or "that was picked up" in text and "same" in text


def plan(instruction: str, demo_events: list[tuple[str, str, str | None]]) -> list[Goal]:
    """Ordered execution subgoals from the instruction and observed demonstration events."""
    text = instruction.lower()
    goals: list[Goal] = []
    if "stick" in text:
        if "pattern" in text:  # PatternLock: retrace the demonstrated moves
            moves = _merge([p for p, _, _ in demo_events if p.startswith("move (")])
            return [Goal(m, "stick", None, (m,)) for m in moves]
        arcs = _merge([(p, o) for p, _, o in demo_events if p.startswith("circle stick")])  # RouteStick
        return [Goal(p, "stick", o, ("circle stick",)) for p, o in arcs]
    if "peg" in text and "box" in text:  # InsertPeg: same end, same side as demonstrated
        pick = next((p for p, s, _ in demo_events if p.startswith("pick up") and s == "peg"), "pick up")
        insert = next((p for p, _, _ in demo_events if p.startswith("insert")), "insert")
        return [Goal(pick, "peg", None, ("pick up",)), Goal(insert, "peg", "box", ("insert",))]
    if "same manner" in text:  # MoveCube: demonstrated manner
        preds = [p for p, _, _ in demo_events]
        if any(p.startswith("hook") for p in preds):
            return [Goal("pick up", "peg", None, ("pick up",)), Goal("hook with peg", "cube", "target", ("hook",))]
        if any(p.startswith("push") for p in preds):
            return [Goal("push", "cube", "target", ("push",))]
        return [_pick("cube"), _put("cube", "target")]
    if is_repick(text):  # VideoRepick: the demonstrated object, picked n times
        after = re.split(r"previously picked up|that was picked up", text, 1)[1]
        n = _count(after, default=1)
        put = "put" in text or "place down" in text or "repeatedly" in text
        for _ in range(n):
            goals.append(_pick("correct cube"))
            if put:
                goals.append(_put("correct cube", None, "put down"))
        if "press the button" in text:
            goals.append(_press("finish"))
        return goals
    if "containers hiding" in text or "container hiding" in text:  # ButtonUnmask(Swap), VideoUnmask(Swap)
        if "both buttons" in text:
            goals += [_press(), _press()]
        elif "press the button" in text:
            goals.append(_press())
        for i, (color, every) in enumerate(unmask_targets(text)):
            if i:
                goals.append(_put("container", None, "put down"))
            goals.append(Goal("pick up", f"container hiding {color} cube", None, ("pick up",), repeat=every))
        return goals
    if "highlight" in text:  # PickHighlight: picks appended once highlights are observed (see GoalTracker)
        return [_press()]
    if "stop the cube" in text:  # StopCube
        return [_press("stop cube")]
    if "right-side target" in text:  # SwingXtimes
        color = _color(text)
        goals.append(_pick(f"{color} cube"))
        first, second = swing_order(text)
        cycle = [Goal("move above", f"{first} target", None, ("move above",)),
                 Goal("move above", f"{second} target", None, ("move above",))]
        if "put it down on the left-side target" in text or "then put it down" in text and "repeating" not in text:
            goals += cycle
        else:
            n = _count(text.split("repeating", 1)[1]) if "repeating" in text else 1
            for _ in range(n):
                goals += [Goal(g.predicate, g.subject, g.object, g.completes) for g in cycle]
        goals.append(_put(f"{color} cube", "table"))
        goals.append(_press())
        return goals
    if "into the bin" in text:  # BinFill: per-colour counts
        for word, color in re.findall(rf"\b({NUMBER_RE}) (\w+) cubes?", text):
            for _ in range(NUMBERS[word]):
                goals += [_pick(f"{color} cube"), _put(f"{color} cube", "bin", "put into")]
        goals.append(_press())
        return goals
    if "place it on the target" in text or "pick-and-place" in text:  # PickXtimes
        color = _color(text)
        n = _count(text.split("repeating", 1)[1]) if "repeating" in text else 1
        for _ in range(n):
            goals += [_pick(f"{color} cube"), _put(f"{color} cube", "target")]
        goals.append(_press("stop"))
        return goals
    if re.search(r"place the \w+ cube on the", text):  # VideoPlaceOrder / VideoPlaceButton
        color = _color(text)
        return [_pick(f"{color} cube"), _put(f"{color} cube", "correct target")]
    return goals


@dataclass
class GoalTracker:
    episode: str
    instruction: str
    demo_events: list = field(default_factory=list)
    goals: list = field(default_factory=list)
    index: int = -1
    highlights: list = field(default_factory=list)
    # For repeated goals ("all containers hiding X cubes"): how many such containers are still unpicked, as far as
    # the writer that owns this tracker believes. None (no belief state) leaves a repeated goal single.
    remaining: Callable[[str], int] | None = None

    def on_demo_event(self, predicate, subject, obj):
        self.demo_events.append((predicate, subject, obj))

    def _record(self, k, value, t):
        g = self.goals[k]
        ev = EvidenceRef(self.episode, t, "execution", "robot_state", "predicted")
        return MemoryRecord(f"goal-e{k}", "goal", g.predicate, g.subject, g.object, value, "execution", t, 1.0, (ev,))

    def start(self, t) -> list[MemoryRecord]:
        self.goals = plan(self.instruction, self.demo_events)
        self.index = 0
        return [self._record(0, "active", t)] if self.goals else []

    def on_event(self, t, predicate, subject, obj) -> list[MemoryRecord]:
        if predicate == "highlighted" and subject not in self.highlights:
            self.highlights.append(subject)
            return []
        if not (0 <= self.index < len(self.goals)) or not self.goals[self.index].matches(predicate):
            return []
        out = [self._record(self.index, "done", t)]
        done = self.goals[self.index]
        if "highlight" in self.instruction.lower() and self.index == 0 and len(self.goals) == 1:
            # PickHighlight: after the press, pick up each observed highlighted cube (put down in between).
            for i, cube in enumerate(self.highlights):
                if i:
                    self.goals.append(_put("cube", "table"))
                self.goals.append(_pick(f"highlighted {cube}"))
            if re.search(r"press the button again|finally press the button|press the button to stop",
                         self.instruction.lower()):
                self.goals.append(_press())
        elif done.repeat and self.remaining is not None and self.remaining(done.subject.split()[2]) > 0:
            # "all containers hiding X cubes": another such container is still covered; put this one down first.
            self.goals[self.index + 1:self.index + 1] = [_put("container", None, "put down"), done]
        self.index += 1
        if self.index < len(self.goals):
            out.append(self._record(self.index, "active", t))
        return out
