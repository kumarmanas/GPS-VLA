"""Parse the RoboMME solver's grounded subgoals into structured, causally timed segments.

The raw demonstrations store, per timestep, the solver's current subgoal in two forms:
`grounded_subgoal` (aligned to offline segment boundaries) and `grounded_subgoal_online`
(switches as soon as the solver detects that a subgoal is achieved). Completion times are
taken from the online stream, so no label is dated after information it depends on.

Image points in the annotations are written `<row, col>` in the 256x256 front-camera image
(verified against object positions); `Point` keeps them as (row, col).

These annotations come from the scripted solver, which uses simulator state. They are
reference (oracle) information: usable for diagnostic reference memory, labels and audits,
never as deployed predicted memory.
"""

from dataclasses import dataclass, field
import re

IMAGE_SIZE = 256
ORDINALS = {"first": 1, "second": 2, "third": 3, "fourth": 4, "fifth": 5, "sixth": 6}
NON_GOALS = {"static", "remain static", "NO RECORD", "All tasks completed", ""}

_POINT = re.compile(r"\s+at <(\d+), (\d+)>")  # every annotated point is written " at <row, col>"
_ORD = "(?P<ord>" + "|".join(ORDINALS) + ")"
_COLOR = r"(?P<color>[a-z]+)"


@dataclass(frozen=True)
class Point:
    row: int
    col: int

    def __post_init__(self):
        if not (0 <= self.row < IMAGE_SIZE and 0 <= self.col < IMAGE_SIZE):
            raise ValueError(f"Annotation point outside the {IMAGE_SIZE}x{IMAGE_SIZE} image: {self}")

    def box(self, half: int = 20) -> tuple[float, float, float, float]:
        """Normalized xyxy crop centred on the point, clipped to the image."""
        x1, y1 = max(0, self.col - half), max(0, self.row - half)
        x2, y2 = min(IMAGE_SIZE, self.col + half), min(IMAGE_SIZE, self.row + half)
        return (x1 / IMAGE_SIZE, y1 / IMAGE_SIZE, x2 / IMAGE_SIZE, y2 / IMAGE_SIZE)


@dataclass(frozen=True)
class ParsedSubgoal:
    predicate: str
    subject: str
    object: str | None = None
    subject_point: Point | None = None
    object_point: Point | None = None
    ordinal: int | None = None
    qualifier: str | None = None
    text: str = field(default="", compare=False)


# (pattern, builder) pairs, tried in order. Points are removed from the text first and passed
# separately, in reading order, so the patterns stay readable.
def _rules():
    def r(pattern, build):
        # Every point position is optional: the solver omits a point when the object is occluded.
        # Position k becomes a named optional group so missing points keep their role (None).
        counter = iter(range(10))
        pattern = re.sub("@", lambda _: f"(?P<p{next(counter)}>@)?", pattern.replace("@?", "@"))
        return re.compile("^" + pattern + "$"), build

    return [
        r(rf"pick up the {_ORD} {_COLOR} cube@",
          lambda m, p: dict(predicate="pick up", subject=f"{m['color']} cube", subject_point=p[0], ordinal=ORDINALS[m["ord"]])),
        r(rf"pick up the {_COLOR} cube@ for the {_ORD} time",
          lambda m, p: dict(predicate="pick up", subject=f"{m['color']} cube", subject_point=p[0], ordinal=ORDINALS[m["ord"]])),
        r(rf"pick up the {_COLOR} cube@",
          lambda m, p: dict(predicate="pick up", subject=f"{m['color']} cube", subject_point=p[0])),
        r(rf"pick up the correct cube@ for the {_ORD} time",
          lambda m, p: dict(predicate="pick up", subject="correct cube", subject_point=p[0], ordinal=ORDINALS[m["ord"]])),
        r(rf"pick up the (?:{_ORD} )?highlighted cube@, which is {_COLOR}",
          lambda m, p: dict(predicate="pick up", subject=f"highlighted {m['color']} cube", subject_point=p[0],
                            ordinal=ORDINALS[m["ord"]] if m["ord"] else None)),
        r(rf"pick up the container@? that hides the {_COLOR} cube",
          lambda m, p: dict(predicate="pick up", subject=f"container hiding {m['color']} cube",
                            subject_point=p[0])),
        r(r"pick up the cube@?", lambda m, p: dict(predicate="pick up", subject="cube", subject_point=p[0])),
        r(r"Pick up the (?P<thing>cube|peg)@",
          lambda m, p: dict(predicate="pick up", subject=m["thing"], subject_point=p[0])),
        r(r"Pick up the peg by grasping the (?P<end>far|near) end@",
          lambda m, p: dict(predicate="pick up", subject="peg", subject_point=p[0], qualifier=f"{m['end']} end")),
        r(r"Insert the peg from the (?P<side>left|right) side(?: of the box)?@",
          lambda m, p: dict(predicate="insert", subject="peg", object="box", object_point=p[0], qualifier=f"{m['side']} side")),
        r(r"put it into the bin@", lambda m, p: dict(predicate="put into", subject="it", object="bin", object_point=p[0])),
        r(r"put it down", lambda m, p: dict(predicate="put down", subject="it")),
        r(r"put down the container", lambda m, p: dict(predicate="put down", subject="container")),
        r(rf"put the {_COLOR} cube on the table",
          lambda m, p: dict(predicate="put onto", subject=f"{m['color']} cube", object="table")),
        r(rf"place the {_COLOR} cube onto the target@",
          lambda m, p: dict(predicate="put onto", subject=f"{m['color']} cube", object="target", object_point=p[0])),
        r(r"place the cube onto the (?P<which>correct )?target@",
          lambda m, p: dict(predicate="put onto", subject="cube", object="correct target" if m["which"] else "target",
                            object_point=p[0])),
        r(r"place the cube onto the table", lambda m, p: dict(predicate="put onto", subject="cube", object="table")),
        r(r"drop the cube onto target@?",
          lambda m, p: dict(predicate="put onto", subject="cube", object="target", object_point=p[0])),
        r(r"drop the cube on(?:to)? (?:the )?table", lambda m, p: dict(predicate="put onto", subject="cube", object="table")),
        r(rf"press the (?:{_ORD} )?button@?(?: to (?P<why>stop|finish))?",
          lambda m, p: dict(predicate="press", subject="button", subject_point=p[0],
                            ordinal=ORDINALS[m["ord"]] if m["ord"] else None, qualifier=m["why"])),
        r(r"press the button to stop the cube on the target@",
          lambda m, p: dict(predicate="press", subject="button", object="target", object_point=p[0], qualifier="stop cube")),
        r(r"move to the top of the button@ to prepare",
          lambda m, p: dict(predicate="move above", subject="button", subject_point=p[0], qualifier="prepare")),
        r(rf"move to the top of the (?P<side>left|right)-side target@ for the {_ORD} time",
          lambda m, p: dict(predicate="move above", subject=f"{m['side']} target", subject_point=p[0],
                            ordinal=ORDINALS[m["ord"]])),
        r(r"Close the gripper and push the cube@ to the target@",
          lambda m, p: dict(predicate="push", subject="cube", object="target", subject_point=p[0], object_point=p[1])),
        r(r"Hook the cube@ to the target@ with the peg",
          lambda m, p: dict(predicate="hook with peg", subject="cube", object="target", subject_point=p[0], object_point=p[1])),
        r(r"move (?P<dir>forward|backward|left|right|forward-left|forward-right|backward-left|backward-right)",
          lambda m, p: dict(predicate="move", subject="stick", qualifier=m["dir"])),
        r(r"move to the nearest (?P<side>left|right) target by circling around the stick (?P<rot>clockwise|counterclockwise)",
          lambda m, p: dict(predicate="circle stick", subject="stick", object=f"nearest {m['side']} target", qualifier=m["rot"])),
    ]


_RULES = _rules()


def parse_subgoal(text: str) -> ParsedSubgoal | None:
    """Structured subgoal, or None for 'static' / 'NO RECORD' / completion markers. Unknown text raises."""
    text = text.strip()
    if text in NON_GOALS:
        return None
    points = [Point(int(a), int(b)) for a, b in _POINT.findall(text)]
    skeleton = _POINT.sub("@", text)
    for pattern, build in _RULES:
        match = pattern.match(skeleton)
        if match is not None:
            present = [match.group(name) is not None for name in sorted(n for n in pattern.groupindex if n[0] == "p"
                                                                        and n[1:].isdigit())]
            if sum(present) != len(points):
                raise ValueError(f"Unconsumed annotation points in {text!r}")
            supply = iter(points)
            slots = [next(supply) if here else None for here in present] + [None, None]
            fields = build(match, slots)
            return ParsedSubgoal(text=text, **fields)
    raise ValueError(f"Unknown RoboMME subgoal template: {text!r}")


@dataclass(frozen=True)
class Segment:
    """One solver subgoal: active from `start` (inclusive) until `end` (exclusive), when it was achieved.

    `end` is None when the episode ended before the solver moved on (the final subgoal).
    """
    index: int
    start: int
    end: int | None
    phase: str  # "demonstration" | "execution"
    subgoal: ParsedSubgoal


def segments(online: list[str], is_demo: list[bool]) -> list[Segment]:
    """Group the per-timestep online subgoal stream into segments, resolving 'it' to the previous subject."""
    if len(online) != len(is_demo) or not online:
        raise ValueError("Online subgoals and demonstration flags must cover the same nonempty timeline")
    result, current, start, last_subject = [], None, None, None

    def close(end):
        nonlocal current, last_subject
        if current is None:
            return
        parsed, begin = current
        if parsed.subject == "it":
            if last_subject is None:
                raise ValueError("'it' has no antecedent subject")
            parsed = ParsedSubgoal(**{**parsed.__dict__, "subject": last_subject})
        phase = "demonstration" if is_demo[begin] else "execution"
        result.append(Segment(len(result), begin, end, phase, parsed))
        last_subject = parsed.subject
        current = None

    previous_text = None
    for t, text in enumerate(online):
        if text == previous_text:
            continue
        previous_text = text
        parsed = parse_subgoal(text)
        close(t)
        if parsed is not None:
            current = (parsed, t)
    close(None)
    # The solver announces the first execution subgoal a few steps before the demonstration flag
    # turns off; such a segment is an execution subgoal and starts at the first execution frame.
    # Any other crossing of the demonstration/execution boundary is an error.
    fixed = []
    for s in result:
        stop = s.end if s.end is not None else len(online)
        if len(set(is_demo[s.start:stop])) > 1:
            boundary = next(t for t in range(s.start, stop) if is_demo[t] != is_demo[s.start])
            if not is_demo[s.start] or any(is_demo[boundary:stop]):
                raise ValueError(f"Segment {s.index} crosses the demonstration boundary at step {boundary}")
            s = Segment(s.index, boundary, s.end, "execution", s.subgoal)
        fixed.append(s)
    return fixed
