"""Symbolic memory of GPS-VLA for RoboMME.

The memory is a small set of records (goals, beliefs, events, groundings) that a Writer keeps up to date from
the observation stream and a Reader turns into prefix tokens for the policy. The Writer is fed by
observation-only recognizers (colour segmentation, gripper opening, end-effector trajectory, camera projection).

- `interface`: the eleven-field record layout and its integer vocabularies.
- `writer`: the evidence-based Writer: task-conditioned concept selection, grounding, evidence merging and
  the update rules, serialized to interface rows.
- `reader`: the field-embedding Reader.
- `cache`: causal per-episode memory snapshots for training.
- `runtime`: the policy-server side of online memory.
"""
