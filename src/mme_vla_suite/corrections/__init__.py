"""Correction data: the policy drives a training-scene episode until it
stalls or fails, the benchmark's scripted solver finishes it in the same live environment, and the whole episode
is written in the official raw layout with `info/is_policy_step` marking the policy-driven prefix.

Pure, simulator-free pieces live here (hand-off policy, episode allocation and scene seeds, H5 merge/validation);
`scripts/collect_corrections.py` drives the environment and talks to the policy server."""
