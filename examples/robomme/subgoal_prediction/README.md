# VLM subgoal predictors (not used by GPS-VLA)

This folder is not needed for GPS-VLA. It is kept from the RoboMME benchmark code so that its VLM subgoal
baselines (Gemini, Qwen-VL, MemER) can still be run through the same `eval.py` for comparison.

GPS-VLA is evaluated with all of these switched off (`use_gemini`, `use_qwenvl`, `use_memer` and `use_oracle`
are false by default), so no API key or adapter checkpoint is required.
