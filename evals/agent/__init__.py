"""Agent harness for the governance model (paper outline §10, claims C11-C16).

Any model runs the multi-turn tool loop it was trained for, against training's executors on the pinned snapshot,
and is scored with training's reward components plus task accuracy. Nothing here re-implements a tool, a renderer
or a reward component: `clara_train` is imported unchanged.
"""
