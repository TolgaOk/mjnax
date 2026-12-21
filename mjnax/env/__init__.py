"""MuJoCo environments composed of a physics backend and a task."""

from mjnax.env.env import Box, Discrete, Env, Spec, check_space
from mjnax.env.registry import make, names, recipe

__all__ = ["Box", "Discrete", "Env", "Spec", "check_space", "make", "names", "recipe"]
