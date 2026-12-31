"""Gymnasium MuJoCo v5 and v4 tasks, ported from Gymnasium 1.4.0.

Each task reproduces the observation, reward, termination, and reset distribution
of ``gymnasium/envs/mujoco/<task>_v5.py`` or ``<task>_v4.py`` on the unmodified models.
Task fields carry the keyword arguments of the Gymnasium constructor under the same
names, plus the physics backend, the MuJoCo engine, and the constraint solver, and
``build`` composes the task with its backend. Resets match in distribution.

On the ``Mujoco`` backend the v5 tasks match Gymnasium to floating-point rounding. An
``engine`` such as ``"3.1.6"`` steps that pinned MuJoCo release instead of the installed
one, as Minari's datasets were recorded on.

The v4 tasks are Gymnasium's v4 environments on MuJoCo 2.3.7, the last release before
MuJoCo 3, which ``Pusher-v4`` requires. MuJoCo 4.1 steps Hopper, Ant, Humanoid,
HumanoidStandup, and Pusher differently, so the v4 tasks step only the pinned MuJoCo 2.3.7
engine, on the ``Mujoco`` backend, and match Gymnasium on MuJoCo 2.3.7 from the same state.
Their frame skips are fixed, as the v4 constructors take none.

The ``Mujoco`` backend is stricter than Gymnasium when MuJoCo warns, as it does when a
simulation diverges or an action is NaN: the call raises, naming the world and the warning.
Gymnasium ignores the warning and steps on, from the state MuJoCo reset the world to or
without the action.
"""

from __future__ import annotations

from mjnax.env.gymnasium._common import V4_ENGINE as V4_ENGINE
from mjnax.env.gymnasium._common import Data as Data
from mjnax.env.gymnasium._common import GymnasiumEnv as GymnasiumEnv
from mjnax.env.gymnasium._common import Solver as Solver
from mjnax.env.gymnasium.ant import Ant, AntV4
from mjnax.env.gymnasium.half_cheetah import HalfCheetah, HalfCheetahV4
from mjnax.env.gymnasium.hopper import Hopper, HopperV4
from mjnax.env.gymnasium.humanoid import Humanoid, HumanoidStandup, HumanoidStandupV4, HumanoidV4
from mjnax.env.gymnasium.inverted_double_pendulum import (
    InvertedDoublePendulum,
    InvertedDoublePendulumV4,
)
from mjnax.env.gymnasium.inverted_pendulum import InvertedPendulum, InvertedPendulumV4
from mjnax.env.gymnasium.pusher import Pusher, PusherV4
from mjnax.env.gymnasium.reacher import Reacher, ReacherV4
from mjnax.env.gymnasium.swimmer import Swimmer, SwimmerV4
from mjnax.env.gymnasium.walker2d import Walker2d, Walker2dV4

RECIPES = (
    Hopper(),
    Walker2d(),
    HalfCheetah(),
    Swimmer(),
    Ant(),
    Humanoid(),
    HumanoidStandup(),
    InvertedPendulum(),
    InvertedDoublePendulum(),
    Reacher(),
    Pusher(),
    HopperV4(),
    Walker2dV4(),
    HalfCheetahV4(),
    SwimmerV4(),
    AntV4(),
    HumanoidV4(),
    HumanoidStandupV4(),
    InvertedPendulumV4(),
    InvertedDoublePendulumV4(),
    ReacherV4(),
    PusherV4(),
)
