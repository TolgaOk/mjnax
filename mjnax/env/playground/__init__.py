"""MuJoCo Playground's DeepMind Control Suite tasks, ported from playground 0.2.0.

Each task reproduces the observation, reward, termination, reset, and model of
``mujoco_playground/_src/dm_control_suite`` without vision. The models are
Playground's versions of the DeepMind Control Suite's, tuned for accelerators with
fewer solver iterations, disabled Euler damping, contact limits, and longer
timesteps for some tasks, so they are not the original ``dm_control`` tasks. Task
fields carry Playground's configuration: the physics backend, the control and
physics timesteps, and the episode length. The default backend is ``MjxWarp`` with
Playground's contact and constraint capacities, as in Playground's default
configuration; it needs the ``warp`` extra.

On the same backend and precision, observations, rewards, and terminations match
Playground bit for bit, including its quirks: targets placed through ``mocap_pos``
appear in the first observation only after the first step, Ball-in-cup and Humanoid
reset deterministically, Finger draws its joint angles from one key twice, and
Cheetah settles for 200 physics steps in its reset. The only termination is a NaN
in the state; episodes end after ``episode_length`` steps.

The reference is Playground 0.2.0's code, and parity holds on mjnax's pinned MuJoCo,
JAX, and Warp, on CPUs and GPUs. Playground's own locked versions, MJX 3.6.0, JAX 0.6.2,
and Warp 1.11.0, round float32 differently: the JAX compiler for the JAX implementation,
and the MJX and Warp releases for the Warp implementation; MJX 3.6.0 and 3.15.0 compute
identically. These differences grow in chaotic tasks, so bitwise results depend on
the versions and the device.
"""

from __future__ import annotations

from mjnax.env.playground._common import Data as Data
from mjnax.env.playground._common import PlaygroundEnv as PlaygroundEnv
from mjnax.env.playground.acrobot import AcrobotSwingup, AcrobotSwingupSparse
from mjnax.env.playground.ball_in_cup import BallInCup
from mjnax.env.playground.cartpole import (
    CartpoleBalance,
    CartpoleBalanceSparse,
    CartpoleSwingup,
    CartpoleSwingupSparse,
)
from mjnax.env.playground.cheetah import CheetahRun
from mjnax.env.playground.finger import FingerSpin, FingerTurnEasy, FingerTurnHard
from mjnax.env.playground.fish import FishSwim
from mjnax.env.playground.hopper import HopperHop, HopperStand
from mjnax.env.playground.humanoid import HumanoidRun, HumanoidStand, HumanoidWalk
from mjnax.env.playground.pendulum import PendulumSwingup
from mjnax.env.playground.point_mass import PointMass
from mjnax.env.playground.reacher import ReacherEasy, ReacherHard
from mjnax.env.playground.swimmer import SwimmerSwimmer6
from mjnax.env.playground.walker import WalkerRun, WalkerStand, WalkerWalk

RECIPES = (
    AcrobotSwingup(),
    AcrobotSwingupSparse(),
    BallInCup(),
    CartpoleBalance(),
    CartpoleBalanceSparse(),
    CartpoleSwingup(),
    CartpoleSwingupSparse(),
    CheetahRun(),
    FingerSpin(),
    FingerTurnEasy(),
    FingerTurnHard(),
    FishSwim(),
    HopperHop(),
    HopperStand(),
    HumanoidRun(),
    HumanoidStand(),
    HumanoidWalk(),
    PendulumSwingup(),
    PointMass(),
    ReacherEasy(),
    ReacherHard(),
    SwimmerSwimmer6(),
    WalkerRun(),
    WalkerStand(),
    WalkerWalk(),
)
