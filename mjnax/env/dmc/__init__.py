"""DeepMind Control Suite tasks on dm_control's own models, ported from dm_control 1.0.53.

One module per dm_control domain. Each task reproduces the model, observation, reward, episode length, and reset
distribution of ``dm_control.suite``, unlike ``playground/``, whose models Playground
tuned for accelerators. Observations are flat arrays in the order of dm_control's
``flat_observation=True``. As in dm_control, episodes never terminate; they end after
``time_limit`` seconds of control steps. Task fields carry the keyword arguments of the
dm_control constructor under the same names, plus the physics backend, by default
``Mujoco``.

dm_control's step ends with ``mj_step1``, which leaves the position- and
velocity-dependent quantities at the new state and the acceleration-dependent ones, such
as touch sensors, at the last physics step; every task builds its backend with
``step1=True``, which does the same. On the ``Mujoco`` backend with ``jax_enable_x64``,
observations, rewards, and states match dm_control on the installed MuJoCo bit for bit
from the same state,
including its solver warm start. Resets match in distribution, except that Cheetah's
first settling step in dm_control reads the position-dependent quantities of the default
pose rather than of the drawn one, which is not reproduced.
"""

from mjnax.env.dmc.acrobot import AcrobotSwingup, AcrobotSwingupSparse
from mjnax.env.dmc.ball_in_cup import BallInCupCatch
from mjnax.env.dmc.cartpole import (
    CartpoleBalance,
    CartpoleBalanceSparse,
    CartpoleSwingup,
    CartpoleSwingupSparse,
    CartpoleThreePoles,
    CartpoleTwoPoles,
)
from mjnax.env.dmc.cheetah import CheetahRun
from mjnax.env.dmc.finger import FingerSpin, FingerTurnEasy, FingerTurnHard
from mjnax.env.dmc.fish import FishSwim, FishUpright
from mjnax.env.dmc.hopper import HopperHop, HopperStand
from mjnax.env.dmc.humanoid import HumanoidRun, HumanoidRunPureState, HumanoidStand, HumanoidWalk
from mjnax.env.dmc.lqr import Lqr21, Lqr62
from mjnax.env.dmc.manipulator import (
    ManipulatorBringBall,
    ManipulatorBringPeg,
    ManipulatorInsertBall,
    ManipulatorInsertPeg,
)
from mjnax.env.dmc.pendulum import PendulumSwingup
from mjnax.env.dmc.point_mass import PointMassEasy, PointMassHard
from mjnax.env.dmc.reacher import ReacherEasy, ReacherHard
from mjnax.env.dmc.stacker import StackerStack2, StackerStack4
from mjnax.env.dmc.swimmer import Swimmer6, Swimmer15
from mjnax.env.dmc.walker import WalkerRun, WalkerStand, WalkerWalk

RECIPES = (
    AcrobotSwingup(),
    AcrobotSwingupSparse(),
    BallInCupCatch(),
    CartpoleBalance(),
    CartpoleBalanceSparse(),
    CartpoleSwingup(),
    CartpoleSwingupSparse(),
    CartpoleTwoPoles(),
    CartpoleThreePoles(),
    CheetahRun(),
    FingerSpin(),
    FingerTurnEasy(),
    FingerTurnHard(),
    FishUpright(),
    FishSwim(),
    HopperStand(),
    HopperHop(),
    HumanoidStand(),
    HumanoidWalk(),
    HumanoidRun(),
    HumanoidRunPureState(),
    Lqr21(),
    Lqr62(),
    ManipulatorBringBall(),
    ManipulatorBringPeg(),
    ManipulatorInsertBall(),
    ManipulatorInsertPeg(),
    PendulumSwingup(),
    PointMassEasy(),
    PointMassHard(),
    ReacherEasy(),
    ReacherHard(),
    StackerStack2(),
    StackerStack4(),
    Swimmer6(),
    Swimmer15(),
    WalkerStand(),
    WalkerWalk(),
    WalkerRun(),
)
