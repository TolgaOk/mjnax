"""The 51 tasks of the DeepMind Control Suite on dm_control's own models, ported from
dm_control 1.0.53.

One module per dm_control domain. Each task reproduces the model, observation, reward,
episode length, termination, and reset distribution of ``dm_control.suite``, unlike
``playground/``, whose models Playground tuned for accelerators. Observations are flat
arrays in the order of dm_control's ``flat_observation=True``. Episodes end after
``time_limit`` seconds of control steps; only LQR also terminates, at rest. Task fields
carry the keyword arguments of the dm_control constructor under the same names, plus the
physics backend, by default ``Mujoco``.

dm_control's step ends with ``mj_step1``, which leaves the position- and
velocity-dependent quantities at the new state and the acceleration-dependent ones, such
as touch sensors, at the last physics step; every task builds its backend with
``step1=True``, which does the same, and with actuation disabled in ``init``'s forward
pass, as dm_control's ``after_reset`` ends every reset. On the ``Mujoco`` backend with
``jax_enable_x64``,
from the same state, including its solver warm start, states match dm_control on the
installed MuJoCo bit for bit and rewards within 1e-12. Observations match bit for bit,
except entries that dm_control computes with numpy outside MuJoCo, such as ``log1p`` of
touch sensors, sines, dot products, and norms, whose last bits depend on the platform's C
library and BLAS even in dm_control; those match within a few units in the last place.
Resets match in distribution, except that Cheetah's first settling step in dm_control
reads the position-dependent quantities of the default pose rather than of the drawn one,
which is not reproduced.

Where dm_control writes the model each episode, each world carries the values it writes:
moved targets in mocap bodies, and the tendon coefficients of Point-mass hard and the
terrain of Quadruped escape as the world's own model fields (see ``Physics.init``). The
MJX backends refuse loudly what they cannot run as C MuJoCo does: model fields that MJX
holds static, the no-slip solver of the dog on ``Mjx``, and collisions that MJX lacks.
The dog's meshes, 20 MB, are downloaded on first use (see ``mjnax.env.dmc.dog``).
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
from mjnax.env.dmc.dog import DogFetch, DogRun, DogStand, DogTrot, DogWalk
from mjnax.env.dmc.finger import FingerSpin, FingerTurnEasy, FingerTurnHard
from mjnax.env.dmc.fish import FishSwim, FishUpright
from mjnax.env.dmc.hopper import HopperHop, HopperStand
from mjnax.env.dmc.humanoid import HumanoidRun, HumanoidRunPureState, HumanoidStand, HumanoidWalk
from mjnax.env.dmc.humanoid_cmu import HumanoidCMURun, HumanoidCMUStand, HumanoidCMUWalk
from mjnax.env.dmc.lqr import Lqr21, Lqr62
from mjnax.env.dmc.manipulator import (
    ManipulatorBringBall,
    ManipulatorBringPeg,
    ManipulatorInsertBall,
    ManipulatorInsertPeg,
)
from mjnax.env.dmc.pendulum import PendulumSwingup
from mjnax.env.dmc.point_mass import PointMassEasy, PointMassHard
from mjnax.env.dmc.quadruped import (
    QuadrupedEscape,
    QuadrupedFetch,
    QuadrupedRun,
    QuadrupedWalk,
)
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
    DogStand(),
    DogWalk(),
    DogTrot(),
    DogRun(),
    DogFetch(),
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
    HumanoidCMUStand(),
    HumanoidCMUWalk(),
    HumanoidCMURun(),
    Lqr21(),
    Lqr62(),
    ManipulatorBringBall(),
    ManipulatorBringPeg(),
    ManipulatorInsertBall(),
    ManipulatorInsertPeg(),
    PendulumSwingup(),
    PointMassEasy(),
    PointMassHard(),
    QuadrupedWalk(),
    QuadrupedRun(),
    QuadrupedEscape(),
    QuadrupedFetch(),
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
