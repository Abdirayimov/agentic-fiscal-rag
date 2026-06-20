"""RL orchestration: a policy that learns *when* to retrieve/compute/answer/escalate.

This session ships the full, runnable skeleton — observable-only state encoding,
the four-action space, the asymmetric reward, a tabular Q-learner, and a
calibrated simulator — plus a heuristic runtime policy so the end-to-end agent
answers today. Training-to-convergence on the simulator and the QQS->ish-haqi
transfer warm-start are the next milestone (the pieces are all here).
"""

from fiscal_rag.orchestration.actions import Action
from fiscal_rag.orchestration.agent import FiscalAgent, default_policy
from fiscal_rag.orchestration.policy import QTable, evaluate, train
from fiscal_rag.orchestration.reward import reward_for
from fiscal_rag.orchestration.simulator import CalibrationProfile, LawSimEnv
from fiscal_rag.orchestration.state import State, encode_state

__all__ = [
    "Action",
    "CalibrationProfile",
    "FiscalAgent",
    "LawSimEnv",
    "QTable",
    "State",
    "default_policy",
    "encode_state",
    "evaluate",
    "reward_for",
    "train",
]
