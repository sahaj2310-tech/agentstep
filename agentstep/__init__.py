"""AgentStep -- predict a coding agent's next action from a session snapshot.

    >>> from agentstep import AgentStep
    >>> model = AgentStep()
    >>> model.predict({"current_prompt": "the auth tests are failing, take a look"})
    'run_tests'

See `ALL_ACTIONS` for the 14 actions the model can predict.
"""

from .predictor import (
    DEFAULT_MODEL_DIR,
    AgentStep,
    ModelNotFound,
    Prediction,
)
from .serialize import ALL_ACTIONS, HISTORY_ACTIONS, serialize

__version__ = "1.0.0"

__all__ = [
    "AgentStep",
    "Prediction",
    "ModelNotFound",
    "ALL_ACTIONS",
    "HISTORY_ACTIONS",
    "serialize",
    "DEFAULT_MODEL_DIR",
    "__version__",
]
