from pathlib import Path

import pytest

from llm_analysis.config import Plan
from llm_analysis.execution import Outcome, simulated_usage
from llm_analysis.files import load_config
from llm_analysis.installation import load_workspace
from llm_analysis.protocols import Result
from llm_analysis.scheduler import Scheduler

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
EP = "demo-hosted"


@pytest.fixture
def workspace():
    return load_workspace(EXAMPLES / "installation.yaml")


@pytest.fixture
def engine(workspace, tmp_path):
    return Scheduler(workspace, tmp_path, simulated_usage, confirmed_stopped=lambda _: True)


@pytest.fixture
def single():
    return load_config(EXAMPLES / "single-task.yaml", Plan)


@pytest.fixture
def mixed():
    return load_config(EXAMPLES / "plan.yaml", Plan)


PASS = Outcome(Result(grade_validity="valid", score=1))
ZERO = Outcome(Result(grade_validity="valid", score=0, category="model_failure"))
OUTAGE = Outcome(Result(grade_validity="ungraded", category="endpoint_unavailable", retryable=True))
STOPPED = Outcome(Result(grade_validity="ungraded", category="operator_interruption"))
