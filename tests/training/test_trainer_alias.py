import importlib
import sys

import pytest


def test_trainer_alias_warns(monkeypatch):
    monkeypatch.delitem(sys.modules, "sckitflow.trainer", raising=False)
    with pytest.warns(FutureWarning, match=r"sckitflow\.training"):
        trainer = importlib.import_module("sckitflow.trainer")

    from sckitflow.training import TrainingPlan

    assert trainer.TrainingPlan is TrainingPlan
