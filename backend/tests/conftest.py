"""Backend tests run on a throwaway database, never on the one in artifacts/."""

import os
import tempfile
from pathlib import Path

_TMP = tempfile.TemporaryDirectory(prefix="adaptivelab-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP.name) / 'test.db'}"
os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{Path(_TMP.name) / 'mlflow.db'}"

import pytest
from fastapi.testclient import TestClient

from app.core.db import Base, engine
from app.main import app


@pytest.fixture()
def client():
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client
