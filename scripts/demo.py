"""Seed a local demo experiment and print a live decision."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)


def wait_for(url: str, timeout: float = 30.0) -> None:
    start = time.time()
    while time.time() - start < timeout:
        try:
            if httpx.get(url, timeout=1.0).status_code == 200:
                return
        except httpx.HTTPError:
            time.sleep(0.4)
    raise RuntimeError(f"service did not start: {url}")


def main() -> None:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}:{ROOT / 'backend'}"
    backend = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "app.main:app", "--app-dir", "backend", "--host", "127.0.0.1", "--port", "8020"],
        env=env,
    )
    frontend = None
    try:
        wait_for("http://127.0.0.1:8020/api/v1/health")
        key = env.get("ADMIN_API_KEY", "")
        client = httpx.Client(
            base_url="http://127.0.0.1:8020/api/v1", timeout=30.0, headers={"X-API-Key": key} if key else {}
        )
        experiment = client.post("/experiments", json={"name": "demo-offers", "policy_name": "linucb"}).json()
        client.post(f"/experiments/{experiment['id']}/start")
        decision = client.post(
            "/decisions",
            json={
                "experiment_id": experiment["id"],
                "user_id": "demo-user",
                "context": {
                    "customer_tenure_days": 180,
                    "purchase_frequency": 4,
                    "cart_value": 120.5,
                    "device_type": "mobile",
                    "customer_segment": "returning",
                    "historical_spending": 800,
                    "previous_campaign_response": 0.4,
                    "session_activity": 0.7,
                },
            },
        ).json()
        print(json.dumps({"experiment": experiment, "decision": decision}, indent=2))
        frontend_dir = ROOT / "frontend"
        if (frontend_dir / "node_modules").exists():
            frontend = subprocess.Popen(["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", "5176"], cwd=frontend_dir)
            print("Dashboard: http://127.0.0.1:5176")
        print("API docs: http://127.0.0.1:8020/docs")
        print("Press Ctrl+C to stop.")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        backend.terminate()
        if frontend is not None:
            frontend.terminate()


if __name__ == "__main__":
    main()
