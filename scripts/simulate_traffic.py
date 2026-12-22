"""Send simulated customers through a running API, then make the offers stop working.

This exercises the whole serving loop: decision, outcome, policy update, drift alarm.
Open the "Drift alarms" page while it runs.
"""

from __future__ import annotations

import argparse
import os
from typing import Any

import httpx
import numpy as np

from adaptivelab.environments.bandits import OFFERS, EcommerceOfferEnv


def to_request_context(x: dict[str, float]) -> dict[str, Any]:
    """Simulator features in the units the API expects."""
    return {
        "customer_tenure_days": round(x["tenure"] * 1200),
        "purchase_frequency": round(x["purchase_frequency"] * 20),
        "historical_spending": round(x["historical_spending"] * 4000, 2),
        "cart_value": round(x["cart_value"] * EcommerceOfferEnv.CART_SCALE, 2),
        "previous_campaign_response": round(x["previous_response"], 3),
        "session_activity": round(x["session_activity"], 3),
        "device_type": "mobile" if x["device_mobile"] else "desktop",
        "customer_segment": "returning" if x["returning"] else "new",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8020/api/v1")
    parser.add_argument("--customers", type=int, default=1000)
    parser.add_argument("--drop", type=float, default=0.7, help="share of sales lost in the second half")
    parser.add_argument("--policy", default="linucb_epsilon")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    env = EcommerceOfferEnv(seed=args.seed, reward_type="conversion")
    rng = np.random.default_rng([args.seed, 1])
    key = os.environ.get("ADMIN_API_KEY", "")
    with httpx.Client(base_url=args.url, timeout=30.0, headers={"X-API-Key": key} if key else {}) as client:

        def call(method: str, path: str, **kwargs: Any) -> Any:
            response = client.request(method, path, **kwargs)
            response.raise_for_status()
            return response.json()

        body = {"name": "simulated-traffic", "policy_name": args.policy, "reward_type": "conversion"}
        experiment_id = call("POST", "/experiments", json=body)["id"]
        call("POST", f"/experiments/{experiment_id}/start")
        change = args.customers // 2
        for i in range(args.customers):
            context = env.context()
            assert context is not None
            features = dict(zip(env.FEATURES, context, strict=True))
            decision = call(
                "POST",
                "/decisions",
                json={
                    "experiment_id": experiment_id,
                    "user_id": f"sim-{i}",
                    "context": to_request_context(features),
                    "idempotency_key": f"sim-{i}",
                },
            )
            chance = env.conversion_probs(context)[OFFERS.index(decision["selected_action"])]
            if i >= change:
                chance *= 1.0 - args.drop
            outcome = call(
                "POST",
                f"/decisions/{decision['decision_id']}/reward",
                json={"converted": bool(rng.random() < chance), "revenue": features["cart_value"] * env.CART_SCALE},
            )
            if i == change:
                print(f"customer {i + 1}: sales now drop by {args.drop:.0%}")
            if outcome["drift_detected"]:
                print(f"customer {i + 1}: drift alarm")
        report = call("GET", "/monitoring/drift", params={"experiment_id": experiment_id})["experiments"][0]
        print(f"{experiment_id}: {report['state']}, alarms {report['alarms']}")


if __name__ == "__main__":
    main()
