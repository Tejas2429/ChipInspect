"""Verify actual running Prometheus scraping and Grafana provisioning, not only YAML parsing."""

import argparse
import json
import time
from pathlib import Path

import requests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="http://127.0.0.1:8017")
    parser.add_argument("--prometheus", default="http://127.0.0.1:9097")
    parser.add_argument("--grafana", default="http://127.0.0.1:3007")
    args = parser.parse_args()
    response = requests.get(args.api + "/ready", timeout=30)
    assert response.status_code == 200, response.text
    deadline = time.monotonic() + 60
    targets = []
    while time.monotonic() < deadline:
        response = requests.get(args.prometheus + "/api/v1/targets", timeout=10)
        response.raise_for_status()
        targets = response.json()["data"]["activeTargets"]
        if any(t["labels"].get("job") == "chipinspect" and t["health"] == "up" for t in targets):
            break
        time.sleep(2)
    else:
        raise AssertionError(f"Prometheus target is not up: {targets}")
    query = requests.get(
        args.prometheus + "/api/v1/query",
        params={"query": 'chipinspect_model_ready{mode="yolo"}'},
        timeout=10,
    )
    query.raise_for_status()
    values = query.json()["data"]["result"]
    assert values and float(values[0]["value"][1]) == 1, query.text
    health = requests.get(args.grafana + "/api/health", timeout=15)
    assert health.status_code == 200 and health.json()["database"] == "ok", health.text
    dashboard = requests.get(args.grafana + "/api/dashboards/uid/chipinspect-overview", timeout=15)
    assert dashboard.status_code == 200, dashboard.text
    assert len(dashboard.json()["dashboard"]["panels"]) == 8
    report = {
        "api_model_ready": True,
        "prometheus_scrape_up": True,
        "yolo_readiness_metric": 1,
        "grafana_database": "ok",
        "dashboard_provisioned": True,
        "dashboard_panels": 8,
        "urls": vars(args),
    }
    Path("docs/stack-verification.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
