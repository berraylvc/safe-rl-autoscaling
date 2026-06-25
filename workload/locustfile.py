"""
Locust load test for Online Boutique - Base configuration.
Enhanced with latency tracking, CSV output, and tag-based filtering.

Usage:
    locust -f locustfile.py --host http://FRONTEND_IP -u 50 -r 10 --run-time 5m --headless
"""

import time
import csv
import os
import random
from locust import HttpUser, task, between, tag, events

# Latency tracking
METRICS_FILE = os.environ.get("METRICS_CSV", "workload/results/latency_metrics.csv")
_latencies = []


@events.request.add_listener
def on_request(request_type, name, response_time, response_length, exception, **kwargs):
    _latencies.append(response_time)


@events.quitting.add_listener
def on_quitting(environment, **kwargs):
    if _latencies:
        os.makedirs(os.path.dirname(METRICS_FILE), exist_ok=True)
        with open(METRICS_FILE, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["index", "response_time_ms"])
            for i, lat in enumerate(_latencies):
                writer.writerow([i, lat])
        import numpy as np
        arr = np.array(_latencies)
        print(f"\n{'='*40}")
        print(f"  Latency Summary")
        print(f"{'='*40}")
        print(f"  P50: {np.percentile(arr, 50):.1f}ms")
        print(f"  P99: {np.percentile(arr, 99):.1f}ms")
        print(f"  Mean: {np.mean(arr):.1f}ms")
        print(f"  Max:  {np.max(arr):.1f}ms")
        print(f"  Saved to: {METRICS_FILE}")


PRODUCT_IDS = [
    "OLJCESPC7Z", "66VCHSJNUP", "1YMWWN1N4O",
    "L9ECAV7KIM", "2ZYFJ3GM2N", "0PUK6V6EV0",
]


class ShopUser(HttpUser):
    wait_time = between(0.5, 2)

    @tag("browse")
    @task(5)
    def browse_home(self):
        self.client.get("/")

    @tag("browse")
    @task(3)
    def browse_product(self):
        pid = random.choice(PRODUCT_IDS)
        self.client.get(f"/product/{pid}")

    @tag("cart")
    @task(1)
    def add_to_cart(self):
        self.client.post("/cart", data={
            "product_id": "OLJCESPC7Z",
            "quantity": 1,
        })

    @tag("cart")
    @task(1)
    def view_cart(self):
        self.client.get("/cart")

    @tag("checkout")
    @task(1)
    def checkout(self):
        self.client.post("/cart/checkout", data={
            "email": "test@example.com",
            "street_address": "123 Test St",
            "zip_code": "10001",
            "city": "New York",
            "state": "NY",
            "country": "US",
            "credit_card_number": "4111111111111111",
            "credit_card_expiration_month": "12",
            "credit_card_expiration_year": "2028",
            "credit_card_cvv": "123",
        })
