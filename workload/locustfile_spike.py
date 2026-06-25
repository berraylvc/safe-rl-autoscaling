"""
Spike Load Pattern - Sudden burst followed by recovery.
Simulates flash crowd / traffic spike scenarios.

Pattern: baseline → spike → recovery → baseline (repeating)
  - Baseline: 20 users for 120s
  - Ramp up: 20 → 200 users over 10s
  - Hold spike: 200 users for 30s
  - Ramp down: 200 → 20 users over 10s

Usage:
    locust -f locustfile_spike.py --host http://FRONTEND_IP --headless --run-time 10m
"""

import random
from locust import HttpUser, task, between, tag, LoadTestShape

PRODUCT_IDS = [
    "OLJCESPC7Z", "66VCHSJNUP", "1YMWWN1N4O",
    "L9ECAV7KIM", "2ZYFJ3GM2N", "0PUK6V6EV0",
]

BASELINE_USERS = 20
SPIKE_USERS = 200
# Cycle: 120s baseline + 10s ramp up + 30s hold + 10s ramp down = 170s
BASELINE_DURATION = 120
RAMP_UP_DURATION = 10
SPIKE_HOLD_DURATION = 30
RAMP_DOWN_DURATION = 10
CYCLE_DURATION = BASELINE_DURATION + RAMP_UP_DURATION + SPIKE_HOLD_DURATION + RAMP_DOWN_DURATION


class SpikeShape(LoadTestShape):
    """
    Custom load shape that creates spike/burst patterns.
    Repeats: baseline → ramp up → spike hold → ramp down.
    """

    def tick(self):
        run_time = self.get_run_time()

        # Stop after 10 minutes
        if run_time > 600:
            return None

        # Position within current cycle
        cycle_pos = run_time % CYCLE_DURATION

        if cycle_pos < BASELINE_DURATION:
            # Baseline phase
            user_count = BASELINE_USERS
            spawn_rate = 5
        elif cycle_pos < BASELINE_DURATION + RAMP_UP_DURATION:
            # Ramp up phase
            progress = (cycle_pos - BASELINE_DURATION) / RAMP_UP_DURATION
            user_count = int(BASELINE_USERS + (SPIKE_USERS - BASELINE_USERS) * progress)
            spawn_rate = 50
        elif cycle_pos < BASELINE_DURATION + RAMP_UP_DURATION + SPIKE_HOLD_DURATION:
            # Spike hold phase
            user_count = SPIKE_USERS
            spawn_rate = 10
        else:
            # Ramp down phase
            progress = (cycle_pos - BASELINE_DURATION - RAMP_UP_DURATION - SPIKE_HOLD_DURATION) / RAMP_DOWN_DURATION
            user_count = int(SPIKE_USERS - (SPIKE_USERS - BASELINE_USERS) * progress)
            spawn_rate = 50

        return user_count, spawn_rate


class SpikeShopUser(HttpUser):
    """Shopping user for spike load tests."""
    wait_time = between(0.3, 1.5)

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
            "product_id": random.choice(PRODUCT_IDS),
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
            "email": "user@example.com",
            "street_address": "123 Main St",
            "zip_code": "10001",
            "city": "New York",
            "state": "NY",
            "country": "US",
            "credit_card_number": "4111111111111111",
            "credit_card_expiration_month": "12",
            "credit_card_expiration_year": "2028",
            "credit_card_cvv": "123",
        })
