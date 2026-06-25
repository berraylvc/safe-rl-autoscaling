"""
Oscillating Load Pattern - Sinusoidal user count variation.
User count follows a sine wave pattern to simulate periodic workload.

Usage:
    locust -f locustfile_oscillating.py --host http://FRONTEND_IP --headless --run-time 10m
"""

import math
import time
import random
from locust import HttpUser, task, between, tag, LoadTestShape

PRODUCT_IDS = [
    "OLJCESPC7Z", "66VCHSJNUP", "1YMWWN1N4O",
    "L9ECAV7KIM", "2ZYFJ3GM2N", "0PUK6V6EV0",
]

# Oscillation parameters
MIN_USERS = 10
MAX_USERS = 100
PERIOD_SECONDS = 120  # Full sine wave period


class OscillatingShape(LoadTestShape):
    """
    Custom load shape that creates a sinusoidal user pattern.
    Users oscillate between MIN_USERS and MAX_USERS over PERIOD_SECONDS.
    """

    def tick(self):
        run_time = self.get_run_time()

        # Stop after 10 minutes
        if run_time > 600:
            return None

        # Sinusoidal pattern
        amplitude = (MAX_USERS - MIN_USERS) / 2
        midpoint = (MAX_USERS + MIN_USERS) / 2
        user_count = int(midpoint + amplitude * math.sin(2 * math.pi * run_time / PERIOD_SECONDS))

        # Spawn rate proportional to change needed
        spawn_rate = max(1, abs(user_count - self.get_current_user_count()) // 2 + 1)

        return user_count, spawn_rate

    def get_current_user_count(self):
        try:
            return len(self.runner.user_greenlets) if self.runner else 0
        except Exception:
            return 0


class OscillatingShopUser(HttpUser):
    """Shopping user for oscillating load tests."""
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
