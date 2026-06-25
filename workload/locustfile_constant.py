"""
Constant Load Pattern - Steady-state load test for Online Boutique.
Maintains a fixed number of users with uniform request rates.

Usage:
    locust -f locustfile_constant.py --host http://FRONTEND_IP -u 50 -r 10 --run-time 5m --headless
"""

import random
from locust import HttpUser, task, between, tag

PRODUCT_IDS = [
    "OLJCESPC7Z", "66VCHSJNUP", "1YMWWN1N4O",
    "L9ECAV7KIM", "2ZYFJ3GM2N", "0PUK6V6EV0",
]


class ConstantShopUser(HttpUser):
    """Simulates steady-state shopping traffic with fixed wait times."""
    wait_time = between(1, 2)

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
