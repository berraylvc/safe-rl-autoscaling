/**
 * k6 Load Testing Scenarios for Online Boutique
 * Alternative to Locust with all 3 workload patterns.
 *
 * Usage:
 *   k6 run --env FRONTEND_URL=http://localhost:80 workload/k6_scenarios.js
 *   k6 run --env SCENARIO=spike workload/k6_scenarios.js
 */

import http from 'k6/http';
import { check, sleep, group } from 'k6';
import { Rate, Trend } from 'k6/metrics';

// Custom metrics
const p99Latency = new Trend('p99_latency', true);
const slaViolations = new Rate('sla_violations');
const SLA_THRESHOLD_MS = 500;

const FRONTEND_URL = __ENV.FRONTEND_URL || 'http://localhost:80';
const SELECTED_SCENARIO = __ENV.SCENARIO || 'all';

const PRODUCT_IDS = [
    'OLJCESPC7Z', '66VCHSJNUP', '1YMWWN1N4O',
    'L9ECAV7KIM', '2ZYFJ3GM2N', '0PUK6V6EV0',
];

// Scenario configurations
export const options = {
    scenarios: {
        constant_load: {
            executor: 'constant-vus',
            vus: 50,
            duration: '5m',
            tags: { scenario: 'constant' },
            ...(SELECTED_SCENARIO !== 'all' && SELECTED_SCENARIO !== 'constant' ? { startTime: '99h' } : {}),
        },
        oscillating_load: {
            executor: 'ramping-vus',
            startVUs: 10,
            stages: [
                { duration: '30s', target: 100 },
                { duration: '30s', target: 10 },
                { duration: '30s', target: 100 },
                { duration: '30s', target: 10 },
                { duration: '30s', target: 100 },
                { duration: '30s', target: 10 },
                { duration: '30s', target: 100 },
                { duration: '30s', target: 10 },
            ],
            tags: { scenario: 'oscillating' },
            startTime: SELECTED_SCENARIO === 'all' ? '5m30s' : '0s',
            ...(SELECTED_SCENARIO !== 'all' && SELECTED_SCENARIO !== 'oscillating' ? { startTime: '99h' } : {}),
        },
        spike_load: {
            executor: 'ramping-vus',
            startVUs: 20,
            stages: [
                { duration: '2m', target: 20 },
                { duration: '10s', target: 200 },
                { duration: '30s', target: 200 },
                { duration: '10s', target: 20 },
                { duration: '2m', target: 20 },
                { duration: '10s', target: 200 },
                { duration: '30s', target: 200 },
                { duration: '10s', target: 20 },
            ],
            tags: { scenario: 'spike' },
            startTime: SELECTED_SCENARIO === 'all' ? '10m' : '0s',
            ...(SELECTED_SCENARIO !== 'all' && SELECTED_SCENARIO !== 'spike' ? { startTime: '99h' } : {}),
        },
    },
    thresholds: {
        http_req_duration: ['p(99)<500'],
        sla_violations: ['rate<0.05'],
    },
};

function trackLatency(response) {
    const duration = response.timings.duration;
    p99Latency.add(duration);
    slaViolations.add(duration > SLA_THRESHOLD_MS);
}

function browseHome() {
    const res = http.get(`${FRONTEND_URL}/`);
    check(res, { 'home status 200': (r) => r.status === 200 });
    trackLatency(res);
}

function browseProduct() {
    const pid = PRODUCT_IDS[Math.floor(Math.random() * PRODUCT_IDS.length)];
    const res = http.get(`${FRONTEND_URL}/product/${pid}`);
    check(res, { 'product status 200': (r) => r.status === 200 });
    trackLatency(res);
}

function addToCart() {
    const res = http.post(`${FRONTEND_URL}/cart`, {
        product_id: 'OLJCESPC7Z',
        quantity: '1',
    });
    check(res, { 'cart add success': (r) => r.status < 400 });
    trackLatency(res);
}

function viewCart() {
    const res = http.get(`${FRONTEND_URL}/cart`);
    check(res, { 'cart view status 200': (r) => r.status === 200 });
    trackLatency(res);
}

export default function () {
    group('Shopping Flow', () => {
        browseHome();
        sleep(0.5);
        browseProduct();
        sleep(0.5);
        browseProduct();
        sleep(0.3);
        addToCart();
        sleep(0.5);
        viewCart();
        sleep(1);
    });
}
