#!/bin/bash
# =============================================================================
# HPA Threshold Experiment Runner
# Applies each HPA config, runs Locust load test, and collects Prometheus metrics
# =============================================================================

set -e

NAMESPACE="default"
DEPLOYMENT="frontend"
PROMETHEUS_URL="http://localhost:9090"
LOCUST_HOST="http://$(minikube ip):80"
RESULTS_DIR="k8s/hpa/results"
DURATION="5m"
USERS=50
SPAWN_RATE=10

mkdir -p "$RESULTS_DIR"

echo "============================================"
echo "  HPA Threshold Comparison Experiment"
echo "============================================"
echo "Duration per experiment: $DURATION"
echo "Users: $USERS | Spawn rate: $SPAWN_RATE"
echo ""

collect_metrics() {
    local threshold=$1
    local outfile="$RESULTS_DIR/hpa_${threshold}_metrics.csv"

    echo "timestamp,replicas,cpu_pct,p99_ms,rps" > "$outfile"

    for i in $(seq 1 30); do
        TIMESTAMP=$(date +%s)

        REPLICAS=$(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" -o jsonpath='{.status.readyReplicas}' 2>/dev/null || echo "0")

        CPU=$(curl -s "${PROMETHEUS_URL}/api/v1/query" \
            --data-urlencode "query=avg(rate(container_cpu_usage_seconds_total{namespace=\"${NAMESPACE}\",pod=~\"${DEPLOYMENT}-.*\"}[1m]))*100" \
            | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['data']['result'][0]['value'][1] if r['data']['result'] else '0')" 2>/dev/null || echo "0")

        P99=$(curl -s "${PROMETHEUS_URL}/api/v1/query" \
            --data-urlencode "query=histogram_quantile(0.99,sum(rate(istio_request_duration_milliseconds_bucket{destination_workload=\"${DEPLOYMENT}\"}[1m])) by (le))" \
            | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['data']['result'][0]['value'][1] if r['data']['result'] else '0')" 2>/dev/null || echo "0")

        RPS=$(curl -s "${PROMETHEUS_URL}/api/v1/query" \
            --data-urlencode "query=sum(rate(istio_requests_total{destination_workload=\"${DEPLOYMENT}\"}[1m]))" \
            | python3 -c "import sys,json; r=json.load(sys.stdin); print(r['data']['result'][0]['value'][1] if r['data']['result'] else '0')" 2>/dev/null || echo "0")

        echo "${TIMESTAMP},${REPLICAS},${CPU},${P99},${RPS}" >> "$outfile"
        sleep 10
    done
}

for THRESHOLD in 50 70 90; do
    echo ""
    echo "────────────────────────────────────────────"
    echo "  Running HPA experiment: CPU ${THRESHOLD}%"
    echo "────────────────────────────────────────────"

    # Remove any existing HPA
    kubectl delete hpa --all -n "$NAMESPACE" 2>/dev/null || true
    sleep 5

    # Reset replicas to 2
    kubectl scale deployment "$DEPLOYMENT" -n "$NAMESPACE" --replicas=2
    sleep 15

    # Apply HPA config
    echo "  Applying HPA with ${THRESHOLD}% CPU threshold..."
    kubectl apply -f "k8s/hpa/hpa-cpu-${THRESHOLD}.yaml"
    sleep 10

    # Start metrics collection in background
    echo "  Starting metrics collection..."
    collect_metrics "$THRESHOLD" &
    METRICS_PID=$!

    # Run Locust load test
    echo "  Starting Locust load test (${DURATION})..."
    locust -f workload/locustfile.py \
        --host "$LOCUST_HOST" \
        -u "$USERS" -r "$SPAWN_RATE" \
        --run-time "$DURATION" \
        --headless \
        --csv "$RESULTS_DIR/locust_hpa_${THRESHOLD}" \
        2>&1 | tail -5

    # Wait for metrics collection
    wait $METRICS_PID 2>/dev/null || true

    echo "  Results saved to $RESULTS_DIR/hpa_${THRESHOLD}_metrics.csv"
done

# Cleanup
kubectl delete hpa --all -n "$NAMESPACE" 2>/dev/null || true

echo ""
echo "============================================"
echo "  Experiment Complete!"
echo "  Results in: $RESULTS_DIR/"
echo "============================================"
echo ""
echo "Files generated:"
ls -la "$RESULTS_DIR/"
