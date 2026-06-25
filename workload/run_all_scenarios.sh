#!/bin/bash
# Run all load testing scenarios and collect results
set -e

RESULTS_DIR="workload/results"
mkdir -p "$RESULTS_DIR"

FRONTEND_URL="${FRONTEND_URL:-http://$(minikube ip 2>/dev/null || echo 'localhost'):80}"
echo "Frontend URL: $FRONTEND_URL"

echo "============================================"
echo "  Running All Load Testing Scenarios"
echo "============================================"

# Check prerequisites
command -v locust >/dev/null 2>&1 || { echo "Error: locust not installed"; exit 1; }

# Locust scenarios
for SCENARIO in constant oscillating spike; do
    echo ""
    echo "── Locust: ${SCENARIO} load ──"
    locust -f "workload/locustfile_${SCENARIO}.py" \
        --host "$FRONTEND_URL" \
        --headless \
        --run-time 5m \
        --csv "$RESULTS_DIR/locust_${SCENARIO}" \
        2>&1 | tail -3
    echo "  Results: $RESULTS_DIR/locust_${SCENARIO}_stats.csv"
done

# k6 scenarios (if installed)
if command -v k6 >/dev/null 2>&1; then
    for SCENARIO in constant oscillating spike; do
        echo ""
        echo "── k6: ${SCENARIO} load ──"
        k6 run --env FRONTEND_URL="$FRONTEND_URL" --env SCENARIO="$SCENARIO" \
            --out csv="$RESULTS_DIR/k6_${SCENARIO}.csv" \
            workload/k6_scenarios.js 2>&1 | tail -5
    done
else
    echo ""
    echo "k6 not installed, skipping k6 scenarios"
fi

echo ""
echo "============================================"
echo "  All scenarios complete!"
echo "  Results in: $RESULTS_DIR/"
echo "============================================"
