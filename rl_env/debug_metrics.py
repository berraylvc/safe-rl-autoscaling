from prometheus_api_client import PrometheusConnect

prom = PrometheusConnect(url="http://localhost:9090", disable_ssl=True)

print("=== CPU metrics for frontend pod (no container filter) ===")
q = 'rate(container_cpu_usage_seconds_total{pod=~"frontend-.*"}[1m])'
r = prom.custom_query(q)
for item in r[:5]:
    print(f"  labels={item['metric']} | value={item['value'][1]}")

print("\n=== All metrics containing 'frontend' ===")
q2 = 'container_cpu_usage_seconds_total{pod=~"frontend-.*"}'
r2 = prom.custom_query(q2)
for item in r2[:3]:
    print(f"  labels={item['metric']} | value={item['value'][1]}")
