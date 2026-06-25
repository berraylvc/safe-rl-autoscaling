# ============================================================
# Safe RL Autoscaling - Baslat
# Calistirmak icin: powershell -ExecutionPolicy Bypass -File start.ps1
# ============================================================

$PROJECT = "C:\Users\Berra\OneDrive\Masaüstü\safe-rl-autoscaling"
Set-Location $PROJECT

Write-Host ""
Write-Host "============================================" -ForegroundColor Cyan
Write-Host "  Safe RL Autoscaling - Baslatiliyor..." -ForegroundColor Cyan
Write-Host "============================================" -ForegroundColor Cyan
Write-Host ""

# 1. Minikube durumu kontrol
Write-Host "[1/5] Minikube kontrol ediliyor..." -ForegroundColor Yellow
$status = minikube status --format='{{.Host}}' 2>$null
if ($status -ne "Running") {
    Write-Host "  Minikube baslatiliyor..." -ForegroundColor Gray
    minikube start --driver=docker --memory=4096 --cpus=2
} else {
    Write-Host "  Minikube zaten calisiyor." -ForegroundColor Green
}

# 2. Grafana dashboard ConfigMap guncelle (duzeltilmis P99 + P50 panelleri ile)
Write-Host ""
Write-Host "[2/5] Grafana dashboard ConfigMap yukleniyor (P99 fix)..." -ForegroundColor Yellow

# Yeni JSON dosyasini ConfigMap olarak uygula (nginx ingress + istio fallback P99)
$dashJson = Get-Content -Path "k8s\monitoring\grafana-dashboard-autoscaling.json" -Raw
$indented = ($dashJson -split "`n" | ForEach-Object { "    $_" }) -join "`n"
$configmap = @"
apiVersion: v1
kind: ConfigMap
metadata:
  name: grafana-dashboard-autoscaling
  labels:
    grafana_dashboard: "1"
data:
  autoscaling.json: |
$indented
"@
$configmap | Set-Content -Path "k8s\monitoring\grafana-dashboard-configmap.yaml" -Encoding UTF8
kubectl apply -f k8s/monitoring/grafana-dashboard-configmap.yaml | Out-Null
Write-Host "  Dashboard ConfigMap guncellendi (P99/P50 panelleri aktif)." -ForegroundColor Green

# 3. Tum servisleri uygula
Write-Host ""
Write-Host "[3/5] Kubernetes kaynaklar yukleniyor..." -ForegroundColor Yellow
kubectl apply -f k8s/monitoring/prometheus.yaml | Out-Null
kubectl apply -f k8s/monitoring/grafana.yaml | Out-Null
kubectl apply -f k8s/deploy/online-boutique.yaml | Out-Null
Write-Host "  Kaynaklar uygulandi." -ForegroundColor Green

# 4. Pod'ların hazır olmasını bekle
Write-Host ""
Write-Host "[4/5] Pod'lar bekleniyor (30 saniye)..." -ForegroundColor Yellow
Start-Sleep -Seconds 30
kubectl rollout restart deployment/grafana | Out-Null
Start-Sleep -Seconds 15
Write-Host "  Pod'lar hazir." -ForegroundColor Green

# 5. URL'leri al ve tarayicide ac
Write-Host ""
Write-Host "[5/5] Servis URL'leri aliniyor..." -ForegroundColor Yellow
Write-Host ""

$frontendUrl = minikube service frontend --url 2>$null | Select-Object -First 1
$grafanaUrl = minikube service grafana --url 2>$null | Select-Object -First 1
$prometheusUrl = minikube service prometheus --url 2>$null | Select-Object -First 1

Write-Host "============================================" -ForegroundColor Green
Write-Host "  HAZIR!" -ForegroundColor Green
Write-Host "============================================" -ForegroundColor Green
Write-Host ""
Write-Host "  Online Boutique : $frontendUrl" -ForegroundColor White
Write-Host "  Grafana         : $grafanaUrl" -ForegroundColor White
Write-Host "    Kullanici: admin | Sifre: admin" -ForegroundColor Gray
Write-Host "  Prometheus      : $prometheusUrl" -ForegroundColor White
Write-Host ""
Write-Host "  Tarayici aciliyor..." -ForegroundColor Yellow
Start-Process $grafanaUrl
Start-Sleep -Seconds 2
Start-Process $frontendUrl
Write-Host ""
Write-Host "  UYARI: Bu terminal acik kalmali!" -ForegroundColor Red
Write-Host "  Kapatirsaniz URL'ler erisemez olur." -ForegroundColor Red
Write-Host ""

# Tunnel'i ayakta tut
Write-Host "Cikimak icin Ctrl+C basin..." -ForegroundColor Gray
while ($true) { Start-Sleep -Seconds 60 }
