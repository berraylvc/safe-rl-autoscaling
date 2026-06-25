# DeathStarBench Social Network - Kubernetes Deployment Guide

## Overview

DeathStarBench Social Network is a microservices benchmark from ASPLOS 2019.
It implements a Twitter-like social network with 12+ microservices.

**Reference:** Gan et al., "An Open-Source Benchmark Suite for Microservices
and Their Hardware-Software Implications for Microarchitecture," ASPLOS 2019.

## Prerequisites

- Kubernetes cluster (Minikube with 6+ CPU, 8GB+ RAM recommended)
- Istio service mesh installed
- kubectl configured

## Deployment Steps

### 1. Enable Istio Sidecar Injection

```bash
kubectl apply -f k8s/istio/istio-injection.yaml
```

### 2. Deploy Social Network

```bash
kubectl apply -f k8s/deathstarbench/social-network.yaml
```

### 3. Verify Deployment

```bash
kubectl get pods -l benchmark=deathstarbench
kubectl get svc nginx-thrift
```

### 4. Apply Istio Traffic Rules

```bash
kubectl apply -f k8s/istio/destination-rules.yaml
kubectl apply -f k8s/istio/virtual-services.yaml
```

### 5. Access the Application

```bash
# Get NodePort URL
minikube service nginx-thrift --url
```

### 6. Initialize Data

```bash
# Register users and create social graph
python scripts/init_social_network.py
```

## Architecture

```
nginx-thrift (frontend) → compose-post-service → post-storage-service
                        → user-timeline-service
                        → home-timeline-service
                        → social-graph-service
                        → user-service
                        → unique-id-service
                        
Backend: MongoDB, Memcached, Redis
```

## HPA Configuration

Apply HPA to the nginx-thrift frontend:

```bash
kubectl apply -f k8s/hpa/hpa-cpu-50.yaml
# (modify scaleTargetRef.name to nginx-thrift)
```

## Monitoring

Istio automatically provides request-level metrics via Envoy sidecars.
Use the Grafana dashboard to monitor P99 latency and scaling behavior.
