# Architecture Diagrams

## Overview

This folder contains the enterprise architecture diagrams for the Smart Manufacturing AI Platform. The architecture integrates factory operations, cloud AI platforms, and business applications into a unified, secure, and scalable ecosystem.

## Diagrams

### Reference Architecture

The reference architecture illustrates the end-to-end data flow from the shop floor (sensors / MES / IoT) through edge and cloud ingestion, the AI/ML platform layer, and up to executive dashboards and business applications.

> Place `architecture.png` in this folder to display it in the main README.

## Layers

1. **Shop Floor & Edge** — sensors, PLCs, MES, IoT gateways
2. **Data Ingestion** — streaming and batch pipelines (Kafka / Event Hubs / IoT Hub)
3. **Data Platform** — lakehouse storage, feature store, governance
4. **AI / ML Platform** — model training, MLOps, serving, monitoring
5. **Applications & Dashboards** — executive control tower, copilot, APIs
6. **Security & Governance** — identity, encryption, lineage, compliance

## Design Principles

- End-to-end data pipeline from shop floor to executive dashboards
- Unified AI platform supporting multiple use cases
- Secure, scalable, and cloud-ready design
- API-driven integration across systems
- Alignment with business KPIs (cost, quality, efficiency)
