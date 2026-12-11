# DUT_SIXTTENDANCE — Technical Architecture & System Diagrams

Publication-grade engineering diagram suite for **Team DUT_SIXTTENDANCE** (*Smart Campus 2026 Final Round — Da Nang University of Science and Technology, Faculty of Electrical Engineering*).

Each diagram is provided in three synchronized formats:
- **`.png`**: Crisp `2400×1350` (16:9) high-DPI raster rendered via Playwright headless Chromium (`device_scale_factor=2`).
- **`.svg`**: Scalable vector source (`viewBox="0 0 2400 1350"`).
- **`.mmd`**: Editable Mermaid source for documentation and Markdown rendering.

## Diagram Index

| # | Diagram | Description | Files |
| :--- | :--- | :--- | :--- |
| **01** | **End-to-End Edge-First System Architecture** | 3-column hardware/edge/cloud/client topology showing `TEXHOO Q3` (`<$85–90/node`), `FastAPI` + `Render DB`, `Self-Service eKYC`, and `WEFE Occupancy API`. | [PNG](./01_System_Architecture_Edge_Cloud.png) · [SVG](./01_System_Architecture_Edge_Cloud.svg) · [Mermaid](./01_System_Architecture_Edge_Cloud.mmd) |
| **02** | **Three-Stage Edge AI Pipeline & Passive Anti-Spoofing** | Parallel `Track A` (`<10s` zero-retraining Fernet AES eKYC enrollment) and `Track B` (`8.2 FPS`, `145 ms P95`, `MiniFASNet` `>=0.85` `ISO/IEC 30107-3` PAD + `3-of-5s` temporal filter). | [PNG](./02_AI_Inference_And_PAD_Pipeline.png) · [SVG](./02_AI_Inference_And_PAD_Pipeline.svg) · [Mermaid](./02_AI_Inference_And_PAD_Pipeline.mmd) |
| **03** | **Offline-First Resilience & Transactional Outbox Pattern** | 3-phase swimlane sequence across normal online sync, 100% network outage (`60m+` offline survival), and FIFO `ON CONFLICT (idempotency_key) DO NOTHING` replay. | [PNG](./03_Offline_First_Transactional_Outbox.png) · [SVG](./03_Offline_First_Transactional_Outbox.svg) · [Mermaid](./03_Offline_First_Transactional_Outbox.mmd) |
| **04** | **Relational Database Schema (ERD)** | 5-table PostgreSQL ERD (`students`, `edge_nodes`, `sessions`, `attendance_logs`, `outbox_events`) detailing PK/FK/UQ keys, `BYTEA` Fernet embeddings, and `SHA-256` idempotency keys. | [PNG](./04_Database_ERD_Schema.png) · [SVG](./04_Database_ERD_Schema.svg) · [Mermaid](./04_Database_ERD_Schema.mmd) |
| **05** | **Classroom Doorway Hardware Deployment & Interface Topology** | `2.1m` doorframe architectural elevation (`15°` downward FOV cone), `V4L2`/`ALSA`/`RJ45` wiring block diagram, and `<$88/classroom` BOM breakdown. | [PNG](./05_Hardware_Deployment_Topology.png) · [SVG](./05_Hardware_Deployment_Topology.svg) · [Mermaid](./05_Hardware_Deployment_Topology.mmd) |
