# DUT_SIXTTENDANCE — Offline-First Edge AI Smart Classroom Attendance System with Passive Face Anti-Spoofing

> *Hệ Thống Điểm Danh Thông Minh Trên Thiết Bị Biên Hoạt Động Offline Với Chống Giả Mạo Khuôn Mặt Thụ Động*  
> **Smart Campus 2026 Final Round** • **Faculty of Electrical Engineering, Da Nang University of Science and Technology (DUT)**

---

## Team & Institution

**Team `DUT_SIXTTENDANCE`** — Faculty of Electrical Engineering, Da Nang University of Science and Technology (DUT), Da Nang, Vietnam:

| Role | Member |
| :--- | :--- |
| **Team Leader** | Nguyen Phi Song Toan |
| **Member** | Vo Hoang |
| **Member** | Nguyen Thien Quoc |
| **Member** | Nguyen Van Hoang Long |

---

## Live Deployment & Repositories

- **Live Lecturer Web Dashboard & Student eKYC Portal:** [https://face-attendance-server-j1bf.onrender.com/](https://face-attendance-server-j1bf.onrender.com/)
- **Edge AI Node Repository (This Repo):** [https://github.com/sogtoan23/EDGE-AI-ATTENDANCE-edge](https://github.com/sogtoan23/EDGE-AI-ATTENDANCE-edge)
- **Cloud Backend & Web Dashboard Repository:** `https://github.com/<your-org-or-username>/EDGE-AI-ATTENDANCE-backend` *(Placeholder — update with the separate Backend/Web GitHub repository URL)*

---

## Key Hardware & Engineering Benchmarks

| Category | Specification / Validated Benchmark |
| :--- | :--- |
| **Edge Compute Node** | **TEXHOO Q3 Mini-PC** (Intel Celeron N5095, 4 GB RAM, Debian 12, `systemd` watchdog) |
| **Optical & Audio I/O** | **USB UVC 1080p Camera** (`V4L2` bounded frame queue, `:8080` MJPEG) + **Wired AUX Speaker** (`ALSA` offline TTS) |
| **Hardware BOM Cost** | **`<$85–90 / classroom`** (`$0` recurring cloud GPU inference cost; `>50%` lower CAPEX) |
| **Sustained Throughput** | **`8.2 FPS`** CPU-only ONNX Runtime (`SCRFD-500M` → `MiniFASNet` → `INT8 MobileFaceNet`) |
| **Inference Latency** | **`145 ms P95 latency`** (`125 ms P50`) |
| **Anti-Spoofing (PAD)** | **`ISO/IEC 30107-3 APCER < 3%`** passive skin micro-texture & moiré detection (`MiniFASNet`) |
| **Hallway False-Trigger Gate** | **`3-of-5s Temporal Filter`** + ROI cropping (`100%` rejection of `<1s` hallway passersby) |
| **Offline-First Resilience** | **`Local PostgreSQL + Transactional Outbox`** (`SHA-256` idempotency keys, `60m+` offline survival, `0` duplicates) |
| **Privacy by Design** | **`Fernet AES-128-CBC + HMAC-SHA256`** encrypted `512-D` embeddings (zero raw enrollment photos stored) |

---

## Technical Architecture Diagrams

> All source diagrams (`.png`, `.svg`, and editable `.mmd` Mermaid sources) are maintained in [`docs/diagrams/`](docs/diagrams/README.md).

### 01. End-to-End Edge-First System Architecture
![01 System Architecture](docs/diagrams/01_System_Architecture_Edge_Cloud.png)
*Three-tier edge-first architecture connecting the fanless `<$85–90` classroom node (`TEXHOO Q3` + `V4L2` + `ALSA`), the stateless Render FastAPI cloud backend with idempotent ingestion, and the Student eKYC / Lecturer Dashboard & WEFE HVAC occupancy API.*

### 02. Three-Stage Edge AI Pipeline & Passive Anti-Spoofing (`ISO/IEC 30107-3`)
![02 AI Inference & PAD Pipeline](docs/diagrams/02_AI_Inference_And_PAD_Pipeline.png)
*Parallel zero-retraining eKYC biometric enrollment (`<10s`) and real-time `8.2 FPS` classroom doorway inference combining `SCRFD-500M`, `MiniFASNet` passive liveness (`<0.85` spoof rejection), `INT8 MobileFaceNet`, and `3-of-5s` temporal filtering.*

### 03. Offline-First Resilience & Transactional Outbox Pattern
![03 Offline-First Transactional Outbox](docs/diagrams/03_Offline_First_Transactional_Outbox.png)
*Three-phase swimlane sequence illustrating atomic local commits, uninterrupted `8.2 FPS` attendance capture during 100% campus WAN outages, and zero-duplication `ON CONFLICT (idempotency_key) DO NOTHING` replay upon reconnection.*

### 04. Relational Database Schema (ERD) — Edge & Cloud Synchronization
![04 Database ERD Schema](docs/diagrams/04_Database_ERD_Schema.png)
*Five-table relational schema across `students`, `sessions`, `edge_nodes`, `attendance_logs`, and `outbox_events` with `SHA-256` idempotency keys and `BYTEA` Fernet-encrypted `512-D` embeddings.*

### 05. Classroom Doorway Hardware Deployment & Interface Topology
![05 Hardware Deployment Topology](docs/diagrams/05_Hardware_Deployment_Topology.png)
*Doorway installation elevation (`2.1m` mount, `15°` downward FOV cone), `V4L2`/`ALSA`/`RJ45` interface wiring diagram around the `TEXHOO Q3` node, and itemized `<$88 / classroom` BOM summary.*

---

## Repository Structure

```text
EDGE-AI-ATTENDANCE-edge/
├── ai_pipeline.py          # 3-stage ONNX Runtime pipeline (SCRFD-500M, MiniFASNet, INT8 MobileFaceNet)
├── edge_agent.py           # V4L2 frame grabber, temporal tracker, WebSocket sync, & MJPEG stream (:8080)
├── voice_notifier.py       # Offline ALSA audio TTS confirmation feedback
├── config.py               # Thresholds, ROI margins, cooldowns, & server endpoints
├── control.sh              # Edge service lifecycle script
├── audit_status.sh         # Node health & service diagnostics
├── requirements.txt        # Python dependencies for Debian 12 edge deployment
├── models/                 # Pre-quantized ONNX models (det_500m, minifasnet, w600k_mbf)
└── docs/diagrams/          # Publication-grade architecture diagrams (.png, .svg, .mmd)
```
