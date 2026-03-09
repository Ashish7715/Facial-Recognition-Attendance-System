Facial Recognition Smart Attendance System

A production-style biometric attendance system built using modern computer vision and backend engineering practices. The system automatically identifies individuals from facial images and records attendance while enforcing liveness checks, image quality validation, and duplicate prevention policies.

The project was designed not only as a face recognition prototype, but as a complete backend biometric pipeline including model orchestration, vector storage, telemetry, and operational health monitoring.

System Overview

The system processes an image through the following pipeline:

Image
   ↓
Face Detection
   ↓
Face Alignment
   ↓
Face Embedding
   ↓
Identity Recognition
   ↓
Liveness Verification
   ↓
Image Quality Validation
   ↓
Attendance Decision
   ↓
Event Logging & Telemetry

This modular architecture separates machine learning inference from application logic, making the system easier to maintain, scale, and extend.

Key Features
Face Detection

RetinaFace detector from the InsightFace framework

Landmark detection for accurate alignment

Robust against pose and lighting variations

Face Recognition

ArcFace embedding model (w600k_r50.onnx)

512-dimensional identity embeddings

Cosine similarity based matching

Vector Storage

PostgreSQL database

pgvector extension for embedding storage

JSON fallback support for portability

FAISS Index Acceleration

Optional FAISS candidate retrieval

Reduces search cost when profile counts grow

Shortlist-based matching preserves decision logic

Liveness Detection

Passive anti-spoofing safeguards including:

blur analysis

brightness validation

contrast and exposure checks

edge density heuristics

screen spoof detection patterns

Only passed liveness status allows attendance marking.

Image Quality Validation

Prevents unreliable recognition by checking:

blur score

brightness score

Low-quality images are rejected before recognition decisions.

Attendance Management

Attendance events include:

identity verification

duplicate attendance prevention

configurable cooldown windows

timestamped event logging

Telemetry and Observability

Each request records latency metrics for:

detection

alignment

embedding

matching

liveness verification

quality checks

attendance recording

total request latency

This enables performance debugging and monitoring.

Health and Readiness Monitoring

Operational endpoints:
GET /health
GET /ready

Readiness checks include:

database connectivity

model loading state

FAISS availability

runtime environment

Machine Learning Models
Face Detection

Model: RetinaFace

Framework: InsightFace

Purpose:

detect faces

generate facial landmarks

support alignment

Face Recognition

Model:

ArcFace (ResNet50 backbone)

Model file:

w600k_r50.onnx

Embedding size:

512 dimensions

Similarity metric:

Cosine similarity

Operational threshold:

0.65
Recognition Performance Evaluation

Recognition accuracy was evaluated using pairwise embedding comparisons.

Genuine comparisons (same identity)
min: 0.947
mean: 0.951
max: 0.955
Impostor comparisons (different identities)
min: -0.095
mean: -0.015
max: 0.056

The distributions showed clear separation with no overlap.

Evaluation metrics
Metric	Value
True Acceptance Rate	1.0
False Acceptance Rate	0.0
False Rejection Rate	0.0
Equal Error Rate	0.0
ROC AUC	1.0

These results confirm that the ArcFace embedding model produces highly discriminative representations on the evaluation dataset.

Note: the dataset used for calibration is limited in size and therefore represents system validation rather than a large-scale biometric benchmark.

Project Architecture
app/
 ├── api/
 │   ├── routes/
 │   │   ├── recognition.py
 │   │   ├── attendance.py
 │   │   └── health.py
 │
 ├── services/
 │   ├── vision/
 │   │   ├── detection/
 │   │   ├── alignment/
 │   │   ├── embedding/
 │   │   └── recognition/
 │
 │   ├── liveness/
 │   ├── quality/
 │   ├── attendance/
 │   └── telemetry/
 │
 ├── db/
 │   ├── models/
 │   └── repositories/
 │
 ├── schemas/
 └── core/

 This layered design separates:

ML runtime

business logic

database access

API transport


Installation

Clone the repository:
git clone https://github.com/YOUR_USERNAME/facial-recognition-smart-attendance-system.git
cd facial-recognition-smart-attendance-system

Create virtual environment:

python -m venv .venv

Activate environment:

Windows

.venv\Scripts\activate

Install dependencies:

pip install -r requirements.txt
Running the System

Start the backend server:

uvicorn app.main:app --reload

Server will run on:

http://localhost:8000

API documentation:

http://localhost:8000/docs
Testing Recognition

Example API endpoint:

POST /recognitions/recognize-and-attend

Pipeline performed:

Face detection

Alignment

Embedding extraction

Identity matching

Liveness verification

Image quality validation

Attendance recording

Evaluation Script

The project includes a full evaluation tool.

Run:

python scripts/evaluate_face_recognition.py enrollment_samples

This produces:

ROC curve
Score distribution plots
TAR / FAR / FRR metrics
EER calculation

Output location:

artifacts/evaluation/
Webcam Testing

To test with a live camera:

python scripts/test_webcam_capture_and_recognize.py

Controls:

SPACE → capture frame
ESC   → exit

Captured images are sent to the recognition API.

Technologies Used

Python
FastAPI
OpenCV
ONNX Runtime
InsightFace
ArcFace
PostgreSQL
pgvector
FAISS
SQLAlchemy

Challenges Encountered
Model Loading Latency

Initial requests were slow due to repeated model loading.

Solution:

shared detector caching

shared embedder caching

startup warm loading

CUDA Provider Issues

CUDA provider was requested but unavailable.

Solution:

runtime provider detection

automatic CPU fallback

FAISS Lifecycle Management

The FAISS index could become stale after enrollment updates.

Solution:

cache invalidation strategy

optional warm rebuild

Webcam Recognition Failures

Live webcam frames initially failed recognition.

Root cause:

insufficient enrollment image diversity.

Solution:

multi-sample enrollment recommendation

improved calibration testing.

Future Improvements

Possible system extensions include:

deep learning anti-spoofing model

GPU acceleration

distributed vector search

multi-camera attendance support

mobile device capture integration

real-time video attendance tracking

Author

Ashish Pattanaik

MSc Data Science
University of Bristol

Final Status

This project demonstrates a complete end-to-end facial recognition attendance system including:

deep learning face recognition

biometric security safeguards

scalable vector search

production-style API design

operational monitoring

quantitative evaluation metrics

It serves as both a machine learning systems engineering project and a portfolio-grade production prototype.
