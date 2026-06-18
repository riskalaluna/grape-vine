from fastapi import FastAPI, File, UploadFile, Query, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image, ImageOps
import io
import os
import uuid
import cv2
import numpy as np
import mysql.connector
import mysql.connector.pooling
import base64
import logging
import time


# ============================================================
# KONFIGURASI LOGGING
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("GrapeGuard")


# ============================================================
# INISIALISASI FASTAPI
# ============================================================

app = FastAPI(title="Grape Disease Detection API")


# ============================================================
# CORS MIDDLEWARE
# ============================================================

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# KONFIGURASI DATABASE MYSQL
# ============================================================

# DB_CONFIG = {
#     "host": "localhost",
#     "user": "root",
#     "password": "",
#     "database": "grape_disease_db"
# }

DB_CONFIG = {
    "host": "grape-vine-db-grape-vine-176.d.aivencloud.com",
    "port": 19474,
    "user": "avnadmin",
    "password": "AVNS_464AM7qItuaVlPxJSxJ",
    "database": "defaultdb",  # Menggunakan defaultdb bawaan Aiven terlebih dahulu
    "ssl_ca": "ca.pem",       # Pastikan file ca.pem diletakkan di folder yang sama
    "ssl_verify_cert": True
}

db_pool = None


# def init_db():
#     try:
#         conn = mysql.connector.connect(
#             host=DB_CONFIG["host"],
#             user=DB_CONFIG["user"],
#             password=DB_CONFIG["password"]
#         )
#         cursor = conn.cursor()
#         cursor.execute(f"CREATE DATABASE IF NOT EXISTS {DB_CONFIG['database']}")
#         cursor.close()
#         conn.close()

#         conn = mysql.connector.connect(**DB_CONFIG)
#         cursor = conn.cursor()
#         cursor.execute("""
#             CREATE TABLE IF NOT EXISTS deteksi_penyakit (
#                 id INT AUTO_INCREMENT PRIMARY KEY,
#                 penyakit VARCHAR(255),
#                 hasil_deteksi FLOAT,
#                 sesi VARCHAR(255),
#                 created_at DATETIME DEFAULT CURRENT_TIMESTAMP
#             )
#         """)
#         cursor.close()
#         conn.close()

#         logger.info("Database initialized successfully.")

#     except Exception as e:
#         logger.error(f"Error initializing database: {e}")


# def init_db_pool():
#     global db_pool
#     try:
#         db_pool = mysql.connector.pooling.MySQLConnectionPool(
#             pool_name="grape_pool",
#             pool_size=5,
#             **DB_CONFIG
#         )
#         logger.info("Database connection pool created.")

#     except Exception as e:
#         logger.error(f"Error creating connection pool: {e}")
#         db_pool = None
def init_db():
    try:
        # Langsung konek menggunakan DB_CONFIG yang menyertakan database bawaan 'defaultdb' dan SSL
        conn = mysql.connector.connect(**DB_CONFIG)
        cursor = conn.cursor()
        
        # Buat tabel jika belum ada di database defaultdb
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS deteksi_penyakit (
                id INT AUTO_INCREMENT PRIMARY KEY,
                penyakit VARCHAR(255),
                hasil_deteksi FLOAT,
                sesi VARCHAR(255),
                created_at DATETIME DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.close()
        conn.close()

        logger.info("Database initialized and connected to Aiven successfully.")

    except Exception as e:
        logger.error(f"Error initializing database on Aiven: {e}")


def init_db_pool():
    global db_pool
    try:
        # Membuat connection pool dengan konfigurasi SSL dari DB_CONFIG
        db_pool = mysql.connector.pooling.MySQLConnectionPool(
            pool_name="grape_pool",
            pool_size=5,
            **DB_CONFIG
        )
        logger.info("Database connection pool created for Aiven.")

    except Exception as e:
        logger.error(f"Error creating connection pool for Aiven: {e}")
        db_pool = None

def save_to_db(penyakit, confidence, sesi):
    if not db_pool:
        return

    try:
        conn = db_pool.get_connection()
        cursor = conn.cursor()

        sql = """
            INSERT INTO deteksi_penyakit (penyakit, hasil_deteksi, sesi)
            VALUES (%s, %s, %s)
        """

        val = (penyakit, confidence, sesi)
        cursor.execute(sql, val)
        conn.commit()

        cursor.close()
        conn.close()

    except Exception as e:
        logger.error(f"Error saving to database: {e}")


# Jalankan inisialisasi database
init_db()
init_db_pool()


# ============================================================
# KONFIGURASI MODEL DAN DETEKSI
# ============================================================

# Path model YOLOv8m
# Kalau folder kamu memakai "weights/best.pt", path ini sudah benar.
MODEL_PATH = "train_colab_medium/weights/best.pt"

# Fallback kalau best.pt ada langsung di folder train_colab_medium
if not os.path.exists(MODEL_PATH):
    fallback_path = "train_colab_medium/best.pt"
    if os.path.exists(fallback_path):
        MODEL_PATH = fallback_path

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"File model tidak ditemukan: {MODEL_PATH}")

logger.info(f"Loading model from: {MODEL_PATH}")

model = YOLO(MODEL_PATH)
model.fuse()

logger.info("Model loaded and fused successfully.")


# ============================================================
# PARAMETER DETEKSI
# ============================================================

BASE_CONFIDENCE = 0.30
PREDICT_IMAGE_SIZE = 640
MAX_DETECTIONS = 10
MIN_BOX_AREA_RATIO = 0.002

CLASS_CONFIDENCE_THRESHOLDS = {
    "black_rot": 0.45,
    "esca_black_measles": 0.45,
    "leaf_blight_isariopsis_leaf_spot": 0.45,
    "healthy": 0.50,
    # "healty": 0.50,
}

CLASS_MIN_AREA_RATIOS = {
    "black_rot": 0.001,
    "esca_black_measles": 0.001,
    "leaf_blight_isariopsis_leaf_spot": 0.001,
    "healthy": 0.01,
    # "healty": 0.01,
}


# ============================================================
# FUNGSI UTILITAS
# ============================================================

def compute_iou(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0

    return inter_area / union_area


def decode_image_bytes(image_bytes):
    try:
        pil_image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        pil_image = ImageOps.exif_transpose(pil_image)

        rgb_image = np.array(pil_image)
        bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)

        return bgr_image

    except Exception as e:
        logger.error(f"Error decoding image bytes: {e}")
        return None


def filter_detections(raw_detections, image_shape):
    filtered = []

    for det in raw_detections:
        nx1, ny1, nx2, ny2 = det["bbox"]

        area_ratio = max(0.0, nx2 - nx1) * max(0.0, ny2 - ny1)

        class_name = det["class_name"].lower()

        min_conf = CLASS_CONFIDENCE_THRESHOLDS.get(
            class_name,
            BASE_CONFIDENCE
        )

        if det["confidence"] < min_conf:
            continue

        min_area_ratio = CLASS_MIN_AREA_RATIOS.get(
            class_name,
            MIN_BOX_AREA_RATIO
        )

        if area_ratio < min_area_ratio:
            continue

        filtered.append({
            **det,
            "area_ratio": area_ratio
        })

    filtered.sort(key=lambda item: item["confidence"], reverse=True)

    final_detections = []

    for det in filtered:
        is_duplicate = False

        for kept in final_detections:
            iou = compute_iou(det["bbox"], kept["bbox"])

            if iou >= 0.60 and det["class_name"] == kept["class_name"]:
                is_duplicate = True
                break

        if not is_duplicate:
            final_detections.append({
                "class_id": det["class_id"],
                "class_name": det["class_name"],
                "confidence": det["confidence"],
                "bbox": det["bbox"],
            })

    return final_detections[:MAX_DETECTIONS]


def _run_model_inference(img, conf_threshold):
    height, width = img.shape[:2]

    results = model.predict(
        source=img,
        conf=conf_threshold,
        imgsz=PREDICT_IMAGE_SIZE,
        iou=0.50,
        augment=False,
        max_det=MAX_DETECTIONS,
        verbose=False,
    )

    raw_detections = []

    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            class_name = model.names[cls_id]

            x1, y1, x2, y2 = box.xyxy[0].tolist()

            normalized_bbox = [
                round(x1 / width, 4),
                round(y1 / height, 4),
                round(x2 / width, 4),
                round(y2 / height, 4)
            ]

            raw_detections.append({
                "class_id": cls_id,
                "class_name": class_name,
                "confidence": round(conf, 2),
                "bbox": normalized_bbox
            })

    return raw_detections


def process_image_detection(img, sesi):
    """
    Menjalankan inferensi YOLOv8m dan menghitung waktu proses deteksi.
    Waktu yang dihitung adalah proses model inference + filtering detection.
    """
    height, width = img.shape[:2]

    logger.info(f"Processing image: {width}x{height} | session: {sesi}")

    start_time = time.perf_counter()

    raw_detections = _run_model_inference(img, BASE_CONFIDENCE)
    detections = filter_detections(raw_detections, img.shape)

    if not detections:
        logger.info("No detections on primary pass, trying relaxed fallback pass.")

        fallback_raw_detections = _run_model_inference(img, 0.20)
        detections = filter_detections(fallback_raw_detections, img.shape)

    end_time = time.perf_counter()

    processing_time_s = end_time - start_time
    processing_time_ms = processing_time_s * 1000

    fps = 1000 / processing_time_ms if processing_time_ms > 0 else 0

    logger.info(
        f"Detection finished | session={sesi} | "
        f"time={processing_time_ms:.2f} ms | "
        f"fps={fps:.2f} | "
        f"count={len(detections)}"
    )

    return detections, processing_time_ms, processing_time_s, fps


# ============================================================
# WEBSOCKET UNTUK DETEKSI REALTIME
# ============================================================

@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    sesi = str(uuid.uuid4())

    logger.info(f"New WebSocket session: {sesi}")

    try:
        while True:
            data = await websocket.receive_text()

            try:
                img_bytes = base64.b64decode(data.split(",")[-1])
                img = decode_image_bytes(img_bytes)

                if img is not None:
                    detections, processing_time_ms, processing_time_s, fps = process_image_detection(
                        img,
                        sesi
                    )

                    for det in detections:
                        save_to_db(det["class_name"], det["confidence"], sesi)

                    await websocket.send_json({
                        "sesi": sesi,
                        "detection_count": len(detections),
                        "processing_time_ms": round(processing_time_ms, 2),
                        "processing_time_s": round(processing_time_s, 4),
                        "fps": round(fps, 2),
                        "results": detections
                    })

                else:
                    await websocket.send_json({
                        "sesi": sesi,
                        "error": "Invalid image frame",
                        "results": []
                    })

            except Exception as e:
                logger.error(f"Error processing WS frame: {e}")

                await websocket.send_json({
                    "sesi": sesi,
                    "error": str(e),
                    "results": []
                })

    except WebSocketDisconnect:
        logger.info(f"Client disconnected: {sesi}")

    except Exception as e:
        logger.error(f"WebSocket General Error: {e}")


# ============================================================
# CLEAR HISTORY DATABASE
# ============================================================

@app.delete("/clear_history")
async def clear_database_history():
    if not db_pool:
        raise HTTPException(status_code=500, detail="Database not connected")

    try:
        conn = db_pool.get_connection()
        cursor = conn.cursor()

        cursor.execute("DELETE FROM deteksi_penyakit")
        conn.commit()

        cursor.close()
        conn.close()

        return {
            "message": "Database history cleared successfully"
        }

    except Exception as e:
        logger.error(f"Error clearing database: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# ROOT
# ============================================================

@app.get("/")
def read_root():
    if os.path.exists("index.html"):
        return FileResponse("index.html")

    return {
        "message": "Grape Disease Detection API is running",
        "model": "YOLOv8m",
        "max_detections": MAX_DETECTIONS
    }


# ============================================================
# ENDPOINT PREDICT UNTUK UPLOAD GAMBAR DAN AMBIL FOTO LANGSUNG
# ============================================================

@app.post("/predict")
async def predict_disease(
    file: UploadFile = File(...),
    sesi: str = Query(None, description="ID Sesi Deteksi")
):
    if not sesi:
        sesi = str(uuid.uuid4())

    try:
        contents = await file.read()
        img = decode_image_bytes(contents)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image file")

        detections, processing_time_ms, processing_time_s, fps = process_image_detection(
            img,
            sesi
        )

        for det in detections:
            save_to_db(det["class_name"], det["confidence"], sesi)

        return {
            "sesi": sesi,
            "detection_count": len(detections),
            "processing_time_ms": round(processing_time_ms, 2),
            "processing_time_s": round(processing_time_s, 4),
            "fps": round(fps, 2),
            "results": detections
        }

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Predict error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ============================================================
# RUN SERVER
# ============================================================

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="localhost",
        port=8000
    )