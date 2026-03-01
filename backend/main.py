import os
import cv2
import uuid
from typing import Optional, List
from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn
import numpy as np
from pydantic import BaseModel

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from algorithm.detector import PowerBankDetector
from backend.database import Database

app = FastAPI(title="PowerBank Compliance Detection System")

# CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize
db = Database(os.path.join(os.path.dirname(__file__), "powerbank.db"))
detector = PowerBankDetector()

# Mount static files
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "snapshots"), exist_ok=True)
os.makedirs(os.path.join(os.path.dirname(__file__), "..", "frontend"), exist_ok=True)

app.mount("/snapshots", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "snapshots")), name="snapshots")
app.mount("/frontend", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "..", "frontend")), name="frontend")

# Make sure rules are synced on startup
rules = db.get_rules()
detector.update_rules(rules["mah_limit"], rules["require_3c"])

active_websockets = []

class UpdateRuleRequest(BaseModel):
    mah_limit: int
    require_3c: bool

@app.websocket("/ws/live")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    active_websockets.append(websocket)
    try:
        while True:
            # Keep connection alive
            await websocket.receive_text()
    except:
        active_websockets.remove(websocket)

async def broadcast_result(result, img_base64=None):
    if not active_websockets:
        return
        
    payload = {"result": result}
    if img_base64:
        payload["image"] = img_base64

    for ws in active_websockets:
        try:
            await ws.send_json(payload)
        except:
            pass

@app.post("/api/detect")
async def detect(file: UploadFile = File(...)):
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if img is None:
        raise HTTPException(status_code=400, detail="Invalid image file format")

    # Run algorithm
    result, vis_image = detector.process_image(img)
    
    # Save snapshot if not compliant
    if not result["is_compliant"]:
        snapshot_filename = f"{uuid.uuid4().hex}.jpg"
        snapshot_path = os.path.join(os.path.dirname(__file__), "..", "snapshots", snapshot_filename)
        cv2.imwrite(snapshot_path, vis_image)
        result["snapshot_path"] = f"/snapshots/{snapshot_filename}"
    else:
        result["snapshot_path"] = None

    # Save to database
    db_id = db.insert_detection(result)
    result["id"] = db_id

    # Encode visualization for websocket
    _, buffer = cv2.imencode('.jpg', vis_image)
    import base64
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    
    # Broadcast
    await broadcast_result(result, f"data:image/jpeg;base64,{img_b64}")
    
    return result

@app.get("/api/detections")
def get_detections(page: int = 1, size: int = 20, compliant: Optional[bool] = None):
    offset = (page - 1) * size
    return db.get_detections(limit=size, offset=offset, compliant_only=compliant)

@app.get("/api/alarms")
def get_alarms(page: int = 1, size: int = 20):
    offset = (page - 1) * size
    return db.get_detections(limit=size, offset=offset, compliant_only=False)

@app.get("/api/rules")
def get_rules():
    return db.get_rules()

@app.put("/api/rules")
def update_rules(request: UpdateRuleRequest):
    success = db.update_rules(request.mah_limit, request.require_3c)
    if success:
        detector.update_rules(request.mah_limit, request.require_3c)
        return {"status": "success"}
    raise HTTPException(status_code=500, detail="Failed to update rules")

@app.get("/")
def index():
    # Redirect to frontend
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/frontend/index.html")

if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
