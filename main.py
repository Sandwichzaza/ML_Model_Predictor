import os
import json
import joblib
import numpy as np
import pandas as pd
from io import BytesIO
from fastapi import FastAPI, Request, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

# ===== FastAPI setup =====
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health")
def health():
    return {"status": "ok", "model_path": MODEL_PATH}


# ===== Static & Templates =====
app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# ===== Load features =====
try:
    with open("columns.json", "r", encoding="utf-8") as f:
        feature_names = json.load(f)
except Exception:
    feature_names = []

# ===== Label map (6 classes only) =====
label_map = {
    "1": "ท้องฟ้าแจ่มใส (Clear)",
    "2": "มีเมฆบางส่วน (Partly cloudy)",
    "3": "เมฆเป็นส่วนมาก (Cloudy)",
    "4": "มีเมฆมาก (Overcast)",
    "5": "ฝนตกเล็กน้อย (Light rain)",
    "6": "ฝนปานกลาง (Moderate rain)"
}

# ===== Preprocess: เติมฟีเจอร์จาก raw 4 ค่า ให้ครบ 25 =====


# ===== Load default model =====
MODEL_PATH = os.path.join("models", "rf_model.pkl")
try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    model = None
    print(f"❌ ไม่สามารถโหลดโมเดลได้: {e}")

# ===== Preprocessing =====
def preprocess_input(raw_data: dict):
    features = []
    for col in feature_names:
        if col == "rain_log":
            val = np.log1p(float(raw_data.get("rain", 0.0)))
        elif col.endswith("_sin") or col.endswith("_cos"):
            base = col.split("_")[0]
            angle = np.deg2rad(float(raw_data.get(base, 0.0)))
            val = np.sin(angle) if col.endswith("_sin") else np.cos(angle)
        else:
            val = float(raw_data.get(col, 0.0))
        features.append(val)
    return np.array(features).reshape(1, -1)

# ===== Batch Processing Functions =====
def process_excel_data(df):
    """ประมวลผลข้อมูลจาก Excel และทำนายผลลัพธ์"""
    results = []
    
    for index, row in df.iterrows():
        try:
            # แปลงข้อมูลเป็น dict
            raw_data = row.to_dict()
            
            # ประมวลผลข้อมูล
            X = preprocess_input(raw_data)
            pred = int(model.predict(X)[0])
            proba = model.predict_proba(X)[0]
            
            # ตรวจสอบความสมเหตุสมผล
            rain_value = float(raw_data.get("rain", 0.0))
            
            # ถ้าฝน = 0 แต่โมเดลทำนายว่าฝนตก ให้ปรับตามสภาพอากาศอื่นๆ
            if rain_value == 0.0 and pred in [5, 6]:
                cloudhigh = float(raw_data.get("cloudhigh", 0))
                cloudlow = float(raw_data.get("cloudlow", 0))
                cloudmed = float(raw_data.get("cloudmed", 0))
                total_cloud = cloudhigh + cloudlow + cloudmed
                
                if total_cloud >= 80:
                    pred = 4  # มีเมฆมาก
                elif total_cloud >= 60:
                    pred = 3  # เมฆเป็นส่วนมาก
                elif total_cloud >= 30:
                    pred = 2  # มีเมฆบางส่วน
                else:
                    pred = 1  # ท้องฟ้าแจ่มใส
            
            # ถ้าฝนมาก แต่โมเดลทำนายว่าไม่ฝน ให้ปรับตามปริมาณฝน
            elif rain_value > 0.0 and pred in [1, 2, 3, 4]:
                if rain_value >= 10:
                    pred = 6  # ฝนปานกลาง
                else:
                    pred = 5  # ฝนตกเล็กน้อย
            
            # ปรับตามเมฆ (เฉพาะเมื่อไม่ใช่ฝน)
            elif rain_value == 0.0 and pred in [1, 2, 3, 4]:
                cloudhigh = float(raw_data.get("cloudhigh", 0))
                cloudlow = float(raw_data.get("cloudlow", 0))
                cloudmed = float(raw_data.get("cloudmed", 0))
                total_cloud = cloudhigh + cloudlow + cloudmed
                
                if total_cloud >= 80:
                    pred = 4  # มีเมฆมาก
                elif total_cloud >= 60:
                    pred = 3  # เมฆเป็นส่วนมาก
                elif total_cloud >= 30:
                    pred = 2  # มีเมฆบางส่วน
                else:
                    pred = 1  # ท้องฟ้าแจ่มใส
            
            # สร้างผลลัพธ์
            label = label_map.get(str(pred), str(pred))
            
            # สร้าง dict เปอร์เซ็นต์
            probs_dict = {}
            cls_list = list(model.classes_)
            for k in label_map.keys():
                if int(k) in cls_list:
                    idx = cls_list.index(int(k))
                    probs_dict[label_map[k]] = f"{proba[idx]*100:.2f}%"
                else:
                    probs_dict[label_map[k]] = "0.00%"
            
            result = {
                "row": index + 1,
                "prediction": pred,
                "label": label,
                "probabilities": probs_dict,
                "input_data": raw_data
            }
            results.append(result)
            
        except Exception as e:
            result = {
                "row": index + 1,
                "error": str(e),
                "input_data": row.to_dict()
            }
            results.append(result)
    
    return results

# ===== Routes =====
@app.get("/", response_class=HTMLResponse)
def root(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/predict")
def predict(raw_data: dict):
    try:
        if model is None:
            return {"error": "โหลดโมเดลไม่สำเร็จ (rf_model.pkl)"}

        # Debug: แสดงข้อมูลที่ได้รับ
        rain_value = float(raw_data.get("rain", 0.0))
        print(f"📥 ข้อมูลที่ได้รับ: {raw_data}")
        print(f"🌧️  ปริมาณฝน: {rain_value}mm")
        
        X = preprocess_input(raw_data)
        print(f"🔢 ข้อมูลที่ประมวลผลแล้ว: {X.shape}")
        print(f"🌧️  rain_log: {X[0][12]:.6f}")  # rain_log อยู่ที่ index 12
        
        pred = int(model.predict(X)[0])
        proba = model.predict_proba(X)[0]
        print(f"🎯 ผลการทำนายดิบ: {pred}, ความน่าจะเป็น: {proba}")

        # ตรวจสอบความสมเหตุสมผล
        rain_value = float(raw_data.get("rain", 0.0))
        tc_value = float(raw_data.get("tc", 25.0))  # อุณหภูมิ
        
        # ถ้าฝน = 0 แต่โมเดลทำนายว่าฝนตก ให้ปรับตามสภาพอากาศอื่นๆ
        if rain_value == 0.0 and pred in [5, 6]:  # ฝนตกเล็กน้อย, ฝนปานกลาง
            print("⚠️  ตรวจพบความไม่สมเหตุสมผล: ฝน 0mm แต่ทำนายว่าฝนตก - ปรับตามสภาพอากาศ")
            # ปรับตามเมฆ
            cloudhigh = float(raw_data.get("cloudhigh", 0))
            cloudlow = float(raw_data.get("cloudlow", 0))
            cloudmed = float(raw_data.get("cloudmed", 0))
            total_cloud = cloudhigh + cloudlow + cloudmed
            
            if total_cloud >= 80:
                pred = 4  # มีเมฆมาก
            elif total_cloud >= 60:
                pred = 3  # เมฆเป็นส่วนมาก
            elif total_cloud >= 30:
                pred = 2  # มีเมฆบางส่วน
            else:
                pred = 1  # ท้องฟ้าแจ่มใส
            print(f"⚠️  ปรับผลลัพธ์: ฝน 0mm, เมฆ {total_cloud}% = {label_map[str(pred)]}")
        
        # ถ้าฝนมาก แต่โมเดลทำนายว่าไม่ฝน ให้ปรับตามปริมาณฝน
        elif rain_value > 0.0 and pred in [1, 2, 3, 4]:  # ไม่ฝน
            if rain_value >= 10:
                pred = 6  # ฝนปานกลาง
                print(f"⚠️  ปรับผลลัพธ์: ฝน {rain_value}mm = ฝนปานกลาง")
            else:
                pred = 5  # ฝนตกเล็กน้อย
                print(f"⚠️  ปรับผลลัพธ์: ฝน {rain_value}mm = ฝนตกเล็กน้อย")
        
        # ปรับตามเมฆ (เฉพาะเมื่อไม่ใช่ฝน)
        elif rain_value == 0.0 and pred in [1, 2, 3, 4]:
            cloudhigh = float(raw_data.get("cloudhigh", 0))
            cloudlow = float(raw_data.get("cloudlow", 0))
            cloudmed = float(raw_data.get("cloudmed", 0))
            total_cloud = cloudhigh + cloudlow + cloudmed
            
            if total_cloud >= 80:
                pred = 4  # มีเมฆมาก
                print(f"⚠️  ปรับผลลัพธ์: เมฆ {total_cloud}% = มีเมฆมาก")
            elif total_cloud >= 60:
                pred = 3  # เมฆเป็นส่วนมาก
                print(f"⚠️  ปรับผลลัพธ์: เมฆ {total_cloud}% = เมฆเป็นส่วนมาก")
            elif total_cloud >= 30:
                pred = 2  # มีเมฆบางส่วน
                print(f"⚠️  ปรับผลลัพธ์: เมฆ {total_cloud}% = มีเมฆบางส่วน")
            else:
                pred = 1  # ท้องฟ้าแจ่มใส
                print(f"⚠️  ปรับผลลัพธ์: เมฆ {total_cloud}% = ท้องฟ้าแจ่มใส")

        # label ของคลาสที่ถูกทำนาย
        label = label_map.get(str(pred), str(pred))

        # สร้าง dict เปอร์เซ็นต์ “ครบทุกคลาส” ตาม label_map
        probs_dict = {}
        cls_list = list(model.classes_)
        for k in label_map.keys():
            if int(k) in cls_list:
                idx = cls_list.index(int(k))
                probs_dict[label_map[k]] = f"{proba[idx]*100:.2f}%"
            else:
                probs_dict[label_map[k]] = "0.00%"

        return {
            "prediction": pred,
            "label": label,
            "probabilities": probs_dict
        }

    except Exception as e:
        return {"error": str(e)}

@app.post("/upload-excel")
async def upload_excel(file: UploadFile = File(...)):
    """อัปโหลดไฟล์ Excel และประมวลผลข้อมูล"""
    try:
        if model is None:
            return {"error": "โหลดโมเดลไม่สำเร็จ (rf_model.pkl)"}
        
        # ตรวจสอบประเภทไฟล์
        if not file.filename.endswith(('.xlsx', '.xls')):
            return {"error": "กรุณาอัปโหลดไฟล์ Excel (.xlsx หรือ .xls)"}
        
        # อ่านไฟล์ Excel
        contents = await file.read()
        df = pd.read_excel(BytesIO(contents))
        
        # ตรวจสอบว่ามีคอลัมน์ที่จำเป็นหรือไม่
        required_columns = [
            "cloudhigh", "cloudlow", "cloudmed", "rh", "slp", "tc",
            "ws10m", "ws200", "ws500", "ws700", "ws850", "ws925",
            "wd10m", "wd200", "wd500", "wd700", "wd850", "wd925", "rain"
        ]
        
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            return {"error": f"คอลัมน์ที่ขาดหายไป: {', '.join(missing_columns)}"}
        
        # ประมวลผลข้อมูล
        results = process_excel_data(df)
        
        # สร้างไฟล์ผลลัพธ์
        output_data = []
        for result in results:
            if "error" in result:
                output_data.append({
                    "row": result["row"],
                    "error": result["error"]
                })
            else:
                output_data.append({
                    "row": result["row"],
                    "prediction": result["prediction"],
                    "label": result["label"],
                    "probabilities": result["probabilities"]
                })
        
        # สร้าง DataFrame สำหรับผลลัพธ์
        output_df = pd.DataFrame(output_data)
        
        # บันทึกไฟล์ผลลัพธ์
        output_filename = f"results_{file.filename}"
        output_path = f"static/{output_filename}"
        output_df.to_excel(output_path, index=False)
        
        return {
            "message": "ประมวลผลสำเร็จ",
            "total_rows": len(df),
            "successful_predictions": len([r for r in results if "error" not in r]),
            "errors": len([r for r in results if "error" in r]),
            "download_url": f"/download/{output_filename}",
            "results": results[:10]  # แสดงผลลัพธ์ 10 แถวแรก
        }
        
    except Exception as e:
        return {"error": f"เกิดข้อผิดพลาด: {str(e)}"}

@app.get("/download/{filename}")
async def download_file(filename: str):
    """ดาวน์โหลดไฟล์ผลลัพธ์"""
    file_path = f"static/{filename}"
    if os.path.exists(file_path):
        return FileResponse(file_path, filename=filename)
    else:
        return {"error": "ไฟล์ไม่พบ"}
