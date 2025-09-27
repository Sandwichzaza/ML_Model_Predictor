import joblib
import json
import os

# โหลดโมเดล Random Forest
model_path = os.path.join("models", "rf_model.pkl")
model = joblib.load(model_path)

# ดึง class ที่โมเดลรู้จัก
classes = model.classes_
print("Classes found in model:", classes)

# ถ้าอยากเซฟเป็น labels.json อัตโนมัติ
label_map = {str(i): str(cls) for i, cls in enumerate(classes)}

with open("labels.json", "w", encoding="utf-8") as f:
    json.dump(label_map, f, ensure_ascii=False, indent=2)

print("✅ labels.json ถูกสร้างแล้ว!")
