# ECG Arrhythmia Classification using Decision Tree

โปรเจกต์นี้เป็นการพัฒนาระบบจำแนกประเภทความผิดปกติของคลื่นไฟฟ้าหัวใจ (Electrocardiogram - ECG) ออกเป็น 5 คลาส (Classes 0–4) โดยใช้อัลกอริทึม **Decision Tree** พร้อมทั้งมีการวิเคราะห์ลักษณะของสัญญาณ (Waveform Analysis), การคัดเลือกคุณลักษณะสำคัญ (Feature Importance) และการปรับแต่งพารามิเตอร์ (Fine-Tuning) เพื่อรับมือกับข้อมูลที่มีความไม่สมดุล (Class Imbalance)

## ภาพรวมของข้อมูล (Dataset & EDA)

ชุดข้อมูลคลื่นไฟฟ้าหัวใจประกอบด้วยสัญญาณอนุกรมเวลา (Time-Series) ความยาว **187 Time Steps** (Features `f_0` ถึง `f_186`) ที่ผ่านการปรับสเกลค่าแอมพลิจูด (Amplitude) ให้อยู่ในช่วง `0.0 - 1.0` แล้ว แบ่งออกเป็น 5 คลาส ดังนี้:

| Class | ความหมายเบื้องต้น (มาตรฐาน AAMI) | จำนวนตัวอย่างทั้งหมด (โดยประมาณ) | สัดส่วน |
| :--- | :--- | :--- | :--- |
| **0** | Normal Beat (จังหวะการเต้นปกติ) | ~58,000 | ~82.8% |
| **1** | Supraventricular Ectopic Beat (หัวใจเต้นผิดจังหวะจากห้องบน) | ~1,800 | ~2.6% |
| **2** | Ventricular Ectopic Beat (หัวใจเต้นผิดจังหวะจากห้องล่าง) | ~4,600 | ~6.6% |
| **3** | Fusion Beat (จังหวะผสม) | ~500 | ~0.7% |
| **4** | Unknown Beat (ไม่สามารถระบุได้ / อื่นๆ) | ~5,100 | ~7.3% |

* **ความท้าทายของข้อมูล:** ข้อมูลใน **Class 0** มีสัดส่วนสูงถึง ~83% ในขณะที่ **Class 3** และ **Class 1** มีจำนวนน้อยมาก ทำให้ต้องมีการเตรียมข้อมูลและการจูนโมเดลเพื่อลดความลำเอียง (Bias) ในการทำนาย

![ECG Class Distribution](result_plot/class_distribution.png)
![Sample ECG Waveforms by Class](result_plot/sample_waveforms.png)

## โครงสร้างโปรเจกต์ (Repository Structure)

```text
├── model/              # โฟลเดอร์สำหรับบันทึกโมเดลที่ผ่านการเทรนแล้ว
├── result_csv/         # ผลลัพธ์การทำนายและตารางประเมินผลในรูปแบบไฟล์ CSV
├── result_plot/        # กราฟวิเคราะห์ข้อมูลและผลลัพธ์จากโมเดล (EDA, Feature Importance, Confusion Matrix)
├── load_data.py        # สคริปต์สำหรับโหลดและตรวจสอบชุดข้อมูลเบื้องต้น
├── preprocess.py       # สคริปต์สำหรับเตรียมข้อมูลและจัดการความไม่สมดุลของคลาส
├── plot_data.py        # สคริปต์สำหรับสร้างกราฟแสดงการกระจายตัวและรูปคลื่น ECG
├── dt_test.py          # สคริปต์สำหรับเทรนและทดสอบโมเดล Decision Tree พื้นฐาน
├── fine_tune.py        # สคริปต์สำหรับปรับจูน Hyperparameters ของ Decision Tree
├── run_proj.py         # สคริปต์หลักสำหรับรันกระบวนการทำงานทั้งหมดแบบ End-to-End
├── requirements.txt    # รายชื่อ Python Libraries ที่จำเป็นสำหรับโปรเจกต์
└── README.md           # เอกสารอธิบายภาพรวมและวิธีการใช้งานโปรเจกต์
```

## ผลลัพธ์จากการทดลอง (Model Evaluation)

### 1. ประสิทธิภาพของโมเดล (Decision Tree Confusion Matrix)
จากการทดสอบโมเดลบนชุดข้อมูลทดสอบ (Test Set จำนวน 21,892 ตัวอย่าง) โมเดลสามารถทำนายได้อย่างแม่นยำในหลายคลาส โดยมีรายละเอียดการทำนายที่ถูกต้อง (True Positives) ดังนี้:
* **Class 0:** ทำนายถูก 17,099 จาก 18,118 รายการ
* **Class 1:** ทำนายถูก 393 จาก 556 รายการ
* **Class 2:** ทำนายถูก 1,279 จาก 1,448 รายการ
* **Class 3:** ทำนายถูก 118 จาก 162 รายการ
* **Class 4:** ทำนายถูก 1,539 จาก 1,608 รายการ
* **ภาพรวม (Overall Accuracy):** ทำนายถูกต้องรวม **20,428 รายการ** คิดเป็นความแม่นยำประมาณ **93.31%**

![Decision Tree Confusion Matrix](result_plot/confusion_matrix.png)

### 2. คุณลักษณะที่มีความสำคัญสูงสุด (Top 15 Feature Importances)
จากการวิเคราะห์ Feature Importance ของ Decision Tree พบว่าจุดเวลา (Time Steps) ที่มีผลต่อการตัดสินใจจำแนกประเภทคลื่นหัวใจมากที่สุด 5 อันดับแรก ได้แก่:
1. **`f_3`** (Importance ~0.195) — ช่วงจุดเริ่มต้นของคลื่น (QRS Complex)
2. **`f_95`** (Importance ~0.144) — ช่วงกึ่งกลางถึงท้ายของรอบคลื่น (T-wave / ST-segment)
3. **`f_0`** (Importance ~0.063)
4. **`f_8`** (Importance ~0.050)
5. **`f_1`** (Importance ~0.046)

![Top 15 Feature Importances](result_plot/feature_importance.png)

## การติดตั้งและการใช้งาน (Installation & Usage)

1. **โคลนโปรเจกต์ (Clone Repository):**
   ```bash
   git clone https://github.com<repository-name>.git
   cd <repository-name>
   ```

2. **ติดตั้ง Library ที่จำเป็น:**
   ```bash
   pip install -r requirements.txt
   ```

3. **รันโปรเจกต์ทั้งหมด:**
   ```bash
   python run_proj.py
   ```
   *(หรือสามารถรันแยกทีละขั้นตอนได้ตามลำดับ เช่น `load_data.py` -> `preprocess.py` -> `dt_test.py` -> `fine_tune.py`)*

