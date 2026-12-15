# EEG Channel Clustering (`ml_clustering`)

โปรเจกต์จัดกลุ่มช่องสัญญาณคลื่นไฟฟ้าสมอง (EEG) แบบ Unsupervised Learning ด้วย **K-Means Clustering** จากไฟล์ `features_raw.csv` ขนาด **8,064 แถว × 32 ช่องสัญญาณ EEG** (`Fp1`, `AF3`, `F3`, `F7`, `FC5`, `FC1`, `C3`, `T7`, `CP5`, `CP1`, `P3`, `P7`, `PO3`, `O1`, `Oz`, `Pz`, `Fp2`, `AF4`, `Fz`, `F4`, `F8`, `FC6`, `FC2`, `Cz`, `C4`, `T8`, `CP6`, `CP2`, `P4`, `P8`, `PO4`, `O2`)

---

## โครงสร้างไฟล์และโฟลเดอร์

- `features_raw.csv` — ข้อมูลดิบ 8,064 แถว × 32 ช่องสัญญาณ EEG (มีเครื่องหมาย `,` ปิดท้ายแต่ละบรรทัดทำให้เกิดคอลัมน์ว่าง `Unnamed: 32`)
- `step1.py` — โหลดและทำความสะอาดข้อมูล ลบคอลัมน์ `Unnamed:*` และตรวจค่าว่าง → บันทึก `results/features_clean.csv`
- `step2.py` — กรองสัญญาณความถี่สูงด้วย Butterworth Low-pass filter (40 Hz) และสกัดฟีเจอร์รายช่องสัญญาณ (32 แถว × 20 คอลัมน์):
  - **Time domain:** `mean`, `std`, `min`, `max`, `range`, `skewness`, `kurtosis`, `line_length`, `zero_cross`
  - **Frequency domain (Welch PSD):** `log_*` และ `rel_*` ของย่าน `delta` (0.5–4 Hz), `theta` (4–8 Hz), `alpha` (8–13 Hz), `beta` (13–30 Hz), `gamma` (30–40 Hz)
  - บันทึกผลลง `results/eeg_features.csv`
- `step3.py` — ทำ `StandardScaler` (ตัด `mean` ออกตามแนวทางฟีเจอร์สถานะคลื่นสมอง) ทดสอบ `k = 2..10` ด้วย Inertia และ Silhouette Score รัน K-Means (`k = 5` และ `k = 2`) และลดมิติด้วย PCA 2D (`PC1` อธิบายความแปรปรวน `72.4%`, `PC2` `16.8%` รวม `89.2%`) → บันทึก `elbow_result.csv`, `cluster_result.csv`, `cluster_centers.csv` ใน `results/`
- `step4.py` — ประเมินผลการจัดกลุ่มด้วย Internal Metrics (Silhouette Score, Davies-Bouldin Index, Calinski-Harabasz Score) และสรุปรายชื่อช่องสัญญาณในแต่ละคลัสเตอร์ → บันทึก `evaluation.csv`, `cluster_summary_k5.csv`, `cluster_summary_k2.csv` ใน `results/`
- `step5.py` — จูนพารามิเตอร์ K-Means แบบ Grid Search (`scaler`, `k`, `init`, `n_init`, `max_iter`, `algorithm`) และทดสอบความเสถียรข้าม 10 random seeds → บันทึก `tuning_result.csv`, `tuning_best_per_k.csv`, `tuning_stability.csv`, `cluster_result_tuned.csv`, `cluster_summary_tuned.csv` ใน `results/`
- `step6.py` — อ่านไฟล์ผลลัพธ์จาก `results/*.csv` และสร้างกราฟสรุปผล → บันทึกไฟล์ภาพ `.png` ลงโฟลเดอร์ `figures/`
- `results/` — เก็บไฟล์ผลลัพธ์ `.csv` จากแต่ละขั้นตอน
- `figures/` — เก็บไฟล์กราฟสรุปผล `.png`

---

## สรุปผลลัพธ์จากการทดลอง

### 1. การประเมินผลการจัดกลุ่ม (Step 4)

| โมเดล | จำนวนกลุ่ม (`k`) | Silhouette Score (สูงดีกว่า) | Davies-Bouldin Index (ต่ำดีกว่า) | Calinski-Harabasz Score (สูงดีกว่า) |
| :--- | :---: | :---: | :---: | :---: |
| K-Means (`k=5`) | 5 | 0.3079 | 0.9023 | 33.6734 |
| K-Means (`k=2`) | 2 | 0.4430 | 0.7127 | 20.2419 |

### 2. การแบ่งกลุ่มช่องสัญญาณ EEG (`k=5` และ `k=2`)

- **K-Means (`k=5`):**
  - **Cluster 0 (11 ช่อง):** `FC1`, `CP1`, `P3`, `P7`, `PO3`, `Pz`, `Fp2`, `AF4`, `F8`, `C4`, `O2`
  - **Cluster 1 (4 ช่อง):** `CP5`, `CP6`, `CP2`, `PO4`
  - **Cluster 2 (5 ช่อง):** `Fp1`, `F3`, `Oz`, `Fz`, `Cz`
  - **Cluster 3 (1 ช่อง):** `FC2`
  - **Cluster 4 (11 ช่อง):** `AF3`, `F7`, `FC5`, `C3`, `T7`, `O1`, `F4`, `FC6`, `T8`, `P4`, `P8`
- **K-Means (`k=2`):**
  - **Cluster 0 (26 ช่อง):** `AF3`, `F7`, `FC5`, `C3`, `T7`, `CP5`, `CP1`, `P3`, `P7`, `PO3`, `O1`, `Pz`, `Fp2`, `AF4`, `F4`, `F8`, `FC6`, `FC2`, `C4`, `T8`, `CP6`, `CP2`, `P4`, `P8`, `PO4`, `O2`
  - **Cluster 1 (6 ช่อง):** `Fp1`, `F3`, `FC1`, `Oz`, `Fz`, `Cz`
- **K-Means Tuned (`StandardScaler`, `k=5`, `init='random'`, `n_init=10`, `max_iter=10`, `algorithm='lloyd'`):**
  - **Cluster 0 (9 ช่อง):** `FC5`, `FC1`, `C3`, `P3`, `O1`, `Fp2`, `F4`, `P4`, `O2`
  - **Cluster 1 (12 ช่อง):** `AF3`, `F7`, `T7`, `CP1`, `P7`, `PO3`, `Pz`, `AF4`, `F8`, `C4`, `T8`, `P8`
  - **Cluster 2 (5 ช่อง):** `CP5`, `FC6`, `CP6`, `CP2`, `PO4`
  - **Cluster 3 (5 ช่อง):** `Fp1`, `F3`, `Oz`, `Fz`, `Cz`
  - **Cluster 4 (1 ช่อง):** `FC2`

---

## วิธีรันโค้ด

เปิด Terminal ที่โฟลเดอร์ `ml_clustering` แล้วรันเรียงตามลำดับ:

```bash
python step1.py
python step2.py
python step3.py
python step4.py
python step5.py
python step6.py

