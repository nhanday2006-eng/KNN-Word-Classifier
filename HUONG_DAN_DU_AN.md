# HƯỚNG DẪN DỰ ÁN: PHÂN LOẠI CẶP TỪ TIẾNG ANH BẰNG THUẬT TOÁN k-NN (TỰ CODE PYTHON THUẦN)

Tài liệu này hướng dẫn chi tiết cấu trúc mã nguồn, luồng trích xuất 12 đặc trưng, cách hoạt động của thuật toán `CustomKNN` tự gõ chay và cách chạy toàn bộ chương trình.

---

## 1. Cấu trúc các file trong dự án

```text
knn_word_pair_classifier/
├── custom_knn.py            # Lớp CustomKNN tự cài đặt 100% bằng Python thuần (math + for + if/else)
├── commonsense_lexicon.py   # Từ điển đời thường, bảng so sánh hơn/nhất và chính tả Anh-Anh/Anh-Mỹ
├── feature_extractor.py     # Trích xuất 12 đặc trưng ngôn ngữ học & hình thái thuần Python
├── dataset_builder.py       # Quét WordNet tạo bộ dữ liệu 3000 cặp từ cân bằng (1000 cặp/nhãn)
├── train_and_test.py        # Chia Train/Test, quét k từ 1..21, huấn luyện CustomKNN, xuất đồ thị & model
├── word_explorer.py         # Nghiệp vụ cho Tab 1 (phân loại cặp) và Tab 2 (tra cứu mở rộng 1 từ)
├── qa_tester.py             # Bộ kiểm thử tự động 5 nhóm (137 test cases) không mở GUI
├── app_gui.py               # Giao diện phần mềm Desktop Dark Mode (CustomTkinter - 3 Tab)
├── updater.py               # Công cụ kiểm tra & cập nhật mã nguồn an toàn từ GitHub
├── Start_Tool.bat           # File chạy nhanh phần mềm trên Windows
├── data/dataset.csv         # Bộ dữ liệu 3000 cặp từ sau khi trích xuất
├── models/knn_pipeline.pkl  # Gói mô hình CustomKNN + StandardScaler + FeatureExtractor đã huấn luyện
└── plots/                   # Ảnh biểu đồ tối ưu k (k_optimization.png) và ma trận nhầm lẫn
```

---

## 2. Luồng hoạt động tổng thể của hệ thống

```text
[1] dataset_builder.py
      │  Quét WordNet + Từ điển đời thường -> tạo 3000 cặp từ cân bằng (data/dataset.csv)
      ▼
[2] feature_extractor.py (WordPairFeatureExtractor)
      │  Chuẩn hóa từ gốc (better->good, colour->color) + rút trích 12 con số cho mỗi cặp từ
      ▼
[3] train_and_test.py + custom_knn.py (CustomKNN)
      │  Chia Train (2400) / Test (600) -> StandardScaler -> Huấn luyện CustomKNN (quét k=1..21)
      │  Xuất mô hình: models/knn_pipeline.pkl và 2 ảnh biểu đồ trong plots/
      ▼
[4] word_explorer.py  --->  [5] app_gui.py (Giao diện 3 Tab) & qa_tester.py (Kiểm thử 137 ca)
```

---

## 3. Chi tiết bộ 12 đặc trưng thuần Python (`feature_extractor.py`)

Máy tính không hiểu trực tiếp chữ cái tiếng Anh, nên hàm `extract_pair_features(w1, w2)` trong `feature_extractor.py` thực hiện biến mỗi cặp từ thành một vector gồm **12 con số**:

| STT | Tên đặc trưng | Cách tính bằng Python thuần | Ý nghĩa ngôn ngữ học |
| :---: | :--- | :--- | :--- |
| **1** | `lemma_overlap` | Tỷ lệ chia sẻ chung Synset (tập đồng nghĩa WordNet) | Hai từ nằm chung nghĩa -> gần như chắc chắn Đồng nghĩa |
| **2** | `similar_to_score` | Kiểm tra `similar_tos()`, `also_sees()`, từ phái sinh và từ điển đồng nghĩa đời thường | Bắt chính xác tính từ đồng nghĩa gần gũi (`tall - tallish`) |
| **3** | `antonym_graph_score` | Kiểm tra `antonyms()` trực tiếp, bắc cầu 2 bước (qua `similar_tos` & từ phái sinh) và từ điển đời thường | Nhận diện cặp trái nghĩa trực tiếp lẫn gián tiếp (`fun - boring`) |
| **4** | `shared_attr_hyp` | Tỷ lệ chung thuộc tính `attributes()` và từ cấp trên 2 tầng `hypernyms()` | Các tính từ đối lập thường chung thuộc tính (`fast - slow` cùng chung `speed`) |
| **5** | `max_path` | Gọi `path_similarity()` lớn nhất (kèm bù đắp mức độ cho tính từ) | Đo khoảng cách đường đi ngắn nhất trên cây phân cấp WordNet |
| **6** | `max_wup` | Gọi `wup_similarity()` lớn nhất giữa các synset chính | Đo độ tương đồng dựa trên độ sâu cây phân cấp từ vựng |
| **7** | `same_lexname` | Tỷ lệ trùng lặp chủ đề/trường từ vựng `lexname()` | Kiểm tra hai từ có cùng ngữ cảnh rộng (ví dụ `adj.all`, `noun.food`) |
| **8** | `same_pos` | Tỷ lệ trùng lặp từ loại `pos()` (gộp `a` và `s` thành tính từ) | Từ đồng nghĩa và trái nghĩa thường có cùng từ loại |
| **9** | `gloss_word_overlap` | Tách từ trong câu định nghĩa `definition()` + `examples()`, lọc từ nối rồi tính tỷ lệ từ chung | Từ đồng nghĩa thường dùng nhiều từ khóa giống nhau để giải thích nghĩa |
| **10** | `definition_cross_match` | Vòng lặp `for` kiểm tra xem từ này có xuất hiện trong câu định nghĩa của từ kia không | Từ liên quan hay nhắc trực tiếp tới nhau trong từ điển |
| **11** | `negation_in_definition` | Kiểm tra xem trong câu định nghĩa nhắc tới từ kia có kèm từ phủ định (`not`, `lack`, `without`, `opposite`...) không | Phân biệt định nghĩa trái nghĩa (ví dụ `short`: *"not tall"*) |
| **12** | `morph_opposition_flag` | Cờ kiểm tra tiền tố (`un-`, `in-`, `im-`, `dis-`, `ir-`, `il-`...) và hậu tố `-ful / -less` | Bắt cặp đối lập hình thái (`legal - illegal`, `useful - useless`) |

### Tiền xử lý từ vựng thông minh (`commonsense_lexicon.py`):
- **Quy đổi so sánh hơn/nhất**: `normalize_base_word()` đưa `better -> good`, `worse -> bad`, `bigger -> big`, `taller -> tall`...
- **Chuẩn hóa chính tả Anh-Anh / Anh-Mỹ**: `is_spelling_variant()` nhận diện `color - colour`, `center - centre`, `gray - grey` là Đồng nghĩa 100%.
- **Từ điển đời thường**: Hỗ trợ các cặp thông dụng hay lệch từ loại trong WordNet như `fun - boring`, `smart - stupid`, `hungry - full`, `sick - healthy`.

---

## 4. Cách hoạt động của thuật toán KNN tự gõ chay (`custom_knn.py`)

Toàn bộ thuật toán k-NN được tự cài đặt trong lớp `CustomKNN` (file `custom_knn.py`), tuyệt đối **không gọi `KNeighborsClassifier` của `scikit-learn`**:

1. **`fit(X_train, y_train)`**: Chuyển từng vector mẫu sang danh sách số thực chuẩn Python bằng vòng lặp `for` và lưu toàn bộ vào `self.X_train`, `self.y_train`.
2. **`tinh_khoang_cach_euclidean(vector_a, vector_b)`**: Dùng vòng lặp `for i in range(so_chieu)` cộng dồn bình phương hiệu từng cặp tọa độ `(a[i] - b[i]) ** 2`, sau đó gọi `math.sqrt(tong_binh_phuong)` để ra khoảng cách Euclidean.
3. **`kneighbors(X, n_neighbors)`**: Với mỗi mẫu đầu vào:
   - Duyệt toàn bộ tập Train để tính khoảng cách tới từng mẫu và lưu cặp `(khoảng_cách, vị_trí_index)`.
   - Gọi `.sort()` để sắp xếp từ khoảng cách nhỏ nhất đến lớn nhất.
   - Cắt `[:k]` để lấy đúng `k` hàng xóm gần nhất và trả về mảng `(distances, indices)` tương thích hoàn toàn với bảng hiển thị hàng xóm trên `app_gui.py`.
4. **`predict_proba(X)` & `predict(X)`**: Duyệt qua `k` hàng xóm gần nhất vừa tìm được:
   - Nếu `weights == "distance"`, mỗi hàng xóm có trọng số phiếu bầu `1.0 / (khoang_cach + 0.0001)` (hàng xóm càng gần thì lá phiếu càng có giá trị cao).
   - Dùng `if / elif / else` cộng dồn điểm vào 3 biến `diem_nhan_0` (Antonym), `diem_nhan_1` (Synonym), `diem_nhan_2` (Unrelated), chia cho tổng điểm để ra xác suất và trả về nhãn có điểm cao nhất.

> Lưu ý: Thư viện `scikit-learn` chỉ được dùng ở các bước phụ trợ cho gọn code gồm `train_test_split`, `StandardScaler`, `accuracy_score`, `precision_score`, `recall_score`, `f1_score`, `classification_report`, `confusion_matrix`.

---

## 5. Kết quả thực nghiệm & Kiểm thử tự động

Sau khi huấn luyện trên **3.000 cặp từ** (2.400 Train / 600 Test) với `CustomKNN`:

- **Tham số k tối ưu tìm được:** `k = 3`
- **Độ chính xác trên tập Test (Accuracy):** **99.33%**
- **Macro Precision / Recall / F1-Score:** **99.35% / 99.33% / 99.33%**
  - `Antonym (0)`: Precision **1.0000**, Recall **0.9950**, F1 **0.9975** (200 mẫu)
  - `Synonym (1)`: Precision **1.0000**, Recall **0.9850**, F1 **0.9924** (200 mẫu)
  - `Unrelated (2)`: Precision **0.9804**, Recall **1.0000**, F1 **0.9901** (200 mẫu)
- **Kiểm thử tự động (`qa_tester.py`):** **137 / 137 bài kiểm thử ĐẠT (100.00%)** trong 1.46 giây trên cả 5 nhóm bài test.

---

## 6. Cách chạy chương trình

Mở Terminal (PowerShell hoặc CMD) tại thư mục gốc của dự án:

1. **Tạo lại bộ dữ liệu 3000 cặp từ (tùy chọn, đã tạo sẵn ở `data/dataset.csv`):**
   ```powershell
   py dataset_builder.py
   ```
2. **Huấn luyện lại mô hình `CustomKNN`, tạo `models/knn_pipeline.pkl` và 2 ảnh biểu đồ:**
   ```powershell
   py train_and_test.py
   ```
3. **Chạy bộ kiểm thử tự động 137 ca test (không bật cửa sổ GUI):**
   ```powershell
   py qa_tester.py
   ```
4. **Mở phần mềm giao diện Desktop GUI:**
   ```powershell
   py app_gui.py
   ```
   *(Hoặc click đúp `Start_Tool.bat` trên Windows, hoặc chạy `bash Start_Tool.sh` trên Linux/macOS)*
