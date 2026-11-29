# k-NN Word Pair Classifier

Ứng dụng Desktop phân loại quan hệ ngữ nghĩa giữa các cặp từ tiếng Anh thành **Đồng nghĩa (Synonym)**, **Trái nghĩa (Antonym)** hoặc **Không liên quan (Unrelated)**, sử dụng thuật toán **K-Nearest Neighbors (`CustomKNN`)** tự cài đặt hoàn toàn bằng Python thuần kết hợp trích xuất 12 đặc trưng ngôn ngữ học & hình thái từ WordNet.

---

## Tính năng chính

Giao diện Desktop được xây dựng bằng `CustomTkinter` theo phong cách **Fluent 2 Midnight Slate** với 3 tab chức năng chính:

1. **Phân loại cặp từ**
   - Nhập hai từ tiếng Anh bất kỳ và bấm **`PHÂN LOẠI`** (hỗ trợ hoán đổi hai từ nhanh và các cặp mẫu thử nhanh).
   - Tự động chuẩn hóa dạng so sánh hơn / so sánh nhất (`better -> good`, `worse -> bad`, `taller -> tall`), đồng bộ biến thể chính tả Anh – Anh / Anh – Mỹ (`color - colour`, `center - centre`), và nhận diện các cặp từ giao tiếp đời thường (`fun - boring`, `smart - stupid`).
   - Hiển thị nhãn kết quả phân loại cùng biểu đồ xác suất tin cậy cho cả 3 lớp (**Đồng nghĩa**, **Trái nghĩa**, **Không liên quan**).
2. **Tra cứu 1 từ**
   - Nhập một từ tiếng Anh đơn lẻ để tự động quét các từ liên quan trong WordNet và Từ điển Đời thường.
   - Loại bỏ các từ nghĩa bóng cổ ít dùng và lọc theo ngưỡng tin cậy `>= 70%` để phân tách thành 2 cột: **Từ đồng nghĩa (Synonyms)** và **Từ trái nghĩa (Antonyms)**.
   - Hỗ trợ chuyển trực tiếp một cặp từ tìm được sang tab **Phân loại cặp từ** để kiểm tra chi tiết.
3. **Mô hình & Benchmark**
   - Hiển thị 4 thẻ chỉ số hiệu năng trên tập kiểm thử độc lập (**Accuracy**, **Macro F1-Score**, **Macro Precision**, **Macro Recall**).
   - Cho phép tùy chỉnh siêu tham số trực tiếp (**số láng giềng `k` từ 1 đến 21**, công thức khoảng cách **`euclidean` / `manhattan` / `cosine`**, cách tính trọng số **`distance` / `uniform`**) và chạy **`HUẤN LUYỆN LẠI`** ngay trên giao diện bằng `CustomKNN`.
   - Trình xem trực tiếp **Biểu đồ Tối ưu `k`** và **Ma trận Nhầm lẫn** cùng nút mở nhanh thư mục `plots/`.
4. **Cập nhật từ GitHub an toàn (`updater.py`)**
   - Tích hợp kiểm tra phiên bản (`version.txt`) và kiểm tra trạng thái Git local trước khi tải mã nguồn mới, tránh ghi đè nhầm khi mã nguồn trên máy mới hơn hoặc có thay đổi chưa commit.

---

## Cấu trúc thư mục

```text
knn_word_pair_classifier/
├── app_gui.py               # Ứng dụng Desktop GUI (CustomTkinter, 3 tab + Sidebar trạng thái)
├── custom_knn.py            # Lớp CustomKNN tự cài đặt 100% bằng Python thuần (math + for + if/else)
├── feature_extractor.py     # Trích xuất vector 12 đặc trưng ngôn ngữ học & hình thái từ WordNet
├── commonsense_lexicon.py   # Từ điển đời thường, bảng quy đổi so sánh hơn/nhất và chính tả UK/US
├── dataset_builder.py       # Xây dựng bộ dữ liệu cân bằng 3.000 cặp từ từ WordNet (1.000 cặp/lớp)
├── train_and_test.py        # Chia Train/Test, chuẩn hóa, quét tối ưu k, huấn luyện, vẽ đồ thị & lưu .pkl
├── word_explorer.py         # Nghiệp vụ phân loại an toàn và tra cứu mở rộng 1 từ (ngưỡng >= 70%)
├── qa_tester.py             # Bộ kiểm thử tự động 5 nhóm (137 test cases) trên CLI
├── updater.py               # Module kiểm tra và cập nhật mã nguồn an toàn từ GitHub
├── Start_Tool.bat           # Script khởi động nhanh trên Windows
├── Start_Tool.sh            # Script khởi động nhanh trên Linux / macOS (tự tạo .venv, cài gói & WordNet)
├── requirements.txt         # Danh sách thư viện Python cần thiết
├── repo_config.txt          # Cấu hình URL repository GitHub cho updater
├── version.txt              # Phiên bản hiện tại của phần mềm (v2.0)
├── HUONG_DAN_DU_AN.md       # Tài liệu hướng dẫn chi tiết kiến trúc mã nguồn bằng tiếng Việt
├── .gitattributes           # Ép chuẩn xuống dòng LF cho .sh và CRLF cho .bat đa nền tảng
├── .gitignore               # Quy tắc loại trừ .venv, cache, IDE và thư mục tạm của agent khỏi Git
├── data/
│   └── dataset.csv          # Bộ dữ liệu 3.000 cặp từ tiếng Anh cân bằng 3 nhãn
├── models/
│   └── knn_pipeline.pkl     # Pipeline đã huấn luyện (CustomKNN + StandardScaler + Extractor + Metrics)
└── plots/
    ├── k_optimization.png   # Biểu đồ đường cong tối ưu tham số k từ 1 đến 21
    └── confusion_matrix.png # Biểu đồ ma trận nhầm lẫn trên tập kiểm thử 600 mẫu
```

---

## Kiến trúc thuật toán

### 1. Luồng xử lý (Pipeline)

1. **Xây dựng dữ liệu (`dataset_builder.py`):** Quét WordNet kết hợp từ điển cốt lõi & từ điển đời thường để tạo **3.000 cặp từ** cân bằng tuyệt đối: `1.000` Antonym (`0`), `1.000` Synonym (`1`), `1.000` Unrelated (`2`). Chia theo tỷ lệ **80% Train (`2.400` cặp) / 20% Test (`600` cặp)** có phân tầng (`stratify=y`).
2. **Trích xuất 12 đặc trưng (`feature_extractor.py`):** Chuyển đổi mỗi cặp `(w1, w2)` thành vector **12 chiều** thuần Python (không dùng `TfidfVectorizer` hay `TruncatedSVD`), sau đó chuẩn hóa bằng `StandardScaler`:
   - *Nhóm quan hệ đồ thị WordNet (1–8):* `lemma_overlap`, `similar_to_score`, `antonym_graph_score` (trực tiếp + bắc cầu 2 bước + từ điển đời thường), `shared_attr_hyp` (thuộc tính & hypernyms 2 tầng), `max_path` (kèm bù đắp cho tính từ), `max_wup`, `same_lexname`, `same_pos`.
   - *Nhóm phân tích định nghĩa & hình thái (9–12):* `gloss_word_overlap` (trùng lặp từ khóa định nghĩa sau khi lọc stop-words), `definition_cross_match` (từ này xuất hiện trong định nghĩa của từ kia), `negation_in_definition` (dấu hiệu phủ định kèm từ kia trong định nghĩa như *"not tall"*), `morph_opposition_flag` (tiền tố phủ định `un-/in-/im-/ir-/il-/dis-/non-` và hậu tố `-ful / -less`).
3. **Thuật toán `CustomKNN` (`custom_knn.py`):**
   - Tự cài đặt toàn bộ bằng Python thuần (`math.sqrt`, vòng lặp `for`, `.sort()`, `if / elif / else`), **không gọi `KNeighborsClassifier`**.
   - Hỗ trợ đầy đủ 3 công thức đo khoảng cách (`euclidean`, `manhattan`, `cosine`) và 2 cơ chế bỏ phiếu (`distance` với trọng số `1.0 / (d + 0.0001)` và `uniform`).
   - Cung cấp hàm `kneighbors()`, `predict_proba()` và `predict()` để xuất khoảng cách và dự đoán nhãn chính xác cho giao diện và kiểm thử tự động.

---

## Yêu cầu môi trường & Hướng dẫn chạy

### Yêu cầu hệ thống
- **Python:** Phiên bản `3.9` trở lên.
- **Hệ điều hành:** Windows 10/11 (khuyên dùng) hoặc Linux / macOS có hỗ trợ `Tkinter`.

### Cài đặt thư viện
```bash
pip install -r requirements.txt
```

Nếu chạy lần đầu trên máy chưa có dữ liệu từ điển WordNet của NLTK, có thể tải nhanh bằng lệnh (hoặc để `dataset_builder.py` tự động tải):
```bash
python -c "import nltk; nltk.download('wordnet'); nltk.download('omw-1.4')"
```

### Khởi chạy ứng dụng

* **Cách 1 — Chạy nhanh bằng Launcher (khuyên dùng):**
  - **Trên Windows:** Click đúp chuột vào **`Start_Tool.bat`** (hoặc chạy `Start_Tool.bat` trong Command Prompt / PowerShell).
  - **Trên Linux / macOS:**
    1. Nếu bạn tải về bằng `git clone`, file `Start_Tool.sh` đã có sẵn quyền thực thi (`./Start_Tool.sh`). Nếu bạn tải file `.zip` từ GitHub, chạy lệnh cấp quyền trước rồi khởi động:
       ```bash
       chmod +x Start_Tool.sh && ./Start_Tool.sh
       ```
       Hoặc chạy trực tiếp bằng `bash`:
       ```bash
       bash Start_Tool.sh
       ```
    2. Script sẽ tự động tạo môi trường ảo `.venv` trong thư mục dự án (tránh lỗi `externally-managed-environment` PEP 668 trên Ubuntu/Debian/Arch mới), cài đặt thư viện trong `requirements.txt`, kiểm tra/tải dữ liệu WordNet và mở giao diện Desktop.
    3. **Lưu ý riêng cho Linux (lỗi thiếu `tkinter` hoặc `python3-venv`):** Một số bản Linux không cài sẵn GUI `Tkinter` hoặc `venv` trong Python mặc định. Nếu `Start_Tool.sh` báo thiếu, cài nhanh bằng lệnh:
       - **Ubuntu / Debian / Linux Mint:**
         ```bash
         sudo apt update && sudo apt install -y python3-tk python3-venv
         ```
       - **Fedora / RHEL:**
         ```bash
         sudo dnf install -y python3-tkinter
         ```
       - **Arch Linux / Manjaro:**
         ```bash
         sudo pacman -S tk
         ```

* **Cách 2 — Chạy thủ công từng bước qua Python:**
  1. Tạo lại bộ dữ liệu 3.000 cặp từ (tùy chọn):
     ```bash
     python dataset_builder.py
     ```
  2. Huấn luyện `CustomKNN`, xuất `models/knn_pipeline.pkl` và 2 ảnh biểu đồ trong `plots/`:
     ```bash
     python train_and_test.py
     ```
  3. Chạy bộ kiểm thử tự động 137 ca test trên Terminal:
     ```bash
     python qa_tester.py
     ```
  4. Mở giao diện Desktop:
     ```bash
     python app_gui.py
     ```

---

## Kết quả Benchmark & Đánh giá thực tế

Kết quả đánh giá thực tế của mô hình `CustomKNN` trên tập kiểm thử độc lập **600 cặp từ** (200 cặp mỗi nhãn) với `metric="euclidean"`, `weights="distance"`:

- **Tham số `k` tối ưu:** **`k = 3`**
- **Accuracy (Độ chính xác tổng thể):** **`99.33%`** (596/600 cặp)
- **Macro Precision:** **`99.35%`** | **Macro Recall:** **`99.33%`** | **Macro F1-Score:** **`99.33%`**

| Lớp quan hệ | Precision | Recall | F1-Score | Số mẫu (Support) |
| :--- | :---: | :---: | :---: | :---: |
| **Antonym (0)** | `1.0000` | `0.9950` | `0.9975` | 200 |
| **Synonym (1)** | `1.0000` | `0.9850` | `0.9924` | 200 |
| **Unrelated (2)** | `0.9804` | `1.0000` | `0.9901` | 200 |
| **Macro Avg / Accuracy** | **`0.9935`** | **`0.9933`** | **`0.9933`** | **600** |

### Kiểm thử tự động (`qa_tester.py`)
- Toàn bộ **137 / 137 test cases đạt chuẩn (`100.00% PASSED`)** qua 5 nhóm kiểm thử: cặp trái nghĩa kinh điển & đời thường, cặp đồng nghĩa & chính tả UK/US, cặp không liên quan & từ đồng vị, tra cứu mở rộng 1 từ và xử lý ngoại lệ/chuỗi rỗng.

### Biểu đồ đánh giá mô hình

| Tối ưu hóa tham số `k` (`k = 1..21`) | Ma trận nhầm lẫn (`k = 3`) |
| :---: | :---: |
| ![Biểu đồ Tối ưu hóa tham số k](plots/k_optimization.png) | ![Ma trận nhầm lẫn](plots/confusion_matrix.png) |
