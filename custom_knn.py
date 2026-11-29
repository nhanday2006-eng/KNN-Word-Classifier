# -*- coding: utf-8 -*-
"""
================================================================================
FILE: custom_knn.py
NHIỆM VỤ: Tự cài đặt (gõ chay) hoàn toàn thuật toán K-Nearest Neighbors (k-NN)
          bằng ngôn ngữ Python thuần (chỉ dùng thư viện toán học 'math' và
          vòng lặp 'for', câu lệnh 'if / elif / else').
          KHÔNG sử dụng KNeighborsClassifier có sẵn của thư viện scikit-learn.
================================================================================
"""

import math       # Dùng hàm math.sqrt() để tính căn bậc hai khi đo khoảng cách Euclidean
import numpy as np  # Dùng để đóng gói kết quả trả về thành mảng đúng định dạng giao diện yêu cầu


class CustomKNN:
    """
    Lớp tự cài đặt thuật toán k-Nearest Neighbors (K-Láng giềng gần nhất).
    Cơ chế hoạt động:
    1. Giai đoạn học (fit): Chỉ ghi nhớ lại toàn bộ các mẫu dữ liệu đã biết (X_train, y_train).
    2. Giai đoạn dự đoán (predict):
       - Tính khoảng cách từ mẫu mới tới TẤT CẢ các mẫu đã nhớ trong X_train.
       - Sắp xếp các khoảng cách tăng dần từ nhỏ đến lớn.
       - Chọn ra K mẫu gần nhất (K hàng xóm gần nhất).
       - Cho K hàng xóm bỏ phiếu bầu chọn nhãn (có thể bỏ phiếu đồng đều hoặc
         cộng dồn trọng số theo công thức 1 / (khoang_cach + 0.0001)).
       - Trả về nhãn nào có tổng số điểm bình chọn cao nhất.
    """

    def __init__(self, n_neighbors=3, weights="distance", metric="euclidean"):
        """
        Hàm khởi tạo mô hình CustomKNN.

        Đầu vào (Input):
            - n_neighbors (int): Số lượng hàng xóm gần nhất cần xét (K). Mặc định K = 3.
            - weights (str): Cách tính phiếu bầu của hàng xóm:
                + "distance": Hàng xóm càng gần thì phiếu bầu càng nặng ký.
                + "uniform": Mọi hàng xóm đều có phiếu bầu bằng nhau (= 1.0).
            - metric (str): Công thức đo khoảng cách ("euclidean" hoặc "manhattan").
        Đầu ra (Output):
            - Không trả về (khởi tạo các thuộc tính bên trong đối tượng).
        """
        self.n_neighbors = int(n_neighbors)
        self.weights = weights
        self.metric = metric

        # Hai danh sách rỗng dùng để lưu giữ toàn bộ tập dữ liệu huấn luyện
        self.X_train = []
        self.y_train = []

        # Danh sách các nhãn phân loại có trong bài toán:
        # 0 = Antonym (Trái nghĩa), 1 = Synonym (Đồng nghĩa), 2 = Unrelated (Không liên quan)
        self.classes_ = [0, 1, 2]

    def _chuyen_sang_list_thuc(self, vector):
        """
        Hàm phụ trợ: Chuyển một dòng dữ liệu (có thể là mảng numpy hoặc tuple)
        sang danh sách list số thực thuần Python để tính toán bằng vòng lặp dễ dàng.

        Đầu vào (Input): vector (mảng 1 chiều gồm các con số)
        Đầu ra (Output): list chứa các số float chuẩn Python
        """
        ket_qua = []
        for gia_tri in vector:
            ket_qua.append(float(gia_tri))
        return ket_qua

    def fit(self, X_train, y_train):
        """
        Hàm huấn luyện mô hình k-NN (Lazy Learning - Học lười).
        Thuật toán k-NN không có công thức tham số phức tạp ở bước học,
        nhiệm vụ của hàm fit() chỉ đơn giản là lưu toàn bộ dữ liệu mẫu vào bộ nhớ.

        Đầu vào (Input):
            - X_train: Ma trận các vector đặc trưng huấn luyện (N mẫu x 12 đặc trưng).
            - y_train: Danh sách nhãn thực tế tương ứng của N mẫu (giá trị 0, 1 hoặc 2).
        Đầu ra (Output):
            - Trả về chính đối tượng mô hình (self) sau khi đã lưu dữ liệu.
        """
        # Làm rỗng bộ nhớ trước khi nạp tập mới
        self.X_train = []
        self.y_train = []

        # Duyệt qua từng mẫu trong X_train để lưu vào danh sách Python thuần
        for i in range(len(X_train)):
            vector_mau = self._chuyen_sang_list_thuc(X_train[i])
            self.X_train.append(vector_mau)

            # Lưu nhãn dưới dạng số nguyên (int)
            nhan_mau = int(y_train[i])
            self.y_train.append(nhan_mau)

        # Ghi nhận các lớp nhãn duy nhất có mặt trong tập huấn luyện
        cac_nhan_duy_nhat = []
        for nhan in self.y_train:
            if nhan not in cac_nhan_duy_nhat:
                cac_nhan_duy_nhat.append(nhan)
        cac_nhan_duy_nhat.sort()
        if len(cac_nhan_duy_nhat) > 0:
            self.classes_ = cac_nhan_duy_nhat

        return self

    def tinh_khoang_cach_euclidean(self, vector_a, vector_b):
        """
        Tự tính khoảng cách giữa 2 vector bằng Python thuần.
        Công thức Euclidean: d = sqrt( (a[0]-b[0])^2 + (a[1]-b[1])^2 + ... )

        Đầu vào (Input):
            - vector_a (list): Vector đặc trưng thứ nhất (gồm 12 số).
            - vector_b (list): Vector đặc trưng thứ hai (gồm 12 số).
        Đầu ra (Output):
            - float: Khoảng cách giữa 2 vector (số càng nhỏ tức là 2 mẫu càng giống nhau).
        """
        so_chieu = len(vector_a)

        # Nếu chọn metric Manhattan (tổng trị tuyệt đối hiệu từng chiều)
        if self.metric == "manhattan":
            tong_tri_tuyet_doi = 0.0
            for i in range(so_chieu):
                hieu = vector_a[i] - vector_b[i]
                if hieu < 0:
                    hieu = -hieu
                tong_tri_tuyet_doi = tong_tri_tuyet_doi + hieu
            return tong_tri_tuyet_doi

        # Nếu chọn metric Cosine (khoảng cách góc = 1 - tích vô hướng / (độ dài A * độ dài B))
        if self.metric == "cosine":
            tich_vo_huong = 0.0
            tong_binh_a = 0.0
            tong_binh_b = 0.0
            for i in range(so_chieu):
                tich_vo_huong = tich_vo_huong + vector_a[i] * vector_b[i]
                tong_binh_a = tong_binh_a + vector_a[i] * vector_a[i]
                tong_binh_b = tong_binh_b + vector_b[i] * vector_b[i]
            do_dai = math.sqrt(tong_binh_a) * math.sqrt(tong_binh_b)
            if do_dai == 0.0:
                return 1.0
            cos_sim = tich_vo_huong / do_dai
            # Kẹp giá trị trong [-1, 1] tránh sai số dấu phẩy động
            if cos_sim > 1.0:
                cos_sim = 1.0
            elif cos_sim < -1.0:
                cos_sim = -1.0
            return 1.0 - cos_sim

        # Mặc định dùng công thức khoảng cách Euclidean
        tong_binh_phuong = 0.0
        for i in range(so_chieu):
            hieu = vector_a[i] - vector_b[i]        # Tính hiệu giữa 2 tọa độ ở chiều thứ i
            binh_phuong = hieu * hieu               # Bình phương hiệu đó lên
            tong_binh_phuong = tong_binh_phuong + binh_phuong  # Cộng dồn vào tổng

        # Lấy căn bậc hai của tổng bình phương
        khoang_cach = math.sqrt(tong_binh_phuong)
        return khoang_cach

    def _tim_k_hang_xom_cho_1_mau(self, vector_can_du_doan, k):
        """
        Tìm ra K mẫu trong tập huấn luyện nằm gần vector_can_du_doan nhất.

        Đầu vào (Input):
            - vector_can_du_doan (list): Vector 12 chiều của cặp từ người dùng nhập.
            - k (int): Số lượng hàng xóm cần lấy.
        Đầu ra (Output):
            - Tuple gồm 2 list:
                + top_k_khoang_cach: Danh sách k khoảng cách nhỏ nhất (tăng dần).
                + top_k_vi_tri: Danh sách k chỉ số (index) trong tập huấn luyện.
        """
        # Bước 1: Duyệt toàn bộ tập X_train và tính khoảng cách tới từng mẫu
        danh_sach_khoang_cach = []
        so_mau_train = len(self.X_train)

        for vi_tri in range(so_mau_train):
            mau_train = self.X_train[vi_tri]
            kc = self.tinh_khoang_cach_euclidean(vector_can_du_doan, mau_train)
            # Lưu cặp (khoảng_cách, vị_trí) vào danh sách để lát nữa sắp xếp
            danh_sach_khoang_cach.append((kc, vi_tri))

        # Bước 2: Sắp xếp danh sách từ khoảng cách nhỏ nhất đến lớn nhất
        # Hàm .sort() sẽ tự động so sánh phần tử đầu tiên của tuple (tức là kc)
        danh_sach_khoang_cach.sort()

        # Bước 3: Cắt lấy đúng K phần tử đầu tiên (gần nhất)
        if k > so_mau_train:
            k = so_mau_train
        top_k = danh_sach_khoang_cach[:k]

        # Bước 4: Tách thành 2 list riêng (list khoảng cách và list vị trí index)
        top_k_khoang_cach = []
        top_k_vi_tri = []
        for muc in top_k:
            top_k_khoang_cach.append(muc[0])
            top_k_vi_tri.append(muc[1])

        return top_k_khoang_cach, top_k_vi_tri

    def kneighbors(self, X, n_neighbors=None):
        """
        Tìm K hàng xóm gần nhất cho một danh sách các mẫu đầu vào X.
        Hàm này giữ đúng tên và định dạng đầu ra để giao diện app_gui.py
        có thể gọi hiển thị bảng "K Hàng xóm gần nhất" mà không cần sửa GUI.

        Đầu vào (Input):
            - X: Danh sách hoặc ma trận các mẫu cần tìm hàng xóm (M mẫu x 12 chiều).
            - n_neighbors (int, tùy chọn): Số lượng hàng xóm K muốn lấy.
        Đầu ra (Output):
            - distances (numpy.ndarray 2D): Mảng khoảng cách kích thước (M, K).
            - indices (numpy.ndarray 2D): Mảng vị trí index tương ứng kích thước (M, K).
        """
        if n_neighbors is None:
            k = self.n_neighbors
        else:
            k = int(n_neighbors)

        tat_ca_khoang_cach = []
        tat_ca_vi_tri = []

        # Duyệt từng mẫu trong tập X đầu vào
        for mau in X:
            vector_thuc = self._chuyen_sang_list_thuc(mau)
            ds_kc, ds_vi_tri = self._tim_k_hang_xom_cho_1_mau(vector_thuc, k)
            tat_ca_khoang_cach.append(ds_kc)
            tat_ca_vi_tri.append(ds_vi_tri)

        # Đóng gói sang mảng numpy để tương thích với code giao diện app_gui.py
        return np.array(tat_ca_khoang_cach, dtype=float), np.array(tat_ca_vi_tri, dtype=int)

    def _tinh_xac_suat_cho_1_mau(self, vector_can_du_doan):
        """
        Đếm phiếu bầu (hoặc tính điểm trọng số) của K hàng xóm gần nhất cho 1 mẫu
        và quy đổi thành xác suất % cho cả 3 nhãn (0, 1, 2).

        Đầu vào (Input):
            - vector_can_du_doan (list): Vector 12 số cần dự đoán.
        Đầu ra (Output):
            - list gồm 3 số float [p0, p1, p2] có tổng bằng 1.0:
                + p0: Xác suất nhãn 0 (Trái nghĩa - Antonym)
                + p1: Xác suất nhãn 1 (Đồng nghĩa - Synonym)
                + p2: Xác suất nhãn 2 (Không liên quan - Unrelated)
        """
        # Lấy K hàng xóm gần nhất
        ds_kc, ds_vi_tri = self._tim_k_hang_xom_cho_1_mau(vector_can_du_doan, self.n_neighbors)

        # Khởi tạo số điểm bình chọn cho 3 nhãn ban đầu đều bằng 0.0
        diem_nhan_0 = 0.0  # Nhãn 0: Antonym (Trái nghĩa)
        diem_nhan_1 = 0.0  # Nhãn 1: Synonym (Đồng nghĩa)
        diem_nhan_2 = 0.0  # Nhãn 2: Unrelated (Không liên quan)

        # Duyệt qua từng người hàng xóm trong K hàng xóm vừa tìm được
        for i in range(len(ds_vi_tri)):
            vi_tri_hang_xom = ds_vi_tri[i]
            khoang_cach = ds_kc[i]
            nhan_hang_xom = self.y_train[vi_tri_hang_xom]

            # Tính trọng số lá phiếu của người hàng xóm này
            if self.weights == "distance":
                # Hàng xóm càng gần (khoang_cach càng nhỏ) thì điểm bỏ phiếu càng lớn.
                # Cộng thêm 0.0001 ở mẫu số để tránh lỗi chia cho 0 khi khoang_cach = 0.0
                trong_so = 1.0 / (khoang_cach + 0.0001)
            else:
                # Nếu dùng bỏ phiếu đồng đều ("uniform"), mỗi hàng xóm có đúng 1 phiếu
                trong_so = 1.0

            # Dùng if / elif / else cộng dồn điểm vào đúng nhóm nhãn của hàng xóm
            if nhan_hang_xom == 0:
                diem_nhan_0 = diem_nhan_0 + trong_so
            elif nhan_hang_xom == 1:
                diem_nhan_1 = diem_nhan_1 + trong_so
            else:
                diem_nhan_2 = diem_nhan_2 + trong_so

        # Tính tổng điểm của cả 3 nhãn để quy đổi ra tỷ lệ xác suất (từ 0.0 đến 1.0)
        tong_diem = diem_nhan_0 + diem_nhan_1 + diem_nhan_2

        if tong_diem > 0.0:
            xac_suat_0 = diem_nhan_0 / tong_diem
            xac_suat_1 = diem_nhan_1 / tong_diem
            xac_suat_2 = diem_nhan_2 / tong_diem
        else:
            # Phòng trường hợp bất thường tổng bằng 0 thì trả về mặc định Không liên quan
            xac_suat_0 = 0.0
            xac_suat_1 = 0.0
            xac_suat_2 = 1.0

        return [xac_suat_0, xac_suat_1, xac_suat_2]

    def predict_proba(self, X):
        """
        Dự đoán xác suất thuộc về từng lớp (0, 1, 2) cho một danh sách mẫu X.

        Đầu vào (Input):
            - X: Danh sách hoặc ma trận các vector 12 chiều cần dự đoán.
        Đầu ra (Output):
            - numpy.ndarray 2D kích thước (M, 3) chứa xác suất 3 nhãn cho từng mẫu.
        """
        ket_qua_xac_suat = []

        for mau in X:
            vector_thuc = self._chuyen_sang_list_thuc(mau)
            xac_suat_1_mau = self._tinh_xac_suat_cho_1_mau(vector_thuc)
            ket_qua_xac_suat.append(xac_suat_1_mau)

        return np.array(ket_qua_xac_suat, dtype=float)

    def predict(self, X):
        """
        Dự đoán nhãn cuối cùng (0, 1 hoặc 2) cho một danh sách các mẫu X.
        Chọn nhãn nào có xác suất bình chọn cao nhất từ K hàng xóm gần nhất.

        Đầu vào (Input):
            - X: Danh sách hoặc ma trận các vector 12 chiều cần dự đoán.
        Đầu ra (Output):
            - numpy.ndarray 1D chứa các nhãn số nguyên (0, 1 hoặc 2) tương ứng.
        """
        ket_qua_nhan = []

        for mau in X:
            vector_thuc = self._chuyen_sang_list_thuc(mau)
            xs = self._tinh_xac_suat_cho_1_mau(vector_thuc)

            p0 = xs[0]  # Xác suất Trái nghĩa
            p1 = xs[1]  # Xác suất Đồng nghĩa
            p2 = xs[2]  # Xác suất Không liên quan

            # So sánh để chọn nhãn có xác suất lớn nhất bằng if / elif / else
            if p0 >= p1 and p0 >= p2:
                nhan_tot_nhat = 0
            elif p1 >= p0 and p1 >= p2:
                nhan_tot_nhat = 1
            else:
                nhan_tot_nhat = 2

            ket_qua_nhan.append(nhan_tot_nhat)

        return np.array(ket_qua_nhan, dtype=int)
