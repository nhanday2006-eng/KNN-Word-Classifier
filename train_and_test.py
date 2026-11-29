# -*- coding: utf-8 -*-
"""
================================================================================
FILE: train_and_test.py
NHIỆM VỤ: Chương trình chính thực hiện quy trình Học máy (Machine Learning Pipeline):
          1. Nạp/Tạo bộ dữ liệu 3000 cặp từ từ dataset_builder.py.
          2. Trích xuất 12 đặc trưng ngôn ngữ học bằng feature_extractor.py.
          3. Chia tập Train (80%) và tập Test (20%), chuẩn hóa bằng StandardScaler.
          4. Huấn luyện mô hình CustomKNN (tự gõ chay trong custom_knn.py,
             KHÔNG dùng KNeighborsClassifier của scikit-learn).
          5. Quét giá trị k từ 1 đến 21 để tìm ra tham số k tối ưu nhất.
          6. In bảng báo cáo đánh giá và xuất 2 đồ thị trực quan ra thư mục plots/.
          7. Lưu toàn bộ mô hình và dữ liệu cần thiết vào models/knn_pipeline.pkl
             để giao diện app_gui.py và bài test qa_tester.py sử dụng.
================================================================================
"""

import os
import sys
import time
import shutil
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")  # Chế độ vẽ đồ thị ngầm ra file ảnh (không bật cửa sổ GUI)
import matplotlib.pyplot as plt
import seaborn as sns

# Chỉ sử dụng scikit-learn cho các bước phụ trợ: chia dữ liệu, chuẩn hóa và chấm điểm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score

from dataset_builder import build_or_load_dataset, LABEL_NAMES
from feature_extractor import WordPairFeatureExtractor
from custom_knn import CustomKNN  # Lớp KNN tự viết chay bằng Python thuần

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


def plot_k_optimization(k_values, accuracies, f1_scores, best_k, best_score, save_path="plots/k_optimization.png"):
    """
    Vẽ và lưu biểu đồ đường cong thể hiện độ chính xác (Accuracy) và điểm F1
    khi thay đổi số lượng hàng xóm k từ 1 đến 21.

    Đầu vào (Input):
        - k_values (list): Danh sách các giá trị k đã thử nghiệm.
        - accuracies (list): Độ chính xác tương ứng với từng k.
        - f1_scores (list): Điểm F1 trung bình tương ứng với từng k.
        - best_k (int): Giá trị k tốt nhất được chọn.
        - best_score (float): Điểm F1 cao nhất đạt được.
        - save_path (str): Đường dẫn file ảnh PNG đầu ra.
    Đầu ra (Output):
        - Lưu file ảnh đồ thị vào đường dẫn save_path.
    """
    thu_muc = os.path.dirname(save_path)
    if thu_muc:
        os.makedirs(thu_muc, exist_ok=True)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    ax.plot(k_values, accuracies, marker="o", color="#58a6ff", linewidth=2.2, markersize=6, label="Accuracy (Độ chính xác)")
    ax.plot(k_values, f1_scores, marker="s", color="#3fb950", linewidth=2.2, markersize=6, linestyle="--", label="Macro F1-Score")

    # Tìm vị trí điểm tối ưu để đánh dấu đỏ trên biểu đồ
    vi_tri_best = k_values.index(best_k)
    best_acc = accuracies[vi_tri_best]
    ax.scatter([best_k], [best_acc], color="#f85149", s=140, zorder=5, edgecolors="#ffffff", linewidth=2)

    if best_acc > 0.88:
        vi_tri_chu_y = best_acc - 0.035
    else:
        vi_tri_chu_y = best_acc + 0.015

    ax.annotate(
        f"Điểm tối ưu k={best_k}\nAcc: {best_acc * 100:.2f}%\nF1: {best_score * 100:.2f}%",
        xy=(best_k, best_acc),
        xytext=(best_k + 1.2, vi_tri_chu_y),
        arrowprops=dict(facecolor="#f85149", shrink=0.08, width=1.5, headwidth=7),
        fontsize=10,
        fontweight="bold",
        color="#ffffff",
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#21262d", edgecolor="#f85149", alpha=0.9)
    )

    ax.set_title(
        "TỐI ƯU HÓA THAM SỐ k TRONG THUẬT TOÁN CustomKNN (12 ĐẶC TRƯNG)\n(Hyperparameter Tuning on 12-Dimensional Feature Space)",
        fontsize=12, fontweight="bold", color="#e6edf3", pad=15
    )
    ax.set_xlabel("Số lượng láng giềng k (Number of Neighbors)", fontsize=11, color="#c9d1d9", labelpad=10)
    ax.set_ylabel("Điểm số Đánh giá (Score)", fontsize=11, color="#c9d1d9", labelpad=10)
    ax.set_xticks(k_values)

    gia_tri_min = min(min(accuracies), min(f1_scores))
    ax.set_ylim([gia_tri_min - 0.05, 1.02])
    ax.grid(True, linestyle=":", alpha=0.3, color="#8b949e")

    legend = ax.legend(frameon=True, facecolor="#21262d", edgecolor="#30363d", fontsize=10)
    for text in legend.get_texts():
        text.set_color("#c9d1d9")

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"[Plot] Đã xuất biểu đồ tối ưu k: {save_path}")


def plot_confusion_matrix(y_true, y_pred, target_names, save_path="plots/confusion_matrix.png"):
    """
    Vẽ và lưu biểu đồ Ma trận nhầm lẫn (Confusion Matrix) thể hiện số lượng cặp từ
    dự đoán đúng và nhầm lẫn giữa 3 nhãn trên tập kiểm thử.

    Đầu vào (Input):
        - y_true: Nhãn thực tế của tập kiểm thử.
        - y_pred: Nhãn do CustomKNN dự đoán.
        - target_names (list): Tên hiển thị của 3 nhãn.
        - save_path (str): Đường dẫn file ảnh PNG đầu ra.
    Đầu ra (Output):
        - Lưu file ảnh ma trận nhầm lẫn vào đường dẫn save_path.
    """
    thu_muc = os.path.dirname(save_path)
    if thu_muc:
        os.makedirs(thu_muc, exist_ok=True)

    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype("float") / cm.sum(axis=1)[:, np.newaxis]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#161b22")

    annot = np.empty_like(cm).astype(str)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    sns.heatmap(
        cm,
        annot=annot,
        fmt="",
        cmap="Blues",
        cbar=True,
        xticklabels=target_names,
        yticklabels=target_names,
        ax=ax,
        linewidths=1.5,
        linecolor="#0d1117"
    )

    ax.set_title(
        "MA TRẬN NHẦM LẪN (CONFUSION MATRIX) - CustomKNN 12-DIMENSIONAL",
        fontsize=12, fontweight="bold", color="#e6edf3", pad=15
    )
    ax.set_xlabel("Nhãn Dự đoán (Predicted Label)", fontsize=10, color="#c9d1d9", labelpad=10)
    ax.set_ylabel("Nhãn Thực tế (Actual Ground Truth)", fontsize=10, color="#c9d1d9", labelpad=10)

    plt.tight_layout()
    plt.savefig(save_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close()
    print(f"[Plot] Đã xuất ma trận nhầm lẫn: {save_path}")


def main():
    """
    Hàm điều khiển toàn bộ quá trình từ xây dựng dữ liệu, trích xuất 12 đặc trưng,
    huấn luyện mô hình CustomKNN, vẽ biểu đồ, lưu file .pkl đến kiểm tra nhanh.

    Đầu vào (Input): Không có.
    Đầu ra (Output): Tạo file mô hình 'models/knn_pipeline.pkl' và 2 biểu đồ trong 'plots/'.
    """
    thoi_gian_bat_dau = time.time()
    print("=" * 70)
    print("  HUẤN LUYỆN THUẬT TOÁN CustomKNN (TỰ CODE PYTHON THUẦN - 12 ĐẶC TRƯNG)")
    print("  Đề tài: Antonym (0) vs Synonym (1) vs Unrelated (2)")
    print("=" * 70)

    # Đường dẫn gốc dự án giúp chạy đúng từ mọi thư mục trên Linux/macOS/Windows
    base_dir = os.path.dirname(os.path.abspath(__file__))

    # Bước 1: Tạo hoặc nạp bộ dữ liệu 3000 cặp từ
    dataset_path = os.path.join(base_dir, "data", "dataset.csv")
    df = build_or_load_dataset(filepath=dataset_path, n_per_class=1000, random_seed=42)

    # Đọc danh sách các cặp từ (word1, word2) và nhãn y tương ứng bằng vòng lặp for
    pairs = []
    so_dong = len(df)
    cot_w1 = df["word1"].astype(str).tolist()
    cot_w2 = df["word2"].astype(str).tolist()
    for i in range(so_dong):
        pairs.append((cot_w1[i], cot_w2[i]))

    y = df["label"].values

    # Bước 2: Khởi tạo và chạy bộ trích xuất 12 đặc trưng thuần Python
    print("\n[Trích xuất đặc trưng] Đang trích xuất 12 đặc trưng ngôn ngữ & hình thái...")
    t_feat = time.time()

    all_words = set()
    for w1, w2 in pairs:
        all_words.add(w1)
        all_words.add(w2)

    extractor = WordPairFeatureExtractor()
    extractor.fit(all_words)

    X = extractor.transform(pairs)
    print(f"[Trích xuất đặc trưng] Hoàn thành trong {time.time() - t_feat:.2f}s! Kích thước ma trận: {X.shape}")

    # Bước 3: Chia tập Train (80% = 2400 cặp) và Test (20% = 600 cặp)
    cac_chi_so = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        cac_chi_so,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    X_train = X[train_indices]
    X_test = X[test_indices]
    y_train = y[train_indices]
    y_test = y[test_indices]

    # Tách danh sách cặp từ chữ cái của tập Train để lưu phục vụ hiển thị hàng xóm trên GUI
    train_pairs = []
    for idx in train_indices:
        train_pairs.append(pairs[idx])

    # Chuẩn hóa 12 cột đặc trưng về cùng một thang đo bằng StandardScaler
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Bước 4: Dùng vòng lặp quét tìm tham số k tối ưu trong các số lẻ từ 1 đến 21
    print("\n[Huấn luyện CustomKNN] Đang quét k từ 1 đến 21 để tìm k tối ưu...")
    k_range = list(range(1, 22, 2))  # 1, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21
    accuracies = []
    f1_scores = []

    best_k = 3
    best_f1 = -1.0
    best_model = None

    for k in k_range:
        # Khởi tạo lớp KNN tự gõ chay bằng Python thuần
        clf = CustomKNN(n_neighbors=k, weights="distance", metric="euclidean")
        clf.fit(X_train_scaled, y_train)
        pred = clf.predict(X_test_scaled)

        acc = accuracy_score(y_test, pred)
        f1 = f1_score(y_test, pred, average="macro")

        accuracies.append(acc)
        f1_scores.append(f1)
        print(f"  + k = {k:2d} | Accuracy = {acc * 100:.2f}% | Macro F1 = {f1 * 100:.2f}%")

        # Chọn k đạt F1 cao nhất (nếu k=1 và k=3 bằng điểm nhau thì ưu tiên k=3 để tránh học vẹt 1 mẫu)
        if f1 > best_f1 or (f1 == best_f1 and best_k == 1 and k >= 3):
            best_f1 = f1
            best_k = k
            best_model = clf

    print(f"\n=> GIÁ TRỊ k TỐI ƯU NHẤT: k = {best_k} (Macro F1 = {best_f1 * 100:.2f}%)")

    # Bước 5: Đánh giá chi tiết mô hình tối ưu trên tập Test
    y_pred = best_model.predict(X_test_scaled)

    target_names = []
    for i in range(3):
        target_names.append(f"{LABEL_NAMES[i]} ({i})")

    report = classification_report(y_test, y_pred, target_names=target_names, digits=4)

    acc_final = accuracy_score(y_test, y_pred)
    prec_final = precision_score(y_test, y_pred, average="macro")
    rec_final = recall_score(y_test, y_pred, average="macro")
    f1_final = f1_score(y_test, y_pred, average="macro")

    print("\n" + "=" * 70)
    print("                     BẢNG BÁO CÁO ĐÁNH GIÁ CHI TIẾT")
    print("=" * 70)
    print(report)
    print(f"Tổng kết: Accuracy = {acc_final * 100:.2f}% | Precision = {prec_final * 100:.2f}% | Recall = {rec_final * 100:.2f}% | F1 = {f1_final * 100:.2f}%")
    print("=" * 70)

    # Bước 6: Xuất 2 biểu đồ báo cáo ra thư mục plots/
    plots_dir = os.path.join(base_dir, "plots")
    os.makedirs(plots_dir, exist_ok=True)
    plot_k_optimization(k_range, accuracies, f1_scores, best_k, best_f1, save_path=os.path.join(plots_dir, "k_optimization.png"))
    plot_confusion_matrix(y_test, y_pred, ["Antonym", "Synonym", "Unrelated"], save_path=os.path.join(plots_dir, "confusion_matrix.png"))

    # Bước 7: Đóng gói mô hình CustomKNN và dữ liệu lưu vào models/knn_pipeline.pkl
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)
    pipeline_data = {
        "model": best_model,
        "scaler": scaler,
        "extractor": extractor,
        "train_pairs": train_pairs,
        "train_labels": y_train,
        "train_features_scaled": X_train_scaled,
        "test_features_scaled": X_test_scaled,
        "test_labels": y_test,
        "best_k": best_k,
        "k_range": k_range,
        "accuracies": accuracies,
        "f1_scores": f1_scores,
        "metrics": {
            "accuracy": acc_final,
            "precision": prec_final,
            "recall": rec_final,
            "f1": f1_final,
            "report_str": report
        },
        "label_names": {
            0: "Antonym (Trái nghĩa)",
            1: "Synonym (Đồng nghĩa)",
            2: "Unrelated (Không liên quan)"
        }
    }

    model_path = os.path.join(models_dir, "knn_pipeline.pkl")
    joblib.dump(pipeline_data, model_path, compress=3)
    print(f"\n[Model] Đã lưu pipeline mô hình CustomKNN 12 chiều vào: {model_path}")
    print(f"[Model] Kích thước file lưu: {os.path.getsize(model_path) / 1024:.1f} KB")

    # Bước 8: Chạy Unit Test kiểm tra nhanh một số cặp từ kinh điển
    print("\n" + "=" * 70)
    print("                  KIỂM TRA NHANH CÁC CẶP TỪ KINH ĐIỂN")
    print("=" * 70)

    unit_tests = [
        ("tall", "short", 0, "Antonym"),
        ("tall", "high", 1, "Synonym"),
        ("tall", "tallish", 1, "Synonym"),
        ("tall", "apple", 2, "Unrelated"),
        ("hot", "cold", 0, "Antonym"),
        ("happy", "glad", 1, "Synonym"),
        ("apple", "car", 2, "Unrelated")
    ]

    all_passed = True
    for w1, w2, exp_lbl, exp_name in unit_tests:
        f_val = extractor.extract_pair_features(w1, w2)
        f_scaled = scaler.transform([f_val])
        pred = best_model.predict(f_scaled)[0]
        prob = best_model.predict_proba(f_scaled)[0]
        passed = (pred == exp_lbl)
        if not passed:
            all_passed = False
        if passed:
            status_str = "PASSED ✓"
        else:
            status_str = "FAILED ✗"
        print(f"  [{status_str}] ({w1:7}, {w2:7}) => Dự đoán: {LABEL_NAMES[pred]:10} (Kỳ vọng: {exp_name:10}) | Conf: {prob[pred]*100:.1f}%")

    if all_passed:
        print("\n>>> TẤT CẢ UNIT TESTS ĐỀU ĐẠT CHUẨN 100%! <<<")
    else:
        print("\n>>> CẢNH BÁO: CÓ UNIT TEST CHƯA ĐẠT! <<<")

    # Dọn dẹp thư mục bộ nhớ đệm __pycache__
    for root, dirs, files in os.walk(base_dir):
        for d in dirs:
            if d == "__pycache__":
                shutil.rmtree(os.path.join(root, d), ignore_errors=True)

    print(f"\n>>> HOÀN THÀNH XUẤT SẮC TRONG: {time.time() - thoi_gian_bat_dau:.2f} GIÂY! <<<")


if __name__ == "__main__":
    main()
