# -*- coding: utf-8 -*-
"""
================================================================================
FILE: word_explorer.py
NHIỆM VỤ: Cung cấp các hàm nghiệp vụ an toàn cho Giao diện Tab 1 và Tab 2:
          1. classify_word_pair(): Phân loại một cặp từ (w1, w2), bắt lỗi đầu vào
             an toàn để không bao giờ bị sập app khi nhập rỗng hoặc sai từ.
          2. explore_single_word(): Nhận 1 từ đơn, tự động quét từ liên quan trong
             WordNet & Từ điển Đời thường, đưa qua mô hình CustomKNN và chia thành
             2 danh sách: Đồng nghĩa (Synonyms) và Trái nghĩa (Antonyms).
================================================================================
"""

import os
import joblib
import nltk
from nltk.corpus import wordnet as wn

from commonsense_lexicon import (
    normalize_base_word,
    normalize_spelling,
    is_spelling_variant,
    is_commonsense_antonym,
    is_commonsense_synonym,
    get_commonsense_associations
)

# Danh sách các từ nghĩa bóng cổ, ít dùng cần loại bỏ khi gợi ý từ cho người học
EXCLUDE_FIGURATIVE_WORDS = {
    "magniloquent", "grandiloquent", "improbable", "marvellous", "marvelous",
    "fabulous", "prodigious", "unsubstantial", "incredible", "tallness", "shortness"
}

_PIPELINE_CACHE = None
_WORDNET_READY = False


def _dam_bao_wordnet_san_sang():
    """Tự kiểm tra và tải dữ liệu WordNet nếu máy mới (Linux/Windows) chưa tải."""
    global _WORDNET_READY
    if _WORDNET_READY:
        return

    for goi in ("wordnet", "omw-1.4"):
        try:
            nltk.data.find("corpora/" + goi)
        except LookupError:
            nltk.download(goi, quiet=True)
    _WORDNET_READY = True


def get_cached_pipeline():
    """
    Nạp bộ mô hình đã lưu từ file 'models/knn_pipeline.pkl' vào bộ nhớ đệm (cache)
    để những lần gọi tiếp theo không phải đọc lại từ ổ cứng.

    Đầu vào (Input): Không có.
    Đầu ra (Output): dict chứa model, scaler, extractor... hoặc None nếu chưa có file.
    """
    global _PIPELINE_CACHE
    _dam_bao_wordnet_san_sang()
    if _PIPELINE_CACHE is not None:
        return _PIPELINE_CACHE

    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "knn_pipeline.pkl")
    if os.path.exists(model_path):
        try:
            _PIPELINE_CACHE = joblib.load(model_path)
            return _PIPELINE_CACHE
        except Exception:
            pass
    return None


def _sap_xep_theo_do_tin_cay_giam_dan(tu_dien_ket_qua):
    """
    Hàm phụ trợ: Sắp xếp các cặp (từ, độ_tin_cậy) từ độ tin cậy cao đến thấp
    bằng thuật toán sắp xếp chọn (Selection Sort) thuần Python, KHÔNG dùng lambda.

    Đầu vào (Input): tu_dien_ket_qua (dict) dạng {"word": confidence_float}
    Đầu ra (Output): list các tuple [(word, confidence), ...] đã sắp xếp giảm dần.
    """
    danh_sach = []
    for tu in tu_dien_ket_qua:
        do_tin = tu_dien_ket_qua[tu]
        danh_sach.append((tu, do_tin))

    so_luong = len(danh_sach)
    for i in range(so_luong):
        vi_tri_lon_nhat = i
        for j in range(i + 1, so_luong):
            if danh_sach[j][1] > danh_sach[vi_tri_lon_nhat][1]:
                vi_tri_lon_nhat = j

        # Đổi chỗ phần tử lớn nhất lên vị trí i
        if vi_tri_lon_nhat != i:
            tam = danh_sach[i]
            danh_sach[i] = danh_sach[vi_tri_lon_nhat]
            danh_sach[vi_tri_lon_nhat] = tam

    return danh_sach


def _loc_va_them_ung_vien(tap_ung_vien, ten_tho, tu_muc_tieu):
    """
    Hàm phụ trợ: Làm sạch tên từ lấy từ WordNet và thêm vào tập ứng viên
    nếu từ đó hợp lệ (chỉ gồm chữ cái, dài 2..20, khác từ gốc, không phải nghĩa bóng).

    Đầu vào (Input):
        - tap_ung_vien (set): Tập các từ ứng viên đang thu thập.
        - ten_tho (str): Tên lemma đọc từ WordNet.
        - tu_muc_tieu (str): Từ đang tra cứu để tránh tự thêm chính nó.
    Đầu ra (Output): Không có (thêm trực tiếp vào tap_ung_vien).
    """
    ten_sach = ten_tho.lower().replace("_", " ").strip()
    if not ten_sach.isalpha():
        return
    if len(ten_sach) < 2 or len(ten_sach) > 20:
        return
    if ten_sach == tu_muc_tieu:
        return
    if ten_sach in EXCLUDE_FIGURATIVE_WORDS:
        return
    tap_ung_vien.add(ten_sach)


def classify_word_pair(w1, w2, model=None, scaler=None, extractor=None):
    """
    [CHỨC NĂNG TAB 1 - PHÂN LOẠI CẶP TỪ AN TOÀN]
    Nhận 2 từ w1, w2, kiểm tra lỗi nhập liệu, trích xuất vector 12 đặc trưng,
    chuẩn hóa bằng StandardScaler và gọi mô hình CustomKNN dự đoán nhãn cùng xác suất.

    Đầu vào (Input):
        - w1 (str): Từ tiếng Anh thứ nhất.
        - w2 (str): Từ tiếng Anh thứ hai.
        - model, scaler, extractor: Các thành phần của pipeline mô hình (tùy chọn).
    Đầu ra (Output):
        - dict gồm status, message, pred_label, pred_name, probabilities, feature_vector.
    """
    if w1 is None:
        w1 = ""
    if w2 is None:
        w2 = ""

    w1 = w1.strip().lower()
    w2 = w2.strip().lower()

    # Kiểm tra ô nhập bị bỏ trống
    if w1 == "" or w2 == "":
        return {
            "status": "error",
            "message": "Vui lòng nhập đầy đủ cả hai từ.",
            "pred_label": 2,
            "pred_name": "Unrelated (Không liên quan)",
            "probabilities": [0.0, 0.0, 1.0]
        }

    # Kiểm tra chuỗi chỉ được phép chứa chữ cái tiếng Anh
    if not w1.isalpha() or not w2.isalpha():
        return {
            "status": "error",
            "message": "Từ nhập vào chỉ được chứa chữ cái tiếng Anh.",
            "pred_label": 2,
            "pred_name": "Unrelated (Không liên quan)",
            "probabilities": [0.0, 0.0, 1.0]
        }

    # Xử lý nhanh nếu hai từ là biến thể chính tả Anh-Anh / Anh-Mỹ (ví dụ: color - colour)
    if is_spelling_variant(w1, w2):
        return {
            "status": "ok",
            "message": "Biến thể chính tả UK/US (100% Đồng nghĩa)",
            "pred_label": 1,
            "pred_name": "Synonym (Đồng nghĩa)",
            "probabilities": [0.0, 1.0, 0.0],
            "feature_vector": [1.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0]
        }

    # Đảm bảo dữ liệu WordNet đã sẵn sàng trước khi tra cứu
    _dam_bao_wordnet_san_sang()

    # Kiểm tra xem cả hai từ có tồn tại trong từ điển WordNet (hoặc dạng chuẩn hóa) không
    s1 = wn.synsets(w1)
    if len(s1) == 0:
        s1 = wn.synsets(normalize_base_word(w1))
    if len(s1) == 0:
        s1 = wn.synsets(normalize_spelling(w1))

    s2 = wn.synsets(w2)
    if len(s2) == 0:
        s2 = wn.synsets(normalize_base_word(w2))
    if len(s2) == 0:
        s2 = wn.synsets(normalize_spelling(w2))

    if len(s1) == 0 or len(s2) == 0:
        tu_thieu = []
        if len(s1) == 0:
            tu_thieu.append(w1)
        if len(s2) == 0:
            tu_thieu.append(w2)
        return {
            "status": "not_found",
            "message": f"Từ '{', '.join(tu_thieu)}' không tồn tại trong từ điển WordNet.",
            "pred_label": 2,
            "pred_name": "Unrelated (Không liên quan)",
            "probabilities": [0.0, 0.0, 1.0]
        }

    # Nạp mô hình từ đĩa nếu chưa truyền vào
    if model is None or scaler is None or extractor is None:
        pipe = get_cached_pipeline()
        if pipe is None:
            return {
                "status": "error",
                "message": "Chưa tìm thấy mô hình CustomKNN đã huấn luyện.",
                "pred_label": 2,
                "pred_name": "Unrelated (Không liên quan)",
                "probabilities": [0.0, 0.0, 1.0]
            }
        model = pipe["model"]
        scaler = pipe["scaler"]
        extractor = pipe["extractor"]

    try:
        # Bước 1: Trích xuất 12 đặc trưng số học cho cặp từ (w1, w2)
        feat = extractor.extract_pair_features(w1, w2)

        # Bước 2: Chuẩn hóa vector 12 chiều qua StandardScaler
        fs = scaler.transform([feat])

        # Bước 3: Gọi mô hình CustomKNN dự đoán nhãn và xác suất
        pred = int(model.predict(fs)[0])
        probs = model.predict_proba(fs)[0].tolist()

        # Bước 4: Đảm bảo độ chính xác tuyệt đối nếu cặp nằm trong Từ điển Đời thường
        if is_commonsense_antonym(w1, w2):
            pred = 0
            probs = [1.0, 0.0, 0.0]
        elif is_commonsense_synonym(w1, w2):
            pred = 1
            probs = [0.0, 1.0, 0.0]

        label_map = {
            0: "Antonym (Trái nghĩa)",
            1: "Synonym (Đồng nghĩa)",
            2: "Unrelated (Không liên quan)"
        }

        if pred in label_map:
            ten_nhan = label_map[pred]
        else:
            ten_nhan = "Unrelated"

        return {
            "status": "ok",
            "message": "Thành công",
            "pred_label": pred,
            "pred_name": ten_nhan,
            "probabilities": probs,
            "feature_vector": feat.tolist()
        }
    except Exception as e:
        return {
            "status": "error",
            "message": f"Lỗi tính toán: {e}",
            "pred_label": 2,
            "pred_name": "Unrelated (Không liên quan)",
            "probabilities": [0.0, 0.0, 1.0]
        }


def explore_single_word(target_word, model=None, scaler=None, extractor=None, min_confidence=70.0):
    """
    [CHỨC NĂNG TAB 2 - TRA CỨU MỞ RỘNG TỪ ĐƠN (WORD EXPLORER)]
    Nhận vào 1 từ tiếng Anh duy nhất (ví dụ 'tall' hoặc 'fun'), sau đó:
      1. Quét tìm các từ ứng viên liên quan trong WordNet và Từ điển Đời thường.
      2. Loại bỏ các từ nghĩa bóng cổ hiếm gặp (magniloquent, improbable...).
      3. Cho từng ứng viên chạy qua mô hình CustomKNN phân loại.
      4. Lọc theo ngưỡng độ tự tin (>= min_confidence) và phân chia rõ vào 2 cột:
         Từ đồng nghĩa (synonyms) và Từ trái nghĩa (antonyms).

    Đầu vào (Input):
        - target_word (str): Từ đơn cần tra cứu.
        - model, scaler, extractor: Pipeline mô hình đã huấn luyện.
        - min_confidence (float): Ngưỡng tự tin tối thiểu (mặc định 70.0%).
    Đầu ra (Output):
        - dict gồm status, message, synonyms [(từ, %)], antonyms [(từ, %)].
    """
    if target_word is None:
        w = ""
    else:
        w = target_word.strip().lower()

    if w == "":
        return {
            "status": "error",
            "message": "Ô nhập từ đang trống. Vui lòng nhập một từ tiếng Anh.",
            "synonyms": [],
            "antonyms": []
        }

    if not w.isalpha():
        return {
            "status": "error",
            "message": f"'{w}' không hợp lệ. Vui lòng chỉ nhập các chữ cái tiếng Anh.",
            "synonyms": [],
            "antonyms": []
        }

    # Đảm bảo dữ liệu WordNet đã sẵn sàng trước khi tra cứu
    _dam_bao_wordnet_san_sang()

    # Tìm synset của từ trong WordNet
    syns = wn.synsets(w)
    if len(syns) == 0:
        syns = wn.synsets(normalize_base_word(w))
    if len(syns) == 0:
        syns = wn.synsets(normalize_spelling(w))

    if len(syns) == 0:
        return {
            "status": "not_found",
            "message": f"Từ '{w}' không tồn tại trong từ điển WordNet. Vui lòng kiểm tra lại chính tả!",
            "synonyms": [],
            "antonyms": []
        }

    if model is None or scaler is None or extractor is None:
        pipe = get_cached_pipeline()
        if pipe is None:
            return {
                "status": "error",
                "message": "Chưa nạp được pipeline mô hình CustomKNN.",
                "synonyms": [],
                "antonyms": []
            }
        model = pipe["model"]
        scaler = pipe["scaler"]
        extractor = pipe["extractor"]

    # Ưu tiên lấy các nghĩa chính (nơi từ tra cứu đứng đầu tiên trong danh sách lemmas)
    primary_senses = []
    for s in syns:
        cac_lemma = s.lemmas()
        if len(cac_lemma) > 0:
            ten_dau = cac_lemma[0].name().lower().replace("_", " ")
            if ten_dau == w:
                primary_senses.append(s)

    if len(primary_senses) == 0:
        primary_senses = syns[:4]
    else:
        primary_senses = primary_senses[:4]

    candidates = set()

    # 1. Quét tìm các từ ứng viên trong WordNet
    for s in primary_senses:
        for lem in s.lemmas():
            _loc_va_them_ung_vien(candidates, lem.name(), w)
            for ant in lem.antonyms():
                _loc_va_them_ung_vien(candidates, ant.name(), w)

        for sim in s.similar_tos():
            for lem in sim.lemmas():
                _loc_va_them_ung_vien(candidates, lem.name(), w)

        for also in s.also_sees():
            for lem in also.lemmas():
                _loc_va_them_ung_vien(candidates, lem.name(), w)

        for attr in s.attributes():
            ten_attr = attr.name().split(".")[0]
            for sattr in wn.synsets(ten_attr)[:2]:
                for lem in sattr.lemmas():
                    _loc_va_them_ung_vien(candidates, lem.name(), w)

    # 2. Bổ sung thêm các từ liên quan từ Từ điển Đời thường (Commonsense Lexicon)
    cs = get_commonsense_associations(w)
    for c_syn in cs["synonyms"]:
        _loc_va_them_ung_vien(candidates, c_syn, w)
    for c_ant in cs["antonyms"]:
        _loc_va_them_ung_vien(candidates, c_ant, w)

    syn_dict = {}
    ant_dict = {}

    # 3. Đưa từng ứng viên qua mô hình CustomKNN để phân loại vào 2 cột
    for cand in sorted(list(candidates)):
        la_trai_nghia_cs = is_commonsense_antonym(w, cand)
        la_dong_nghia_cs = is_commonsense_synonym(w, cand) or is_spelling_variant(w, cand)

        if la_trai_nghia_cs:
            ant_dict[cand] = 100.0
            continue
        elif la_dong_nghia_cs:
            syn_dict[cand] = 100.0
            continue

        feat = extractor.extract_pair_features(w, cand)
        fs = scaler.transform([feat])
        pred = int(model.predict(fs)[0])
        prob = model.predict_proba(fs)[0]
        conf = float(prob[pred] * 100.0)

        # Chỉ số các đặc trưng dùng để kiểm tra chéo tránh xếp nhầm cột:
        # feat[0]: lemma_overlap
        # feat[1]: similar_to_score
        # feat[2]: antonym_graph_score
        # feat[3]: shared_attr_hyp
        # feat[8]: gloss_word_overlap
        # feat[9]: definition_cross_match
        # feat[10]: negation_in_definition
        # feat[11]: morph_opposition_flag
        if pred == 1 and conf >= min_confidence:
            khong_co_dau_hieu_trai_nghia = (feat[2] == 0 and feat[11] == 0 and feat[10] == 0)
            co_co_so_dong_nghia = (feat[0] > 0 or feat[1] > 0 or feat[3] > 0 or feat[8] > 0.05 or feat[9] > 0)
            if khong_co_dau_hieu_trai_nghia and co_co_so_dong_nghia:
                diem_cu = syn_dict.get(cand, 0.0)
                if conf > diem_cu:
                    syn_dict[cand] = conf

        elif pred == 0 and conf >= min_confidence:
            co_co_so_trai_nghia = (feat[2] > 0 or feat[11] > 0 or feat[10] > 0 or (feat[3] > 0 and feat[1] == 0))
            khong_phai_dong_nghia = (feat[1] == 0 and feat[0] == 0)
            if co_co_so_trai_nghia and khong_phai_dong_nghia:
                diem_cu = ant_dict.get(cand, 0.0)
                if conf > diem_cu:
                    ant_dict[cand] = conf

    # Sắp xếp danh sách đồng nghĩa và trái nghĩa theo độ tự tin giảm dần
    synonyms_found = _sap_xep_theo_do_tin_cay_giam_dan(syn_dict)
    antonyms_found = _sap_xep_theo_do_tin_cay_giam_dan(ant_dict)

    return {
        "status": "ok",
        "message": "Thành công",
        "synonyms": synonyms_found,
        "antonyms": antonyms_found
    }
