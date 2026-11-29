# -*- coding: utf-8 -*-
"""
================================================================================
FILE: feature_extractor.py
NHIỆM VỤ: Chuyển đổi mỗi cặp từ tiếng Anh (word1, word2) thành một vector
          gồm đúng 12 con số (12 đặc trưng ngôn ngữ học & hình thái) để
          thuật toán CustomKNN có thể tính khoảng cách Euclidean.
          Toàn bộ mã nguồn viết bằng vòng lặp for và if/else cơ bản của Python thuần,
          KHÔNG dùng TF-IDF hay TruncatedSVD.
================================================================================
"""

import sys
from difflib import SequenceMatcher
import numpy as np
from nltk.corpus import wordnet as wn

from commonsense_lexicon import (
    normalize_base_word,
    normalize_spelling,
    is_spelling_variant,
    is_commonsense_antonym,
    is_commonsense_synonym,
    get_commonsense_associations
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Danh sách các tiền tố mang nghĩa phủ định phổ biến trong tiếng Anh
TIEN_TO_PHU_DINH = (
    "un", "in", "im", "ir", "il", "dis", "non", "ab", "de", "anti", "mis", "counter"
)

# Danh sách các từ nối (stop-words) không mang nhiều nghĩa khi so sánh định nghĩa
TU_NOI_CO_BAN = {
    "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "by",
    "is", "are", "was", "were", "be", "been", "being", "or", "and", "as",
    "that", "which", "who", "from", "into", "about", "than", "it", "its",
    "this", "these", "those", "having", "have", "has", "do", "does"
}

# Các từ mang ý nghĩa phủ định / đối lập trong câu định nghĩa từ điển
TU_PHU_DINH_TRONG_NGHIA = {
    "not", "no", "never", "without", "lack", "lacking", "opposite",
    "contrary", "unlike", "absence", "free", "less"
}


def check_morphological_opposition(w1, w2):
    """
    [ĐẶC TRƯNG SỐ 12 - ĐỐI LẬP HÌNH THÁI HỌC]
    Kiểm tra xem hai từ có đối lập nhau bằng cách thêm tiền tố phủ định
    (ví dụ: happy - unhappy, legal - illegal, visible - invisible)
    hoặc đổi hậu tố -ful / -less (ví dụ: useful - useless) hay không.

    Đầu vào (Input):
        - w1 (str): Từ thứ nhất.
        - w2 (str): Từ thứ hai.
    Đầu ra (Output):
        - float: Trả về 1.0 nếu phát hiện đối lập hình thái, ngược lại trả về 0.0.
    """
    tu1 = normalize_base_word(w1.lower().strip())
    tu2 = normalize_base_word(w2.lower().strip())

    # Xác định từ nào dài hơn và từ nào ngắn hơn để so sánh tiền tố
    if len(tu1) >= len(tu2):
        tu_dai = tu1
        tu_ngan = tu2
    else:
        tu_dai = tu2
        tu_ngan = tu1

    # 1. Kiểm tra tiền tố phủ định ở đầu từ dài
    for tien_to in TIEN_TO_PHU_DINH:
        if tu_dai.startswith(tien_to):
            # Cắt bỏ phần tiền tố để lấy phần gốc còn lại
            phan_con_lai = tu_dai[len(tien_to):]
            if phan_con_lai == tu_ngan:
                return 1.0
            # Nếu độ dài >= 3 và giống từ ngắn trên 85% (xử lý biến âm nhẹ)
            if len(phan_con_lai) >= 3:
                ti_le_giong = SequenceMatcher(None, phan_con_lai, tu_ngan).ratio()
                if ti_le_giong >= 0.85:
                    return 1.0

    # 2. Kiểm tra cặp hậu tố đối lập '-ful' và '-less' (ví dụ: useful - useless)
    if tu1.endswith("ful") and tu2.endswith("less"):
        goc1 = tu1[:-3]  # Bỏ 'ful'
        goc2 = tu2[:-4]  # Bỏ 'less'
        if goc1 == goc2:
            return 1.0
    elif tu1.endswith("less") and tu2.endswith("ful"):
        goc1 = tu1[:-4]
        goc2 = tu2[:-3]
        if goc1 == goc2:
            return 1.0
    elif tu_dai.endswith("less") and tu_dai[:-4] == tu_ngan:
        # Trường hợp ghép trực tiếp: care - careless
        return 1.0

    return 0.0


class WordPairFeatureExtractor:
    """
    Lớp trích xuất đúng 12 đặc trưng ngôn ngữ học & hình thái cho cặp từ (w1, w2).
    Toàn bộ việc phân tích dựa trên từ điển WordNet, phân tích câu định nghĩa thuần Python
    và Từ điển Đời thường (Commonsense Lexicon).
    """

    def __init__(self):
        """
        Hàm khởi tạo bộ trích xuất đặc trưng.

        Đầu vào (Input): Không có.
        Đầu ra (Output): Khởi tạo bộ nhớ đệm info_cache rỗng.
        """
        self.info_cache = {}

    def _lay_tap_tu_trong_dinh_nghia(self, word):
        """
        Tách các câu định nghĩa (definition) và ví dụ (examples) của từ trong WordNet
        thành hai phần:
          1. Tập hợp các từ khóa nội dung đã lọc bỏ stop-words (dùng tính độ trùng lặp).
          2. Danh sách các câu định nghĩa viết thường (dùng kiểm tra từ chéo và từ phủ định).

        Đầu vào (Input): word (str) - Từ cần tra định nghĩa.
        Đầu ra (Output): Tuple (tap_tu_khoa (set), danh_sach_cau_nghia (list)).
        """
        w_goc = normalize_base_word(word.lower().strip())
        w_my = normalize_spelling(w_goc)

        # Tìm các synset phổ biến đầu tiên của từ (tối đa 4 nghĩa đầu)
        cac_synset = wn.synsets(w_my)[:4]
        if len(cac_synset) == 0:
            cac_synset = wn.synsets(word.lower().strip())[:4]

        tap_tu_khoa = set()
        danh_sach_cau_nghia = []

        for syn in cac_synset:
            cau_nghia = syn.definition().lower()
            danh_sach_cau_nghia.append(cau_nghia)

            # Tách câu định nghĩa thành các từ đơn lẻ và làm sạch dấu câu
            cac_tu_tho = cau_nghia.split()
            for tu_tho in cac_tu_tho:
                tu_sach = tu_tho.strip(".,;:!?\"'()-")
                if len(tu_sach) >= 2 and tu_sach.isalpha():
                    if tu_sach not in TU_NOI_CO_BAN:
                        tap_tu_khoa.add(tu_sach)

            # Xét thêm tối đa 2 câu ví dụ của mỗi synset
            cac_vi_du = syn.examples()[:2]
            for vi_du in cac_vi_du:
                vd_thuong = vi_du.lower()
                for tu_tho in vd_thuong.split():
                    tu_sach = tu_tho.strip(".,;:!?\"'()-")
                    if len(tu_sach) >= 2 and tu_sach.isalpha():
                        if tu_sach not in TU_NOI_CO_BAN:
                            tap_tu_khoa.add(tu_sach)

        return tap_tu_khoa, danh_sach_cau_nghia

    def fit(self, words_iterable):
        """
        Nạp trước thông tin WordNet cho toàn bộ danh sách từ trong tập huấn luyện
        để tăng tốc độ lúc trích xuất đặc trưng hàng loạt.

        Đầu vào (Input): words_iterable - Tập hợp các từ xuất hiện trong tập train.
        Đầu ra (Output): Trả về chính đối tượng extractor (self).
        """
        for tu in words_iterable:
            if tu is not None:
                tu_sach = str(tu).lower().strip()
                if tu_sach != "":
                    self.get_word_info(tu_sach)
        return self

    def get_word_info(self, word):
        """
        Quét WordNet và Từ điển đời thường để thu thập toàn bộ thông tin ngữ nghĩa
        của 1 từ (synsets, lemmas, similar_tos, antonyms trực tiếp & bắc cầu 2 bước,
        hypernyms/attributes, lexnames, từ loại POS, từ khóa định nghĩa).

        Đầu vào (Input): word (str) - Từ tiếng Anh cần phân tích.
        Đầu ra (Output): dict chứa đầy đủ các thông tin vừa quét được của từ đó.
        """
        tu_goc = word.lower().strip()
        tu_chuan_hoa = normalize_base_word(tu_goc)
        tu_chinh_ta_us = normalize_spelling(tu_chuan_hoa)

        khoa_cache = tu_goc + ":" + tu_chinh_ta_us
        if khoa_cache in self.info_cache:
            return self.info_cache[khoa_cache]

        # Bước 1: Gom tất cả synset của từ gốc và các dạng đã chuẩn hóa
        tu_dien_synset = {}
        cac_dang_tra = [tu_goc, tu_chuan_hoa, tu_chinh_ta_us]
        for tu_tra in cac_dang_tra:
            for syn in wn.synsets(tu_tra):
                tu_dien_synset[syn.name()] = syn

        # Bước 2: Thử tìm biến thể hình thái qua WordNet morphy (verb, noun, adj)
        cac_loai_tu = (wn.VERB, wn.NOUN, wn.ADJ)
        for loai in cac_loai_tu:
            try:
                tu_morphy = wn.morphy(tu_goc, loai)
                if tu_morphy is not None and tu_morphy not in cac_dang_tra:
                    for syn in wn.synsets(tu_morphy):
                        tu_dien_synset[syn.name()] = syn
            except Exception:
                pass

        # Bước 3: Thử cắt các hậu tố phổ biến (-ing, -ed, -ly, -ness)
        for hau_to in ("ing", "ed", "ly", "ness"):
            if tu_goc.endswith(hau_to) and len(tu_goc) > len(hau_to) + 2:
                phan_than = tu_goc[:-len(hau_to)]
                for loai in cac_loai_tu:
                    try:
                        tu_morphy = wn.morphy(phan_than, loai)
                        if tu_morphy is not None:
                            for syn in wn.synsets(tu_morphy):
                                tu_dien_synset[syn.name()] = syn
                    except Exception:
                        pass
                # Thử thêm lại chữ 'e' ở cuối (ví dụ: boring -> bor -> bore)
                if phan_than.endswith("e") or tu_goc.endswith("ing"):
                    if phan_than.endswith("e"):
                        than_co_e = phan_than
                    else:
                        than_co_e = phan_than + "e"
                    for syn in wn.synsets(than_co_e):
                        tu_dien_synset[syn.name()] = syn

        # Chuyển sang danh sách và ưu tiên tối đa 5 nghĩa phổ biến đầu tiên
        tat_ca_synsets = list(tu_dien_synset.values())
        synsets_chinh = tat_ca_synsets[:5]

        # Bước 4: Gom toàn bộ Lemmas (từ đồng nghĩa cùng synset)
        tap_lemmas = set()
        for syn in tat_ca_synsets:
            for lem in syn.lemmas():
                ten_sach = lem.name().lower().replace("_", " ")
                tap_lemmas.add(ten_sach)
        tap_lemmas.add(tu_goc)
        tap_lemmas.add(tu_chuan_hoa)
        tap_lemmas.add(tu_chinh_ta_us)

        # Bước 5: Gom các synset liên kết vệ tinh similar_tos() và also_sees() (quan trọng với Tính từ)
        tap_similar_syns = set()
        for syn in tat_ca_synsets:
            for st in syn.similar_tos():
                tap_similar_syns.add(st)
            for asyn in syn.also_sees():
                tap_similar_syns.add(asyn)

        tap_similar_lemmas = set()
        for syn in tap_similar_syns:
            for lem in syn.lemmas():
                ten_sach = lem.name().lower().replace("_", " ")
                tap_similar_lemmas.add(ten_sach)

        # Bước 6: Gom từ trái nghĩa trực tiếp trong WordNet (antonyms)
        tap_trai_nghia_truc_tiep = set()
        for syn in tat_ca_synsets:
            for lem in syn.lemmas():
                for ant in lem.antonyms():
                    ten_ant = ant.name().lower().replace("_", " ")
                    tap_trai_nghia_truc_tiep.add(ten_ant)

        # Bước 7: Gom họ từ phái sinh (derivationally_related_forms) và trái nghĩa qua phái sinh
        tap_phai_sinh_lemmas = set()
        tap_phai_sinh_antonyms = set()
        for syn in tat_ca_synsets:
            for lem in syn.lemmas():
                for drf in lem.derivationally_related_forms():
                    ten_drf = drf.name().lower().replace("_", " ")
                    tap_phai_sinh_lemmas.add(ten_drf)
                    for ant in drf.antonyms():
                        tap_phai_sinh_antonyms.add(ant.name().lower().replace("_", " "))
                    # Gom thêm các tính từ vệ tinh của từ phái sinh
                    syn_drf = drf.synset()
                    for sim in syn_drf.similar_tos():
                        for sl in sim.lemmas():
                            tap_phai_sinh_lemmas.add(sl.name().lower().replace("_", " "))

        # Bước 8: Gom trái nghĩa bắc cầu 2 bước (lấy antonyms của các từ trong similar_tos)
        tap_trai_nghia_bac_cau = set()
        for syn in tap_similar_syns:
            for lem in syn.lemmas():
                for ant in lem.antonyms():
                    tap_trai_nghia_bac_cau.add(ant.name().lower().replace("_", " "))

        # Bước 9: Lấy danh sách đồng nghĩa/trái nghĩa từ Từ điển Đời thường
        cs = get_commonsense_associations(tu_goc)

        # Bước 10: Gom thuộc tính chung (attributes) và từ cấp trên 2 tầng (hypernyms)
        tap_khai_niem_cha = set()
        for syn in tat_ca_synsets:
            for attr in syn.attributes():
                tap_khai_niem_cha.add(attr.name())
            for hyp in syn.hypernyms():
                tap_khai_niem_cha.add(hyp.name())
                for hyp_cap2 in hyp.hypernyms():
                    tap_khai_niem_cha.add(hyp_cap2.name())

        # Bước 11: Lấy danh sách tên trường từ vựng (lexnames) và từ loại (POS)
        tap_lexnames = set()
        tap_pos = set()
        for syn in synsets_chinh:
            tap_lexnames.add(syn.lexname())
            loai = syn.pos()
            if loai == "a" or loai == "s":
                tap_pos.add("a")  # Gộp tính từ 'a' và tính từ vệ tinh 's' thành một
            else:
                tap_pos.add(loai)

        # Bước 12: Lấy tên của các synset để dùng kiểm tra giao/hợp nhanh
        ds_ten_synset = []
        for syn in tat_ca_synsets:
            ds_ten_synset.append(syn.name())

        ds_ten_synset_chinh = []
        for syn in synsets_chinh:
            ds_ten_synset_chinh.append(syn.name())

        ds_ten_similar_syn = []
        for syn in tap_similar_syns:
            ds_ten_similar_syn.append(syn.name())

        # Bước 13: Lấy tập từ khóa định nghĩa và danh sách câu định nghĩa
        tap_tu_gloss, ds_cau_nghia = self._lay_tap_tu_trong_dinh_nghia(tu_goc)

        # Đóng gói toàn bộ vào dictionary và lưu vào cache
        info = {
            "synset_names": ds_ten_synset,
            "primary_synset_names": ds_ten_synset_chinh,
            "lemmas": tap_lemmas,
            "similar_synset_names": ds_ten_similar_syn,
            "similar_lemmas": tap_similar_lemmas,
            "antonyms": tap_trai_nghia_truc_tiep,
            "derivational_lemmas": tap_phai_sinh_lemmas,
            "derivational_antonyms": tap_phai_sinh_antonyms,
            "cluster_antonyms": tap_trai_nghia_bac_cau,
            "cs_synonyms": cs["synonyms"],
            "cs_antonyms": cs["antonyms"],
            "concepts": tap_khai_niem_cha,
            "lexnames": tap_lexnames,
            "poses": tap_pos,
            "gloss_words": tap_tu_gloss,
            "definitions": ds_cau_nghia
        }
        self.info_cache[khoa_cache] = info
        return info

    def _tinh_ti_le_giao_nhau_jaccard(self, tap1, tap2):
        """
        Hàm phụ trợ: Tính tỷ lệ giống nhau Jaccard giữa 2 tập hợp = |tap1 & tap2| / |tap1 | tap2|.

        Đầu vào (Input): tap1 (set), tap2 (set)
        Đầu ra (Output): float từ 0.0 đến 1.0
        """
        tap_hop = tap1 | tap2
        if len(tap_hop) == 0:
            return 0.0
        tap_giao = tap1 & tap2
        return float(len(tap_giao)) / float(len(tap_hop))

    def _co_giao_nhau(self, tap1, tap2):
        """
        Hàm phụ trợ: Kiểm tra 2 tập hợp có ít nhất 1 phần tử chung không.

        Đầu vào (Input): tap1 (set), tap2 (set)
        Đầu ra (Output): bool (True nếu có ít nhất 1 phần tử chung)
        """
        for phan_tu in tap1:
            if phan_tu in tap2:
                return True
        return False

    def _kiem_tra_tu_trong_dinh_nghia(self, tu_can_tim, tu_can_tim_goc, danh_sach_cau_nghia):
        """
        Kiểm tra xem từ này có được nhắc tới trong câu định nghĩa của từ kia không,
        và có đi kèm với từ mang nghĩa phủ định (ví dụ 'not tall') hay không.

        Đầu vào (Input):
            - tu_can_tim (str): Từ thứ nhất.
            - tu_can_tim_goc (str): Dạng gốc chuẩn hóa của từ thứ nhất.
            - danh_sach_cau_nghia (list): Các câu định nghĩa của từ thứ hai.
        Đầu ra (Output):
            - Tuple (co_xuat_hien (bool), co_phu_dinh (bool)).
        """
        co_xuat_hien = False
        co_phu_dinh = False

        for cau in danh_sach_cau_nghia:
            # Tách câu thành các từ để kiểm tra chính xác từng từ một
            cac_tu = []
            for tu_tho in cau.split():
                tu_sach = tu_tho.strip(".,;:!?\"'()-")
                if tu_sach != "":
                    cac_tu.append(tu_sach)

            # Kiểm tra xem tu_can_tim có mặt trong danh sách từ của câu không
            co_tu_trong_cau = False
            if tu_can_tim in cac_tu or tu_can_tim_goc in cac_tu:
                co_tu_trong_cau = True
                co_xuat_hien = True

            # Nếu từ có mặt trong câu, kiểm tra xem câu đó có từ phủ định không
            if co_tu_trong_cau:
                for tu in cac_tu:
                    if tu in TU_PHU_DINH_TRONG_NGHIA:
                        co_phu_dinh = True
                        break

        return co_xuat_hien, co_phu_dinh

    def extract_pair_features(self, w1, w2):
        """
        [HÀM TRÍCH XUẤT 12 ĐẶC TRƯNG CHÍNH]
        Biến đổi cặp từ tiếng Anh (w1, w2) thành mảng 12 con số (float32).

        Danh sách 12 đặc trưng:
          1. lemma_overlap          (Chung nhóm đồng nghĩa Synset)
          2. similar_to_score       (Liên kết vệ tinh similar_tos / từ phái sinh)
          3. antonym_graph_score    (Trái nghĩa trực tiếp + bắc cầu 2 bước + từ điển)
          4. shared_attr_hyp        (Chung thuộc tính attributes / từ cha hypernyms)
          5. max_path               (Độ gần đường đi trên cây WordNet)
          6. max_wup                (Độ đo Wu-Palmer trên cây WordNet)
          7. same_lexname           (Cùng lĩnh vực/chủ đề từ điển)
          8. same_pos               (Cùng từ loại POS)
          9. gloss_word_overlap     (Tỷ lệ từ khóa giống nhau trong câu định nghĩa)
         10. definition_cross_match (Từ này xuất hiện trong câu định nghĩa từ kia)
         11. negation_in_definition (Có dấu hiệu phủ định kèm từ kia trong định nghĩa)
         12. morph_opposition_flag  (Cờ đối lập tiền tố un-/in-/im-/dis- hoặc -ful/-less)

        Đầu vào (Input): w1 (str), w2 (str)
        Đầu ra (Output): numpy.ndarray gồm đúng 12 số kiểu float32.
        """
        w1_goc = w1.lower().strip()
        w2_goc = w2.lower().strip()

        # Kiểm tra ngay biến thể chính tả Anh-Anh / Anh-Mỹ (ví dụ: color - colour)
        if is_spelling_variant(w1_goc, w2_goc):
            return np.array([
                1.0,  # 1. lemma_overlap
                1.0,  # 2. similar_to_score
                0.0,  # 3. antonym_graph_score
                1.0,  # 4. shared_attr_hyp
                1.0,  # 5. max_path
                1.0,  # 6. max_wup
                1.0,  # 7. same_lexname
                1.0,  # 8. same_pos
                1.0,  # 9. gloss_word_overlap
                1.0,  # 10. definition_cross_match
                0.0,  # 11. negation_in_definition
                0.0   # 12. morph_opposition_flag
            ], dtype=np.float32)

        # Chuẩn hóa dạng so sánh hơn / so sánh nhất về từ gốc
        w1_norm = normalize_base_word(w1_goc)
        w2_norm = normalize_base_word(w2_goc)

        # Kiểm tra trong kho Từ điển Đời thường (Commonsense Lexicon)
        la_trai_nghia_doi_thuong = is_commonsense_antonym(w1_goc, w2_goc) or is_commonsense_antonym(w1_norm, w2_norm)
        la_dong_nghia_doi_thuong = is_commonsense_synonym(w1_goc, w2_goc) or is_commonsense_synonym(w1_norm, w2_norm)

        # Lấy thông tin đồ thị WordNet của cả 2 từ
        info1 = self.get_word_info(w1_goc)
        info2 = self.get_word_info(w2_goc)

        # --- ĐẶC TRƯNG 1: lemma_overlap (Chia sẻ chung synset) ---
        s1_set = set(info1["synset_names"])
        s2_set = set(info2["synset_names"])
        lemma_overlap = self._tinh_ti_le_giao_nhau_jaccard(s1_set, s2_set)
        if w1_norm == w2_norm:
            lemma_overlap = 1.0

        # --- ĐẶC TRƯNG 2: similar_to_score (Tính từ gần nghĩa / Phái sinh) ---
        similar_to_score = 0.0
        if w2_goc in info1["similar_lemmas"] or w1_goc in info2["similar_lemmas"]:
            similar_to_score = 1.0
        elif w2_norm in info1["similar_lemmas"] or w1_norm in info2["similar_lemmas"]:
            similar_to_score = 1.0
        elif w2_goc in info1["cs_synonyms"] or w1_goc in info2["cs_synonyms"]:
            similar_to_score = 1.0
        elif self._co_giao_nhau(info1["derivational_lemmas"], info2["lemmas"]) or self._co_giao_nhau(info2["derivational_lemmas"], info1["lemmas"]):
            similar_to_score = 0.85
        else:
            sim_set1 = set(info1["similar_synset_names"])
            sim_set2 = set(info2["similar_synset_names"])
            similar_to_score = self._tinh_ti_le_giao_nhau_jaccard(sim_set1, sim_set2)

        # --- ĐẶC TRƯNG 3: antonym_graph_score (Trái nghĩa trực tiếp & Bắc cầu 2 bước) ---
        antonym_graph_score = 0.0
        if la_trai_nghia_doi_thuong:
            antonym_graph_score = 1.0
        elif w2_goc in info1["antonyms"] or w1_goc in info2["antonyms"]:
            antonym_graph_score = 1.0
        elif w2_norm in info1["antonyms"] or w1_norm in info2["antonyms"]:
            antonym_graph_score = 1.0
        elif w2_goc in info1["cs_antonyms"] or w1_goc in info2["cs_antonyms"]:
            antonym_graph_score = 1.0
        elif self._co_giao_nhau(info1["antonyms"], info2["lemmas"]) or self._co_giao_nhau(info2["antonyms"], info1["lemmas"]):
            antonym_graph_score = 0.95
        elif self._co_giao_nhau(info1["antonyms"], info2["similar_lemmas"]) or self._co_giao_nhau(info2["antonyms"], info1["similar_lemmas"]):
            antonym_graph_score = 0.90
        elif self._co_giao_nhau(info1["cluster_antonyms"], info2["lemmas"]) or self._co_giao_nhau(info2["cluster_antonyms"], info1["lemmas"]):
            antonym_graph_score = 0.90
        elif self._co_giao_nhau(info1["derivational_antonyms"], info2["lemmas"]) or self._co_giao_nhau(info2["derivational_antonyms"], info1["lemmas"]):
            antonym_graph_score = 0.85
        elif self._co_giao_nhau(info1["derivational_antonyms"], info2["similar_lemmas"]) or self._co_giao_nhau(info2["derivational_antonyms"], info1["similar_lemmas"]):
            antonym_graph_score = 0.80

        # --- ĐẶC TRƯNG 4: shared_attr_hyp (Chung thuộc tính hoặc từ cha) ---
        shared_attr_hyp = self._tinh_ti_le_giao_nhau_jaccard(info1["concepts"], info2["concepts"])

        # --- ĐẶC TRƯNG 5 & 6: max_path & max_wup (Độ gần trên cây phân cấp WordNet) ---
        max_path = 0.0
        max_wup = 0.0

        # Lấy tối đa 3 synset chính của mỗi từ để tính điểm tương đồng cây
        raw_s1 = []
        for ten_s1 in info1["primary_synset_names"][:3]:
            raw_s1.append(wn.synset(ten_s1))

        raw_s2 = []
        for ten_s2 in info2["primary_synset_names"][:3]:
            raw_s2.append(wn.synset(ten_s2))

        for x in raw_s1:
            for y in raw_s2:
                try:
                    p = x.path_similarity(y)
                    if p is not None and float(p) > max_path:
                        max_path = float(p)
                    w = x.wup_similarity(y)
                    if w is not None and float(w) > max_wup:
                        max_wup = float(w)
                except Exception:
                    pass

        # Bù đắp cho Tính từ (vì WordNet không có cây hypernym cho tính từ nên path_sim hay bằng None/thấp)
        ca_hai_la_tinh_tu = ("a" in info1["poses"]) and ("a" in info2["poses"])
        if ca_hai_la_tinh_tu or max_path <= 0.10:
            if similar_to_score > 0.0:
                if max_path < 0.50:
                    max_path = 0.50
                if max_wup < 0.70:
                    max_wup = 0.70
            elif antonym_graph_score > 0.0:
                if max_path < 0.33:
                    max_path = 0.33
                if max_wup < 0.50:
                    max_wup = 0.50
            elif shared_attr_hyp > 0.0:
                if max_path < 0.25:
                    max_path = 0.25
                if max_wup < 0.40:
                    max_wup = 0.40
            elif self._co_giao_nhau(info1["lexnames"], info2["lexnames"]) and self._co_giao_nhau(info1["poses"], info2["poses"]):
                if max_path < 0.12:
                    max_path = 0.12
                if max_wup < 0.25:
                    max_wup = 0.25

        # --- ĐẶC TRƯNG 7: same_lexname (Cùng trường từ vựng trong từ điển) ---
        same_lexname = self._tinh_ti_le_giao_nhau_jaccard(info1["lexnames"], info2["lexnames"])

        # --- ĐẶC TRƯNG 8: same_pos (Cùng từ loại: Danh từ, Động từ, Tính từ, Trạng từ) ---
        same_pos = self._tinh_ti_le_giao_nhau_jaccard(info1["poses"], info2["poses"])

        # --- ĐẶC TRƯNG 9: gloss_word_overlap (Độ trùng lặp từ khóa câu định nghĩa) ---
        gloss_word_overlap = self._tinh_ti_le_giao_nhau_jaccard(info1["gloss_words"], info2["gloss_words"])

        # --- ĐẶC TRƯNG 10 & 11: Kiểm tra từ chéo và phủ định trong câu định nghĩa ---
        xh_1_trong_2, pd_1_trong_2 = self._kiem_tra_tu_trong_dinh_nghia(w1_goc, w1_norm, info2["definitions"])
        xh_2_trong_1, pd_2_trong_1 = self._kiem_tra_tu_trong_dinh_nghia(w2_goc, w2_norm, info1["definitions"])

        if xh_1_trong_2 or xh_2_trong_1:
            definition_cross_match = 1.0
        else:
            definition_cross_match = 0.0

        if pd_1_trong_2 or pd_2_trong_1:
            negation_in_definition = 1.0
        else:
            negation_in_definition = 0.0

        # --- ĐẶC TRƯNG 12: morph_opposition_flag (Cờ đối lập tiền tố/hậu tố) ---
        morph_opposition_flag = check_morphological_opposition(w1_goc, w2_goc)

        # Hiệu chỉnh rõ nét cho các cặp thuộc Từ điển Đời thường (Commonsense Lexicon)
        if la_trai_nghia_doi_thuong:
            antonym_graph_score = 1.0
            similar_to_score = 0.0
            lemma_overlap = 0.0
            if shared_attr_hyp < 0.35:
                shared_attr_hyp = 0.35
            if max_path < 0.33:
                max_path = 0.33
            if max_wup < 0.50:
                max_wup = 0.50
            if same_pos < 0.50:
                same_pos = 0.50
        elif la_dong_nghia_doi_thuong:
            antonym_graph_score = 0.0
            morph_opposition_flag = 0.0
            negation_in_definition = 0.0
            similar_to_score = 1.0
            if lemma_overlap < 0.50:
                lemma_overlap = 0.50
            if shared_attr_hyp < 0.40:
                shared_attr_hyp = 0.40
            if max_path < 0.50:
                max_path = 0.50
            if max_wup < 0.70:
                max_wup = 0.70
            if same_pos < 0.50:
                same_pos = 0.50
            if gloss_word_overlap < 0.25:
                gloss_word_overlap = 0.25

        # Gom tất cả 12 con số thành vector kết quả
        features = np.array([
            lemma_overlap,           # 1
            similar_to_score,        # 2
            antonym_graph_score,     # 3
            shared_attr_hyp,         # 4
            max_path,                # 5
            max_wup,                 # 6
            same_lexname,            # 7
            same_pos,                # 8
            gloss_word_overlap,      # 9
            definition_cross_match,  # 10
            negation_in_definition,  # 11
            morph_opposition_flag    # 12
        ], dtype=np.float32)

        return features

    def transform(self, pairs):
        """
        Trích xuất ma trận đặc trưng kích thước (N, 12) cho cả một danh sách cặp từ.

        Đầu vào (Input): pairs (list) - Danh sách các cặp từ [(w1, w2), ...].
        Đầu ra (Output): numpy.ndarray kích thước (len(pairs), 12).
        """
        danh_sach_vector = []
        for cap in pairs:
            w1 = cap[0]
            w2 = cap[1]
            vec = self.extract_pair_features(w1, w2)
            danh_sach_vector.append(vec)
        return np.array(danh_sach_vector, dtype=np.float32)

    def get_feature_names(self):
        """
        Trả về tên gọi của 12 đặc trưng theo đúng thứ tự.

        Đầu vào (Input): Không có.
        Đầu ra (Output): list gồm 12 chuỗi tên đặc trưng.
        """
        return [
            "lemma_overlap",
            "similar_to_score",
            "antonym_graph_score",
            "shared_attr_hyp",
            "max_path",
            "max_wup",
            "same_lexname",
            "same_pos",
            "gloss_word_overlap",
            "definition_cross_match",
            "negation_in_definition",
            "morph_opposition_flag"
        ]
