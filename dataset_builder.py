# -*- coding: utf-8 -*-
"""
================================================================================
FILE: dataset_builder.py
NHIỆM VỤ: Tự động quét cơ sở dữ liệu từ điển WordNet và Từ điển Đời thường
          để xây dựng bộ dữ liệu cân bằng gồm 3000 cặp từ tiếng Anh:
            - 1000 cặp Trái nghĩa (Antonyms)   -> Nhãn 0
            - 1000 cặp Đồng nghĩa (Synonyms)   -> Nhãn 1
            - 1000 cặp Không liên quan (Unrelated) -> Nhãn 2
          Sau đó lưu bộ dữ liệu vào file 'data/dataset.csv'.
================================================================================
"""

import os
import random
import sys
import time
import pandas as pd
import nltk
from nltk.corpus import wordnet as wn

from commonsense_lexicon import (
    COMMONSENSE_ANTONYMS,
    COMMONSENSE_SYNONYMS,
    UK_US_PAIRS,
    is_commonsense_antonym,
    is_commonsense_synonym
)

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Bảng ánh xạ từ nhãn số sang tên tiếng Anh dễ hiểu
LABEL_NAMES = {
    0: "Antonym",
    1: "Synonym",
    2: "Unrelated"
}

# 1. Danh sách cặp từ trái nghĩa cốt lõi phổ biến trong tiếng Anh
CORE_ANTONYMS = [
    ("tall", "short"), ("hot", "cold"), ("big", "small"), ("large", "little"),
    ("fast", "slow"), ("happy", "sad"), ("good", "bad"), ("rich", "poor"),
    ("strong", "weak"), ("bright", "dark"), ("high", "low"), ("old", "young"),
    ("easy", "difficult"), ("clean", "dirty"), ("heavy", "light"), ("wide", "narrow"),
    ("thick", "thin"), ("hard", "soft"), ("dry", "wet"), ("deep", "shallow"),
    ("loud", "quiet"), ("sweet", "sour"), ("smooth", "rough"), ("safe", "dangerous"),
    ("alive", "dead"), ("true", "false"), ("empty", "full"), ("tight", "loose"),
    ("early", "late"), ("near", "far"), ("sharp", "dull"), ("brave", "cowardly"),
    ("cruel", "kind"), ("cheap", "expensive"), ("simple", "complex"), ("increase", "decrease"),
    ("accept", "refuse"), ("enter", "exit"), ("win", "lose"), ("push", "pull"),
    ("open", "close"), ("start", "finish"), ("love", "hate"), ("buy", "sell"),
    ("give", "take"), ("careful", "careless"), ("hopeful", "hopeless"), ("useful", "useless"),
    ("happy", "unhappy"), ("able", "unable"), ("visible", "invisible"), ("legal", "illegal"),
    ("possible", "impossible"), ("regular", "irregular"), ("patient", "impatient"),
    ("polite", "impolite"), ("agree", "disagree"), ("honest", "dishonest"),
    ("appear", "disappear"), ("connect", "disconnect"), ("cover", "uncover"),
    ("active", "passive"), ("brave", "timid"), ("clever", "foolish"), ("healthy", "sick"),
    ("calm", "stormy"), ("friendly", "hostile"), ("guilty", "innocent"), ("proud", "humble"),
    ("wise", "foolish"), ("sharp", "blunt"), ("fresh", "stale"), ("wild", "tame"),
    ("public", "private"), ("modern", "ancient"), ("permanent", "temporary"),
    ("normal", "abnormal"), ("sane", "insane"), ("stable", "unstable")
]

# 2. Danh sách cặp từ đồng nghĩa cốt lõi phổ biến
CORE_SYNONYMS = [
    ("tall", "high"), ("tall", "tallish"), ("short", "little"), ("short", "brief"),
    ("hot", "warm"), ("cold", "chilly"), ("big", "large"), ("huge", "giant"),
    ("small", "tiny"), ("small", "miniature"), ("fast", "quick"), ("fast", "speedy"),
    ("happy", "glad"), ("happy", "joyful"), ("happy", "cheerful"), ("sad", "unhappy"),
    ("sad", "sorrowful"), ("good", "fine"), ("good", "great"), ("bad", "terrible"),
    ("bad", "awful"), ("bad", "dreadful"), ("rich", "wealthy"), ("rich", "affluent"),
    ("poor", "needy"), ("poor", "penniless"), ("strong", "powerful"), ("strong", "mighty"),
    ("weak", "frail"), ("weak", "feeble"), ("bright", "shining"), ("bright", "radiant"),
    ("dark", "dim"), ("dark", "gloomy"), ("high", "elevated"), ("high", "lofty"),
    ("low", "depressed"), ("old", "aged"), ("old", "ancient"), ("young", "youthful"),
    ("easy", "simple"), ("easy", "effortless"), ("difficult", "hard"), ("difficult", "tough"),
    ("clean", "pure"), ("clean", "spotless"), ("dirty", "filthy"), ("dirty", "grimy"),
    ("brave", "courageous"), ("brave", "valiant"), ("smart", "clever"), ("smart", "bright"),
    ("smart", "intelligent"), ("begin", "start"), ("end", "finish"), ("buy", "purchase"),
    ("stop", "halt"), ("help", "assist"), ("speak", "talk"), ("answer", "reply"),
    ("calm", "peaceful"), ("careful", "cautious"), ("angry", "furious"), ("tired", "exhausted"),
    ("tasty", "delicious"), ("strange", "odd"), ("correct", "accurate"), ("false", "untrue"),
    ("silent", "quiet"), ("near", "close"), ("leave", "depart"), ("create", "make"),
    ("hide", "conceal"), ("show", "display"), ("protect", "defend"), ("rich", "loaded"),
    ("famous", "renowned"), ("kind", "generous"), ("brave", "fearless"), ("neat", "tidy")
]

# 3. Danh sách cặp từ không liên quan cốt lõi (gồm cả các từ cùng nhóm đồ vật/động vật)
CORE_UNRELATED = [
    ("tall", "apple"), ("hot", "computer"), ("apple", "banana"), ("table", "chair"),
    ("dog", "cat"), ("car", "bicycle"), ("pizza", "music"),
    ("shirt", "pants"), ("coffee", "tea"), ("pen", "pencil"), ("hammer", "wrench"),
    ("bus", "train"), ("orange", "lemon"), ("fork", "spoon"), ("sun", "moon"),
    ("gold", "silver"), ("red", "blue"), ("lion", "tiger"), ("horse", "cow"),
    ("guitar", "piano"), ("doctor", "nurse"), ("ocean", "lake"), ("potato", "tomato"),
    ("knife", "fork"), ("football", "basketball"), ("newspaper", "magazine"),
    ("apple", "car"), ("doctor", "hospital"), ("table", "sky"), ("water", "guitar"),
    ("music", "window"), ("river", "clock"), ("chair", "cloud"), ("keyboard", "tree"),
    ("coffee", "mountain"), ("shoe", "cloud"), ("window", "cat"), ("banana", "keyboard"),
    ("elephant", "pencil"), ("plane", "soup"), ("lamp", "forest"), ("stone", "cloud"),
    ("bread", "bicycle"), ("bottle", "star"), ("watch", "flower"), ("camera", "river")
]


def _tao_cap_chuan(w1, w2):
    """
    Hàm phụ trợ: Đưa cặp từ về chữ thường và sắp xếp theo thứ tự bảng chữ cái
    để tránh bị lưu trùng cặp đảo ngược nhau (ví dụ: ('big','small') và ('small','big')).

    Đầu vào (Input): w1 (str), w2 (str)
    Đầu ra (Output): tuple (str, str)
    """
    a = w1.lower().strip()
    b = w2.lower().strip()
    if a <= b:
        return (a, b)
    else:
        return (b, a)


def ensure_nltk_resources():
    """
    Kiểm tra xem máy tính đã tải gói dữ liệu WordNet chưa.
    Nếu chưa có thì tự động tải xuống để chương trình không bị lỗi.

    Đầu vào (Input): Không có.
    Đầu ra (Output): Không có.
    """
    cac_goi = ["wordnet", "omw-1.4"]
    for goi in cac_goi:
        try:
            nltk.data.find("corpora/" + goi)
        except LookupError:
            nltk.download(goi, quiet=True)


def is_valid_word(w):
    """
    Kiểm tra một từ có hợp lệ để đưa vào bộ dữ liệu hay không:
    Chỉ nhận từ toàn chữ cái tiếng Anh (a-z), dài từ 2 đến 20 ký tự.

    Đầu vào (Input): w (str) - Từ cần kiểm tra.
    Đầu ra (Output): bool (True nếu hợp lệ, False nếu chứa số/dấu cách/ký tự lạ).
    """
    if not w:
        return False
    if not w.isalpha():
        return False
    if len(w) < 2 or len(w) > 20:
        return False
    return True


def extract_antonyms_wordnet(target_count=1000, initial_set=None):
    """
    [TRÍCH XUẤT NHÃN 0 - TỪ TRÁI NGHĨA]
    Duyệt qua toàn bộ các Synset trong WordNet để tìm các cặp từ có quan hệ antonyms().

    Đầu vào (Input):
        - target_count (int): Số lượng cặp cần thu thập (mặc định 1000).
        - initial_set (set): Tập các cặp trái nghĩa cốt lõi nạp sẵn.
    Đầu ra (Output):
        - set chứa tối đa target_count cặp từ trái nghĩa.
    """
    antonyms = set()
    if initial_set is not None:
        for cap in initial_set:
            antonyms.add(cap)

    for syn in wn.all_synsets():
        for lem in syn.lemmas():
            w1 = lem.name().lower().strip()
            if not is_valid_word(w1):
                continue

            # Duyệt các từ trái nghĩa gắn với lemma hiện tại
            for ant in lem.antonyms():
                w2 = ant.name().lower().strip()
                if is_valid_word(w2) and w1 != w2:
                    cap = _tao_cap_chuan(w1, w2)
                    antonyms.add(cap)
                    if len(antonyms) >= target_count:
                        return antonyms

    return antonyms


def extract_synonyms_wordnet(target_count=1000, exclude_pairs=None, initial_set=None):
    """
    [TRÍCH XUẤT NHÃN 1 - TỪ ĐỒNG NGHĨA]
    Duyệt qua từng Synset trong WordNet; những từ nằm chung trong cùng 1 Synset
    thì được ghép đôi thành cặp từ đồng nghĩa.

    Đầu vào (Input):
        - target_count (int): Số lượng cặp cần thu thập (mặc định 1000).
        - exclude_pairs (set): Tập cặp cần loại trừ để không bị trùng sang nhóm Trái nghĩa.
        - initial_set (set): Tập các cặp đồng nghĩa cốt lõi nạp sẵn.
    Đầu ra (Output):
        - set chứa tối đa target_count cặp từ đồng nghĩa.
    """
    if exclude_pairs is None:
        exclude_pairs = set()

    synonyms = set()
    if initial_set is not None:
        for cap in initial_set:
            synonyms.add(cap)

    for syn in wn.all_synsets():
        # Lấy tất cả các từ hợp lệ trong cùng synset hiện tại
        cac_tu_hop_le = []
        for lem in syn.lemmas():
            ten_tu = lem.name().lower().strip()
            if is_valid_word(ten_tu):
                if ten_tu not in cac_tu_hop_le:
                    cac_tu_hop_le.append(ten_tu)

        cac_tu_hop_le.sort()

        # Ghép đôi từng cặp từ trong cùng synset
        so_tu = len(cac_tu_hop_le)
        if so_tu >= 2:
            for i in range(so_tu):
                for j in range(i + 1, so_tu):
                    cap = _tao_cap_chuan(cac_tu_hop_le[i], cac_tu_hop_le[j])
                    if cap not in exclude_pairs and cap not in synonyms:
                        synonyms.add(cap)
                        if len(synonyms) >= target_count:
                            return synonyms

    return synonyms


def extract_unrelated_wordnet(vocab_list, target_count=1000, exclude_pairs=None, initial_set=None):
    """
    [TRÍCH XUẤT NHÃN 2 - TỪ KHÔNG LIÊN QUAN]
    Ghép ngẫu nhiên hai từ bất kỳ trong kho từ vựng nhưng kiểm tra thật kỹ:
    chúng không được chung Synset, không có quan hệ Antonym, không có quan hệ Similar_to
    và không nằm trong Từ điển Đời thường.

    Đầu vào (Input):
        - vocab_list (list): Danh sách các từ vựng tiếng Anh hợp lệ.
        - target_count (int): Số lượng cặp cần tạo (mặc định 1000).
        - exclude_pairs (set): Tập các cặp đã xuất hiện ở nhãn 0 và nhãn 1.
        - initial_set (set): Tập các cặp không liên quan mẫu nạp sẵn.
    Đầu ra (Output):
        - set chứa tối đa target_count cặp từ không liên quan.
    """
    if exclude_pairs is None:
        exclude_pairs = set()

    unrelated = set()
    if initial_set is not None:
        for cap in initial_set:
            unrelated.add(cap)

    so_lan_thu = 0
    gioi_han_thu = target_count * 35

    while len(unrelated) < target_count and so_lan_thu < gioi_han_thu:
        so_lan_thu = so_lan_thu + 1

        # Chọn ngẫu nhiên 2 từ khác nhau
        hai_tu = random.sample(vocab_list, 2)
        w1 = hai_tu[0]
        w2 = hai_tu[1]

        cap = _tao_cap_chuan(w1, w2)
        if cap in exclude_pairs or cap in unrelated:
            continue

        # Không được nằm trong danh sách đồng nghĩa/trái nghĩa đời thường
        if is_commonsense_antonym(w1, w2) or is_commonsense_synonym(w1, w2):
            continue

        tap_syn1 = set(wn.synsets(w1))
        tap_syn2 = set(wn.synsets(w2))

        # Không được chung bất kỳ synset nào
        if len(tap_syn1 & tap_syn2) > 0:
            continue

        # Không được có quan hệ trái nghĩa trực tiếp trong WordNet
        co_trai_nghia = False
        for syn in tap_syn1:
            for lem in syn.lemmas():
                for ant in lem.antonyms():
                    if ant.name().lower() == w2:
                        co_trai_nghia = True
                        break
                if co_trai_nghia:
                    break
            if co_trai_nghia:
                break

        if co_trai_nghia:
            continue

        # Không được có quan hệ similar_tos() giữa 2 từ
        tap_sim1 = set()
        for syn in tap_syn1:
            for st in syn.similar_tos():
                tap_sim1.add(st)

        if len(tap_syn2 & tap_sim1) > 0:
            continue

        unrelated.add(cap)

    return unrelated


def build_or_load_dataset(filepath="data/dataset.csv", n_per_class=1000, random_seed=42):
    """
    Hàm điều phối chính để tạo bộ dữ liệu 3000 cặp từ cân bằng và lưu ra file CSV.

    Đầu vào (Input):
        - filepath (str): Đường dẫn file CSV đầu ra.
        - n_per_class (int): Số mẫu cho mỗi nhãn (mặc định 1000 -> tổng 3000 mẫu).
        - random_seed (int): Hạt giống ngẫu nhiên để đảm bảo tái lặp kết quả giống nhau.
    Đầu ra (Output):
        - pandas.DataFrame chứa các cột: word1, word2, label, label_name.
    """
    ensure_nltk_resources()

    print(f"[Dataset] Đang xây dựng dataset cân bằng ({n_per_class} cặp/nhãn)...")
    random.seed(random_seed)
    thoi_gian_bat_dau = time.time()

    # Gom các tập hạt giống cốt lõi bằng vòng lặp for rõ ràng
    core_ant_set = set()
    for w1, w2 in CORE_ANTONYMS:
        core_ant_set.add(_tao_cap_chuan(w1, w2))
    for cap in COMMONSENSE_ANTONYMS:
        core_ant_set.add(cap)

    core_syn_set = set()
    for w1, w2 in CORE_SYNONYMS:
        core_syn_set.add(_tao_cap_chuan(w1, w2))
    for cap in COMMONSENSE_SYNONYMS:
        core_syn_set.add(cap)
    for cap in UK_US_PAIRS:
        core_syn_set.add(cap)

    core_unrel_set = set()
    for w1, w2 in CORE_UNRELATED:
        core_unrel_set.add(_tao_cap_chuan(w1, w2))

    # 1. Trích xuất 1000 cặp Trái nghĩa (Label 0)
    ant_pairs = extract_antonyms_wordnet(target_count=n_per_class, initial_set=core_ant_set)
    print(f"  + Trích xuất {len(ant_pairs)} cặp Antonyms (Label 0)")

    # 2. Trích xuất 1000 cặp Đồng nghĩa (Label 1)
    syn_pairs = extract_synonyms_wordnet(target_count=n_per_class, exclude_pairs=ant_pairs, initial_set=core_syn_set)
    print(f"  + Trích xuất {len(syn_pairs)} cặp Synonyms (Label 1)")

    # 3. Gom từ vựng đã biết để ghép cặp Không liên quan (Label 2)
    known_pairs = ant_pairs | syn_pairs
    vocab = set()
    for w1, w2 in known_pairs:
        vocab.add(w1)
        vocab.add(w2)
    vocab_list = sorted(list(vocab))

    unrelated_pairs = extract_unrelated_wordnet(
        vocab_list,
        target_count=n_per_class,
        exclude_pairs=known_pairs,
        initial_set=core_unrel_set
    )
    print(f"  + Trích xuất {len(unrelated_pairs)} cặp Unrelated (Label 2)")

    # 4. Đóng gói toàn bộ dữ liệu thành bảng DataFrame
    danh_sach_dong = []

    ds_ant = sorted(list(ant_pairs))[:n_per_class]
    for w1, w2 in ds_ant:
        danh_sach_dong.append({"word1": w1, "word2": w2, "label": 0, "label_name": LABEL_NAMES[0]})

    ds_syn = sorted(list(syn_pairs))[:n_per_class]
    for w1, w2 in ds_syn:
        danh_sach_dong.append({"word1": w1, "word2": w2, "label": 1, "label_name": LABEL_NAMES[1]})

    ds_unrel = sorted(list(unrelated_pairs))[:n_per_class]
    for w1, w2 in ds_unrel:
        danh_sach_dong.append({"word1": w1, "word2": w2, "label": 2, "label_name": LABEL_NAMES[2]})

    df = pd.DataFrame(danh_sach_dong)
    # Xáo trộn ngẫu nhiên các dòng để mô hình không học theo thứ tự nhãn
    df = df.sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Chuẩn hóa đường dẫn đầu ra theo thư mục chứa script nếu dùng đường dẫn tương đối
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if not os.path.isabs(filepath):
        filepath = os.path.join(base_dir, filepath)

    # Lưu ra file CSV
    thu_muc_cha = os.path.dirname(filepath)
    if thu_muc_cha:
        os.makedirs(thu_muc_cha, exist_ok=True)
    df.to_csv(filepath, index=False, encoding="utf-8")

    thoi_gian_chay = time.time() - thoi_gian_bat_dau
    print(f"[Dataset] Hoàn tất lưu {len(df)} mẫu vào '{filepath}' trong {thoi_gian_chay:.2f}s!")
    return df


if __name__ == "__main__":
    df_ket_qua = build_or_load_dataset()
    print("\nPhân bố nhãn:")
    print(df_ket_qua["label_name"].value_counts())
    print("\n5 mẫu đầu tiên:")
    print(df_ket_qua.head())
