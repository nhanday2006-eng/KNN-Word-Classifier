# -*- coding: utf-8 -*-
"""
================================================================================
FILE: commonsense_lexicon.py
NHIỆM VỤ: Chứa từ điển bổ trợ các cặp từ giao tiếp đời thường (Commonsense Lexicon),
          bảng quy đổi từ so sánh hơn/nhất (better -> good, worse -> bad),
          và bảng chuẩn hóa chính tả Anh - Anh (UK) với Anh - Mỹ (US).
          Giúp xử lý những cặp từ thông dụng mà từ điển WordNet hay bị lệch từ loại
          hoặc thiếu liên kết trực tiếp (ví dụ: fun - boring, smart - stupid).
================================================================================
"""

from nltk.corpus import wordnet as wn

# ==============================================================================
# PHẦN 1: BẢNG QUY ĐỔI SO SÁNH HƠN / SO SÁNH NHẤT VỀ TỪ GỐC
# ==============================================================================
# Ví dụ: người dùng nhập "better" và "worse", máy tính quy đổi về "good" và "bad"
BANG_SO_SANH = {
    # Các dạng so sánh bất quy tắc
    "better": "good",    "best": "good",
    "worse": "bad",      "worst": "bad",
    "farther": "far",    "further": "far",
    "farthest": "far",   "furthest": "far",
    "less": "little",    "least": "little",
    "more": "much",      "most": "much",

    # Các tính từ so sánh hơn (-er) và so sánh nhất (-est) thông dụng
    "bigger": "big",       "biggest": "big",
    "smaller": "small",    "smallest": "small",
    "older": "old",        "oldest": "old",
    "younger": "young",    "youngest": "young",
    "faster": "fast",      "fastest": "fast",
    "slower": "slow",      "slowest": "slow",
    "taller": "tall",      "tallest": "tall",
    "shorter": "short",    "shortest": "short",
    "higher": "high",      "highest": "high",
    "lower": "low",        "lowest": "low",
    "heavier": "heavy",    "heaviest": "heavy",
    "lighter": "light",    "lightest": "light",
    "cleaner": "clean",    "cleanest": "clean",
    "dirtier": "dirty",    "dirtiest": "dirty",
    "easier": "easy",      "easiest": "easy",
    "harder": "hard",      "hardest": "hard",
    "earlier": "early",    "earliest": "early",
    "later": "late",       "latest": "late",
    "richer": "rich",      "richest": "rich",
    "poorer": "poor",      "poorest": "poor",
    "stronger": "strong",  "strongest": "strong",
    "weaker": "weak",      "weakest": "weak",
    "hotter": "hot",       "hottest": "hot",
    "colder": "cold",      "coldest": "cold",
    "brighter": "bright",  "brightest": "bright",
    "darker": "dark",      "darkest": "dark",
    "sweeter": "sweet",    "sweetest": "sweet",
    "cheaper": "cheap",    "cheapest": "cheap",
    "wider": "wide",       "widest": "wide",
    "narrower": "narrow",  "narrowest": "narrow",
    "thicker": "thick",    "thickest": "thick",
    "thinner": "thin",     "thinnest": "thin",
    "deeper": "deep",      "deepest": "deep",
    "shallower": "shallow", "shallowest": "shallow",
    "quieter": "quiet",    "quietest": "quiet",
    "louder": "loud",      "loudest": "loud",
    "safer": "safe",       "safest": "safe",
    "simpler": "simple",   "simplest": "simple"
}

# Giữ lại tên biến tiếng Anh để các file khác nếu cần vẫn gọi được
IRREGULAR_COMPARATIVES = BANG_SO_SANH


# ==============================================================================
# PHẦN 2: BẢNG QUY ĐỔI CHÍNH TẢ ANH - ANH (UK) SANG ANH - MỸ (US)
# ==============================================================================
UK_TO_US_SPELLING = {
    "colour": "color",
    "centre": "center",
    "favourite": "favorite",
    "grey": "gray",
    "behaviour": "behavior",
    "analyse": "analyze",
    "traveller": "traveler",
    "theatre": "theater",
    "organise": "organize",
    "defence": "defense",
    "licence": "license",
    "programme": "program",
    "flavour": "flavor",
    "humour": "humor",
    "honour": "honor",
    "neighbour": "neighbor",
    "catalogue": "catalog",
    "dialogue": "dialog",
    "apologise": "apologize",
    "realise": "realize"
}

# Tạo tập hợp các cặp chính tả UK-US bằng vòng lặp for rõ ràng
UK_US_PAIRS = set()
for tu_anh in UK_TO_US_SPELLING:
    tu_my = UK_TO_US_SPELLING[tu_anh]
    if tu_anh < tu_my:
        UK_US_PAIRS.add((tu_anh, tu_my))
    else:
        UK_US_PAIRS.add((tu_my, tu_anh))


def _tao_cap_sap_xep(w1, w2):
    """
    Hàm phụ trợ: Sắp xếp 2 từ theo thứ tự bảng chữ cái (a-z) thành một tuple (tu_nho, tu_lon)
    để cặp ('hot', 'cold') và ('cold', 'hot') luôn được coi là một cặp duy nhất.

    Đầu vào (Input): w1 (str), w2 (str)
    Đầu ra (Output): tuple (str, str) đã sắp xếp theo thứ tự ABC
    """
    if w1 <= w2:
        return (w1, w2)
    else:
        return (w2, w1)


def normalize_spelling(word):
    """
    Quy đổi một từ từ chính tả Anh - Anh (UK) sang Anh - Mỹ (US) nếu nằm trong bảng.

    Đầu vào (Input): word (str) - Từ cần chuẩn hóa chính tả.
    Đầu ra (Output): str - Từ sau khi đưa về chuẩn Anh - Mỹ (ví dụ 'colour' -> 'color').
    """
    w = word.lower().strip()
    if w in UK_TO_US_SPELLING:
        return UK_TO_US_SPELLING[w]
    return w


def is_spelling_variant(w1, w2):
    """
    Kiểm tra xem hai từ có phải là cùng một từ nhưng viết khác kiểu Anh - Anh / Anh - Mỹ không.
    Ví dụ: ('color', 'colour') -> True.

    Đầu vào (Input): w1 (str), w2 (str)
    Đầu ra (Output): bool (True nếu là biến thể chính tả của nhau, ngược lại False)
    """
    w1_sach = w1.lower().strip()
    w2_sach = w2.lower().strip()

    if w1_sach == w2_sach:
        return True

    cap = _tao_cap_sap_xep(w1_sach, w2_sach)
    if cap in UK_US_PAIRS:
        return True

    # Kiểm tra sau khi quy đổi cả 2 từ sang chuẩn US
    if normalize_spelling(w1_sach) == normalize_spelling(w2_sach):
        return True

    return False


def normalize_base_word(word):
    """
    Quy đổi từ về dạng gốc nguyên mẫu (Positive / Base form).
    Ví dụ:
      - 'better' -> 'good', 'worse' -> 'bad'
      - 'bigger' -> 'big', 'taller' -> 'tall'
      - 'happier' -> 'happy', 'fastest' -> 'fast'

    Đầu vào (Input): word (str) - Từ tiếng Anh bất kỳ.
    Đầu ra (Output): str - Từ gốc sau khi chuẩn hóa.
    """
    w = word.lower().strip()

    # Bước 1: Kiểm tra ngay trong bảng so sánh hơn/nhất thông dụng
    if w in BANG_SO_SANH:
        return BANG_SO_SANH[w]

    # Bước 2: Dùng công cụ morphy có sẵn của WordNet cho tính từ
    try:
        tu_goc_wn = wn.morphy(w, wn.ADJ)
        if tu_goc_wn is not None and tu_goc_wn != w and len(tu_goc_wn) >= 2:
            return tu_goc_wn
    except Exception:
        pass

    # Bước 3: Tự cắt đuôi so sánh nhất '-est' nếu có
    if w.endswith("est") and len(w) >= 5:
        # Trường hợp kết thúc bằng '-iest' (ví dụ: happiest -> happy)
        if w.endswith("iest"):
            tu_thu = w[:-4] + "y"
            if len(wn.synsets(tu_thu)) > 0:
                return tu_thu

        phan_goc = w[:-3]
        # Trường hợp gấp đôi phụ âm cuối (ví dụ: biggest -> bigg -> big)
        if len(phan_goc) >= 3 and phan_goc[-1] == phan_goc[-2]:
            if phan_goc[-1] not in "aeiouls":
                tu_thu = phan_goc[:-1]
                if len(wn.synsets(tu_thu)) > 0:
                    return tu_thu

        if len(wn.synsets(phan_goc)) > 0:
            return phan_goc

    # Bước 4: Tự cắt đuôi so sánh hơn '-er' nếu có
    if w.endswith("er") and len(w) >= 4:
        # Trường hợp kết thúc bằng '-ier' (ví dụ: happier -> happy)
        if w.endswith("ier"):
            tu_thu = w[:-3] + "y"
            if len(wn.synsets(tu_thu)) > 0:
                return tu_thu

        phan_goc = w[:-2]
        # Trường hợp gấp đôi phụ âm cuối (ví dụ: bigger -> bigg -> big)
        if len(phan_goc) >= 3 and phan_goc[-1] == phan_goc[-2]:
            if phan_goc[-1] not in "aeiouls":
                tu_thu = phan_goc[:-1]
                if len(wn.synsets(tu_thu)) > 0:
                    return tu_thu

        if len(wn.synsets(phan_goc)) > 0:
            return phan_goc

    return w


# ==============================================================================
# PHẦN 3: DANH SÁCH CÁC CẶP TỪ TRÁI NGHĨA ĐỜI THƯỜNG (COMMONSENSE ANTONYMS)
# ==============================================================================
RAW_COMMONSENSE_ANTONYMS = [
    ("fun", "boring"), ("fun", "dull"), ("exciting", "boring"), ("interesting", "boring"),
    ("smart", "stupid"), ("smart", "dumb"), ("clever", "stupid"), ("clever", "dumb"),
    ("funny", "serious"), ("brave", "cowardly"), ("brave", "scared"), ("brave", "afraid"),
    ("calm", "nervous"), ("calm", "anxious"), ("calm", "stressed"),
    ("quiet", "noisy"), ("quiet", "loud"),
    ("cheap", "expensive"), ("clean", "messy"), ("clean", "dirty"),
    ("fake", "real"), ("fake", "genuine"),
    ("lazy", "hardworking"), ("lazy", "diligent"),
    ("polite", "rude"), ("safe", "dangerous"),
    ("easy", "hard"), ("easy", "difficult"),
    ("hungry", "full"), ("free", "busy"),
    ("sick", "healthy"), ("ill", "healthy"),
    ("tired", "energetic"), ("tired", "rested"),
    ("excited", "bored"), ("relaxed", "tense"),
    ("afraid", "confident"), ("awake", "asleep"),
    ("alive", "dead"), ("married", "single"),
    ("guilty", "innocent"), ("public", "private"),
    ("ancient", "modern"), ("fresh", "stale"),
    ("sharp", "blunt"), ("sweet", "sour"), ("sweet", "bitter"),
    ("deep", "shallow"), ("wide", "narrow"),
    ("thick", "thin"), ("tight", "loose"),
    ("wet", "dry"), ("empty", "full"),
    ("heavy", "light"), ("raw", "cooked"),
    ("rich", "poor"), ("rich", "broke"),
    ("cool", "lame"), ("dad", "mom"),
    ("buy", "sell"), ("borrow", "lend"),
    ("win", "lose"), ("hire", "fire"),
    # Các cặp kinh điển hỗ trợ chuẩn hóa từ so sánh hơn
    ("good", "bad"), ("tall", "short"), ("big", "small"), ("large", "little"),
    ("fast", "slow"), ("happy", "sad"), ("hot", "cold"), ("high", "low"),
    ("old", "young"), ("strong", "weak"), ("bright", "dark"), ("near", "far"),
    ("hard", "soft"), ("early", "late"), ("true", "false"),
    ("open", "close"), ("start", "finish"), ("love", "hate"), ("give", "take")
]

# Đưa toàn bộ danh sách trái nghĩa đời thường vào tập hợp (set) bằng vòng lặp for
COMMONSENSE_ANTONYMS = set()
for cap_tu in RAW_COMMONSENSE_ANTONYMS:
    tu1_goc = normalize_base_word(cap_tu[0])
    tu2_goc = normalize_base_word(cap_tu[1])
    cap_chuan = _tao_cap_sap_xep(tu1_goc, tu2_goc)
    COMMONSENSE_ANTONYMS.add(cap_chuan)


# ==============================================================================
# PHẦN 4: DANH SÁCH CÁC CẶP TỪ ĐỒNG NGHĨA ĐỜI THƯỜNG (COMMONSENSE SYNONYMS)
# ==============================================================================
RAW_COMMONSENSE_SYNONYMS = [
    ("fun", "enjoyable"), ("fun", "entertaining"), ("fun", "amusing"),
    ("funny", "hilarious"), ("tired", "exhausted"),
    ("scared", "frightened"), ("scared", "afraid"),
    ("angry", "mad"), ("angry", "furious"),
    ("smart", "clever"), ("smart", "bright"), ("smart", "intelligent"),
    ("cool", "awesome"), ("great", "awesome"),
    ("sick", "ill"), ("gift", "present"),
    ("job", "work"), ("house", "home"),
    ("stone", "rock"), ("trash", "garbage"),
    ("fast", "quick"), ("kid", "child"),
    ("hard", "difficult"),
    # Các cặp cốt lõi bổ sung
    ("happy", "joyful"), ("happy", "glad"), ("big", "large"), ("small", "tiny"),
    ("buy", "purchase"), ("start", "begin"), ("rich", "wealthy"),
    ("tall", "high"), ("tall", "tallish"), ("hot", "warm"), ("cold", "chilly")
]

# Đưa toàn bộ danh sách đồng nghĩa đời thường vào tập hợp (set) bằng vòng lặp for
COMMONSENSE_SYNONYMS = set()
for cap_tu in RAW_COMMONSENSE_SYNONYMS:
    tu1_goc = normalize_base_word(cap_tu[0])
    tu2_goc = normalize_base_word(cap_tu[1])
    cap_chuan = _tao_cap_sap_xep(tu1_goc, tu2_goc)
    COMMONSENSE_SYNONYMS.add(cap_chuan)


def is_commonsense_antonym(w1, w2):
    """
    Kiểm tra một cặp từ có nằm trong từ điển trái nghĩa đời thường không.

    Đầu vào (Input): w1 (str), w2 (str)
    Đầu ra (Output): bool (True nếu là trái nghĩa đời thường, False nếu không)
    """
    n1 = normalize_base_word(w1)
    n2 = normalize_base_word(w2)
    cap = _tao_cap_sap_xep(n1, n2)
    if cap in COMMONSENSE_ANTONYMS:
        return True

    # Thử lại sau khi chuẩn hóa chính tả Anh-Mỹ
    s1 = normalize_spelling(n1)
    s2 = normalize_spelling(n2)
    cap_chinh_ta = _tao_cap_sap_xep(s1, s2)
    if cap_chinh_ta in COMMONSENSE_ANTONYMS:
        return True

    return False


def is_commonsense_synonym(w1, w2):
    """
    Kiểm tra một cặp từ có nằm trong từ điển đồng nghĩa đời thường
    hoặc là biến thể chính tả Anh-Anh / Anh-Mỹ của nhau không.

    Đầu vào (Input): w1 (str), w2 (str)
    Đầu ra (Output): bool (True nếu đồng nghĩa, False nếu không)
    """
    if is_spelling_variant(w1, w2):
        return True

    n1 = normalize_base_word(w1)
    n2 = normalize_base_word(w2)
    cap = _tao_cap_sap_xep(n1, n2)
    if cap in COMMONSENSE_SYNONYMS:
        return True

    s1 = normalize_spelling(n1)
    s2 = normalize_spelling(n2)
    cap_chinh_ta = _tao_cap_sap_xep(s1, s2)
    if cap_chinh_ta in COMMONSENSE_SYNONYMS:
        return True

    return False


def get_commonsense_associations(word):
    """
    Tìm toàn bộ các từ đồng nghĩa và trái nghĩa đời thường liên kết với một từ đơn lẻ.
    Hàm này phục vụ cho chức năng Tra cứu 1 từ (Word Explorer ở Tab 2).

    Đầu vào (Input): word (str) - Từ đơn cần tra cứu.
    Đầu ra (Output): dict chứa 2 tập hợp {"synonyms": set, "antonyms": set}.
    """
    w_goc = normalize_base_word(word)
    w_my = normalize_spelling(w_goc)

    tap_dong_nghia = set()
    tap_trai_nghia = set()

    # 1. Tìm biến thể chính tả Anh-Anh / Anh-Mỹ tương ứng
    for uk, us in UK_US_PAIRS:
        if w_goc == uk:
            tap_dong_nghia.add(us)
        elif w_goc == us:
            tap_dong_nghia.add(uk)

    # 2. Quét danh sách cặp trái nghĩa đời thường
    for p1, p2 in COMMONSENSE_ANTONYMS:
        if w_goc == p1 or w_my == p1:
            tap_trai_nghia.add(p2)
        elif w_goc == p2 or w_my == p2:
            tap_trai_nghia.add(p1)

    # 3. Quét danh sách cặp đồng nghĩa đời thường
    for p1, p2 in COMMONSENSE_SYNONYMS:
        if w_goc == p1 or w_my == p1:
            tap_dong_nghia.add(p2)
        elif w_goc == p2 or w_my == p2:
            tap_dong_nghia.add(p1)

    return {"synonyms": tap_dong_nghia, "antonyms": tap_trai_nghia}
