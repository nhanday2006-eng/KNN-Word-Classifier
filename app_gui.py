# -*- coding: utf-8 -*-
"""
app_gui.py
Ứng dụng Desktop GUI hoàn chỉnh bằng CustomTkinter — Phong cách Fluent 2 Midnight Slate:
Phân loại cặp từ tiếng Anh thành Đồng nghĩa (Synonyms), Trái nghĩa (Antonyms), Không liên quan (Unrelated).
Sử dụng mô hình CustomKNN tự cài đặt trên không gian 12 đặc trưng ngôn ngữ học & hình thái.

Gồm 3 tab chức năng:
- Tab 1: Phân loại cặp từ
- Tab 2: Tra cứu 1 từ + Phân chia 2 cột Đồng nghĩa / Trái nghĩa (lọc ngưỡng >= 70%)
- Tab 3: Mô hình & Benchmark + Tùy chỉnh siêu tham số CustomKNN + Trình xem đồ thị
"""

import os
import sys
import queue
import shutil
import subprocess
import threading
from tkinter import font as tkfont
from tkinter import messagebox
import joblib
from PIL import Image, ImageDraw

import customtkinter as ctk
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

from custom_knn import CustomKNN
from dataset_builder import build_or_load_dataset, ensure_nltk_resources
from feature_extractor import WordPairFeatureExtractor
from word_explorer import explore_single_word, classify_word_pair

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LANCZOS_RESAMPLE = getattr(Image, "Resampling", Image).LANCZOS

if hasattr(sys.stdout, "reconfigure"):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

# Thiết lập nền tối chuẩn Fluent 2
ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")

# =============================================================================
# HỆ THỐNG DESIGN TOKENS — FLUENT 2 MIDNIGHT SLATE
# =============================================================================
COLOR_BG_MAIN = "#181A1F"           # Nền chính dịu mắt (không đen thuần)
COLOR_SIDEBAR = "#1F2228"           # Thanh điều hướng bên trái
COLOR_SURFACE = "#262A32"           # Nền Card chính
COLOR_SURFACE_ELEVATED = "#2D323C"  # Nền ô nhập liệu, item row, pill
COLOR_SURFACE_HOVER = "#353B47"     # Trạng thái Hover
COLOR_BORDER = "#353B45"            # Viền mảnh 1px tách lớp bề mặt
COLOR_BORDER_SUBTLE = "#2B303A"     # Đường phân cách nhẹ

COLOR_ACCENT = "#3B82F6"            # Màu nhấn Cobalt dịu
COLOR_ACCENT_HOVER = "#60A5FA"      # Hover màu nhấn
COLOR_ACCENT_SOFT = "#1E3A5F"       # Nền tint xanh nhẹ

COLOR_TEXT_MAIN = "#F3F4F6"         # Chữ chính (độ tương phản cao)
COLOR_TEXT_SECONDARY = "#9CA3AF"    # Chữ phụ mô tả (> 4.5:1)
COLOR_TEXT_MUTED = "#7B8494"        # Chữ chú thích / nhãn nhỏ

# Bảng màu trạng thái ngữ nghĩa (dịu mắt, có nền tint tối + viền mảnh)
COLOR_SYN_FG = "#34D399"
COLOR_SYN_BG = "#163029"
COLOR_SYN_BORDER = "#245446"

COLOR_ANT_FG = "#F87171"
COLOR_ANT_BG = "#331D22"
COLOR_ANT_BORDER = "#692E33"

COLOR_UNREL_FG = "#CBD5E1"
COLOR_UNREL_BG = "#282D37"
COLOR_UNREL_BORDER = "#475569"

COLOR_WARN_FG = "#FBBF24"
COLOR_WARN_BG = "#33291A"
COLOR_WARN_BORDER = "#785722"

# Hệ thống Typography mặc định (tự nhận diện theo Windows / Linux / macOS lúc khởi động)
FONT_DISPLAY = "Segoe UI Variable Display" if sys.platform == "win32" else "DejaVu Sans"
FONT_TEXT = "Segoe UI Variable Text" if sys.platform == "win32" else "DejaVu Sans"
FONT_MONO = "Cascadia Mono" if sys.platform == "win32" else "DejaVu Sans Mono"


def detect_platform_fonts():
    """Tự động chọn phông chữ sắc nét hiện có trên Windows, Linux hoặc macOS."""
    global FONT_DISPLAY, FONT_TEXT, FONT_MONO
    try:
        available = set(tkfont.families())
    except Exception:
        available = set()

    if sys.platform == "win32":
        display_candidates = ("Segoe UI Variable Display", "Segoe UI", "Arial")
        text_candidates = ("Segoe UI Variable Text", "Segoe UI", "Arial")
        mono_candidates = ("Cascadia Mono", "Consolas", "Courier New")
    elif sys.platform == "darwin":
        display_candidates = ("SF Pro Display", "Helvetica Neue", "Arial")
        text_candidates = ("SF Pro Text", "Helvetica Neue", "Arial")
        mono_candidates = ("SF Mono", "Menlo", "Monaco")
    else:
        display_candidates = ("Ubuntu", "Noto Sans", "Cantarell", "DejaVu Sans", "Liberation Sans")
        text_candidates = ("Ubuntu", "Noto Sans", "Cantarell", "DejaVu Sans", "Liberation Sans")
        mono_candidates = ("Ubuntu Mono", "DejaVu Sans Mono", "Liberation Mono", "Noto Sans Mono", "Consolas")

    for cand in display_candidates:
        if cand in available:
            FONT_DISPLAY = cand
            break
    for cand in text_candidates:
        if cand in available:
            FONT_TEXT = cand
            break
    for cand in mono_candidates:
        if cand in available:
            FONT_MONO = cand
            break


# =============================================================================
# BỘ TẠO ICON VECTOR SẮC NÉT BẰNG PIL (KHÔNG DÙNG UNICODE EMOJI)
# =============================================================================
class VectorIconFactory:
    """Vẽ icon hình học tối giản nét mảnh (supersampling 4x) thay thế hoàn toàn Emoji."""

    def __init__(self):
        self._cache = {}

    def get_icon(self, name, color="#F3F4F6", size=16):
        key = (name, color, size)
        if key in self._cache:
            return self._cache[key]

        scale = 4
        canvas_size = size * scale
        img = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        w = max(5, int(1.6 * scale))

        if name == "pair":
            # Hai mũi tên ngược chiều xếp song song (đại diện so sánh cặp từ)
            y1 = int(canvas_size * 0.33)
            y2 = int(canvas_size * 0.67)
            x_left = int(canvas_size * 0.16)
            x_right = int(canvas_size * 0.84)
            ah = int(canvas_size * 0.14)
            # Mũi tên trên -> phải
            draw.line([(x_left, y1), (x_right, y1)], fill=color, width=w)
            draw.line([(x_right - ah, y1 - ah), (x_right, y1), (x_right - ah, y1 + ah)], fill=color, width=w)
            # Mũi tên dưới -> trái
            draw.line([(x_right, y2), (x_left, y2)], fill=color, width=w)
            draw.line([(x_left + ah, y2 - ah), (x_left, y2), (x_left + ah, y2 + ah)], fill=color, width=w)

        elif name == "book":
            # Kính lúp tối giản (đại diện tra cứu 1 từ)
            r = int(canvas_size * 0.25)
            cx = int(canvas_size * 0.42)
            cy = int(canvas_size * 0.42)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=color, width=w)
            hx1 = int(cx + r * 0.7)
            hy1 = int(cy + r * 0.7)
            hx2 = int(canvas_size * 0.84)
            hy2 = int(canvas_size * 0.84)
            draw.line([(hx1, hy1), (hx2, hy2)], fill=color, width=w)

        elif name == "sliders":
            # 3 thanh trượt chỉnh tham số (đại diện Mô hình & Benchmark)
            x1 = int(canvas_size * 0.16)
            x2 = int(canvas_size * 0.84)
            knobs = [(0.25, 0.35), (0.50, 0.68), (0.75, 0.42)]
            kr = int(canvas_size * 0.08)
            for ry, rx in knobs:
                y = int(canvas_size * ry)
                kx = int(canvas_size * rx)
                draw.line([(x1, y), (kx - kr, y)], fill=color, width=w)
                draw.line([(kx + kr, y), (x2, y)], fill=color, width=w)
                draw.ellipse([kx - kr, y - kr, kx + kr, y + kr], outline=color, width=w)

        elif name == "refresh":
            # Mũi tên vòng tròn cập nhật
            pad = int(canvas_size * 0.18)
            box = [pad, pad, canvas_size - pad, canvas_size - pad]
            draw.arc(box, start=35, end=315, fill=color, width=w)
            # Đầu mũi tên
            ax = int(canvas_size * 0.78)
            ay = int(canvas_size * 0.32)
            ah = int(canvas_size * 0.14)
            draw.line([(ax - ah, ay - int(ah * 0.4)), (ax, ay), (ax + int(ah * 0.2), ay - ah)], fill=color, width=w)

        elif name == "swap":
            # Mũi tên 2 chiều hoán đổi
            y1 = int(canvas_size * 0.35)
            y2 = int(canvas_size * 0.65)
            xl = int(canvas_size * 0.20)
            xr = int(canvas_size * 0.80)
            ah = int(canvas_size * 0.12)
            draw.line([(xl, y1), (xr, y1)], fill=color, width=w)
            draw.line([(xr - ah, y1 - ah), (xr, y1), (xr - ah, y1 + ah)], fill=color, width=w)
            draw.line([(xr, y2), (xl, y2)], fill=color, width=w)
            draw.line([(xl + ah, y2 - ah), (xl, y2), (xl + ah, y2 + ah)], fill=color, width=w)

        elif name == "folder":
            # Biểu tượng thư mục tối giản
            x1, y1 = int(canvas_size * 0.14), int(canvas_size * 0.24)
            x2, y2 = int(canvas_size * 0.86), int(canvas_size * 0.78)
            mid_x = int(canvas_size * 0.44)
            top_y = int(canvas_size * 0.36)
            draw.polygon(
                [(x1, y1), (mid_x, y1), (mid_x + int(canvas_size * 0.08), top_y), (x2, top_y), (x2, y2), (x1, y2)],
                outline=color,
                width=w
            )

        elif name == "dot":
            # Chấm tròn trạng thái mượt
            pad = int(canvas_size * 0.22)
            draw.ellipse([pad, pad, canvas_size - pad, canvas_size - pad], fill=color)

        elif name == "check":
            # Dấu tích tròn (Synonym)
            pad = int(canvas_size * 0.12)
            draw.ellipse([pad, pad, canvas_size - pad, canvas_size - pad], outline=color, width=w)
            p1 = (int(canvas_size * 0.32), int(canvas_size * 0.52))
            p2 = (int(canvas_size * 0.45), int(canvas_size * 0.65))
            p3 = (int(canvas_size * 0.69), int(canvas_size * 0.37))
            draw.line([p1, p2, p3], fill=color, width=w)

        elif name == "opposite":
            # Hai dấu đối nghịch bên trong vòng tròn (Antonym)
            pad = int(canvas_size * 0.12)
            draw.ellipse([pad, pad, canvas_size - pad, canvas_size - pad], outline=color, width=w)
            p1 = (int(canvas_size * 0.35), int(canvas_size * 0.35))
            p2 = (int(canvas_size * 0.65), int(canvas_size * 0.65))
            p3 = (int(canvas_size * 0.65), int(canvas_size * 0.35))
            p4 = (int(canvas_size * 0.35), int(canvas_size * 0.65))
            draw.line([p1, p2], fill=color, width=w)
            draw.line([p3, p4], fill=color, width=w)

        elif name == "neutral":
            # Gạch ngang trong vòng tròn (Unrelated)
            pad = int(canvas_size * 0.12)
            draw.ellipse([pad, pad, canvas_size - pad, canvas_size - pad], outline=color, width=w)
            y = int(canvas_size * 0.50)
            draw.line([(int(canvas_size * 0.32), y), (int(canvas_size * 0.68), y)], fill=color, width=w)

        resized = img.resize((size, size), LANCZOS_RESAMPLE)
        ctk_img = ctk.CTkImage(light_image=resized, dark_image=resized, size=(size, size))
        self._cache[key] = ctk_img
        return ctk_img


class KNNWordPairApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        detect_platform_fonts()

        self.title("k-NN Word Pair Classifier")
        self.geometry("1040x700")
        self.minsize(980, 650)
        self.configure(fg_color=COLOR_BG_MAIN)

        self.icons = VectorIconFactory()
        self.active_tab = "tab1"
        self._retrain_queue = queue.Queue()
        self._update_queue = queue.Queue()

        # Nạp Pipeline mô hình 12 chiều (CustomKNN)
        self.pipeline_data = self.load_or_init_pipeline()
        self.model = self.pipeline_data["model"]
        self.scaler = self.pipeline_data["scaler"]
        self.extractor = self.pipeline_data["extractor"]
        self.train_pairs = self.pipeline_data["train_pairs"]
        self.train_labels = self.pipeline_data["train_labels"]
        self.train_features_scaled = self.pipeline_data["train_features_scaled"]
        self.test_features_scaled = self.pipeline_data["test_features_scaled"]
        self.test_labels = self.pipeline_data["test_labels"]
        self.current_k = self.pipeline_data["best_k"]

        # Thiết lập bố cục chính (Sidebar trái + Nội dung phải)
        self.grid_rowconfigure(0, weight=1)
        self.grid_columnconfigure(1, weight=1)

        self.setup_sidebar()
        self.setup_content_tabs()

        # Hiển thị mặc định Tab 1
        self.select_tab("tab1")

    def load_or_init_pipeline(self):
        """Nạp pipeline từ models/knn_pipeline.pkl hoặc tự huấn luyện nếu chưa có."""
        ensure_nltk_resources()
        model_path = os.path.join(BASE_DIR, "models", "knn_pipeline.pkl")
        if os.path.exists(model_path):
            try:
                data = joblib.load(model_path)
                if data["train_features_scaled"].shape[1] == 12:
                    return data
            except Exception as e:
                print(f"[Warning] Cần cập nhật mô hình mới ({e})...")

        from train_and_test import main as run_train
        run_train()
        return joblib.load(model_path)

    # =========================================================================
    # SIDEBAR ĐIỀU HƯỚNG (FLUENT 2 — KHÔNG CỤM LOGO TRÊN CÙNG)
    # =========================================================================
    def setup_sidebar(self):
        self.sidebar_frame = ctk.CTkFrame(
            self,
            width=228,
            corner_radius=0,
            fg_color=COLOR_SIDEBAR,
            border_width=1,
            border_color=COLOR_BORDER_SUBTLE
        )
        self.sidebar_frame.grid(row=0, column=0, sticky="nsew")
        self.sidebar_frame.grid_propagate(False)
        self.sidebar_frame.grid_rowconfigure(4, weight=1)
        self.sidebar_frame.grid_columnconfigure(0, weight=1)

        # Ba mục điều hướng bắt đầu gọn gàng từ phía trên (cân đối sau khi bỏ logo)
        self.nav_items = {}
        nav_specs = [
            ("tab1", "Phân loại cặp từ", "pair", 0),
            ("tab2", "Tra cứu 1 từ", "book", 1),
            ("tab3", "Mô hình & Benchmark", "sliders", 2),
        ]

        for tab_id, label_text, icon_name, row_idx in nav_specs:
            top_pad = 24 if row_idx == 0 else 4
            wrap = ctk.CTkFrame(
                self.sidebar_frame,
                fg_color="transparent",
                corner_radius=8,
                height=42
            )
            wrap.grid(row=row_idx, column=0, padx=12, pady=(top_pad, 4), sticky="ew")
            wrap.grid_columnconfigure(1, weight=1)
            wrap.grid_propagate(False)

            pill = ctk.CTkFrame(
                wrap,
                width=3,
                height=20,
                corner_radius=2,
                fg_color="transparent"
            )
            pill.grid(row=0, column=0, padx=(6, 4), pady=11, sticky="ns")

            btn = ctk.CTkButton(
                wrap,
                text=f"  {label_text}",
                image=self.icons.get_icon(icon_name, COLOR_TEXT_SECONDARY, 16),
                compound="left",
                font=ctk.CTkFont(family=FONT_TEXT, size=13, weight="bold"),
                fg_color="transparent",
                text_color=COLOR_TEXT_SECONDARY,
                hover_color=COLOR_SURFACE,
                anchor="w",
                height=36,
                corner_radius=6,
                command=lambda tid=tab_id: self.select_tab(tid)
            )
            btn.grid(row=0, column=1, padx=(0, 4), pady=3, sticky="nsew")

            self.nav_items[tab_id] = {
                "wrap": wrap,
                "pill": pill,
                "btn": btn,
                "icon": icon_name
            }

        # Đường kẻ mảnh phân cách vùng trạng thái dưới Sidebar
        divider = ctk.CTkFrame(self.sidebar_frame, height=1, fg_color=COLOR_BORDER_SUBTLE)
        divider.grid(row=5, column=0, padx=16, pady=(8, 12), sticky="ew")

        # Khung trạng thái mô hình góc dưới Sidebar
        self.status_card = ctk.CTkFrame(
            self.sidebar_frame,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        self.status_card.grid(row=6, column=0, padx=14, pady=(0, 10), sticky="ew")

        status_header = ctk.CTkFrame(self.status_card, fg_color="transparent")
        status_header.pack(fill="x", padx=12, pady=(10, 6))

        status_dot_lbl = ctk.CTkLabel(
            status_header,
            text=" Model Active",
            image=self.icons.get_icon("dot", COLOR_SYN_FG, 12),
            compound="left",
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            text_color=COLOR_SYN_FG
        )
        status_dot_lbl.pack(anchor="w")

        acc_pct = self.pipeline_data["metrics"]["accuracy"] * 100
        self.lbl_sidebar_k = ctk.CTkLabel(
            self.status_card,
            text=(
                f"Mô hình : CustomKNN (k={self.current_k})\n"
                f"Độ chính xác: {acc_pct:.2f}%\n"
                f"Tập học : {len(self.train_pairs)} cặp từ"
            ),
            font=ctk.CTkFont(family=FONT_MONO, size=11),
            text_color=COLOR_TEXT_SECONDARY,
            justify="left"
        )
        self.lbl_sidebar_k.pack(anchor="w", padx=12, pady=(0, 10))

        # Nút Cập nhật bản mới từ GitHub
        self.btn_update = ctk.CTkButton(
            self.sidebar_frame,
            text="  Cập nhật từ GitHub",
            image=self.icons.get_icon("refresh", COLOR_ACCENT_HOVER, 15),
            compound="left",
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            fg_color=COLOR_SURFACE,
            hover_color=COLOR_SURFACE_ELEVATED,
            text_color=COLOR_ACCENT_HOVER,
            border_width=1,
            border_color=COLOR_BORDER,
            height=36,
            corner_radius=8,
            command=self.trigger_github_update
        )
        self.btn_update.grid(row=7, column=0, padx=14, pady=(0, 18), sticky="ew")

    def select_tab(self, tab_id):
        """Chuyển đổi giao diện giữa 3 tab chức năng và cập nhật trạng thái active sidebar."""
        self.active_tab = tab_id
        for tid, item in self.nav_items.items():
            is_active = (tid == tab_id)
            item["wrap"].configure(fg_color=COLOR_SURFACE if is_active else "transparent")
            item["pill"].configure(fg_color=COLOR_ACCENT if is_active else "transparent")
            item["btn"].configure(
                fg_color=COLOR_SURFACE if is_active else "transparent",
                hover_color=COLOR_SURFACE_ELEVATED if is_active else COLOR_SURFACE,
                text_color=COLOR_TEXT_MAIN if is_active else COLOR_TEXT_SECONDARY,
                image=self.icons.get_icon(
                    item["icon"],
                    COLOR_TEXT_MAIN if is_active else COLOR_TEXT_SECONDARY,
                    16
                )
            )

        self.tab1_frame.grid_forget()
        self.tab2_frame.grid_forget()
        self.tab3_frame.grid_forget()

        if tab_id == "tab1":
            self.tab1_frame.grid(row=0, column=1, sticky="nsew", padx=24, pady=22)
        elif tab_id == "tab2":
            self.tab2_frame.grid(row=0, column=1, sticky="nsew", padx=24, pady=22)
        elif tab_id == "tab3":
            self.tab3_frame.grid(row=0, column=1, sticky="nsew", padx=24, pady=22)
            self.after(20, self.refresh_plot_image)

    # =========================================================================
    # KHỞI TẠO CÁC TAB NỘI DUNG
    # =========================================================================
    def setup_content_tabs(self):
        self.tab1_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.build_tab1()

        self.tab2_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.build_tab2()

        self.tab3_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.build_tab3()

    # =========================================================================
    # TAB 1: PHÂN LOẠI CẶP TỪ
    # =========================================================================
    def build_tab1(self):
        self.tab1_frame.grid_rowconfigure(2, weight=1)
        self.tab1_frame.grid_columnconfigure(0, weight=1)

        # Tiêu đề Tab 1
        header_frame = ctk.CTkFrame(self.tab1_frame, fg_color="transparent")
        header_frame.grid(row=0, column=0, sticky="ew", pady=(0, 12))

        title = ctk.CTkLabel(
            header_frame,
            text="Phân loại cặp từ",
            font=ctk.CTkFont(family=FONT_DISPLAY, size=22, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        title.pack(anchor="w")

        # Khung nhập liệu
        input_card = ctk.CTkFrame(
            self.tab1_frame,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        input_card.grid(row=1, column=0, sticky="ew", pady=(0, 14))

        input_row = ctk.CTkFrame(input_card, fg_color="transparent")
        input_row.pack(fill="x", padx=16, pady=(16, 12))

        self.entry_w1 = ctk.CTkEntry(
            input_row,
            placeholder_text="Từ thứ nhất (vd: tall)",
            height=42,
            corner_radius=8,
            font=ctk.CTkFont(family=FONT_TEXT, size=14),
            fg_color=COLOR_SURFACE_ELEVATED,
            border_width=1,
            border_color=COLOR_BORDER,
            text_color=COLOR_TEXT_MAIN,
            placeholder_text_color=COLOR_TEXT_MUTED
        )
        self.entry_w1.pack(side="left", fill="x", expand=True, padx=(0, 8))
        self.entry_w1.bind("<Return>", lambda event: self.classify_pair())

        btn_swap = ctk.CTkButton(
            input_row,
            text="",
            image=self.icons.get_icon("swap", COLOR_TEXT_SECONDARY, 16),
            width=42,
            height=42,
            corner_radius=8,
            fg_color=COLOR_SURFACE_ELEVATED,
            hover_color=COLOR_SURFACE_HOVER,
            border_width=1,
            border_color=COLOR_BORDER,
            command=self.swap_words
        )
        btn_swap.pack(side="left", padx=2)

        self.entry_w2 = ctk.CTkEntry(
            input_row,
            placeholder_text="Từ thứ hai (vd: short)",
            height=42,
            corner_radius=8,
            font=ctk.CTkFont(family=FONT_TEXT, size=14),
            fg_color=COLOR_SURFACE_ELEVATED,
            border_width=1,
            border_color=COLOR_BORDER,
            text_color=COLOR_TEXT_MAIN,
            placeholder_text_color=COLOR_TEXT_MUTED
        )
        self.entry_w2.pack(side="left", fill="x", expand=True, padx=(8, 12))
        self.entry_w2.bind("<Return>", lambda event: self.classify_pair())

        # Nút phân loại chính (Chỉ giữ chữ "PHÂN LOẠI", bỏ icon tên lửa & "(RUN k-NN)")
        btn_run = ctk.CTkButton(
            input_row,
            text="PHÂN LOẠI",
            width=144,
            height=42,
            corner_radius=8,
            font=ctk.CTkFont(family=FONT_TEXT, size=13, weight="bold"),
            fg_color=COLOR_ACCENT,
            hover_color=COLOR_ACCENT_HOVER,
            text_color="#FFFFFF",
            command=self.classify_pair
        )
        btn_run.pack(side="right")

        # Hàng nút thử cặp mẫu nhanh
        samples_frame = ctk.CTkFrame(input_card, fg_color="transparent")
        samples_frame.pack(fill="x", padx=16, pady=(0, 14))

        lbl_sample = ctk.CTkLabel(
            samples_frame,
            text="Mẫu nhanh:",
            font=ctk.CTkFont(family=FONT_TEXT, size=11, weight="bold"),
            text_color=COLOR_TEXT_MUTED
        )
        lbl_sample.pack(side="left", padx=(0, 8))

        samples = [
            ("tall", "short"),
            ("tall", "high"),
            ("hot", "cold"),
            ("happy", "glad"),
            ("fun", "boring"),
            ("better", "worse"),
            ("color", "colour"),
            ("apple", "car")
        ]

        for w1, w2 in samples:
            btn_s = ctk.CTkButton(
                samples_frame,
                text=f"{w1} / {w2}",
                height=26,
                corner_radius=6,
                font=ctk.CTkFont(family=FONT_TEXT, size=11),
                fg_color=COLOR_SURFACE_ELEVATED,
                hover_color=COLOR_SURFACE_HOVER,
                text_color=COLOR_TEXT_SECONDARY,
                command=lambda a=w1, b=w2: self.fill_and_classify(a, b)
            )
            btn_s.pack(side="left", padx=3)

        # Khu vực Kết quả phân loại (trải rộng toàn bộ vùng dưới Tab 1)
        results_grid = ctk.CTkFrame(self.tab1_frame, fg_color="transparent")
        results_grid.grid(row=2, column=0, sticky="nsew")
        results_grid.grid_rowconfigure(0, weight=1)
        results_grid.grid_columnconfigure(0, weight=1)

        # Thẻ Kết quả phân loại & Xác suất
        self.card_prediction = ctk.CTkFrame(
            results_grid,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        self.card_prediction.grid(row=0, column=0, sticky="nsew")

        lbl_pred_title = ctk.CTkLabel(
            self.card_prediction,
            text="KẾT QUẢ PHÂN LOẠI",
            font=ctk.CTkFont(family=FONT_TEXT, size=11, weight="bold"),
            text_color=COLOR_TEXT_MUTED
        )
        lbl_pred_title.pack(anchor="w", padx=20, pady=(18, 12))

        self.badge_container = ctk.CTkFrame(
            self.card_prediction,
            fg_color=COLOR_SURFACE_ELEVATED,
            corner_radius=8,
            border_width=1,
            border_color=COLOR_BORDER,
            height=58
        )
        self.badge_container.pack(fill="x", padx=20, pady=(0, 16))
        self.badge_container.pack_propagate(False)

        self.lbl_main_badge = ctk.CTkLabel(
            self.badge_container,
            text="CHƯA CÓ KẾT QUẢ",
            font=ctk.CTkFont(family=FONT_DISPLAY, size=16, weight="bold"),
            text_color=COLOR_TEXT_MUTED
        )
        self.lbl_main_badge.pack(expand=True, fill="both", padx=12)

        conf_container = ctk.CTkFrame(self.card_prediction, fg_color="transparent")
        conf_container.pack(fill="x", padx=20, pady=(4, 20))

        # Thanh xác suất 1: Đồng nghĩa
        self.lbl_prob_syn, self.val_prob_syn, self.bar_prob_syn = self._create_prob_row(
            conf_container, "Đồng nghĩa (Synonym)", COLOR_SYN_FG
        )
        # Thanh xác suất 2: Trái nghĩa
        self.lbl_prob_ant, self.val_prob_ant, self.bar_prob_ant = self._create_prob_row(
            conf_container, "Trái nghĩa (Antonym)", COLOR_ANT_FG
        )
        # Thanh xác suất 3: Không liên quan
        self.lbl_prob_unrel, self.val_prob_unrel, self.bar_prob_unrel = self._create_prob_row(
            conf_container, "Không liên quan (Unrelated)", COLOR_UNREL_FG
        )

    def _create_prob_row(self, parent, title_text, bar_color):
        row_header = ctk.CTkFrame(parent, fg_color="transparent")
        row_header.pack(fill="x", pady=(6, 4))

        lbl_title = ctk.CTkLabel(
            row_header,
            text=title_text,
            font=ctk.CTkFont(family=FONT_TEXT, size=12),
            text_color=COLOR_TEXT_SECONDARY
        )
        lbl_title.pack(side="left")

        lbl_val = ctk.CTkLabel(
            row_header,
            text="0.0%",
            font=ctk.CTkFont(family=FONT_MONO, size=12, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        lbl_val.pack(side="right")

        bar = ctk.CTkProgressBar(
            parent,
            height=8,
            corner_radius=4,
            fg_color=COLOR_SURFACE_ELEVATED,
            progress_color=bar_color
        )
        bar.pack(fill="x", pady=(0, 8))
        bar.set(0)
        return lbl_title, lbl_val, bar

    def swap_words(self):
        w1 = self.entry_w1.get()
        w2 = self.entry_w2.get()
        self.entry_w1.delete(0, "end")
        self.entry_w2.delete(0, "end")
        self.entry_w1.insert(0, w2)
        self.entry_w2.insert(0, w1)

    def fill_and_classify(self, w1, w2):
        self.entry_w1.delete(0, "end")
        self.entry_w2.delete(0, "end")
        self.entry_w1.insert(0, w1)
        self.entry_w2.insert(0, w2)
        self.classify_pair()

    def classify_pair(self):
        w1 = self.entry_w1.get().strip().lower()
        w2 = self.entry_w2.get().strip().lower()

        res = classify_word_pair(w1, w2, model=self.model, scaler=self.scaler, extractor=self.extractor)

        if res["status"] in ("error", "not_found"):
            self.badge_container.configure(fg_color=COLOR_WARN_BG, border_color=COLOR_WARN_BORDER)
            self.lbl_main_badge.configure(
                text=res["message"],
                image=None,
                font=ctk.CTkFont(family=FONT_TEXT, size=13, weight="bold"),
                text_color=COLOR_WARN_FG
            )
            return

        pred_label = res["pred_label"]
        probs = res["probabilities"]

        if pred_label == 1:
            self.badge_container.configure(fg_color=COLOR_SYN_BG, border_color=COLOR_SYN_BORDER)
            self.lbl_main_badge.configure(
                text=f"  ĐỒNG NGHĨA (SYNONYM) — {probs[1] * 100:.1f}%",
                image=self.icons.get_icon("check", COLOR_SYN_FG, 18),
                compound="left",
                font=ctk.CTkFont(family=FONT_DISPLAY, size=15, weight="bold"),
                text_color=COLOR_SYN_FG
            )
        elif pred_label == 0:
            self.badge_container.configure(fg_color=COLOR_ANT_BG, border_color=COLOR_ANT_BORDER)
            self.lbl_main_badge.configure(
                text=f"  TRÁI NGHĨA (ANTONYM) — {probs[0] * 100:.1f}%",
                image=self.icons.get_icon("opposite", COLOR_ANT_FG, 18),
                compound="left",
                font=ctk.CTkFont(family=FONT_DISPLAY, size=15, weight="bold"),
                text_color=COLOR_ANT_FG
            )
        else:
            self.badge_container.configure(fg_color=COLOR_UNREL_BG, border_color=COLOR_UNREL_BORDER)
            self.lbl_main_badge.configure(
                text=f"  KHÔNG LIÊN QUAN — {probs[2] * 100:.1f}%",
                image=self.icons.get_icon("neutral", COLOR_UNREL_FG, 18),
                compound="left",
                font=ctk.CTkFont(family=FONT_DISPLAY, size=15, weight="bold"),
                text_color=COLOR_UNREL_FG
            )

        # Cập nhật 3 thanh xác suất
        self.val_prob_syn.configure(text=f"{probs[1] * 100:.1f}%")
        self.bar_prob_syn.set(probs[1])

        self.val_prob_ant.configure(text=f"{probs[0] * 100:.1f}%")
        self.bar_prob_ant.set(probs[0])

        self.val_prob_unrel.configure(text=f"{probs[2] * 100:.1f}%")
        self.bar_prob_unrel.set(probs[2])

    # =========================================================================
    # TAB 2: TRA CỨU 1 TỪ (WORD EXPLORER)
    # =========================================================================
    def build_tab2(self):
        self.tab2_frame.grid_rowconfigure(2, weight=1)
        self.tab2_frame.grid_columnconfigure(0, weight=1)
        self.tab2_frame.grid_columnconfigure(1, weight=1)

        header = ctk.CTkFrame(self.tab2_frame, fg_color="transparent")
        header.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 14))

        title = ctk.CTkLabel(
            header,
            text="Tra cứu 1 từ",
            font=ctk.CTkFont(family=FONT_DISPLAY, size=22, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        title.pack(anchor="w")

        desc = ctk.CTkLabel(
            header,
            text="Quét nghĩa thông dụng trong WordNet & Từ điển Đời thường, tự động phân tách 2 cột với ngưỡng tin cậy >= 70%.",
            font=ctk.CTkFont(family=FONT_TEXT, size=12),
            text_color=COLOR_TEXT_SECONDARY
        )
        desc.pack(anchor="w", pady=(3, 0))

        explore_input_card = ctk.CTkFrame(
            self.tab2_frame,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        explore_input_card.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(0, 14))

        input_row = ctk.CTkFrame(explore_input_card, fg_color="transparent")
        input_row.pack(fill="x", padx=16, pady=(16, 12))

        self.entry_explorer = ctk.CTkEntry(
            input_row,
            placeholder_text="Nhập 1 từ tiếng Anh (vd: tall, happy, fun, smart, rich, cold)...",
            height=42,
            corner_radius=8,
            font=ctk.CTkFont(family=FONT_TEXT, size=14),
            fg_color=COLOR_SURFACE_ELEVATED,
            border_width=1,
            border_color=COLOR_BORDER,
            text_color=COLOR_TEXT_MAIN,
            placeholder_text_color=COLOR_TEXT_MUTED
        )
        self.entry_explorer.pack(side="left", fill="x", expand=True, padx=(0, 12))
        self.entry_explorer.bind("<Return>", lambda event: self.run_word_explorer())

        btn_explore = ctk.CTkButton(
            input_row,
            text="QUÉT TỪ LIÊN QUAN",
            width=180,
            height=42,
            corner_radius=8,
            font=ctk.CTkFont(family=FONT_TEXT, size=13, weight="bold"),
            fg_color=COLOR_ACCENT,
            hover_color=COLOR_ACCENT_HOVER,
            text_color="#FFFFFF",
            command=self.run_word_explorer
        )
        btn_explore.pack(side="right")

        quick_words = ["tall", "happy", "fun", "smart", "hot", "rich", "apple", "table"]
        quick_frame = ctk.CTkFrame(explore_input_card, fg_color="transparent")
        quick_frame.pack(fill="x", padx=16, pady=(0, 14))

        lbl_qw = ctk.CTkLabel(
            quick_frame,
            text="Từ mẫu nhanh:",
            font=ctk.CTkFont(family=FONT_TEXT, size=11, weight="bold"),
            text_color=COLOR_TEXT_MUTED
        )
        lbl_qw.pack(side="left", padx=(0, 8))

        for qw in quick_words:
            btn_qw = ctk.CTkButton(
                quick_frame,
                text=qw,
                height=26,
                width=58,
                corner_radius=6,
                font=ctk.CTkFont(family=FONT_TEXT, size=11),
                fg_color=COLOR_SURFACE_ELEVATED,
                hover_color=COLOR_SURFACE_HOVER,
                text_color=COLOR_TEXT_SECONDARY,
                command=lambda w=qw: self.fill_explorer_and_run(w)
            )
            btn_qw.pack(side="left", padx=3)

        # Cột Đồng nghĩa (trái)
        self.card_syn_col = ctk.CTkFrame(
            self.tab2_frame,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        self.card_syn_col.grid(row=2, column=0, sticky="nsew", padx=(0, 8))
        self.card_syn_col.grid_rowconfigure(1, weight=1)
        self.card_syn_col.grid_columnconfigure(0, weight=1)

        syn_header = ctk.CTkFrame(self.card_syn_col, fg_color="transparent")
        syn_header.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))

        lbl_syn_title = ctk.CTkLabel(
            syn_header,
            text="  TỪ ĐỒNG NGHĨA (SYNONYMS)",
            image=self.icons.get_icon("dot", COLOR_SYN_FG, 12),
            compound="left",
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            text_color=COLOR_SYN_FG
        )
        lbl_syn_title.pack(side="left")

        self.lbl_syn_count_pill = ctk.CTkLabel(
            syn_header,
            text="0 từ",
            font=ctk.CTkFont(family=FONT_MONO, size=11, weight="bold"),
            fg_color=COLOR_SYN_BG,
            text_color=COLOR_SYN_FG,
            corner_radius=6,
            padx=8,
            pady=2
        )
        self.lbl_syn_count_pill.pack(side="right")

        self.scroll_syn_col = ctk.CTkScrollableFrame(
            self.card_syn_col,
            fg_color=COLOR_BG_MAIN,
            corner_radius=8,
            border_width=1,
            border_color=COLOR_BORDER_SUBTLE
        )
        self.scroll_syn_col.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))

        # Cột Trái nghĩa (phải)
        self.card_ant_col = ctk.CTkFrame(
            self.tab2_frame,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        self.card_ant_col.grid(row=2, column=1, sticky="nsew", padx=(8, 0))
        self.card_ant_col.grid_rowconfigure(1, weight=1)
        self.card_ant_col.grid_columnconfigure(0, weight=1)

        ant_header = ctk.CTkFrame(self.card_ant_col, fg_color="transparent")
        ant_header.grid(row=0, column=0, sticky="ew", padx=16, pady=(14, 10))

        lbl_ant_title = ctk.CTkLabel(
            ant_header,
            text="  TỪ TRÁI NGHĨA (ANTONYMS)",
            image=self.icons.get_icon("dot", COLOR_ANT_FG, 12),
            compound="left",
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            text_color=COLOR_ANT_FG
        )
        lbl_ant_title.pack(side="left")

        self.lbl_ant_count_pill = ctk.CTkLabel(
            ant_header,
            text="0 từ",
            font=ctk.CTkFont(family=FONT_MONO, size=11, weight="bold"),
            fg_color=COLOR_ANT_BG,
            text_color=COLOR_ANT_FG,
            corner_radius=6,
            padx=8,
            pady=2
        )
        self.lbl_ant_count_pill.pack(side="right")

        self.scroll_ant_col = ctk.CTkScrollableFrame(
            self.card_ant_col,
            fg_color=COLOR_BG_MAIN,
            corner_radius=8,
            border_width=1,
            border_color=COLOR_BORDER_SUBTLE
        )
        self.scroll_ant_col.grid(row=1, column=0, sticky="nsew", padx=14, pady=(0, 14))

    def fill_explorer_and_run(self, word):
        self.entry_explorer.delete(0, "end")
        self.entry_explorer.insert(0, word)
        self.run_word_explorer()

    def run_word_explorer(self):
        target = self.entry_explorer.get().strip().lower()

        for widget in self.scroll_syn_col.winfo_children():
            widget.destroy()
        for widget in self.scroll_ant_col.winfo_children():
            widget.destroy()

        result = explore_single_word(
            target,
            model=self.model,
            scaler=self.scaler,
            extractor=self.extractor,
            min_confidence=70.0
        )

        if result["status"] in ("error", "not_found"):
            lbl_err1 = ctk.CTkLabel(
                self.scroll_syn_col,
                text=result["message"],
                font=ctk.CTkFont(family=FONT_TEXT, size=12),
                text_color=COLOR_WARN_FG,
                wraplength=260,
                justify="center"
            )
            lbl_err1.pack(pady=48, padx=16)
            lbl_err2 = ctk.CTkLabel(
                self.scroll_ant_col,
                text=result["message"],
                font=ctk.CTkFont(family=FONT_TEXT, size=12),
                text_color=COLOR_WARN_FG,
                wraplength=260,
                justify="center"
            )
            lbl_err2.pack(pady=48, padx=16)
            self.lbl_syn_count_pill.configure(text="0 từ")
            self.lbl_ant_count_pill.configure(text="0 từ")
            return

        synonyms_found = result["synonyms"]
        antonyms_found = result["antonyms"]

        # Cập nhật Cột Đồng nghĩa
        self.lbl_syn_count_pill.configure(text=f"{len(synonyms_found)} từ")
        if not synonyms_found:
            lbl_empty = ctk.CTkLabel(
                self.scroll_syn_col,
                text="Không có từ đồng nghĩa đạt ngưỡng tin cậy >= 70%.",
                font=ctk.CTkFont(family=FONT_TEXT, size=12),
                text_color=COLOR_TEXT_MUTED,
                wraplength=260,
                justify="center"
            )
            lbl_empty.pack(pady=48, padx=16)
        else:
            for cand, conf in synonyms_found:
                self._add_explorer_row(self.scroll_syn_col, target, cand, conf, COLOR_SYN_FG, COLOR_SYN_BG)

        # Cập nhật Cột Trái nghĩa
        self.lbl_ant_count_pill.configure(text=f"{len(antonyms_found)} từ")
        if not antonyms_found:
            lbl_empty = ctk.CTkLabel(
                self.scroll_ant_col,
                text="Không có từ trái nghĩa phù hợp cho từ này\n(thường gặp ở danh từ cụ thể).",
                font=ctk.CTkFont(family=FONT_TEXT, size=12),
                text_color=COLOR_TEXT_MUTED,
                wraplength=260,
                justify="center"
            )
            lbl_empty.pack(pady=48, padx=16)
        else:
            for cand, conf in antonyms_found:
                self._add_explorer_row(self.scroll_ant_col, target, cand, conf, COLOR_ANT_FG, COLOR_ANT_BG)

    def _add_explorer_row(self, parent, target_word, cand, conf, fg_color, bg_tint):
        row = ctk.CTkFrame(
            parent,
            fg_color=COLOR_SURFACE,
            height=40,
            corner_radius=8,
            border_width=1,
            border_color=COLOR_BORDER_SUBTLE
        )
        row.pack(fill="x", pady=3, padx=2)
        row.pack_propagate(False)

        lbl_w = ctk.CTkLabel(
            row,
            text=cand,
            font=ctk.CTkFont(family=FONT_TEXT, size=13, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        lbl_w.pack(side="left", padx=12)

        btn_test = ctk.CTkButton(
            row,
            text="Thử cặp ->",
            width=74,
            height=26,
            corner_radius=6,
            font=ctk.CTkFont(family=FONT_TEXT, size=11),
            fg_color=COLOR_SURFACE_ELEVATED,
            hover_color=COLOR_SURFACE_HOVER,
            text_color=COLOR_TEXT_SECONDARY,
            command=lambda c=cand: self.jump_to_pair_classifier(target_word, c)
        )
        btn_test.pack(side="right", padx=(4, 8))

        lbl_conf = ctk.CTkLabel(
            row,
            text=f"{conf:.1f}%",
            font=ctk.CTkFont(family=FONT_MONO, size=11, weight="bold"),
            fg_color=bg_tint,
            text_color=fg_color,
            corner_radius=5,
            padx=7,
            pady=2
        )
        lbl_conf.pack(side="right", padx=6)

    def jump_to_pair_classifier(self, w1, w2):
        self.select_tab("tab1")
        self.fill_and_classify(w1, w2)

    # =========================================================================
    # TAB 3: MÔ HÌNH & BENCHMARK
    # =========================================================================
    def build_tab3(self):
        self.tab3_frame.grid_rowconfigure(3, weight=1)
        self.tab3_frame.grid_columnconfigure(0, weight=1)

        header = ctk.CTkFrame(self.tab3_frame, fg_color="transparent")
        header.grid(row=0, column=0, sticky="ew", pady=(0, 14))

        title = ctk.CTkLabel(
            header,
            text="Mô hình & Benchmark",
            font=ctk.CTkFont(family=FONT_DISPLAY, size=22, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        title.pack(anchor="w")

        desc = ctk.CTkLabel(
            header,
            text="Tùy chỉnh siêu tham số thuật toán CustomKNN trên không gian 12 đặc trưng và xem biểu đồ đánh giá.",
            font=ctk.CTkFont(family=FONT_TEXT, size=12),
            text_color=COLOR_TEXT_SECONDARY
        )
        desc.pack(anchor="w", pady=(3, 0))

        # 4 Thẻ chỉ số KPI đồng bộ Fluent 2 (không phối màu cầu vồng rời rạc)
        kpi_frame = ctk.CTkFrame(self.tab3_frame, fg_color="transparent")
        kpi_frame.grid(row=1, column=0, sticky="ew", pady=(0, 12))
        for col in range(4):
            kpi_frame.grid_columnconfigure(col, weight=1)

        metrics = self.pipeline_data["metrics"]
        self.kpi_acc = self.create_kpi_card(kpi_frame, 0, "Accuracy (Độ chính xác)", f"{metrics['accuracy']*100:.2f}%", COLOR_ACCENT_HOVER)
        self.kpi_f1 = self.create_kpi_card(kpi_frame, 1, "Macro F1-Score", f"{metrics['f1']*100:.2f}%", COLOR_SYN_FG)
        self.kpi_prec = self.create_kpi_card(kpi_frame, 2, "Macro Precision", f"{metrics['precision']*100:.2f}%", COLOR_TEXT_MAIN)
        self.kpi_rec = self.create_kpi_card(kpi_frame, 3, "Macro Recall", f"{metrics['recall']*100:.2f}%", COLOR_TEXT_MAIN)

        # Khung điều khiển huấn luyện lại
        control_card = ctk.CTkFrame(
            self.tab3_frame,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        control_card.grid(row=2, column=0, sticky="ew", pady=(0, 12))

        ctrl_row = ctk.CTkFrame(control_card, fg_color="transparent")
        ctrl_row.pack(fill="x", padx=18, pady=14)

        # 1. Slider k
        k_frame = ctk.CTkFrame(ctrl_row, fg_color="transparent")
        k_frame.pack(side="left", padx=(0, 18))

        self.lbl_k_slider = ctk.CTkLabel(
            k_frame,
            text=f"Số láng giềng k: {self.current_k}",
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        self.lbl_k_slider.pack(anchor="w")

        self.slider_k = ctk.CTkSlider(
            k_frame,
            from_=1,
            to=21,
            number_of_steps=20,
            width=185,
            fg_color=COLOR_SURFACE_ELEVATED,
            progress_color=COLOR_ACCENT,
            button_color=COLOR_ACCENT_HOVER,
            button_hover_color="#FFFFFF",
            command=self.on_slider_k_changed
        )
        self.slider_k.set(self.current_k)
        self.slider_k.pack(pady=(6, 0))

        # 2. Metric dropdown
        metric_frame = ctk.CTkFrame(ctrl_row, fg_color="transparent")
        metric_frame.pack(side="left", padx=14)

        lbl_m = ctk.CTkLabel(
            metric_frame,
            text="Khoảng cách (Metric):",
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        lbl_m.pack(anchor="w")

        self.opt_metric = ctk.CTkOptionMenu(
            metric_frame,
            values=["euclidean", "manhattan", "cosine"],
            width=132,
            height=32,
            corner_radius=6,
            font=ctk.CTkFont(family=FONT_TEXT, size=12),
            fg_color=COLOR_SURFACE_ELEVATED,
            button_color=COLOR_BORDER,
            button_hover_color=COLOR_SURFACE_HOVER,
            dropdown_fg_color=COLOR_SURFACE,
            dropdown_hover_color=COLOR_SURFACE_HOVER,
            dropdown_text_color=COLOR_TEXT_MAIN,
            text_color=COLOR_TEXT_MAIN
        )
        self.opt_metric.set("euclidean")
        self.opt_metric.pack(pady=(4, 0))

        # 3. Weights dropdown
        weight_frame = ctk.CTkFrame(ctrl_row, fg_color="transparent")
        weight_frame.pack(side="left", padx=14)

        lbl_w = ctk.CTkLabel(
            weight_frame,
            text="Trọng số phiếu bầu:",
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            text_color=COLOR_TEXT_MAIN
        )
        lbl_w.pack(anchor="w")

        self.opt_weight = ctk.CTkOptionMenu(
            weight_frame,
            values=["distance", "uniform"],
            width=124,
            height=32,
            corner_radius=6,
            font=ctk.CTkFont(family=FONT_TEXT, size=12),
            fg_color=COLOR_SURFACE_ELEVATED,
            button_color=COLOR_BORDER,
            button_hover_color=COLOR_SURFACE_HOVER,
            dropdown_fg_color=COLOR_SURFACE,
            dropdown_hover_color=COLOR_SURFACE_HOVER,
            dropdown_text_color=COLOR_TEXT_MAIN,
            text_color=COLOR_TEXT_MAIN
        )
        self.opt_weight.set("distance")
        self.opt_weight.pack(pady=(4, 0))

        # 4. Button Huấn luyện lại
        self.btn_retrain = ctk.CTkButton(
            ctrl_row,
            text="HUẤN LUYỆN LẠI",
            width=152,
            height=38,
            corner_radius=8,
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            fg_color=COLOR_ACCENT,
            hover_color=COLOR_ACCENT_HOVER,
            text_color="#FFFFFF",
            command=self.retrain_model
        )
        self.btn_retrain.pack(side="right", pady=(8, 0))

        # Khung Xem Đồ thị Báo cáo
        plot_card = ctk.CTkFrame(
            self.tab3_frame,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        plot_card.grid(row=3, column=0, sticky="nsew")
        plot_card.grid_rowconfigure(1, weight=1)
        plot_card.grid_columnconfigure(0, weight=1)

        plot_top = ctk.CTkFrame(plot_card, fg_color="transparent")
        plot_top.grid(row=0, column=0, sticky="ew", padx=16, pady=(12, 8))

        self.seg_plot = ctk.CTkSegmentedButton(
            plot_top,
            values=["Biểu đồ Tối ưu k", "Ma trận Nhầm lẫn"],
            font=ctk.CTkFont(family=FONT_TEXT, size=12, weight="bold"),
            fg_color=COLOR_SURFACE_ELEVATED,
            selected_color=COLOR_ACCENT,
            selected_hover_color=COLOR_ACCENT_HOVER,
            unselected_color=COLOR_SURFACE_ELEVATED,
            unselected_hover_color=COLOR_SURFACE_HOVER,
            text_color=COLOR_TEXT_MAIN,
            command=lambda v: self.refresh_plot_image()
        )
        self.seg_plot.set("Biểu đồ Tối ưu k")
        self.seg_plot.pack(side="left")

        btn_open_folder = ctk.CTkButton(
            plot_top,
            text="  Mở thư mục Plots",
            image=self.icons.get_icon("folder", COLOR_TEXT_SECONDARY, 14),
            compound="left",
            width=152,
            height=30,
            corner_radius=6,
            font=ctk.CTkFont(family=FONT_TEXT, size=11, weight="bold"),
            fg_color=COLOR_SURFACE_ELEVATED,
            hover_color=COLOR_SURFACE_HOVER,
            border_width=1,
            border_color=COLOR_BORDER,
            text_color=COLOR_TEXT_SECONDARY,
            command=self.open_plots_folder
        )
        btn_open_folder.pack(side="right")

        self.plot_display = ctk.CTkLabel(plot_card, text="", fg_color=COLOR_BG_MAIN, corner_radius=8)
        self.plot_display.grid(row=1, column=0, sticky="nsew", padx=16, pady=(0, 14))

    def create_kpi_card(self, parent, col, title, value, accent_text_color):
        card = ctk.CTkFrame(
            parent,
            fg_color=COLOR_SURFACE,
            corner_radius=10,
            border_width=1,
            border_color=COLOR_BORDER
        )
        pad_l = 0 if col == 0 else 5
        pad_r = 0 if col == 3 else 5
        card.grid(row=0, column=col, sticky="ew", padx=(pad_l, pad_r))

        t = ctk.CTkLabel(
            card,
            text=title,
            font=ctk.CTkFont(family=FONT_TEXT, size=11),
            text_color=COLOR_TEXT_SECONDARY
        )
        t.pack(anchor="w", padx=14, pady=(12, 2))

        val_lbl = ctk.CTkLabel(
            card,
            text=value,
            font=ctk.CTkFont(family=FONT_MONO, size=21, weight="bold"),
            text_color=accent_text_color
        )
        val_lbl.pack(anchor="w", padx=14, pady=(0, 12))
        return val_lbl

    def on_slider_k_changed(self, val):
        self.current_k = int(round(val))
        self.lbl_k_slider.configure(text=f"Số láng giềng k: {self.current_k}")

    def retrain_model(self):
        """Huấn luyện lại CustomKNN bằng luồng nền an toàn qua Queue để giao diện không bị đơ."""
        k = self.current_k
        metric = self.opt_metric.get()
        weight = self.opt_weight.get()

        # Làm rỗng queue cũ nếu có
        while not self._retrain_queue.empty():
            try:
                self._retrain_queue.get_nowait()
            except queue.Empty:
                break

        self.btn_retrain.configure(state="disabled", text="ĐANG TÍNH...")

        def worker():
            new_clf = CustomKNN(n_neighbors=k, weights=weight, metric=metric)
            new_clf.fit(self.train_features_scaled, self.train_labels)
            y_pred = new_clf.predict(self.test_features_scaled)

            acc = accuracy_score(self.test_labels, y_pred)
            f1 = f1_score(self.test_labels, y_pred, average="macro")
            prec = precision_score(self.test_labels, y_pred, average="macro")
            rec = recall_score(self.test_labels, y_pred, average="macro")
            self._retrain_queue.put((new_clf, k, acc, f1, prec, rec))

        threading.Thread(target=worker, daemon=True).start()
        self.after(50, self._poll_retrain_queue)

    def _poll_retrain_queue(self):
        """Kiểm tra kết quả huấn luyện từ luồng chính (tránh lỗi Tk multi-thread)."""
        try:
            res = self._retrain_queue.get_nowait()
            self._on_retrain_done(*res)
        except queue.Empty:
            if self.winfo_exists():
                self.after(50, self._poll_retrain_queue)

    def _on_retrain_done(self, new_clf, k, acc, f1, prec, rec):
        self.model = new_clf
        self.kpi_acc.configure(text=f"{acc * 100:.2f}%")
        self.kpi_f1.configure(text=f"{f1 * 100:.2f}%")
        self.kpi_prec.configure(text=f"{prec * 100:.2f}%")
        self.kpi_rec.configure(text=f"{rec * 100:.2f}%")

        self.lbl_sidebar_k.configure(
            text=(
                f"Mô hình : CustomKNN (k={k})\n"
                f"Độ chính xác: {acc * 100:.2f}%\n"
                f"Tập học : {len(self.train_pairs)} cặp từ"
            )
        )
        self.btn_retrain.configure(state="normal", text="HUẤN LUYỆN LẠI")

    def refresh_plot_image(self):
        """Hiển thị ảnh đồ thị theo đúng tỷ lệ khung hình thực tế (không bị méo hình)."""
        choice = self.seg_plot.get()
        if "Tối ưu" in choice:
            img_path = os.path.join(BASE_DIR, "plots", "k_optimization.png")
        else:
            img_path = os.path.join(BASE_DIR, "plots", "confusion_matrix.png")

        if os.path.exists(img_path):
            try:
                pil_img = Image.open(img_path)
                orig_w, orig_h = pil_img.size

                # Tính kích thước vừa khít với khung hiển thị nhưng giữ nguyên tỷ lệ ảnh gốc
                avail_w = max(500, self.plot_display.winfo_width() - 24)
                avail_h = max(250, self.plot_display.winfo_height() - 16)
                scale = min(avail_w / orig_w, avail_h / orig_h)
                disp_w = max(220, int(orig_w * scale))
                disp_h = max(180, int(orig_h * scale))

                ctk_img = ctk.CTkImage(light_image=pil_img, dark_image=pil_img, size=(disp_w, disp_h))
                self.plot_display.configure(image=ctk_img, text="")
                self.plot_display._current_img_ref = ctk_img
            except Exception as e:
                self.plot_display.configure(image=None, text=f"Lỗi nạp ảnh: {e}")
        else:
            self.plot_display.configure(image=None, text="Chưa tìm thấy tệp ảnh biểu đồ trong thư mục plots/")

    def open_plots_folder(self):
        plots_dir = os.path.join(BASE_DIR, "plots")
        os.makedirs(plots_dir, exist_ok=True)
        if sys.platform == "win32":
            os.startfile(plots_dir)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", plots_dir])
        else:
            opener = shutil.which("xdg-open")
            if opener:
                subprocess.Popen([opener, plots_dir])
            else:
                messagebox.showinfo("Thư mục Plots", f"Đường dẫn thư mục biểu đồ:\n{plots_dir}")

    # =========================================================================
    # TỰ ĐỘNG CẬP NHẬT TỪ GITHUB
    # =========================================================================
    def trigger_github_update(self):
        """Kích hoạt tiến trình cập nhật từ GitHub trong luồng nền an toàn qua Queue."""
        while not self._update_queue.empty():
            try:
                self._update_queue.get_nowait()
            except queue.Empty:
                break

        self.btn_update.configure(state="disabled", text="  Đang kiểm tra...")
        threading.Thread(target=self._run_update_worker, daemon=True).start()
        self.after(50, self._poll_update_queue)

    def _run_update_worker(self):
        try:
            from updater import update_from_github
            res = update_from_github()
        except Exception as e:
            res = {"status": "error", "message": str(e)}
        self._update_queue.put(res)

    def _poll_update_queue(self):
        try:
            res = self._update_queue.get_nowait()
            self._on_update_completed(res)
        except queue.Empty:
            if self.winfo_exists():
                self.after(50, self._poll_update_queue)

    def _on_update_completed(self, res):
        self.btn_update.configure(
            state="normal",
            text="  Cập nhật từ GitHub",
            image=self.icons.get_icon("refresh", COLOR_ACCENT_HOVER, 15)
        )
        status = res.get("status")
        if status == "success":
            messagebox.showinfo(
                "Cập nhật thành công",
                f"{res.get('message', 'Đã cập nhật mã nguồn thành công!')}\n\n"
                "Vui lòng khởi động lại ứng dụng để áp dụng các thay đổi mới nhất!"
            )
        elif status == "up_to_date":
            messagebox.showinfo(
                "Thông báo phiên bản",
                res.get("message", "Ứng dụng của bạn đã ở phiên bản mới nhất!")
            )
        elif status == "local_changes":
            messagebox.showwarning(
                "Phát hiện thay đổi Local (Chốt an toàn)",
                f"{res.get('message')}\n\n"
                "Chốt an toàn đã ngăn ghi đè để bảo vệ mã nguồn đang phát triển của bạn!"
            )
        else:
            messagebox.showwarning(
                "Thông báo cập nhật",
                f"Không thể cập nhật tự động từ GitHub:\n{res.get('message', 'Lỗi không xác định')}\n\n"
                "Gợi ý: Kiểm tra kết nối mạng hoặc cập nhật URL trong file repo_config.txt."
            )


if __name__ == "__main__":
    app = KNNWordPairApp()
    app.mainloop()
