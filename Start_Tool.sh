#!/usr/bin/env bash
# ==============================================================================
# Start_Tool.sh - Script khoi dong nhanh cho Linux / macOS
# Xu ly tu dong:
#   - Chuyen dung thu muc du an du chay tu bat ky vi tri nao
#   - Kiem tra python3 & tkinter (gui yeu cau cai python3-tk theo distro neu thieu)
#   - Tu tao & kich hoat moi truong ao .venv (tranh loi PEP 668 tren Ubuntu/Debian/Arch)
#   - Tu cai thu vien tu requirements.txt va tai du lieu NLTK WordNet neu can
#   - Huan luyen mo hinh lan dau neu chua co models/knn_pipeline.pkl
#   - Giu man hinh khi co loi de nguoi dung doc duoc thong bao
# ==============================================================================

# Luon chuyen ve dung thu muc chua file Start_Tool.sh
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR" || exit 1

pause_on_error() {
    echo ""
    echo "======================================================================"
    echo "  [LOI] Chuong trinh da dung do gap su co!"
    echo "======================================================================"
    printf "Nhan phim Enter de dong..."
    read -r _
}

echo "======================================================================"
echo "   k-NN Word Pair Classifier - Desktop Application (Linux / macOS)"
echo "======================================================================"
echo ""

# 1. Tim Python 3 he thong
SYS_PY=""
if command -v python3 >/dev/null 2>&1; then
    SYS_PY="python3"
elif command -v python >/dev/null 2>&1; then
    if python -c "import sys; sys.exit(0 if sys.version_info.major >= 3 else 1)" >/dev/null 2>&1; then
        SYS_PY="python"
    fi
fi

if [ -z "$SYS_PY" ]; then
    echo "[LOI] Khong tim thay Python 3 tren may!"
    echo "Vui long cai dat Python 3.9 tro len:"
    echo "  - Ubuntu / Debian : sudo apt update && sudo apt install -y python3 python3-venv python3-tk"
    echo "  - Fedora          : sudo dnf install -y python3 python3-tkinter"
    echo "  - Arch Linux      : sudo pacman -S python tk"
    pause_on_error
    exit 1
fi

echo "[1/5] Phat hien Python: $($SYS_PY --version 2>&1)"

# 2. Kiem tra thu vien giao dien tkinter (Linux thuong khong cai san)
if ! "$SYS_PY" -c "import tkinter" >/dev/null 2>&1; then
    echo ""
    echo "[LOI] Thieu thu vien giao dien 'tkinter' tren Python he thong!"
    echo "Vui long cai dat goi tkinter tuong ung voi he dieu hanh cua ban:"
    echo "  - Ubuntu / Debian / Mint : sudo apt update && sudo apt install -y python3-tk"
    echo "  - Fedora / RHEL          : sudo dnf install -y python3-tkinter"
    echo "  - Arch / Manjaro         : sudo pacman -S tk"
    echo "  - openSUSE               : sudo zypper install python3-tk"
    pause_on_error
    exit 1
fi

# 3. Tao va kich hoat moi truong ao .venv (tranh loi PEP 668 externally-managed-environment)
VENV_DIR="$SCRIPT_DIR/.venv"
VENV_PY="$VENV_DIR/bin/python"

if [ ! -x "$VENV_PY" ]; then
    echo "[2/5] Dang tao moi truong ao Python (.venv)..."
    if ! "$SYS_PY" -m venv "$VENV_DIR" >/dev/null 2>&1; then
        rm -rf "$VENV_DIR"
        echo ""
        echo "[LOI] Khong the tao moi truong ao (.venv) do thieu module 'venv'!"
        echo "Hay cai dat bo sung goi python3-venv roi chay lai:"
        echo "  - Ubuntu / Debian : sudo apt update && sudo apt install -y python3-venv python3-tk"
        echo "  - Fedora          : sudo dnf install -y python3-libs"
        pause_on_error
        exit 1
    fi
else
    echo "[2/5] Da tim thay moi truong ao .venv."
fi

# Kich hoat moi truong ao
# shellcheck source=/dev/null
. "$VENV_DIR/bin/activate" || {
    echo "[LOI] Khong the kich hoat moi truong ao .venv!"
    pause_on_error
    exit 1
}

# Kiem tra tkinter trong moi truong ao .venv
if ! "$VENV_PY" -c "import tkinter" >/dev/null 2>&1; then
    echo ""
    echo "[LOI] Moi truong ao .venv khong co tkinter!"
    echo "Hay cai python3-tk roi xoa thu muc .venv de tao lai:"
    echo "  sudo apt update && sudo apt install -y python3-tk && rm -rf .venv"
    pause_on_error
    exit 1
fi

# 4. Kiem tra va cai dat thu vien trong requirements.txt vao .venv
echo "[3/5] Dang kiem tra thu vien Python trong .venv..."
if ! "$VENV_PY" -c "import customtkinter, nltk, sklearn, pandas, numpy, matplotlib, seaborn, joblib, PIL" >/dev/null 2>&1; then
    echo "      Dang cai dat cac thu vien tu requirements.txt (chi mat 1 lan dau)..."
    "$VENV_PY" -m pip install --upgrade pip >/dev/null 2>&1 || true
    if ! "$VENV_PY" -m pip install -r "$SCRIPT_DIR/requirements.txt"; then
        echo "[LOI] Cai dat thu vien that bai! Hay kiem tra ket noi mang hoac requirements.txt."
        pause_on_error
        exit 1
    fi
fi

# 5. Kiem tra va tu tai du lieu NLTK WordNet neu may moi chua co
echo "[4/5] Dang kiem tra du lieu tu dien NLTK WordNet..."
if ! "$VENV_PY" -c "import nltk; nltk.data.find('corpora/wordnet'); nltk.data.find('corpora/omw-1.4')" >/dev/null 2>&1; then
    echo "      Dang tai du lieu WordNet (wordnet, omw-1.4)..."
    if ! "$VENV_PY" -c "import nltk; nltk.download('wordnet', quiet=True); nltk.download('omw-1.4', quiet=True)"; then
        echo "[LOI] Khong tai duoc du lieu NLTK WordNet! Hay kiem tra ket noi mang."
        pause_on_error
        exit 1
    fi
fi

# 6. Kiem tra mo hinh da huan luyen
if [ ! -f "$SCRIPT_DIR/models/knn_pipeline.pkl" ]; then
    echo "[INFO] Chua thay models/knn_pipeline.pkl, dang huan luyen mo hinh lan dau..."
    if ! "$VENV_PY" "$SCRIPT_DIR/train_and_test.py"; then
        echo "[LOI] Huan luyen mo hinh that bai!"
        pause_on_error
        exit 1
    fi
fi

# 7. Khoi dong giao dien Desktop App
echo "[5/5] Dang khoi dong giao dien k-NN Word Pair Classifier..."
"$VENV_PY" "$SCRIPT_DIR/app_gui.py"
EXIT_CODE=$?

if [ "$EXIT_CODE" -ne 0 ]; then
    echo ""
    echo "[LOI] Ung dung da thoat dot ngot voi ma loi: $EXIT_CODE"
    if [ -z "${DISPLAY:-}" ] && [ -z "${WAYLAND_DISPLAY:-}" ]; then
        echo "[GOI Y] Khong phat hien man hinh do hoa (DISPLAY/WAYLAND_DISPLAY trong)."
        echo "        Neu ban dang ket noi qua SSH, hay chay tren Desktop Linux hoac bat X11 forwarding (ssh -X)."
    fi
    pause_on_error
    exit "$EXIT_CODE"
fi
