# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3 (churn_env)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Pipeline Chuẩn Thống Nhất - Phương Án Chính (Bước 1 → Bước 8)
# ## Explainable Machine Learning for Predicting Customer Churn in E-commerce (UCI Online Retail II)
#
# Đây là notebook thực nghiệm chính, gộp toàn bộ quy trình từ Bước 1 đến Bước 8 để khóa số liệu thống nhất cho báo cáo và bài báo nghiên cứu.
#
# | Bước | Nội dung chuẩn hóa | Đầu ra chính (`results/canonical/`) |
# | --- | --- | --- |
# | **0** | Cấu hình tập trung (`SEEDS=(0,1,2)`, `SD_DDOF=1`, `N_JOBS=4`), cờ `CHURN_LANG=vi/en`, `CHURN_BW=0/1`, `CHURN_SMOKE=0/1`, xuất cả **PNG 300 dpi + PDF vector** | `manifest.json` |
# | **1–2** | Đọc dữ liệu (`.csv`/`.csv.gz`/`.xlsx` hoặc dữ liệu giả khi `CHURN_SMOKE=1`), phễu làm sạch 5 bước & đối chiếu tự động `PAPER_ROWS` | `table_01_cleaning_funnel.csv` |
# | **3** | Thống kê EDA chuẩn hóa & biểu đồ tổng quan 3 khung | `table_02_eda_summary.csv`, `fig_01_eda_overview` |
# | **4** | Nhãn churn 90 ngày + **5 fold Walk-Forward không chồng lấn chuẩn ngày (`Timedelta(days=90)`)** chặn cả lỗi lấn 1 ngày; giữ 8 fold chồng lấn kiểu cũ ở mục độ nhạy | `table_02c_walkforward_folds.csv`, `fig_02_walk_forward_scheme` |
# | **5** | **14 đặc trưng (6 nhóm - Bộ B)** + **Bộ A (19 biến, Top-8 Country one-hot)** + `CLV_proxy` chuẩn hóa theo năm; **vector hóa hoàn toàn**, giữ `NaN` cho `AvgInterval`/`IntervalStd` để `SimpleImputer` chỉ `fit` trên **Train** | `table_02b_feature_dictionary.csv` |
# | **6.1–6.2** | 4 mô hình ML + `Baseline_Recency`, **`scale_pos_weight` công bằng**, **3 seed đều cho cả RF/XGB/LGBM**, lưới **4 cấu hình/mô hình**, xuất đủ `ROC-AUC`, `PR-AUC`, `P/R/F1`, `F1_macro`, `Balanced_Acc`, `Brier`, `ECE`, `Confusion Matrix` | `table_03_*`, `fig_02b_confusion_matrices`, `fig_02c_roc_auc_by_fold` |
# | **6.3** | **Wilcoxon signed-rank + Holm–Bonferroni** (cả 4 cặp Demšar vs mô hình tốt nhất & cả 10 cặp) + **Bootstrap 95% CI theo khách hàng** | `table_04_wilcoxon_holm_bootstrap.csv` |
# | **6.4** | **4 kiểm chứng độ nhạy:** 8 fold chồng lấn kiểu cũ vs `PAPER_OLD`, tách riêng tác động `scale_pos_weight`, Bộ A vs Bộ B, độ nhạy cửa sổ `W = 60, 90, 120` ngày | `table_03c_*`, `table_03d_*`, `table_03e_*`, `table_05b_*` |
# | **6.5** | **Ablation Study 6 nhóm đặc trưng** với **siêu tham số cố định (`params_override`)**: cả *LOGO*, *RFM + 1 nhóm*, và *Forward Cumulative* + Bootstrap CI | `table_05_ablation_6groups.csv`, `fig_02d_ablation_6groups` |
# | **6.6–6.7** | **Calibration (`Platt trên logit(p)` & `Isotonic`)**, **Risk Score 0–100 theo 10 thập phân vị (decile)**, đo dịch chuyển nhãn & **Error Analysis (`FP/FN` theo Frequency, Monetary, vùng biên)** | `table_06_*`, `table_07_error_analysis.csv`, `fig_02e_*`, `fig_04_*` |
# | **7** | **TreeSHAP toàn bộ 100% khách hàng** (đã vá `XGBoost 3.2 + SHAP 0.49` qua native `pred_contribs=True`), độ ổn định qua mọi fold + **Spearman ρ**, **Dependence 2×3 (6 cặp)**, **Waterfall 3 ca** | `table_08_*`, `table_09_*`, `fig_03_*`, `fig_04b_*` |
# | **8** | **Đường cong `Top-K% CLV` đa fold** (`CLV_proxy` chuẩn hóa năm, 6 chiến lược gồm **`CLV_Only`**, **Oracle** & **`Baseline_Recency`** + dải min–max) & **Khung `DRIVER_MAP` 14 luật** cấp từng khách hàng + phân khúc rủi ro cao + **Biểu đồ Top-K% CLV (màu & đen trắng)** | `table_10_*`, `table_11_*`, `table_12_*`, `fig_05_*`, `fig_06_*` |
#
# ### Cách chạy nhanh
# 1. Đặt dữ liệu gốc tại `data/online_retail_II.csv` (hoặc `.csv.gz` / `.xlsx`), sao chép notebook vào `notebooks/` trong bản clone cục bộ.
# 2. Kích hoạt môi trường `churn_env`, chọn **Kernel → Restart & Run All**.
# 3. Tùy chọn biến môi trường trước khi chạy (hoặc sửa trực tiếp ở Bước 0):
#    - `CHURN_SMOKE=1`: chạy kiểm thử nhanh bằng **dữ liệu giả** (chỉ kiểm tra code, không dùng viết bài).
#    - `CHURN_LANG=en` và `CHURN_BW=1`: xuất toàn bộ nhãn biểu đồ tiếng Anh & thang màu đen trắng cho bản in.

# %% [markdown]
# ---
# ## Bước 0 - Cấu hình trung tâm, Cờ xuất bản (`LANG` / `BW` / `SMOKE`) & Khóa tái lập

# %%
import itertools
import json
import os
import platform
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import scipy
import seaborn as sns
import shap
import sklearn
import statsmodels
import xgboost as xgb

from scipy.special import expit, logit
from scipy.stats import spearmanr, wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
T0_GLOBAL = time.time()

# Hỗ trợ chạy trực tiếp bằng `python 00_canonical_pipeline_step1_to_step8.py` ngoài Jupyter
try:
    display  # noqa: F821
except NameError:
    def display(obj):
        print(obj)

# ==============================================================================
# CẤU HÌNH TRUNG TÂM (CHỈ SỬA TẠI ĐÂY HOẶC QUA BIẾN MÔI TRƯỜNG)
# ==============================================================================
DATA_PATH_OVERRIDE = None  # Ví dụ: r"../data/online_retail_II.csv" hoặc None để tự tìm

SMOKE_TEST = os.environ.get("CHURN_SMOKE", "0") == "1"     # True = dữ liệu giả để test nhanh code
LANG = os.environ.get("CHURN_LANG", "vi").lower()          # "vi" hoặc "en" (cho bài báo tiếng Anh)
BW = os.environ.get("CHURN_BW", "0") == "1"                # True = biểu đồ đen trắng cho bản in
FIG_DPI = int(os.environ.get("CHURN_DPI", "300"))          # Đặt 800 nếu cần bản in camera-ready

WINDOW_DAYS = 90                                           # Cửa sổ churn chính W (ngày)
STEP_DAYS = WINDOW_DAYS                                    # Bước nhảy = W -> fold KHÔNG chồng lấn
MIN_HISTORY_DAYS = 90                                      # Lịch sử tối thiểu trước mốc Train đầu tiên
SENSITIVITY_WINDOWS = (60, 90, 120)                        # Độ nhạy theo độ dài cửa sổ churn

SEEDS = (0,) if SMOKE_TEST else (0, 1, 2)                  # 3 seed ĐỒNG ĐỀU cho cả RF, XGBoost, LightGBM
SEED_REPRESENTATIVE = 0                                    # Seed 0 dùng cho TreeSHAP cộng tính chính xác
SD_DDOF = 1                                                # Độ lệch chuẩn mẫu (ddof=1) thống nhất toàn bài
N_JOBS = 4                                                 # Ổn định trên Windows (tránh nghẽn luồng n_jobs=-1)
ALPHA = 0.05
N_BOOT = 80 if SMOKE_TEST else 500                         # Số lần bootstrap theo khách hàng cho CI 95%
SHAP_MAX_ROWS = None                                       # None = chạy 100% khách hàng (không cắt hụt Bước 8)
FINAL_TREE_MODEL_OVERRIDE = None                           # None = tự chọn mô hình cây ROC-AUC cao nhất; hoặc ghi "RandomForest"

# Các kiểm định mở rộng (có thể tắt riêng khi thử nghiệm nhanh)
RUN_OVERLAP_8FOLD_SENSITIVITY = os.environ.get("CHURN_OVERLAP", "1") == "1"
RUN_BOOSTING_SPW_CHECK = True
RUN_SETA_VS_SETB = True
RUN_WINDOW_SENSITIVITY = True
ABLATION_FAST_SINGLE_SEED = SMOKE_TEST                     # False trên dữ liệu thật = chạy đủ 3 seed cho Ablation

CANDIDATE_DATA_PATHS = [
    Path("../data/online_retail_II.csv"),
    Path("../data/online_retail_II.csv.gz"),
    Path("../data/online_retail_II_raw.csv.gz"),
    Path("../data/online_retail_II.xlsx"),
    Path("./data/online_retail_II.csv"),
    Path("./data/online_retail_II.csv.gz"),
    Path("./data/online_retail_II_raw.csv.gz"),
    Path("./data/online_retail_II.xlsx"),
    Path("../03-du-lieu/du-lieu-tho/online_retail_II_raw.csv.gz"),
    Path(r"C:/churn_project/customer-churn-prediction/data/online_retail_II.csv"),
]

# Thư mục xuất kết quả chuẩn
_base_out = Path("../results") if Path("../data").exists() else Path("./results")
OUT_ROOT = _base_out / ("canonical" + ("_SMOKE" if SMOKE_TEST else ""))
TABLES_DIR = OUT_ROOT / "tables"
FIGURES_DIR = OUT_ROOT / "figures"
TABLES_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# 6 nhóm đặc trưng chuẩn (Bộ B = 14 cột)
FEATURE_GROUPS = {
    "RFM_Core":            ["Recency", "Frequency", "Monetary", "AvgOrderValue", "NumProducts"],
    "Tenure":              ["Tenure"],
    "Cadence":             ["AvgInterval", "IntervalStd"],
    "Trend":               ["SpendingTrend", "FrequencyTrend"],
    "Engagement_Behavior": ["CancelRate", "ActiveMonths", "RepeatPurchaseRatio"],
    "Geography":           ["Is_UK"],
}
SET_B_COLS = [c for grp in FEATURE_GROUPS.values() for c in grp]
assert len(SET_B_COLS) == 14 and len(FEATURE_GROUPS) == 6

# Nhãn song ngữ Việt / Anh cho hình xuất bản
FEATURE_LABEL = {
    "vi": {
        "Recency": "Số ngày chưa mua (Recency)",
        "Frequency": "Số lần mua (Frequency)",
        "Monetary": "Tổng chi tiêu (Monetary)",
        "AvgOrderValue": "Giá trị dòng hàng TB",
        "NumProducts": "Số sản phẩm đã mua",
        "Tenure": "Thâm niên (Tenure)",
        "AvgInterval": "Khoảng cách mua TB",
        "IntervalStd": "Độ lệch chuẩn khoảng cách",
        "SpendingTrend": "Xu hướng chi tiêu",
        "FrequencyTrend": "Xu hướng tần suất",
        "CancelRate": "Tỷ lệ hủy đơn",
        "ActiveMonths": "Số tháng có mua",
        "RepeatPurchaseRatio": "Tỷ lệ tháng có mua",
        "Is_UK": "Khách ở Anh (Is_UK)",
    },
    "en": {
        "Recency": "Recency (days)",
        "Frequency": "Frequency (orders)",
        "Monetary": "Monetary (GBP)",
        "AvgOrderValue": "Avg line value",
        "NumProducts": "Distinct products",
        "Tenure": "Tenure (days)",
        "AvgInterval": "Mean purchase gap",
        "IntervalStd": "Std of purchase gap",
        "SpendingTrend": "Spending trend",
        "FrequencyTrend": "Frequency trend",
        "CancelRate": "Cancel rate",
        "ActiveMonths": "Active months",
        "RepeatPurchaseRatio": "Repeat-purchase ratio",
        "Is_UK": "Is UK",
    },
}


def fl(col: str) -> str:
    return FEATURE_LABEL.get(LANG, FEATURE_LABEL["vi"]).get(col, col)


def tt(vi_text: str, en_text: str) -> str:
    return vi_text if LANG == "vi" else en_text


# Bảng màu & kiểu nét tương thích cả bản in màu lẫn bản in đen trắng
plt.style.use("seaborn-v0_8-whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "figure.dpi": 150,
    "savefig.dpi": FIG_DPI,
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
})
COLORS = ["#111111", "#4d4d4d", "#7a7a7a", "#a6a6a6", "#333333"] if BW else [
    "#1a73e8", "#d93025", "#137333", "#f9ab00", "#7b1fa2"
]
BW_CMAP = LinearSegmentedColormap.from_list("bw_shap", ["#cccccc", "#111111"])
LSTYLES = ["-", "--", "-.", ":", (0, (5, 1))]
MARKERS = ["o", "s", "^", "D", "v"]
HATCHES = ["", "///", "...", "xxx", "\\\\\\"]


def save_figure(fig, stem: str):
    '''Lưu đồng thời PNG (FIG_DPI) và PDF vector.'''
    png_path = FIGURES_DIR / f"{stem}.png"
    pdf_path = FIGURES_DIR / f"{stem}.pdf"
    fig.savefig(png_path, dpi=FIG_DPI, bbox_inches="tight")
    fig.savefig(pdf_path, bbox_inches="tight")
    return png_path, pdf_path


def save_table(df: pd.DataFrame, filename: str, index: bool = False) -> Path:
    path = TABLES_DIR / filename
    df.to_csv(path, index=index, encoding="utf-8-sig")
    return path


print("=== MÔI TRƯỜNG & CẤU HÌNH PHƯƠNG ÁN CHÍNH ===")
print(f"SMOKE_TEST={SMOKE_TEST} | LANG={LANG} | BW={BW} | DPI={FIG_DPI}")
print(f"SEEDS={SEEDS} | SD_DDOF={SD_DDOF} | N_JOBS={N_JOBS} | W={WINDOW_DAYS}d | STEP={STEP_DAYS}d | N_BOOT={N_BOOT}")
print(f"Output dir: {OUT_ROOT.resolve()}")
print(
    f"Versions  : python={platform.python_version()}, pandas={pd.__version__}, numpy={np.__version__}, "
    f"sklearn={sklearn.__version__}, xgboost={xgb.__version__}, lightgbm={lgb.__version__}, shap={shap.__version__}"
)

# %% [markdown]
# ---
# ## Bước 1 & Bước 2 - Nạp dữ liệu gốc, Phễu làm sạch 5 bước & Đối chiếu `PAPER_ROWS`
#
# - Hỗ trợ `.csv`, `.csv.gz`, `.xlsx` (gộp cả 2 sheet 2009–2010 và 2010–2011) hoặc dữ liệu giả khi `CHURN_SMOKE=1`.
# - Giữ lại bản rút gọn `df_raw_min` (có cờ `is_cancelled`) để tính `CancelRate` ở Bước 5 mà không rò rỉ tương lai.
# - Tự động đối chiếu số dòng 5 bước với chuỗi chuẩn bài báo: `1.067.371 → 1.047.877 → 1.043.579 → 802.978 → 802.914 → 776.854`.

# %%
PAPER_ROWS = [1067371, 1047877, 1043579, 802978, 802914, 776854]
NON_PRODUCT_CODES = ["POST", "D", "M", "BANK CHARGES", "DOT", "ADJUST", "ADJUST2", "CRUK"]


def tao_du_lieu_gia(seed: int = 0, n_cust: int = 600) -> pd.DataFrame:
    '''DỮ LIỆU GIẢ chỉ dùng khi CHURN_SMOKE=1 để kiểm tra toàn trình mã nguồn. KHÔNG dùng báo cáo nghiên cứu.'''
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp("2009-12-01 07:45:00"), pd.Timestamp("2011-12-09 12:50:00")
    span = (end - start).days
    rows = []
    inv = 500000
    for cid in range(12000, 12000 + n_cust):
        t0 = start + pd.Timedelta(days=float(rng.uniform(0, span * 0.80)))
        rate = float(rng.lognormal(mean=-1.0, sigma=0.8))
        life = float(rng.exponential(scale=240))
        country = (
            "United Kingdom"
            if rng.random() < 0.88
            else str(rng.choice(["Germany", "France", "EIRE", "Spain", "Netherlands", "Belgium", "Switzerland", "Portugal"]))
        )
        t = t0
        first_order = True
        while True:
            if not first_order:
                t = t + pd.Timedelta(days=float(rng.exponential(30.0 / max(rate, 0.06))))
            first_order = False
            if t > end or (t - t0).days > life:
                break
            inv += 1
            for _ in range(int(rng.integers(1, 5))):
                rows.append((
                    str(inv),
                    str(int(rng.integers(10000, 10200))),
                    "SAMPLE ITEM",
                    int(max(1, rng.lognormal(1.6, 0.8))),
                    t + pd.Timedelta(seconds=int(rng.integers(0, 3600))),
                    round(float(rng.lognormal(1.0, 0.6)), 2),
                    float(cid),
                    country,
                ))
    df = pd.DataFrame(
        rows,
        columns=["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"],
    )
    df["InvoiceDate"] = df["InvoiceDate"].clip(upper=end)
    n = len(df)
    g = df.sample(max(10, int(n * 0.15)), random_state=1).copy()
    g["Customer ID"] = np.nan
    g["Invoice"] = [str(800000 + i) for i in range(len(g))]
    c = df.sample(max(5, int(n * 0.02)), random_state=2).copy()
    c["Invoice"] = "C" + c["Invoice"]
    c["Quantity"] = -c["Quantity"]
    np_df = df.sample(max(5, int(n * 0.01)), random_state=3).copy()
    np_df["StockCode"] = rng.choice(["POST", "D", "M", "BANK CHARGES", "DOT"], len(np_df))
    bad = df.sample(min(15, n), random_state=4).copy()
    bad["Price"] = 0.0
    dup = df.sample(max(5, int(n * 0.02)), random_state=5).copy()
    return pd.concat([df, g, c, np_df, bad, dup], ignore_index=True).sample(frac=1, random_state=6).reset_index(drop=True)


def resolve_data_path(override=None) -> Path:
    if override is not None:
        p = Path(override)
        if p.exists():
            return p.resolve()
        raise FileNotFoundError(f"Không tìm thấy DATA_PATH_OVERRIDE: {p}")
    for p in CANDIDATE_DATA_PATHS:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(
        "Không tìm thấy file Online Retail II. Đặt file vào '../data/online_retail_II.csv' "
        "hoặc gán DATA_PATH_OVERRIDE ở Bước 0 (hoặc đặt CHURN_SMOKE=1 để chạy thử dữ liệu giả)."
    )


def load_raw_online_retail() -> tuple:
    if SMOKE_TEST:
        print("!!! CẢNH BÁO: CHURN_SMOKE=1 - ĐANG CHẠY TRÊN DỮ LIỆU GIẢ (CHỈ KIỂM TRA CODE) !!!")
        df = tao_du_lieu_gia(seed=SEED_REPRESENTATIVE)
        src_desc = "SYNTHETIC_SMOKE_DATA"
    else:
        path = resolve_data_path(DATA_PATH_OVERRIDE)
        src_desc = str(path)
        print("Đọc dữ liệu từ:", path)
        if path.suffix.lower() == ".xlsx":
            sheets = pd.read_excel(path, sheet_name=None)
            df = pd.concat(sheets.values(), ignore_index=True)
        elif path.suffix.lower() == ".gz" or path.name.lower().endswith(".csv.gz"):
            df = pd.read_csv(path, encoding="ISO-8859-1", compression="gzip", dtype={"Invoice": str, "StockCode": str})
        else:
            df = pd.read_csv(path, encoding="ISO-8859-1", dtype={"Invoice": str, "StockCode": str})

    rename_map = {}
    if "CustomerID" in df.columns and "Customer ID" not in df.columns:
        rename_map["CustomerID"] = "Customer ID"
    if "InvoiceNo" in df.columns and "Invoice" not in df.columns:
        rename_map["InvoiceNo"] = "Invoice"
    if "UnitPrice" in df.columns and "Price" not in df.columns:
        rename_map["UnitPrice"] = "Price"
    if rename_map:
        df = df.rename(columns=rename_map)

    req = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    miss = [c for c in req if c not in df.columns]
    if miss:
        raise ValueError(f"Thiếu cột bắt buộc trong dữ liệu gốc: {miss}")

    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    df["Invoice"] = df["Invoice"].astype(str)
    df["StockCode"] = df["StockCode"].astype(str)
    df["is_cancelled"] = df["Invoice"].str.startswith("C")
    return df, src_desc


def clean_with_funnel(df_raw_in: pd.DataFrame):
    n0 = len(df_raw_in)
    steps = [("0. Dữ liệu thô", n0)]
    df = df_raw_in[~df_raw_in["is_cancelled"]]
    steps.append(("1. Loại hóa đơn hủy (Invoice bắt đầu bằng 'C')", len(df)))
    df = df[~df["StockCode"].isin(NON_PRODUCT_CODES)]
    steps.append(("2. Loại 8 mã phi sản phẩm (POST, D, M, ...)", len(df)))
    df = df.dropna(subset=["Customer ID"])
    steps.append(("3. Loại dòng thiếu Customer ID", len(df)))
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    steps.append(("4. Loại Quantity <= 0 hoặc Price <= 0", len(df)))
    orig_cols = ["Invoice", "StockCode", "Description", "Quantity", "InvoiceDate", "Price", "Customer ID", "Country"]
    df = df.drop_duplicates(subset=orig_cols).copy()
    steps.append(("5. Loại dòng trùng lặp hoàn toàn (Tập sạch cuối)", len(df)))

    df["Customer ID"] = df["Customer ID"].astype("int64")
    df["Revenue"] = df["Quantity"] * df["Price"]
    df = df.reset_index(drop=True)

    funnel_df = pd.DataFrame(steps, columns=["Buoc", "So_dong_con_lai"])
    funnel_df["So_dong_bi_loai"] = (-funnel_df["So_dong_con_lai"].diff()).fillna(0).astype(int)
    funnel_df["Ty_le_con_lai_%"] = (funnel_df["So_dong_con_lai"] / n0 * 100).round(2)
    return df, funnel_df


df_raw, DATA_SOURCE_DESC = load_raw_online_retail()
df_clean, funnel_df = clean_with_funnel(df_raw)
save_table(funnel_df, "table_01_cleaning_funnel.csv")

# Bản raw gọn cho tính CancelRate vector hóa cực nhanh
df_raw_min = df_raw.loc[df_raw["Customer ID"].notna(), ["Customer ID", "Invoice", "InvoiceDate", "is_cancelled"]].copy()
df_raw_min["Customer ID"] = df_raw_min["Customer ID"].astype("int64")

MIN_DATE = df_clean["InvoiceDate"].min()
MAX_DATE = df_clean["InvoiceDate"].max()

print(f"Khoảng thời gian : {MIN_DATE} -> {MAX_DATE}")
print(f"Khách hàng sạch  : {df_clean['Customer ID'].nunique():,} | Quốc gia: {df_clean['Country'].nunique()}")
display(funnel_df)
if not SMOKE_TEST:
    khop = [int(a) == b for a, b in zip(funnel_df["So_dong_con_lai"], PAPER_ROWS)]
    print("Đối chiếu PAPER_ROWS bài báo:", "KHỚP 100%" if all(khop) else f"LỆCH ({khop}) - kiểm tra phiên bản file nguồn!")

# %% [markdown]
# ---
# ## Bước 3 - Phân tích khám phá chuẩn hóa (EDA)

# %%
monthly_cancel = df_raw.set_index("InvoiceDate").resample("ME")["is_cancelled"].mean() * 100
monthly_rev = df_clean.set_index("InvoiceDate").resample("ME")["Revenue"].sum()
monthly_rev_full = monthly_rev.iloc[:-1] if len(monthly_rev) > 2 else monthly_rev

inv_dates = df_clean.drop_duplicates("Invoice")["InvoiceDate"]
dow_share = inv_dates.dt.day_name().value_counts(normalize=True) * 100
uk_share = (df_clean["Country"] == "United Kingdom").mean() * 100

cust_eda = df_clean.groupby("Customer ID").agg(
    Frequency=("Invoice", "nunique"),
    Monetary=("Revenue", "sum"),
    TotalQuantity=("Quantity", "sum"),
    LastPurchase=("InvoiceDate", "max"),
)
cust_eda["Recency_EDA"] = (MAX_DATE - cust_eda["LastPurchase"]).dt.days
corr_eda = cust_eda[["Recency_EDA", "Frequency", "Monetary", "TotalQuantity"]].corr()
top10_n = max(1, int(np.ceil(0.10 * len(cust_eda))))
top10_rev_share = cust_eda["Monetary"].nlargest(top10_n).sum() / cust_eda["Monetary"].sum() * 100

eda_summary = pd.DataFrame([
    {"Khia_canh": "Dữ liệu gốc -> Sau làm sạch", "Gia_tri": f"{len(df_raw):,} -> {len(df_clean):,} dòng ({len(df_clean)/len(df_raw)*100:.1f}%)"},
    {"Khia_canh": "Số khách hàng & Quốc gia", "Gia_tri": f"{df_clean['Customer ID'].nunique():,} khách hàng | {df_clean['Country'].nunique()} quốc gia | UK = {uk_share:.2f}%"},
    {"Khia_canh": "Thiếu Customer ID (dữ liệu gốc)", "Gia_tri": f"{df_raw['Customer ID'].isna().sum():,} dòng ({df_raw['Customer ID'].isna().mean()*100:.2f}%)"},
    {"Khia_canh": "Tỷ lệ dòng hóa đơn hủy", "Gia_tri": f"Tổng {int(df_raw['is_cancelled'].sum()):,} dòng ({df_raw['is_cancelled'].mean()*100:.2f}%); theo tháng {monthly_cancel.mean():.2f}% ± {monthly_cancel.std(ddof=SD_DDOF):.2f}%"},
    {"Khia_canh": "Phân phối Quantity (sạch)", "Gia_tri": f"Median={df_clean['Quantity'].median():.0f} | P99={df_clean['Quantity'].quantile(0.99):.0f} | Max={int(df_clean['Quantity'].max()):,}"},
    {"Khia_canh": "Tính mùa vụ (tháng đủ ngày)", "Gia_tri": f"Đỉnh {monthly_rev_full.idxmax().strftime('%Y-%m')} (£{monthly_rev_full.max():,.0f}) vs Đáy {monthly_rev_full.idxmin().strftime('%Y-%m')} (£{monthly_rev_full.min():,.0f}), {monthly_rev_full.max()/max(monthly_rev_full.min(),1):.2f}x"},
    {"Khia_canh": "Ngày trong tuần (theo hóa đơn)", "Gia_tri": f"Đông nhất: {dow_share.index[0]} ({dow_share.iloc[0]:.1f}%); Chủ Nhật: {dow_share.get('Sunday', 0.0):.1f}%"},
    {"Khia_canh": "Hành vi cấp khách hàng", "Gia_tri": f"Median={cust_eda['Frequency'].median():.0f} đơn | Chi tiêu median=£{cust_eda['Monetary'].median():,.2f} | Top 10% tạo {top10_rev_share:.2f}% doanh thu"},
    {"Khia_canh": "Tương quan Pearson (EDA)", "Gia_tri": f"Monetary–TotalQty r={corr_eda.loc['Monetary','TotalQuantity']:.3f} | Freq–Monetary r={corr_eda.loc['Frequency','Monetary']:.3f} | Recency–Freq r={corr_eda.loc['Recency_EDA','Frequency']:.3f}"},
])
save_table(eda_summary, "table_02_eda_summary.csv")
display(eda_summary)

fig, axes = plt.subplots(1, 3, figsize=(14.5, 3.9))
axes[0].plot(monthly_rev.index, monthly_rev.values / 1e3, marker="o", color=COLORS[0], linewidth=1.8, markersize=4)
axes[0].set_title(tt("(a) Doanh thu sạch theo tháng", "(a) Clean Monthly Revenue"))
axes[0].set_ylabel(tt("Nghìn GBP (£k)", "GBP (thousands)"))
axes[0].tick_params(axis="x", rotation=30)

top_c = df_clean["Country"].value_counts().head(8)[::-1]
axes[1].barh(top_c.index, top_c.values / 1e3, color=COLORS[1], edgecolor="black", linewidth=0.5)
axes[1].set_title(tt("(b) Top 8 quốc gia (nghìn dòng)", "(b) Top 8 Countries (k rows)"))
axes[1].set_xlabel(tt("Nghìn dòng giao dịch", "Transactions (thousands)"))

axes[2].hist(np.clip(cust_eda["Frequency"], 1, 40), bins=30, color=COLORS[2], edgecolor="black", linewidth=0.4)
axes[2].set_title(tt("(c) Phân phối số đơn/khách (cắt ở 40)", "(c) Orders per Customer (clipped at 40)"))
axes[2].set_xlabel(tt("Số đơn hàng (Frequency)", "Order count (Frequency)"))
axes[2].set_ylabel(tt("Số khách hàng", "Customers"))
plt.tight_layout()
save_figure(fig, "fig_01_eda_overview")
plt.show()

# %% [markdown]
# ---
# ## Bước 4 - Định nghĩa nhãn churn & Thiết kế Walk-Forward không chồng lấn (Trục chính)
#
# - **Nhãn churn tại mốc $T$:** Khách đã mua trước $T$ nhưng không phát sinh giao dịch hợp lệ trong $[T, T + W)$ thì $y = 1$ ($W = 90$ ngày), bắt buộc $T + W \le \max(\text{InvoiceDate})$ (chống *right-censoring*).
# - **Trục chính - 5 fold không chồng lấn chuẩn ngày (`Timedelta(days=90)`):**
#   - Mỗi fold: `Train = T − 180 ngày`, `Val = T − 90 ngày`, `Test = T` → **loại bỏ hoàn toàn lỗi lấn 1 ngày** từng xảy ra ở thiết kế `DateOffset(months=3)` (vì `01/02 → 01/05` chỉ 89 ngày).
#   - Các mốc Test cách nhau đúng `STEP_DAYS = 90 ngày` → cửa sổ nhãn Test của mọi fold tách rời nhau 100%.
#   - *Đánh đổi minh bạch:* (1) Fold 1 (`Train = 2010-03-19` trên dữ liệu thật) có ~108 ngày lịch sử trước Train nên kỳ so sánh `90..180 ngày` của nhóm `Trend` bị cắt bớt ở Fold 1; (2) Với $n = 5$ fold không chồng lấn, p-value nhỏ nhất có thể của kiểm định Wilcoxon hai phía là $2/2^5 = 0{,}0625 \ge 0{,}05$ → do đó Bước 6.3 bổ sung **Bootstrap 95% CI theo khách hàng** làm bằng chứng bổ trợ.
# - **Độ nhạy - 8 fold hàng tháng chồng lấn kiểu cũ:** Giữ riêng ở Bước 6.4 (kèm cảnh báo chồng lấn) để đối chiếu trực tiếp với kết quả bài báo cũ và minh họa tác động của `scale_pos_weight` + lưới 4 cấu hình.

# %%
def gan_nhan_tai_moc(cutoff: pd.Timestamp, W: int = WINDOW_DAYS):
    end = cutoff + pd.Timedelta(days=W)
    if end > MAX_DATE:
        return None
    obs_ids = df_clean.loc[df_clean["InvoiceDate"] < cutoff, "Customer ID"].unique()
    if len(obs_ids) == 0:
        return None
    fut_ids = df_clean.loc[(df_clean["InvoiceDate"] >= cutoff) & (df_clean["InvoiceDate"] < end), "Customer ID"].unique()
    return pd.Series(
        (~pd.Index(obs_ids).isin(fut_ids)).astype(int),
        index=pd.Index(obs_ids, name="Customer ID"),
        name="churn",
    )


def tao_fold_khong_chong_lan(W: int = WINDOW_DAYS, step: int = STEP_DAYS, min_hist: int = MIN_HISTORY_DAYS):
    t = (MAX_DATE - pd.Timedelta(days=W)).normalize()
    folds = []
    while True:
        tr = t - pd.Timedelta(days=2 * W)
        va = t - pd.Timedelta(days=W)
        if (tr - MIN_DATE.normalize()).days < min_hist:
            break
        folds.append((tr, va, t))
        t = t - pd.Timedelta(days=step)
    return sorted(folds, key=lambda f: f[2])


def tao_fold_chong_lan_8fold():
    tests = [pd.Timestamp("2011-02-01") + pd.DateOffset(months=i) for i in range(8)]
    return [(t - pd.DateOffset(months=6), t - pd.DateOffset(months=3), t) for t in tests]


def kiem_tra_fold(folds, W: int = WINDOW_DAYS, require_non_overlap: bool = True, strict: bool = True):
    issues = []
    for tr, va, te in folds:
        if tr + pd.Timedelta(days=W) > va:
            issues.append(f"Nhãn Train lấn {(tr + pd.Timedelta(days=W) - va).days} ngày vào Val (Train={tr.date()})")
        if va + pd.Timedelta(days=W) > te:
            issues.append(f"Nhãn Val lấn {(va + pd.Timedelta(days=W) - te).days} ngày vào Test (Val={va.date()}, Test={te.date()})")
        if te + pd.Timedelta(days=W) > MAX_DATE:
            issues.append(f"Test vượt dữ liệu / right-censoring (Test={te.date()})")
    if issues:
        if strict:
            raise AssertionError("; ".join(issues))
        print("CẢNH BÁO rò rỉ lịch nhẹ ở bộ độ nhạy:", *issues, sep="\n  - ")
    gaps = [(b[2] - a[2]).days for a, b in zip(folds[:-1], folds[1:])]
    if require_non_overlap and any(g < W for g in gaps):
        raise AssertionError(f"Có fold chồng lấn: gaps={gaps} < W={W}")
    return gaps


FOLDS_PRIMARY = tao_fold_khong_chong_lan(WINDOW_DAYS, STEP_DAYS, MIN_HISTORY_DAYS)
kiem_tra_fold(FOLDS_PRIMARY, WINDOW_DAYS, require_non_overlap=True, strict=True)

FOLDS_OVERLAP_8 = tao_fold_chong_lan_8fold()
if RUN_OVERLAP_8FOLD_SENSITIVITY:
    gaps_ov = kiem_tra_fold(FOLDS_OVERLAP_8, WINDOW_DAYS, require_non_overlap=False, strict=False)
    print(f"Bộ độ nhạy 8 fold kiểu cũ: khoảng cách mốc Test = {sorted(set(gaps_ov))} ngày < W={WINDOW_DAYS} (CHỒNG LẤN).")

N_FOLD_PRIMARY = len(FOLDS_PRIMARY)
P_MIN_PRIMARY = 2.0 / (2 ** N_FOLD_PRIMARY)

# Chọn fold đại diện trong bộ chính gần mốc giữa năm 2011 nhất (2011-06-12 trên dữ liệu thật)
TARGET_REP_DATE = pd.Timestamp("2011-06-01")
REP_FOLD_POS = int(np.argmin([abs((f[2] - TARGET_REP_DATE).days) for f in FOLDS_PRIMARY]))
REP_FOLD_TUPLE = FOLDS_PRIMARY[REP_FOLD_POS]

fold_rows = []
for b_name, flist in [("Primary_NonOverlap", FOLDS_PRIMARY)] + ([("Sensitivity_Overlap8", FOLDS_OVERLAP_8)] if RUN_OVERLAP_8FOLD_SENSITIVITY else []):
    for idx, (tr, va, te) in enumerate(flist, start=1):
        y_te = gan_nhan_tai_moc(te, WINDOW_DAYS)
        fold_rows.append({
            "Fold_Set": b_name,
            "Fold": f"F{idx}",
            "Train_Cutoff": str(tr.date()),
            "Val_Cutoff": str(va.date()),
            "Test_Cutoff": str(te.date()),
            "Test_Window_End": str((te + pd.Timedelta(days=WINDOW_DAYS)).date()),
            "History_Before_Train_Days": int((tr - MIN_DATE.normalize()).days),
            "N_Test": int(len(y_te)) if y_te is not None else 0,
            "Churn_Rate_Test_%": round(float(y_te.mean() * 100), 2) if y_te is not None else np.nan,
            "Is_Representative": (b_name == "Primary_NonOverlap") and (idx - 1 == REP_FOLD_POS),
        })
fold_meta_df = pd.DataFrame(fold_rows)
save_table(fold_meta_df, "table_02c_walkforward_folds.csv")
display(fold_meta_df)

print(f"\n--> Số fold chính KHÔNG chồng lấn: n = {N_FOLD_PRIMARY} (p Wilcoxon hai phía tối thiểu = {P_MIN_PRIMARY:.4f})")
print(f"--> Fold đại diện (Bước 7–8)     : F{REP_FOLD_POS+1} (Train={REP_FOLD_TUPLE[0].date()}, Val={REP_FOLD_TUPLE[1].date()}, Test={REP_FOLD_TUPLE[2].date()})")
if int((FOLDS_PRIMARY[0][0] - MIN_DATE.normalize()).days) < 180:
    print(f"--> Lưu ý minh bạch Fold 1       : Lịch sử trước Train = {(FOLDS_PRIMARY[0][0] - MIN_DATE.normalize()).days} ngày (< 180 ngày nên kỳ so sánh Trend bị cắt bớt ở Fold 1).")

# Hình 2: Sơ đồ Walk-Forward Validation (Không chồng lấn - Trục chính)
fig, ax = plt.subplots(figsize=(9.5, 3.6))
for idx, (tr, va, te) in enumerate(FOLDS_PRIMARY, start=1):
    y = N_FOLD_PRIMARY + 1 - idx
    ax.barh(y, WINDOW_DAYS, left=tr, height=0.55, color=COLORS[0], edgecolor="black", linewidth=0.6,
            label=tt("Nhãn Train [T-180d, T-90d)", "Train label [T-180d, T-90d)") if idx == 1 else "")
    ax.barh(y, WINDOW_DAYS, left=va, height=0.55, color=COLORS[3] if not BW else "#aaaaaa", edgecolor="black", linewidth=0.6,
            hatch="///", label=tt("Nhãn Validation [T-90d, T)", "Validation label [T-90d, T)") if idx == 1 else "")
    ax.barh(y, WINDOW_DAYS, left=te, height=0.55, color=COLORS[1], edgecolor="black", linewidth=0.6,
            hatch="xxx", label=tt("Nhãn Test [T, T+90d)", "Test label [T, T+90d)") if idx == 1 else "")
ax.axvline(MAX_DATE, color="black", linestyle="--", linewidth=1.2, label=f"Data end ({MAX_DATE.date()})")
ax.set_yticks(range(1, N_FOLD_PRIMARY + 1))
ax.set_yticklabels([f"Fold {N_FOLD_PRIMARY + 1 - i}" for i in range(1, N_FOLD_PRIMARY + 1)])
ax.set_xlabel(tt("Trục thời gian (cửa sổ 90 ngày không chồng lấn)", "Timeline (non-overlapping 90-day windows)"))
ax.set_title(tt("Hình 2. Sơ đồ Walk-Forward Validation không chồng lấn (chuẩn ngày, không rò rỉ)",
                "Fig. 2. Non-Overlapping Walk-Forward Validation Scheme (Exact 90-Day Windows)"))
ax.legend(loc="lower left", frameon=True, ncol=2)
plt.tight_layout()
save_figure(fig, "fig_02_walk_forward_scheme")
plt.show()

# %% [markdown]
# ---
# ## Bước 5 - Kỹ thuật đặc trưng vector hóa (6 nhóm, Bộ B 14 biến + Bộ A 19 biến + `CLV_proxy`)
#
# - **Vector hóa hoàn toàn:** Tính `AvgInterval` & `IntervalStd` bằng `drop_duplicates() + groupby.diff()` (nhanh gấp ~5–10× so với `groupby.apply`).
# - **Chặn tuyệt đối Imputation Leakage:** Giữ nguyên `NaN` của `AvgInterval` (khách $< 2$ thời điểm mua) và `IntervalStd` (khách $< 3$ thời điểm mua) trong bảng đặc trưng; `SimpleImputer(strategy="median")` chỉ được `fit` trên tập **Train** của từng fold ở Bước 6.
# - **`TOP_COUNTRIES` cho Bộ A (19 biến):** Xác định chỉ từ lịch sử trước mốc `Train` sớm nhất (`FIRST_TRAIN_CUTOFF`).
# - **`CLV_proxy`:** $\text{CLV\_proxy} = \frac{\text{Monetary}}{\max(\text{Tenure}/30{,}44,\, 1)} \times 12$ (chi tiêu quy chuẩn theo năm - **không** đưa vào mô hình, chỉ dùng cho đường cong `Top-K% CLV` & ưu tiên tổn thất kỳ vọng ở Bước 8; ghi rõ đây là doanh thu gộp xấp xỉ, chưa trừ giá vốn/chiết khấu như BG/NBD + Gamma-Gamma).

# %%
FIRST_TRAIN_CUTOFF = min(
    [FOLDS_PRIMARY[0][0]] + ([FOLDS_OVERLAP_8[0][0]] if RUN_OVERLAP_8FOLD_SENSITIVITY else [])
)
_pre_first = df_clean[df_clean["InvoiceDate"] < FIRST_TRAIN_CUTOFF]
if len(_pre_first) == 0:
    _pre_first = df_clean
TOP_COUNTRIES = _pre_first["Country"].value_counts().head(8).index.tolist()
COUNTRY_ONEHOT_COLS = [f"Country_{c}" for c in TOP_COUNTRIES]
SET_A_COLS = [c for c in SET_B_COLS if c not in ("Tenure", "AvgInterval", "Is_UK")] + COUNTRY_ONEHOT_COLS

# Lưu bảng từ điển đặc trưng
feat_dict_rows = []
for g_name, cols in FEATURE_GROUPS.items():
    for c in cols:
        feat_dict_rows.append({
            "Nhom_dac_trung": g_name,
            "Ten_dac_trung": c,
            "Nhan_hien_thi": fl(c),
            "Co_trong_Bo_B": True,
            "Co_trong_Bo_A": c in SET_A_COLS,
        })
save_table(pd.DataFrame(feat_dict_rows), "table_02b_feature_dictionary.csv")
print(f"Bộ B chuẩn (6 nhóm): {len(SET_B_COLS)} đặc trưng -> {SET_B_COLS}")
print(f"Bộ A đối chứng     : {len(SET_A_COLS)} đặc trưng (Top-8 trước {FIRST_TRAIN_CUTOFF.date()}: {TOP_COUNTRIES})")


def compute_features_vectorized(cutoff: pd.Timestamp, top_countries=TOP_COUNTRIES) -> pd.DataFrame:
    '''Tính toàn bộ 14 biến Bộ B + cột one-hot Bộ A + CLV_proxy hoàn toàn từ lịch sử < cutoff (vector hóa, giữ NaN cho Cadence).'''
    obs = df_clean[df_clean["InvoiceDate"] < cutoff]
    if len(obs) == 0:
        return pd.DataFrame()

    g = obs.groupby("Customer ID")
    f = g.agg(
        _last=("InvoiceDate", "max"),
        _first=("InvoiceDate", "min"),
        Frequency=("Invoice", "nunique"),
        Monetary=("Revenue", "sum"),
        AvgOrderValue=("Revenue", "mean"),
        NumProducts=("StockCode", "nunique"),
    )
    f["Recency"] = (cutoff - f["_last"]).dt.days
    f["Tenure"] = (cutoff - f["_first"]).dt.days

    # Quốc gia phổ biến nhất (hòa lấy theo thứ tự chữ cái, khớp Series.mode().iloc[0])
    cc = (
        obs.groupby(["Customer ID", "Country"]).size().rename("n").reset_index()
        .sort_values(["Customer ID", "n", "Country"], ascending=[True, False, True])
        .drop_duplicates("Customer ID")
        .set_index("Customer ID")["Country"]
    )
    c_aligned = cc.reindex(f.index).fillna("Unknown")
    f["Is_UK"] = (c_aligned == "United Kingdom").astype(int)
    for country_name in top_countries:
        f[f"Country_{country_name}"] = (c_aligned == country_name).astype(int)

    # Nhịp độ mua (Cadence) - vector hóa, GIỮ NGUYÊN NaN để SimpleImputer chỉ fit trên Train!
    d = obs[["Customer ID", "InvoiceDate"]].drop_duplicates().sort_values(["Customer ID", "InvoiceDate"])
    d["gap"] = d.groupby("Customer ID")["InvoiceDate"].diff().dt.total_seconds() / 86400.0
    gg = d.groupby("Customer ID")["gap"]
    avg_gap = gg.mean()
    std_gap = gg.std(ddof=0)
    n_gap = gg.count()
    std_gap[n_gap < 2] = np.nan
    f["AvgInterval"] = avg_gap.reindex(f.index)
    f["IntervalStd"] = std_gap.reindex(f.index)

    # Xu hướng (Trend): 90 ngày gần nhất trừ 90 ngày liền trước
    mid, far = cutoff - pd.Timedelta(days=90), cutoff - pd.Timedelta(days=180)
    rec = obs[obs["InvoiceDate"] >= mid]
    prev = obs[(obs["InvoiceDate"] >= far) & (obs["InvoiceDate"] < mid)]
    f["SpendingTrend"] = (
        rec.groupby("Customer ID")["Revenue"].sum().reindex(f.index).fillna(0.0)
        - prev.groupby("Customer ID")["Revenue"].sum().reindex(f.index).fillna(0.0)
    )
    f["FrequencyTrend"] = (
        rec.groupby("Customer ID")["Invoice"].nunique().reindex(f.index).fillna(0.0)
        - prev.groupby("Customer ID")["Invoice"].nunique().reindex(f.index).fillna(0.0)
    )

    # Tỷ lệ hủy đơn (từ dữ liệu thô trước cutoff)
    ro = df_raw_min[df_raw_min["InvoiceDate"] < cutoff]
    tot_inv = ro.groupby("Customer ID")["Invoice"].nunique()
    can_inv = ro.loc[ro["is_cancelled"]].groupby("Customer ID")["Invoice"].nunique()
    f["CancelRate"] = (
        can_inv.reindex(f.index).fillna(0.0) / tot_inv.reindex(f.index).replace(0, np.nan)
    ).fillna(0.0)

    # Gắn kết theo tháng & CLV_proxy chuẩn hóa theo năm (chỉ dùng Bước 8, KHÔNG làm đặc trưng mô hình)
    am = obs.assign(ym=obs["InvoiceDate"].dt.to_period("M")).groupby("Customer ID")["ym"].nunique()
    f["ActiveMonths"] = am.reindex(f.index).fillna(1.0)
    tenure_months = (f["Tenure"] / 30.44).clip(lower=1.0)
    f["RepeatPurchaseRatio"] = (f["ActiveMonths"] / tenure_months).clip(upper=1.0)
    f["CLV_proxy"] = f["Monetary"] / tenure_months * 12.0

    keep_cols = SET_B_COLS + COUNTRY_ONEHOT_COLS + ["CLV_proxy"]
    return f[keep_cols]


_FEATURE_CACHE = {}
_SNAPSHOT_CACHE = {}


def get_snapshot(cutoff: pd.Timestamp, W: int = WINDOW_DAYS):
    c_ts = pd.Timestamp(cutoff)
    key = (c_ts, int(W))
    if key not in _SNAPSHOT_CACHE:
        lab = gan_nhan_tai_moc(c_ts, W)
        if lab is None:
            _SNAPSHOT_CACHE[key] = None
        else:
            if c_ts not in _FEATURE_CACHE:
                _FEATURE_CACHE[c_ts] = compute_features_vectorized(c_ts)
            feats = _FEATURE_CACHE[c_ts]
            _SNAPSHOT_CACHE[key] = feats.join(lab, how="inner").reset_index()
    return _SNAPSHOT_CACHE[key]


t_feat = time.time()
_snap_check = get_snapshot(REP_FOLD_TUPLE[2], WINDOW_DAYS)
print(
    f"Tính đặc trưng 1 mốc vector hóa xong trong {time.time()-t_feat:.2f}s | "
    f"n={len(_snap_check):,} | Churn={_snap_check['churn'].mean():.3f} | "
    f"NaN AvgInterval={_snap_check['AvgInterval'].isna().sum():,}, IntervalStd={_snap_check['IntervalStd'].isna().sum():,} (sẽ điền theo Train)"
)

# %% [markdown]
# ---
# ## Bước 6 - Thực nghiệm chính, Kiểm định thống kê, Độ nhạy, Ablation 6 nhóm, Calibration & Error Analysis
#
# ### 6.1. Thiết kế công bằng 4 mô hình ML + `Baseline_Recency`
# - **Cân bằng lớp công bằng:** `LogisticRegression` & `RandomForest` dùng `class_weight="balanced"`; `XGBoost` & `LightGBM` dùng **`scale_pos_weight = N_neg / N_pos`** tính động trên tập `Train` của từng fold.
# - **Công bằng về Seed & Lưới siêu tham số:** Cả 4 mô hình ML đều có **4 cấu hình** chọn trên Validation ROC-AUC; **cả 3 mô hình cây (`RF`, `XGB`, `LGBM`) đều chạy đồng nhất 3 seed `(0, 1, 2)`** (trung bình xác suất 3 seed để so sánh công bằng ở Bước 6, đồng thời giữ `model_s0` seed 0 cho TreeSHAP cộng tính ở Bước 7–8).
# - **Chặn tuyệt đối rò rỉ tiền xử lý:** `SimpleImputer(strategy="median")` (và `StandardScaler` cho LR) chỉ `fit` trên `X_train` của từng fold.

# %%
def _n_est(full_val: int) -> int:
    return max(25, full_val // 8) if SMOKE_TEST else full_val


def build_model_configs(use_boosting_spw: bool = True):
    return {
        "LogisticRegression": {
            "is_tree": False,
            "needs_scaling": True,
            "seeds": (0,),
            "grid": [
                {"C": 0.01},
                {"C": 0.1},
                {"C": 1.0},
                {"C": 10.0},
            ],
            "builder": lambda p, seed, spw: LogisticRegression(
                random_state=seed, class_weight="balanced", max_iter=3000, **p
            ),
        },
        "RandomForest": {
            "is_tree": True,
            "needs_scaling": False,
            "seeds": SEEDS,
            "grid": [
                {"n_estimators": _n_est(200), "max_depth": 5, "min_samples_leaf": 1},
                {"n_estimators": _n_est(300), "max_depth": 8, "min_samples_leaf": 5},
                {"n_estimators": _n_est(300), "max_depth": 12, "min_samples_leaf": 5},
                {"n_estimators": _n_est(400), "max_depth": None, "min_samples_leaf": 10},
            ],
            "builder": lambda p, seed, spw: RandomForestClassifier(
                random_state=seed, class_weight="balanced", n_jobs=N_JOBS, **p
            ),
        },
        "XGBoost": {
            "is_tree": True,
            "needs_scaling": False,
            "seeds": SEEDS,
            "grid": [
                {"n_estimators": _n_est(200), "max_depth": 3, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
                {"n_estimators": _n_est(200), "max_depth": 4, "learning_rate": 0.10, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
                {"n_estimators": _n_est(300), "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 5},
                {"n_estimators": _n_est(400), "max_depth": 6, "learning_rate": 0.03, "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0},
            ],
            "builder": lambda p, seed, spw: xgb.XGBClassifier(
                random_state=seed,
                eval_metric="logloss",
                scale_pos_weight=(spw if use_boosting_spw else 1.0),
                tree_method="hist",
                verbosity=0,
                n_jobs=N_JOBS,
                **p,
            ),
        },
        "LightGBM": {
            "is_tree": True,
            "needs_scaling": False,
            "seeds": SEEDS,
            "grid": [
                {"n_estimators": _n_est(200), "max_depth": 3, "num_leaves": 15, "learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 20},
                {"n_estimators": _n_est(200), "max_depth": 4, "num_leaves": 23, "learning_rate": 0.10, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 20},
                {"n_estimators": _n_est(300), "max_depth": 5, "num_leaves": 31, "learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 20},
                {"n_estimators": _n_est(300), "num_leaves": 15, "learning_rate": 0.05, "subsample": 0.8, "subsample_freq": 1, "colsample_bytree": 0.8, "min_child_samples": 30},
            ],
            "builder": lambda p, seed, spw: lgb.LGBMClassifier(
                random_state=seed,
                scale_pos_weight=(spw if use_boosting_spw else 1.0),
                verbose=-1,
                force_col_wise=True,
                n_jobs=N_JOBS,
                **p,
            ),
        },
    }


MODEL_CONFIGS = build_model_configs(use_boosting_spw=True)
ALL_MODELS = list(MODEL_CONFIGS.keys()) + ["Baseline_Recency"]
assert all(3 <= len(c["grid"]) <= 4 for c in MODEL_CONFIGS.values())


# ==============================================================================
# HÀM ĐO LƯỜNG CHUẨN, TIỀN XỬ LÝ KHÔNG LEAKAGE & CALIBRATION ĐÚNG CHUẨN LOGIT
# ==============================================================================
def optimal_f1_threshold(y_true, y_score) -> float:
    pr, rc, th = precision_recall_curve(y_true, y_score)
    if len(th) == 0:
        return 0.5
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    return float(th[int(np.argmax(f1))])


def ece_equal_width(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(np.mean(y_true[mask]) - np.mean(y_prob[mask]))
    return float(ece)


def ece_quantile(y_true, y_prob, n_bins: int = 10) -> float:
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    q = np.unique(np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1)))
    if len(q) < 3:
        return ece_equal_width(y_true, y_prob, n_bins=n_bins)
    b = np.clip(np.searchsorted(q, y_prob, side="right") - 1, 0, len(q) - 2)
    tot = 0.0
    for k in np.unique(b):
        m = b == k
        tot += m.sum() * abs(y_true[m].mean() - y_prob[m].mean())
    return float(tot / len(y_prob))


def fit_platt_logit(val_prob, y_val):
    '''Platt Scaling chuẩn trên log-odds logit(p), fit CHỈ trên Validation.'''
    p = np.clip(np.asarray(val_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    z = logit(p).reshape(-1, 1)
    cal = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    cal.fit(z, y_val)
    return cal


def apply_platt_logit(cal, prob):
    p = np.clip(np.asarray(prob, dtype=float), 1e-6, 1.0 - 1e-6)
    return cal.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def fit_isotonic(val_prob, y_val):
    iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
    iso.fit(np.asarray(val_prob, dtype=float), np.asarray(y_val, dtype=float))
    return iso


def compute_all_metrics(y_true, y_score, threshold: float, is_prob: bool = True) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_score = np.asarray(y_score, dtype=float)
    yhat = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, yhat, labels=[0, 1]).ravel()
    y_prob = np.clip(y_score, 1e-6, 1.0 - 1e-6) if is_prob else None
    return {
        "roc_auc": float(roc_auc_score(y_true, y_score)),
        "pr_auc": float(average_precision_score(y_true, y_score)),
        "precision": float(precision_score(y_true, yhat, zero_division=0)),
        "recall": float(recall_score(y_true, yhat, zero_division=0)),
        "f1": float(f1_score(y_true, yhat, zero_division=0)),
        "f1_macro": float(f1_score(y_true, yhat, average="macro", zero_division=0)),
        "accuracy": float(accuracy_score(y_true, yhat)),
        "balanced_acc": float(balanced_accuracy_score(y_true, yhat)),
        "brier": float(brier_score_loss(y_true, y_prob)) if is_prob else np.nan,
        "log_loss": float(log_loss(y_true, y_prob, labels=[0, 1])) if is_prob else np.nan,
        "ece": ece_equal_width(y_true, y_prob, n_bins=10) if is_prob else np.nan,
        "ece_q": ece_quantile(y_true, y_prob, n_bins=10) if is_prob else np.nan,
        "threshold": float(threshold),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "mean_pred": float(np.mean(y_prob)) if is_prob else np.nan,
        "prevalence": float(np.mean(y_true)),
    }


def preprocess_split(tr_df, va_df, te_df, feature_cols, scale: bool = False):
    '''Fit SimpleImputer(median) và StandardScaler CHỈ trên Train của đúng fold.'''
    imp = SimpleImputer(strategy="median", keep_empty_features=True)
    Xtr = pd.DataFrame(imp.fit_transform(tr_df[feature_cols]), columns=feature_cols, index=tr_df.index)
    Xva = pd.DataFrame(imp.transform(va_df[feature_cols]), columns=feature_cols, index=va_df.index)
    Xte = pd.DataFrame(imp.transform(te_df[feature_cols]), columns=feature_cols, index=te_df.index)
    if scale:
        sc = StandardScaler()
        Xtr = pd.DataFrame(sc.fit_transform(Xtr), columns=feature_cols, index=tr_df.index)
        Xva = pd.DataFrame(sc.transform(Xva), columns=feature_cols, index=va_df.index)
        Xte = pd.DataFrame(sc.transform(Xte), columns=feature_cols, index=te_df.index)
    return Xtr, Xva, Xte


def run_fold(
    model_name: str,
    fold: tuple,
    feature_cols: list = SET_B_COLS,
    W: int = WINDOW_DAYS,
    configs=MODEL_CONFIGS,
    keep_artifacts: bool = False,
    params_override=None,
    seeds_override=None,
):
    '''Chạy 1 mô hình trên 1 fold. Hỗ trợ cố định siêu tham số (params_override) cho Ablation.'''
    tr_c, va_c, te_c = fold
    tr, va, te = get_snapshot(tr_c, W), get_snapshot(va_c, W), get_snapshot(te_c, W)
    ytr, yva, yte = tr["churn"].values, va["churn"].values, te["churn"].values

    if model_name == "Baseline_Recency":
        r_min, r_max = tr["Recency"].min(), max(tr["Recency"].max(), tr["Recency"].min() + 1)
        va_s = np.clip((va["Recency"].values - r_min) / (r_max - r_min), 0.0, 1.0)
        te_s = np.clip((te["Recency"].values - r_min) / (r_max - r_min), 0.0, 1.0)
        thr = optimal_f1_threshold(yva, va_s)
        return {
            "model": model_name, "train_c": tr_c, "val_c": va_c, "test_c": te_c,
            "n_train": len(tr), "n_val": len(va), "n_test": len(te),
            "y_val": yva, "y_test": yte, "ids_test": te["Customer ID"].values,
            "clv_test": te["CLV_proxy"].values, "monetary_test": te["Monetary"].values,
            "recency_test": te["Recency"].values, "frequency_test": te["Frequency"].values,
            "val_score": va_s, "test_score": te_s, "val_score_s0": va_s, "test_score_s0": te_s,
            "params": [{}], "spw_train": np.nan, "model_s0": None,
            "Xtr_imp": None, "Xte_imp": None, "te_df": te if keep_artifacts else None,
            "metrics": compute_all_metrics(yte, te_s, thr, is_prob=True),
        }

    cfg = configs[model_name]
    Xtr, Xva, Xte = preprocess_split(tr, va, te, feature_cols, scale=cfg["needs_scaling"])
    spw = float((ytr == 0).sum() / max((ytr == 1).sum(), 1))
    run_seeds = seeds_override if seeds_override is not None else cfg["seeds"]

    per_seed = []
    for k, seed in enumerate(run_seeds):
        grid = [params_override[k]] if params_override is not None else cfg["grid"]
        best = None
        for p in grid:
            m = cfg["builder"](p, seed, spw).fit(Xtr, ytr)
            p_va = m.predict_proba(Xva)[:, 1]
            va_auc = roc_auc_score(yva, p_va) if params_override is None else np.nan
            if best is None or (params_override is None and va_auc > best["val_auc"]):
                best = {"params": p, "val_auc": va_auc, "model": m, "val_score": p_va}
        best["test_score"] = best["model"].predict_proba(Xte)[:, 1]
        if not (keep_artifacts and k == 0):
            best["model"] = None
        per_seed.append(best)

    val_ens = np.mean([s["val_score"] for s in per_seed], axis=0)
    test_ens = np.mean([s["test_score"] for s in per_seed], axis=0)
    thr = optimal_f1_threshold(yva, val_ens)
    metrics = compute_all_metrics(yte, test_ens, thr, is_prob=True)
    if len(per_seed) > 1:
        metrics["roc_auc_per_seed_mean"] = float(np.mean([roc_auc_score(yte, s["test_score"]) for s in per_seed]))

    return {
        "model": model_name, "train_c": tr_c, "val_c": va_c, "test_c": te_c,
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "y_val": yva, "y_test": yte, "ids_test": te["Customer ID"].values,
        "clv_test": te["CLV_proxy"].values, "monetary_test": te["Monetary"].values,
        "recency_test": te["Recency"].values, "frequency_test": te["Frequency"].values,
        "val_score": val_ens, "test_score": test_ens,
        "val_score_s0": per_seed[0]["val_score"], "test_score_s0": per_seed[0]["test_score"],
        "params": [s["params"] for s in per_seed], "spw_train": round(spw, 4),
        "model_s0": per_seed[0]["model"],
        "Xtr_imp": Xtr.reset_index(drop=True) if keep_artifacts else None,
        "Xte_imp": Xte.reset_index(drop=True) if keep_artifacts else None,
        "te_df": te.reset_index(drop=True) if keep_artifacts else None,
        "metrics": metrics,
    }


def run_benchmark_suite(folds, fold_set_label: str, feature_cols=SET_B_COLS, configs=MODEL_CONFIGS, keep_tree_artifacts=False):
    res = {m: [] for m in ALL_MODELS}
    for m in ALL_MODELS:
        t0 = time.time()
        keep = keep_tree_artifacts and (m in configs) and configs[m]["is_tree"]
        for i, fold in enumerate(folds, start=1):
            r = run_fold(m, fold, feature_cols=feature_cols, W=WINDOW_DAYS, configs=configs, keep_artifacts=keep)
            r["fold"] = i
            res[m].append(r)
        aucs = [r["metrics"]["roc_auc"] for r in res[m]]
        prs = [r["metrics"]["pr_auc"] for r in res[m]]
        print(
            f"  [{fold_set_label}] {m:18s} | ROC-AUC={np.mean(aucs):.4f} ± {np.std(aucs, ddof=SD_DDOF):.4f} "
            f"| PR-AUC={np.mean(prs):.4f} ± {np.std(prs, ddof=SD_DDOF):.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    return res


def build_per_fold_df(res_dict, fold_set_label: str) -> pd.DataFrame:
    rows = []
    for m, flist in res_dict.items():
        for r in flist:
            row = {
                "Fold_Set": fold_set_label, "Model": m, "Fold": f"F{r['fold']}", "Fold_Idx": r["fold"],
                "Train_Cutoff": str(r["train_c"].date()), "Val_Cutoff": str(r["val_c"].date()), "Test_Cutoff": str(r["test_c"].date()),
                "N_Train": r["n_train"], "N_Test": r["n_test"], "SPW_Train": r["spw_train"],
                "Params": json.dumps(r["params"], default=str),
            }
            row.update(r["metrics"])
            rows.append(row)
    return pd.DataFrame(rows)


def summarize_benchmark(df_pf: pd.DataFrame) -> pd.DataFrame:
    metric_specs = [
        ("roc_auc", "ROC_AUC"), ("pr_auc", "PR_AUC"), ("precision", "Precision"), ("recall", "Recall"),
        ("f1", "F1_Score"), ("f1_macro", "F1_Macro"), ("accuracy", "Accuracy"), ("balanced_acc", "Balanced_Acc"),
        ("brier", "Brier"), ("ece", "ECE"),
    ]
    rows = []
    for m, sub in df_pf.groupby("Model", sort=False):
        row = {"Model": m, "N_Folds": len(sub)}
        for col, lbl in metric_specs:
            mu = float(sub[col].mean())
            sd = float(sub[col].std(ddof=SD_DDOF)) if len(sub) > 1 else 0.0
            row[f"{lbl}_Mean"] = round(mu, 4)
            row[f"{lbl}_SD"] = round(sd, 4)
            row[lbl] = f"{mu:.3f} ± {sd:.3f}" if not np.isnan(mu) else "-"
        row["Sum_TN"] = int(sub["tn"].sum())
        row["Sum_FP"] = int(sub["fp"].sum())
        row["Sum_FN"] = int(sub["fn"].sum())
        row["Sum_TP"] = int(sub["tp"].sum())
        rows.append(row)
    return pd.DataFrame(rows).sort_values("ROC_AUC_Mean", ascending=False).reset_index(drop=True)


print(f"=== CHẠY BENCHMARK CHÍNH TRÊN {N_FOLD_PRIMARY} FOLD KHÔNG CHỒNG LẤN (BỘ B - 14 BIẾN) ===")
RES_PRIMARY = run_benchmark_suite(FOLDS_PRIMARY, "Primary_NonOverlap", SET_B_COLS, MODEL_CONFIGS, keep_tree_artifacts=True)
DF_PF_PRIMARY = build_per_fold_df(RES_PRIMARY, "Primary_NonOverlap")
SUMMARY_PRIMARY = summarize_benchmark(DF_PF_PRIMARY)

save_table(DF_PF_PRIMARY, "table_03b_per_fold_metrics_primary.csv")
save_table(SUMMARY_PRIMARY, "table_03_model_comparison_primary.csv")

# Tự động chọn mô hình tốt nhất & mô hình cây tốt nhất cho Ablation / TreeSHAP / Bước 8
BEST_MODEL_NAME = SUMMARY_PRIMARY.loc[SUMMARY_PRIMARY["Model"] != "Baseline_Recency", "Model"].iloc[0]
TREE_MODELS = [m for m, cfg in MODEL_CONFIGS.items() if cfg["is_tree"]]
BEST_TREE_MODEL = (
    FINAL_TREE_MODEL_OVERRIDE
    if FINAL_TREE_MODEL_OVERRIDE in TREE_MODELS
    else SUMMARY_PRIMARY.loc[SUMMARY_PRIMARY["Model"].isin(TREE_MODELS), "Model"].iloc[0]
)

print(f"\n=== BẢNG 3: TỔNG HỢP {N_FOLD_PRIMARY} FOLD KHÔNG CHỒNG LẤN (SD ddof={SD_DDOF}) ===")
display(SUMMARY_PRIMARY[["Model", "ROC_AUC", "PR_AUC", "Precision", "Recall", "F1_Score", "F1_Macro", "Balanced_Acc", "Brier", "ECE", "Sum_TN", "Sum_FP", "Sum_FN", "Sum_TP"]])
print(f"--> Mô hình ML tốt nhất (ROC-AUC)       : {BEST_MODEL_NAME}")
print(f"--> Mô hình cây cho Ablation/SHAP/Bước 8: {BEST_TREE_MODEL}")

# Hình 2b: Ma trận nhầm lẫn gộp (chuẩn hóa theo hàng) cho cả 5 mô hình
fig, axes = plt.subplots(1, len(ALL_MODELS), figsize=(3.2 * len(ALL_MODELS), 3.4))
for ax, m in zip(np.atleast_1d(axes), ALL_MODELS):
    sub = DF_PF_PRIMARY[DF_PF_PRIMARY["Model"] == m]
    cm = np.array([[sub["tn"].sum(), sub["fp"].sum()], [sub["fn"].sum(), sub["tp"].sum()]], dtype=float)
    cmn = cm / np.clip(cm.sum(axis=1, keepdims=True), 1.0, None)
    ax.imshow(cmn, cmap="Greys", vmin=0.0, vmax=1.0)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cmn[i, j]:.2f}\n(n={int(cm[i, j]):,})", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black", fontsize=8)
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.grid(False)
    ax.set_xticklabels([tt("Dự đoán: ở lại", "Pred: stay"), tt("Dự đoán: churn", "Pred: churn")], fontsize=7.5)
    ax.set_yticklabels([tt("Thực: ở lại", "True: stay"), tt("Thực: churn", "True: churn")], fontsize=7.5)
    ax.set_title(m, fontsize=9)
fig.suptitle(tt(f"Ma trận nhầm lẫn gộp {N_FOLD_PRIMARY} fold không chồng lấn (chuẩn hóa theo hàng)",
                f"Row-Normalised Pooled Confusion Matrices ({N_FOLD_PRIMARY} Non-Overlapping Folds)"), fontsize=9.5)
plt.tight_layout()
save_figure(fig, "fig_02b_confusion_matrices")
plt.show()

# Hình 2c: ROC-AUC theo từng fold không chồng lấn
fig, ax = plt.subplots(figsize=(7.5, 4.0))
for k, m in enumerate(SUMMARY_PRIMARY["Model"].tolist()):
    sub = DF_PF_PRIMARY[DF_PF_PRIMARY["Model"] == m].sort_values("Fold_Idx")
    ax.plot(sub["Test_Cutoff"], sub["roc_auc"], color=COLORS[k], linestyle=LSTYLES[k], marker=MARKERS[k], linewidth=1.8, label=m)
ax.set_xlabel(tt("Mốc Test (fold không chồng lấn)", "Test Cutoff (non-overlapping folds)"))
ax.set_ylabel("ROC-AUC")
ax.set_title(tt("Độ ổn định ROC-AUC qua các giai đoạn thời gian", "ROC-AUC Stability Across Non-Overlapping Folds"))
ax.legend(frameon=True, fontsize=8)
plt.tight_layout()
save_figure(fig, "fig_02c_roc_auc_by_fold")
plt.show()

# %% [markdown]
# ---
# ### 6.3. Kiểm định Wilcoxon signed-rank + Holm–Bonferroni (Demšar 4 cặp & Toàn bộ 10 cặp) + Bootstrap 95% CI
#
# - **Wilcoxon + Holm:** Báo cáo song song cả **Holm trên 4 phép so sánh kế hoạch với mô hình tốt nhất (Demšar, 2006)** lẫn **Holm/Bonferroni trên toàn bộ 10 cặp**.
# - **Giới hạn toán học khi $n = 5$ fold không chồng lấn:** $p_{\min} = 2/2^5 = 0{,}0625 \ge 0{,}05$ → không cặp nào đạt $p < 0{,}05$ chỉ riêng từ Wilcoxon theo fold (cần $n \ge 8$ cho 4 cặp, $n \ge 9$ cho 10 cặp).
# - **Bootstrap bổ trợ theo khách hàng (`N_BOOT` lần):** Lấy mẫu lại khách hàng có hoàn lại trong từng fold Test rồi tính trung bình $\Delta\text{AUC}$ qua các fold, báo cáo khoảng tin cậy 95%. *(Ghi chú trung thực: phản ánh bất định chọn mẫu khách hàng, không thay thế kiểm định độc lập theo giai đoạn thời gian.)*

# %%
def safe_wilcoxon(a, b) -> tuple:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    if np.allclose(d, 0.0):
        return 0.0, 1.0
    try:
        stat, pval = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        return float(stat), float(pval)
    except ValueError:
        return np.nan, np.nan


def bootstrap_delta_ci(res_a_list, res_b_list, metric: str = "roc_auc", n_boot: int = N_BOOT, seed: int = SEED_REPRESENTATIVE):
    rng = np.random.default_rng(seed)
    fn = roc_auc_score if metric == "roc_auc" else average_precision_score
    diffs = np.empty(n_boot, dtype=float)
    for b_i in range(n_boot):
        fold_d = []
        for ra, rb in zip(res_a_list, res_b_list):
            y = ra["y_test"]
            idx = rng.integers(0, len(y), len(y))
            yb = y[idx]
            if yb.min() == yb.max():
                continue
            fold_d.append(fn(yb, ra["test_score"][idx]) - fn(yb, rb["test_score"][idx]))
        diffs[b_i] = np.mean(fold_d) if fold_d else np.nan
    diffs = diffs[~np.isnan(diffs)]
    return float(np.mean(diffs)), float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))


def pairwise_wilcoxon_holm_boot(res_dict, models_order: list, control_model: str, metric: str = "roc_auc", run_boot: bool = True) -> pd.DataFrame:
    n_f = len(res_dict[models_order[0]])
    p_min = 2.0 / (2 ** n_f)
    rows = []
    for m1, m2 in itertools.combinations(models_order, 2):
        v1 = np.array([r["metrics"][metric] for r in res_dict[m1]], dtype=float)
        v2 = np.array([r["metrics"][metric] for r in res_dict[m2]], dtype=float)
        diff = v1 - v2
        stat, p_raw = safe_wilcoxon(v1, v2)
        row = {
            "Metric": metric.upper(),
            "Model_A": m1,
            "Model_B": m2,
            "Vs_Best": (m1 == control_model) or (m2 == control_model),
            "N_Folds": n_f,
            "Delta_Mean": round(float(np.mean(diff)), 4),
            "Wins_A": int(np.sum(diff > 0)),
            "Wins_B": int(np.sum(diff < 0)),
            "Wilcoxon_Stat": round(stat, 4) if not np.isnan(stat) else np.nan,
            "p_raw": round(p_raw, 4) if not np.isnan(p_raw) else np.nan,
            "p_min_possible": round(p_min, 4),
        }
        if run_boot:
            bm, blo, bhi = bootstrap_delta_ci(res_dict[m1], res_dict[m2], metric=metric)
            row["Boot_Delta"] = round(bm, 4)
            row["Boot_CI95_Lo"] = round(blo, 4)
            row["Boot_CI95_Hi"] = round(bhi, 4)
            row["Boot_Excludes_0"] = bool((blo > 0) or (bhi < 0))
        rows.append(row)

    df_out = pd.DataFrame(rows)
    # 1) Holm trên 4 phép so sánh kế hoạch với mô hình tốt nhất (Demšar, 2006)
    ctrl_mask = df_out["Vs_Best"].values & df_out["p_raw"].notna().values
    p_holm_4 = np.full(len(df_out), np.nan)
    sig_4 = np.full(len(df_out), False)
    if np.any(ctrl_mask):
        rej_4, padj_4, _, _ = multipletests(df_out.loc[ctrl_mask, "p_raw"].values, alpha=ALPHA, method="holm")
        p_holm_4[ctrl_mask] = np.round(padj_4, 4)
        sig_4[ctrl_mask] = rej_4
    df_out["p_holm_vs_best_4pairs"] = p_holm_4
    df_out["Sig_holm_vs_best"] = sig_4

    # 2) Holm & Bonferroni trên toàn bộ 10 cặp
    ok = df_out["p_raw"].notna().values
    for col, meth in [("p_holm_all10", "holm"), ("p_bonferroni_all10", "bonferroni")]:
        arr = np.full(len(df_out), np.nan)
        if np.any(ok):
            arr[ok] = np.round(multipletests(df_out.loc[ok, "p_raw"].values, alpha=ALPHA, method=meth)[1], 4)
        df_out[col] = arr
    df_out["Sig_holm_all10"] = df_out["p_holm_all10"] < ALPHA
    return df_out


ordered_models = SUMMARY_PRIMARY["Model"].tolist()
t_stat = time.time()
stat_roc = pairwise_wilcoxon_holm_boot(RES_PRIMARY, ordered_models, BEST_MODEL_NAME, metric="roc_auc", run_boot=True)
stat_pr = pairwise_wilcoxon_holm_boot(RES_PRIMARY, ordered_models, BEST_MODEL_NAME, metric="pr_auc", run_boot=True)
STAT_PRIMARY = pd.concat([stat_roc, stat_pr], ignore_index=True)
save_table(STAT_PRIMARY, "table_04_wilcoxon_holm_bootstrap.csv")

print(f"=== BẢNG 4: WILCOXON + HOLM–BONFERRONI + BOOTSTRAP 95% CI ({N_FOLD_PRIMARY} FOLD KHÔNG CHỒNG LẤN, {time.time()-t_stat:.1f}s) ===")
display(stat_roc[["Model_A", "Model_B", "Delta_Mean", "Wins_A", "Wins_B", "p_raw", "p_holm_vs_best_4pairs", "p_holm_all10", "Boot_CI95_Lo", "Boot_CI95_Hi", "Boot_Excludes_0"]])
if P_MIN_PRIMARY >= ALPHA:
    print(f"CẢNH BÁO THỐNG KÊ: n={N_FOLD_PRIMARY} fold không chồng lấn -> p_min = {P_MIN_PRIMARY:.4f} >= {ALPHA}. Không kết luận ý nghĩa thống kê từ Wilcoxon 5 fold; hãy báo cáo số fold thắng + Bootstrap 95% CI.")

# %% [markdown]
# ---
# ### 6.4. Bốn kiểm chứng độ nhạy bắt buộc cho bài báo
# 1. **Độ nhạy 8 fold chồng lấn kiểu cũ (`table_03c_*`, `table_04b_*`):** Đối chiếu trực tiếp với số liệu bài báo cũ (`PAPER_OLD`) + minh họa Holm 4 cặp Demšar trên 8 fold (kèm cảnh báo chồng lấn).
# 2. **Tách riêng tác động `scale_pos_weight` (`table_03e_*`):** So sánh XGBoost & LightGBM có vs không `scale_pos_weight` trên cùng lưới 4 cấu hình và cùng 3 seed.
# 3. **Độ nhạy mã hóa địa lý (`table_05b_*`):** So sánh **Bộ A (19 biến, one-hot 8 quốc gia)** vs **Bộ B (14 biến, `Is_UK`)** trên cả 4 mô hình ML.
# 4. **Độ nhạy độ dài cửa sổ churn (`table_03d_*`):** So sánh `W = 60, 90, 120` ngày (dùng fold không chồng lấn tương ứng cho từng `W`).

# %%
PAPER_OLD = {
    "RandomForest": (0.797, 0.014, 0.853),
    "LogisticRegression": (0.790, 0.010, 0.849),
    "LightGBM": (0.769, 0.019, 0.830),
    "XGBoost": (0.766, 0.021, 0.827),
    "Baseline_Recency": (0.756, 0.021, np.nan),
}

# 1. Độ nhạy 8 fold chồng lấn kiểu cũ
if RUN_OVERLAP_8FOLD_SENSITIVITY:
    print("--- [Độ nhạy 1/4] 8 fold hàng tháng chồng lấn kiểu cũ (tham khảo, có cảnh báo chồng lấn) ---")
    RES_OVERLAP8 = run_benchmark_suite(FOLDS_OVERLAP_8, "Overlap8_REF", SET_B_COLS, MODEL_CONFIGS, keep_tree_artifacts=False)
    DF_PF_OV8 = build_per_fold_df(RES_OVERLAP8, "Overlap8_REF")
    SUM_OV8 = summarize_benchmark(DF_PF_OV8)
    save_table(DF_PF_OV8, "table_03c_overlap8_per_fold_REF.csv")
    save_table(SUM_OV8, "table_03c_overlap8_summary_REF.csv")

    cmp_rows = []
    for _, r in SUM_OV8.iterrows():
        po = PAPER_OLD.get(r["Model"], (np.nan, np.nan, np.nan))
        cmp_rows.append({
            "Model": r["Model"],
            "ROC_AUC_Moi": r["ROC_AUC_Mean"],
            "SD_Moi": r["ROC_AUC_SD"],
            "ROC_AUC_BaiBaoCu": po[0],
            "SD_BaiBaoCu": po[1],
            "Delta_vs_Cu": round(r["ROC_AUC_Mean"] - po[0], 4) if not np.isnan(po[0]) else np.nan,
            "PR_AUC_Moi": r["PR_AUC_Mean"],
            "PR_AUC_BaiBaoCu": po[2],
        })
    cmp_old_df = pd.DataFrame(cmp_rows)
    save_table(cmp_old_df, "table_03c_overlap8_vs_old_paper.csv")
    display(cmp_old_df)

    best_ov8 = SUM_OV8.loc[SUM_OV8["Model"] != "Baseline_Recency", "Model"].iloc[0]
    stat_ov8 = pairwise_wilcoxon_holm_boot(RES_OVERLAP8, SUM_OV8["Model"].tolist(), best_ov8, metric="roc_auc", run_boot=False)
    save_table(stat_ov8, "table_04b_wilcoxon_holm_overlap8_REF.csv")
    print("Wilcoxon + Holm trên 8 fold CHỒNG LẤN (chỉ tham khảo - p-value lạc quan do chồng lấn nhãn):")
    display(stat_ov8[["Model_A", "Model_B", "Wins_A", "Wins_B", "p_raw", "p_holm_vs_best_4pairs", "p_holm_all10"]])

# 2. Đối chứng tách riêng tác động scale_pos_weight cho Boosting
if RUN_BOOSTING_SPW_CHECK:
    print("\n--- [Độ nhạy 2/4] Tách riêng tác động scale_pos_weight (XGBoost & LightGBM, giữ nguyên lưới & 3 seed) ---")
    unw_cfgs = build_model_configs(use_boosting_spw=False)
    spw_rows = []
    for bm in ["XGBoost", "LightGBM"]:
        res_u = [run_fold(bm, f, SET_B_COLS, WINDOW_DAYS, unw_cfgs) for f in FOLDS_PRIMARY]
        roc_w = [r["metrics"]["roc_auc"] for r in RES_PRIMARY[bm]]
        roc_u = [r["metrics"]["roc_auc"] for r in res_u]
        pr_w = [r["metrics"]["pr_auc"] for r in RES_PRIMARY[bm]]
        pr_u = [r["metrics"]["pr_auc"] for r in res_u]
        f1_w = [r["metrics"]["f1"] for r in RES_PRIMARY[bm]]
        f1_u = [r["metrics"]["f1"] for r in res_u]
        _, p_w = safe_wilcoxon(roc_w, roc_u)
        _, blo, bhi = bootstrap_delta_ci(RES_PRIMARY[bm], res_u, metric="roc_auc")
        spw_rows.append({
            "Model": bm,
            "ROC_No_SPW": f"{np.mean(roc_u):.3f} ± {np.std(roc_u, ddof=SD_DDOF):.3f}",
            "ROC_With_SPW": f"{np.mean(roc_w):.3f} ± {np.std(roc_w, ddof=SD_DDOF):.3f}",
            "Delta_ROC": round(float(np.mean(roc_w) - np.mean(roc_u)), 4),
            "PR_No_SPW": f"{np.mean(pr_u):.3f} ± {np.std(pr_u, ddof=SD_DDOF):.3f}",
            "PR_With_SPW": f"{np.mean(pr_w):.3f} ± {np.std(pr_w, ddof=SD_DDOF):.3f}",
            "F1_No_SPW": f"{np.mean(f1_u):.3f} ± {np.std(f1_u, ddof=SD_DDOF):.3f}",
            "F1_With_SPW": f"{np.mean(f1_w):.3f} ± {np.std(f1_w, ddof=SD_DDOF):.3f}",
            "Wilcoxon_p": round(p_w, 4) if not np.isnan(p_w) else np.nan,
            "Boot_CI95_Delta_ROC": f"[{blo:+.4f}, {bhi:+.4f}]",
        })
    spw_df = pd.DataFrame(spw_rows)
    save_table(spw_df, "table_03e_boosting_spw_check.csv")
    display(spw_df)

# 3. Đối chứng Bộ A (19 biến, Top-8 Country one-hot) vs Bộ B (14 biến, Is_UK)
if RUN_SETA_VS_SETB:
    print("\n--- [Độ nhạy 3/4] Mã hóa địa lý: Bộ A (19 biến) vs Bộ B (14 biến) trên fold chính ---")
    ab_rows = []
    for m in ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM"]:
        res_a = [run_fold(m, f, SET_A_COLS, WINDOW_DAYS, MODEL_CONFIGS) for f in FOLDS_PRIMARY]
        roc_a = np.array([r["metrics"]["roc_auc"] for r in res_a])
        roc_b = np.array([r["metrics"]["roc_auc"] for r in RES_PRIMARY[m]])
        _, p_ab = safe_wilcoxon(roc_b, roc_a)
        _, blo, bhi = bootstrap_delta_ci(RES_PRIMARY[m], res_a, metric="roc_auc")
        ab_rows.append({
            "Model": m,
            "Set_A_19cols_ROC": f"{np.mean(roc_a):.3f} ± {np.std(roc_a, ddof=SD_DDOF):.3f}",
            "Set_B_14cols_ROC": f"{np.mean(roc_b):.3f} ± {np.std(roc_b, ddof=SD_DDOF):.3f}",
            "Delta_B_minus_A": round(float(np.mean(roc_b - roc_a)), 4),
            "SetB_Wins": f"{int(np.sum(roc_b > roc_a))}/{N_FOLD_PRIMARY}",
            "Wilcoxon_p": round(p_ab, 4) if not np.isnan(p_ab) else np.nan,
            "Boot_CI95_B_minus_A": f"[{blo:+.4f}, {bhi:+.4f}]",
        })
    set_ab_df = pd.DataFrame(ab_rows)
    save_table(set_ab_df, "table_05b_setA_vs_setB.csv")
    display(set_ab_df)

# 4. Độ nhạy độ dài cửa sổ churn W = 60, 90, 120 ngày (fold không chồng lấn cho từng W)
if RUN_WINDOW_SENSITIVITY:
    print("\n--- [Độ nhạy 4/4] Độ dài cửa sổ churn W = 60, 90, 120 ngày (fold không chồng lấn) ---")
    ws_rows = []
    for W in SENSITIVITY_WINDOWS:
        w_folds = tao_fold_khong_chong_lan(W=W, step=W, min_hist=MIN_HISTORY_DAYS)
        if W == WINDOW_DAYS:
            res_w = RES_PRIMARY[BEST_TREE_MODEL]
            res_bw = RES_PRIMARY["Baseline_Recency"]
        else:
            res_w = [run_fold(BEST_TREE_MODEL, f, SET_B_COLS, W, MODEL_CONFIGS) for f in w_folds]
            res_bw = [run_fold("Baseline_Recency", f, SET_B_COLS, W, MODEL_CONFIGS) for f in w_folds]
        ws_rows.append({
            "Window_Days": W,
            "N_NonOverlap_Folds": len(w_folds),
            "Mean_Prevalence_%": round(float(np.mean([r["metrics"]["prevalence"] for r in res_w]) * 100), 2),
            f"{BEST_TREE_MODEL}_ROC": f"{np.mean([r['metrics']['roc_auc'] for r in res_w]):.3f} ± {np.std([r['metrics']['roc_auc'] for r in res_w], ddof=SD_DDOF):.3f}",
            f"{BEST_TREE_MODEL}_PR": f"{np.mean([r['metrics']['pr_auc'] for r in res_w]):.3f} ± {np.std([r['metrics']['pr_auc'] for r in res_w], ddof=SD_DDOF):.3f}",
            "Baseline_Recency_ROC": f"{np.mean([r['metrics']['roc_auc'] for r in res_bw]):.3f} ± {np.std([r['metrics']['roc_auc'] for r in res_bw], ddof=SD_DDOF):.3f}",
        })
    ws_df = pd.DataFrame(ws_rows)
    save_table(ws_df, "table_03d_window_sensitivity.csv")
    display(ws_df)

# %% [markdown]
# ---
# ### 6.5. Ablation Study 6 nhóm đặc trưng - Cố định siêu tham số (`params_override`, trả lời RQ2)
#
# Thực hiện trên mô hình cây chính (`BEST_TREE_MODEL`) với **siêu tham số giữ cố định** theo mô hình đầy đủ của từng fold/seed (tách sạch tác động của đặc trưng khỏi nhiễu do chọn lại siêu tham số), gồm đầy đủ 3 góc nhìn bổ trợ:
# 1. **Leave-One-Group-Out (LOGO):** Bỏ từng nhóm khỏi Bộ B đầy đủ (14 biến). $\Delta < 0$ nghĩa là bỏ nhóm làm mô hình kém đi.
# 2. **Single-Group Addition (`RFM_Core + 1 nhóm`):** Thêm từng nhóm riêng lẻ vào `RFM_Core (5)`. $\Delta > 0$ nghĩa là nhóm bổ sung tín hiệu mới ngoài RFM.
# 3. **Cumulative Forward Addition:** Cộng dồn tuần tự cả 6 nhóm từ `RFM_Core (5)` lên `Full_14`.
#
# > *Lưu ý diễn giải:* Do đa cộng tuyến hành vi giữa các nhóm (ví dụ `Tenure`, `ActiveMonths`, `RepeatPurchaseRatio`), $\Delta \approx 0$ khi bỏ một nhóm không đồng nghĩa nhóm đó vô ích mà có thể do thông tin đã được nhóm khác bù.

# %%
def run_ablation_suite_fixed_params(model_name: str):
    res_main = RES_PRIMARY[model_name]
    ab_seeds = (SEED_REPRESENTATIVE,) if ABLATION_FAST_SINGLE_SEED else MODEL_CONFIGS[model_name]["seeds"]

    def _eval_cols(cols):
        out = []
        for k, fold in enumerate(FOLDS_PRIMARY):
            p_ov = [res_main[k]["params"][0]] if ABLATION_FAST_SINGLE_SEED else res_main[k]["params"]
            out.append(run_fold(model_name, fold, feature_cols=cols, W=WINDOW_DAYS, configs=MODEL_CONFIGS, params_override=p_ov, seeds_override=ab_seeds))
        return out

    # Cache theo bộ cột để không chạy lặp lại các cấu hình trùng nhau (Full_14 & RFM_Core)
    eval_cache = {}

    def get_eval(cols):
        key = tuple(cols)
        if key not in eval_cache:
            eval_cache[key] = _eval_cols(list(cols))
        return eval_cache[key]

    full_res = get_eval(SET_B_COLS)
    if not ABLATION_FAST_SINGLE_SEED:
        chk = float(np.max(np.abs(
            np.array([r["metrics"]["roc_auc"] for r in full_res]) - np.array([r["metrics"]["roc_auc"] for r in res_main])
        )))
        print(f"Kiểm tra tái lập cố định tham số |ROC_AUC(Ablation Full) - ROC_AUC(Main)| max = {chk:.2e}")

    core_cols = FEATURE_GROUPS["RFM_Core"]
    core_res = get_eval(core_cols)

    def _pack_family(fam_name: str, ref_label: str, ref_res: list, variants: list):
        ref_roc = np.array([r["metrics"]["roc_auc"] for r in ref_res])
        rows = [{
            "Model": model_name, "Family": fam_name, "Variant": ref_label,
            "Changed_Features": "Reference", "N_Features": len(ref_res[0]["params"]) if False else (len(SET_B_COLS) if ref_res is full_res else len(core_cols)),
            "ROC_AUC_Mean": round(float(np.mean(ref_roc)), 4),
            "ROC_AUC_SD": round(float(np.std(ref_roc, ddof=SD_DDOF)), 4),
            "PR_AUC_Mean": round(float(np.mean([r["metrics"]["pr_auc"] for r in ref_res])), 4),
            "F1_Mean": round(float(np.mean([r["metrics"]["f1"] for r in ref_res])), 4),
            "Delta_ROC_vs_Ref": 0.0, "Wins_vs_Ref": "-",
            "p_raw": 1.0, "Boot_CI95_Lo": 0.0, "Boot_CI95_Hi": 0.0, "Boot_Excludes_0": False,
        }]
        for v_name, desc, cols in variants:
            v_res = get_eval(cols)
            v_roc = np.array([r["metrics"]["roc_auc"] for r in v_res])
            diff = v_roc - ref_roc
            _, p_val = safe_wilcoxon(v_roc, ref_roc)
            _, blo, bhi = bootstrap_delta_ci(v_res, ref_res, metric="roc_auc")
            wins_str = (
                f"{int(np.sum(v_roc < ref_roc))}/{N_FOLD_PRIMARY} (Full >)"
                if fam_name == "LOGO"
                else f"{int(np.sum(v_roc > ref_roc))}/{N_FOLD_PRIMARY} (> RFM)"
            )
            print(f"  [{fam_name:18s}] {v_name:30s} ROC={np.mean(v_roc):.4f} (Δ={np.mean(diff):+.4f}, CI=[{blo:+.4f},{bhi:+.4f}])", flush=True)
            rows.append({
                "Model": model_name, "Family": fam_name, "Variant": v_name,
                "Changed_Features": desc, "N_Features": len(cols),
                "ROC_AUC_Mean": round(float(np.mean(v_roc)), 4),
                "ROC_AUC_SD": round(float(np.std(v_roc, ddof=SD_DDOF)), 4),
                "PR_AUC_Mean": round(float(np.mean([r["metrics"]["pr_auc"] for r in v_res])), 4),
                "F1_Mean": round(float(np.mean([r["metrics"]["f1"] for r in v_res])), 4),
                "Delta_ROC_vs_Ref": round(float(np.mean(diff)), 4),
                "Wins_vs_Ref": wins_str,
                "p_raw": round(p_val, 4) if not np.isnan(p_val) else np.nan,
                "Boot_CI95_Lo": round(blo, 4),
                "Boot_CI95_Hi": round(bhi, 4),
                "Boot_Excludes_0": bool((blo > 0) or (bhi < 0)),
            })
        df_f = pd.DataFrame(rows)
        pvals = df_f.loc[1:, "p_raw"].values.astype(float)
        ok = ~np.isnan(pvals)
        padj = np.full(len(pvals), np.nan)
        if np.any(ok):
            padj[ok] = np.round(multipletests(pvals[ok], alpha=ALPHA, method="holm")[1], 4)
        df_f["p_holm"] = [1.0] + list(padj)
        return df_f

    logo_vars = [(f"Full - {g}", f"-{', '.join(cols)}", [c for c in SET_B_COLS if c not in cols]) for g, cols in FEATURE_GROUPS.items()]
    add1_vars = [(f"RFM + {g}", f"+{', '.join(cols)}", core_cols + list(cols)) for g, cols in FEATURE_GROUPS.items() if g != "RFM_Core"]

    cum_cols = list(core_cols)
    fwd_vars = []
    for step_i, (g, cols) in enumerate(list(FEATURE_GROUPS.items())[1:], start=2):
        cum_cols = cum_cols + list(cols)
        fwd_vars.append((f"Step {step_i}: +{g}", f"+{', '.join(cols)}", list(cum_cols)))

    df_logo = _pack_family("LOGO", "Full_Set_B (14)", full_res, logo_vars)
    df_add1 = _pack_family("RFM_Plus_One", "RFM_Core (5)", core_res, add1_vars)
    df_fwd = _pack_family("Forward_Cumulative", "Step 1: RFM_Core (5)", core_res, fwd_vars)
    return pd.concat([df_logo, df_add1, df_fwd], ignore_index=True)


AB_DF = run_ablation_suite_fixed_params(BEST_TREE_MODEL)
save_table(AB_DF, "table_05_ablation_6groups.csv")
print(f"\n=== BẢNG 5: ABLATION STUDY 6 NHÓM ĐẶC TRƯNG ({BEST_TREE_MODEL}, CỐ ĐỊNH SIÊU THAM SỐ) ===")
display(AB_DF[["Family", "Variant", "N_Features", "ROC_AUC_Mean", "Delta_ROC_vs_Ref", "Wins_vs_Ref", "p_raw", "p_holm", "Boot_CI95_Lo", "Boot_CI95_Hi"]])

# Hình 2d: Ablation 3 khung (LOGO + RFM+1 + Forward Cumulative)
fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.1))
logo_p = AB_DF[(AB_DF["Family"] == "LOGO") & (AB_DF["Changed_Features"] != "Reference")].sort_values("Delta_ROC_vs_Ref")
axes[0].barh(logo_p["Variant"], logo_p["Delta_ROC_vs_Ref"],
             color=[COLORS[1] if v < 0 else COLORS[0] for v in logo_p["Delta_ROC_vs_Ref"]], edgecolor="black", linewidth=0.5)
axes[0].axvline(0, color="black", linewidth=0.9)
axes[0].set_xlabel("Δ ROC-AUC"); axes[0].set_title(tt("(a) Bỏ từng nhóm (LOGO)", "(a) Drop One Group (LOGO)"))

add1_p = AB_DF[(AB_DF["Family"] == "RFM_Plus_One") & (AB_DF["Changed_Features"] != "Reference")].sort_values("Delta_ROC_vs_Ref")
axes[1].barh(add1_p["Variant"], add1_p["Delta_ROC_vs_Ref"],
             color=[COLORS[2] if v > 0 else COLORS[3] for v in add1_p["Delta_ROC_vs_Ref"]], edgecolor="black", linewidth=0.5)
axes[1].axvline(0, color="black", linewidth=0.9)
axes[1].set_xlabel("Δ ROC-AUC"); axes[1].set_title(tt("(b) RFM + 1 nhóm riêng lẻ", "(b) RFM + Single Group"))

fwd_p = AB_DF[AB_DF["Family"] == "Forward_Cumulative"]
axes[2].errorbar(range(len(fwd_p)), fwd_p["ROC_AUC_Mean"], yerr=fwd_p["ROC_AUC_SD"],
                 marker="o", color=COLORS[0], linewidth=1.8, capsize=4)
axes[2].set_xticks(range(len(fwd_p)))
axes[2].set_xticklabels([v.replace("Step ", "S") for v in fwd_p["Variant"]], rotation=25, ha="right", fontsize=8)
axes[2].set_ylabel("ROC-AUC (± SD)"); axes[2].set_title(tt("(c) Cộng dồn 6 nhóm", "(c) Cumulative Addition"))
plt.tight_layout()
save_figure(fig, "fig_02d_ablation_6groups")
plt.show()

# %% [markdown]
# ---
# ### 6.6. Hiệu chuẩn xác suất (`Platt` trên `logit(p)` & `Isotonic`), Kiểm tra đơn điệu Risk Score (0–100) & Dịch chuyển nhãn
# - Do dùng trọng số cân bằng lớp, điểm đầu ra thô (`Raw Risk Score`) bị kéo về tâm ~0,50 thay vì tỷ lệ churn nền ~65–67%.
# - Fit bộ hiệu chuẩn **Platt Scaling (trên `logit(p)`)** và **Isotonic Regression** **chỉ trên tập Validation** của từng fold; đánh giá trên **Test** bằng `Brier`, `LogLoss`, `ECE (equal-width & quantile)` và `Label Shift = Pred − Actual`.
# - Chốt phương pháp hiệu chuẩn có `Brier` trung bình thấp nhất (chỉ xét giữa 2 ánh xạ đơn điệu Platt/Isotonic nên thứ hạng ROC-AUC bảo toàn). Kiểm tra tính đơn điệu của **Risk Score = Calibrated_Prob × 100** theo 10 thập phân vị (decile).

# %%
FR_TREE = RES_PRIMARY[BEST_TREE_MODEL]
CAL_MODELS = {}
cal_pf_rows = []

for r in FR_TREE:
    yva, yte = r["y_val"], r["y_test"]
    s_va, s_te = r["val_score_s0"], r["test_score_s0"]  # Nhất quán 100% với model_s0 dùng cho SHAP & Bước 8

    platt = fit_platt_logit(s_va, yva)
    iso = fit_isotonic(s_va, yva)
    CAL_MODELS[r["fold"]] = {
        "Uncalibrated_RiskScore": lambda s: np.clip(np.asarray(s, dtype=float), 1e-6, 1.0 - 1e-6),
        "Platt_Logit": lambda s, _p=platt: np.clip(apply_platt_logit(_p, s), 1e-6, 1.0 - 1e-6),
        "Isotonic": lambda s, _i=iso: np.clip(_i.transform(s), 1e-6, 1.0 - 1e-6),
    }

    for cm in ["Uncalibrated_RiskScore", "Platt_Logit", "Isotonic"]:
        va_p = CAL_MODELS[r["fold"]][cm](s_va)
        te_p = CAL_MODELS[r["fold"]][cm](s_te)
        th_c = optimal_f1_threshold(yva, va_p)
        m_c = compute_all_metrics(yte, te_p, th_c, is_prob=True)
        cal_pf_rows.append({
            "Fold": f"F{r['fold']}", "Test_Cutoff": str(r["test_c"].date()), "Calibration_Method": cm,
            "ROC_AUC": round(m_c["roc_auc"], 4), "PR_AUC": round(m_c["pr_auc"], 4), "F1": round(m_c["f1"], 4),
            "Brier": round(m_c["brier"], 4), "LogLoss": round(m_c["log_loss"], 4),
            "ECE_EqualWidth": round(m_c["ece"], 4), "ECE_Quantile": round(m_c["ece_q"], 4),
            "Mean_Pred_Prob": round(m_c["mean_pred"], 4), "Actual_Prevalence": round(m_c["prevalence"], 4),
            "Label_Shift_PredMinusActual": round(m_c["mean_pred"] - m_c["prevalence"], 4),
            "Threshold_Val_F1": round(th_c, 4),
        })

CAL_PF_DF = pd.DataFrame(cal_pf_rows)
save_table(CAL_PF_DF, "table_06b_calibration_per_fold.csv")

cal_sum_rows = []
for cm, sub in CAL_PF_DF.groupby("Calibration_Method", sort=False):
    cal_sum_rows.append({
        "Calibration_Method": cm,
        "ROC_AUC": f"{sub['ROC_AUC'].mean():.3f} ± {sub['ROC_AUC'].std(ddof=SD_DDOF):.3f}",
        "PR_AUC": f"{sub['PR_AUC'].mean():.3f} ± {sub['PR_AUC'].std(ddof=SD_DDOF):.3f}",
        "F1": f"{sub['F1'].mean():.3f} ± {sub['F1'].std(ddof=SD_DDOF):.3f}",
        "Brier_Mean": round(float(sub["Brier"].mean()), 4),
        "Brier_SD": round(float(sub["Brier"].std(ddof=SD_DDOF)), 4),
        "LogLoss_Mean": round(float(sub["LogLoss"].mean()), 4),
        "ECE_EW_Mean": round(float(sub["ECE_EqualWidth"].mean()), 4),
        "ECE_Q_Mean": round(float(sub["ECE_Quantile"].mean()), 4),
        "Mean_Pred_Prob": round(float(sub["Mean_Pred_Prob"].mean()), 4),
        "Actual_Prevalence": round(float(sub["Actual_Prevalence"].mean()), 4),
    })
CAL_SUM_DF = pd.DataFrame(cal_sum_rows).sort_values(["Brier_Mean", "ECE_EW_Mean"]).reset_index(drop=True)
BEST_CALIBRATOR_NAME = CAL_SUM_DF.loc[CAL_SUM_DF["Calibration_Method"].isin(["Platt_Logit", "Isotonic"]), "Calibration_Method"].iloc[0]
save_table(CAL_SUM_DF, "table_06_calibration_summary.csv")

print(f"=== BẢNG 6: HIỆU CHỈNH XÁC SUẤT ({BEST_TREE_MODEL}, {N_FOLD_PRIMARY} FOLD KHÔNG CHỒNG LẤN) ===")
display(CAL_SUM_DF)
print(f"--> CHỐT phương pháp hiệu chuẩn: {BEST_CALIBRATOR_NAME} (Brier TB thấp nhất; không đổi thứ hạng xếp hạng)")
print("\nDịch chuyển nhãn theo từng fold (Pred − Actual):")
display(CAL_PF_DF[CAL_PF_DF["Calibration_Method"] == BEST_CALIBRATOR_NAME][["Fold", "Test_Cutoff", "Mean_Pred_Prob", "Actual_Prevalence", "Label_Shift_PredMinusActual"]])

# Kiểm tra đơn điệu Risk Score (0-100) theo 10 thập phân vị (gộp các fold chính)
pool_cal = pd.concat([
    pd.DataFrame({
        "Fold": r["fold"], "y": r["y_test"], "raw": r["test_score_s0"],
        "cal_prob": CAL_MODELS[r["fold"]][BEST_CALIBRATOR_NAME](r["test_score_s0"]),
        "risk_score_100": 100.0 * CAL_MODELS[r["fold"]][BEST_CALIBRATOR_NAME](r["test_score_s0"]),
        "clv_proxy": r["clv_test"],
    }) for r in FR_TREE
], ignore_index=True)
pool_cal["Decile"] = pd.qcut(pool_cal["risk_score_100"].rank(method="first"), 10, labels=False) + 1
decile_df = pool_cal.groupby("Decile").agg(
    N_Customers=("y", "size"),
    Risk_Score_Mean=("risk_score_100", "mean"),
    Actual_Churn_Rate=("y", "mean"),
    CLV_Proxy_Mean_GBP=("clv_proxy", "mean"),
).reset_index()
decile_df["Actual_Churn_%"] = (decile_df["Actual_Churn_Rate"] * 100).round(2)
decile_df["Monotonic_Tol2pp"] = decile_df["Actual_Churn_Rate"].diff().fillna(1.0) >= -0.02
decile_df["Risk_Score_Mean"] = decile_df["Risk_Score_Mean"].round(2)
decile_df["CLV_Proxy_Mean_GBP"] = decile_df["CLV_Proxy_Mean_GBP"].round(1)
save_table(decile_df, "table_06c_risk_score_deciles.csv")
print("\n=== BẢNG 6C: KIỂM TRA ĐƠN ĐIỆU RISK SCORE (0–100) THEO 10 THẬP PHÂN VỊ ===")
display(decile_df[["Decile", "N_Customers", "Risk_Score_Mean", "Actual_Churn_%", "CLV_Proxy_Mean_GBP", "Monotonic_Tol2pp"]])
print("Đơn điệu (dung sai 2 điểm %)?", bool(decile_df["Monotonic_Tol2pp"].all()))

# Hình 2e: Reliability Diagram gộp các fold Test
fig, ax = plt.subplots(figsize=(6.0, 4.9))
ax.plot([0, 1], [0, 1], "k--", linewidth=1.1, label=tt("Hiệu chuẩn hoàn hảo", "Perfect calibration"))
for k, (cm, lbl) in enumerate([
    ("Uncalibrated_RiskScore", tt("Điểm thô (chưa hiệu chuẩn)", "Uncalibrated Risk Score")),
    ("Platt_Logit", "Platt Scaling (logit)"),
    ("Isotonic", "Isotonic Regression"),
]):
    ps = np.concatenate([CAL_MODELS[r["fold"]][cm](r["test_score_s0"]) for r in FR_TREE])
    ys = np.concatenate([r["y_test"] for r in FR_TREE])
    q = np.unique(np.quantile(ps, np.linspace(0, 1, 11)))
    b = np.clip(np.searchsorted(q, ps, side="right") - 1, 0, len(q) - 2)
    xs = [ps[b == i].mean() for i in np.unique(b)]
    yv = [ys[b == i].mean() for i in np.unique(b)]
    br = brier_score_loss(ys, ps)
    ec = ece_quantile(ys, ps)
    ax.plot(xs, yv, color=COLORS[k + 1] if k + 1 < len(COLORS) else COLORS[0],
            linestyle=LSTYLES[k], marker=MARKERS[k], linewidth=1.8, label=f"{lbl} (Brier={br:.3f}, ECE={ec:.3f})")
ax.set_xlabel(tt("Xác suất dự đoán trung bình", "Mean Predicted Probability"))
ax.set_ylabel(tt("Tỷ lệ churn quan sát thực tế", "Observed Churn Fraction"))
ax.set_title(tt(f"Biểu đồ độ tin cậy - {BEST_TREE_MODEL} (gộp {N_FOLD_PRIMARY} fold)",
                f"Reliability Diagram - {BEST_TREE_MODEL} (Pooled {N_FOLD_PRIMARY} Folds)"))
ax.legend(loc="upper left", frameon=True, fontsize=8)
plt.tight_layout()
save_figure(fig, "fig_02e_calibration_curve")
plt.show()

# %% [markdown]
# ### 6.7. Error Analysis (`FP` vs `FN` theo tầng `Frequency`, tứ phân vị `Monetary` và vùng sát ngưỡng)

# %%
def build_error_frame(fold_records: list) -> pd.DataFrame:
    frames = []
    for r in fold_records:
        cal_fn = CAL_MODELS[r["fold"]][BEST_CALIBRATOR_NAME]
        va_cal = cal_fn(r["val_score_s0"])
        te_cal = cal_fn(r["test_score_s0"])
        th_cal = optimal_f1_threshold(r["y_val"], va_cal)
        df_e = pd.DataFrame({
            "Fold": r["fold"],
            "Customer_ID": r["ids_test"],
            "Frequency": r["frequency_test"],
            "Monetary": r["monetary_test"],
            "CLV_proxy": r["clv_test"],
            "churn": r["y_test"],
            "Calibrated_Prob": te_cal,
            "Threshold": th_cal,
        })
        df_e["Pred"] = (df_e["Calibrated_Prob"] >= th_cal).astype(int)
        df_e["Error_Type"] = np.where(
            (df_e["churn"] == 1) & (df_e["Pred"] == 1), "TP",
            np.where((df_e["churn"] == 0) & (df_e["Pred"] == 0), "TN",
            np.where((df_e["churn"] == 0) & (df_e["Pred"] == 1), "FP", "FN"))
        )
        frames.append(df_e)
    return pd.concat(frames, ignore_index=True)


def summarize_error_strata(df_in: pd.DataFrame, scope_lbl: str) -> pd.DataFrame:
    df_work = df_in.copy()
    df_work["Freq_Tier"] = pd.cut(df_work["Frequency"], bins=[0, 1, 3, 10, 1e9], labels=["1 order", "2-3 orders", "4-10 orders", ">10 orders"])
    df_work["Monetary_Quartile"] = pd.qcut(df_work["Monetary"].rank(method="first"), q=4, labels=["Q1 (Lowest)", "Q2", "Q3", "Q4 (Highest)"])

    rows = []
    for g_col in ["Freq_Tier", "Monetary_Quartile"]:
        for g_val, sub in df_work.groupby(g_col, observed=False):
            n = len(sub)
            tp = int((sub["Error_Type"] == "TP").sum())
            tn = int((sub["Error_Type"] == "TN").sum())
            fp = int((sub["Error_Type"] == "FP").sum())
            fn = int((sub["Error_Type"] == "FN").sum())
            rows.append({
                "Scope": scope_lbl, "Group_By": g_col, "Stratum": str(g_val), "N_Customers": n,
                "Actual_Churn_%": round(sub["churn"].mean() * 100, 1) if n else 0.0,
                "TP": tp, "TN": tn, "FP": fp, "FN": fn,
                "Error_Rate_%": round((fp + fn) / max(n, 1) * 100, 1),
                "FNR_MissedChurn_%": round(fn / max(tp + fn, 1) * 100, 1),
                "FPR_FalseAlarm_%": round(fp / max(tn + fp, 1) * 100, 1),
                "FN_Missed_CLV_GBP": round(float(sub.loc[sub["Error_Type"] == "FN", "CLV_proxy"].sum()), 1),
            })

    b_sub = df_work[np.abs(df_work["Calibrated_Prob"] - df_work["Threshold"]) <= 0.05]
    n_b = len(b_sub)
    tp_b, tn_b = int((b_sub["Error_Type"] == "TP").sum()), int((b_sub["Error_Type"] == "TN").sum())
    fp_b, fn_b = int((b_sub["Error_Type"] == "FP").sum()), int((b_sub["Error_Type"] == "FN").sum())
    rows.append({
        "Scope": scope_lbl, "Group_By": "Borderline_Zone", "Stratum": "|CalProb - Thr| <= 0.05", "N_Customers": n_b,
        "Actual_Churn_%": round(b_sub["churn"].mean() * 100, 1) if n_b else 0.0,
        "TP": tp_b, "TN": tn_b, "FP": fp_b, "FN": fn_b,
        "Error_Rate_%": round((fp_b + fn_b) / max(n_b, 1) * 100, 1),
        "FNR_MissedChurn_%": round(fn_b / max(tp_b + fn_b, 1) * 100, 1),
        "FPR_FalseAlarm_%": round(fp_b / max(tn_b + fp_b, 1) * 100, 1),
        "FN_Missed_CLV_GBP": round(float(b_sub.loc[b_sub["Error_Type"] == "FN", "CLV_proxy"].sum()), 1),
    })
    return pd.DataFrame(rows)


err_pooled = summarize_error_strata(build_error_frame(FR_TREE), f"Pooled_{N_FOLD_PRIMARY}Folds")
err_rep = summarize_error_strata(build_error_frame([FR_TREE[REP_FOLD_POS]]), f"RepFold_{REP_FOLD_TUPLE[2].date()}")
ERROR_ANALYSIS_DF = pd.concat([err_pooled, err_rep], ignore_index=True)
save_table(ERROR_ANALYSIS_DF, "table_07_error_analysis.csv")

print(f"=== BẢNG 7: PHÂN TÍCH LỖI FP/FN (GỘP {N_FOLD_PRIMARY} FOLD CHÍNH) ===")
display(err_pooled[["Group_By", "Stratum", "N_Customers", "Actual_Churn_%", "Error_Rate_%", "FPR_FalseAlarm_%", "FNR_MissedChurn_%", "FN_Missed_CLV_GBP"]])

# Hình 4: Error Analysis FPR / FNR (gộp fold chính)
fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
for ax, g_col, title in [
    (axes[0], "Freq_Tier", tt("(a) Tỷ lệ lỗi theo tần suất mua (Frequency)", "(a) Error Rates by Purchase Frequency")),
    (axes[1], "Monetary_Quartile", tt("(b) Tỷ lệ lỗi theo tứ phân vị chi tiêu (Monetary)", "(b) Error Rates by Monetary Quartile")),
]:
    sub = err_pooled[err_pooled["Group_By"] == g_col]
    xs = np.arange(len(sub))
    w = 0.35
    ax.bar(xs - w / 2, sub["FPR_FalseAlarm_%"], width=w, label="FPR (False Alarm %)",
           color=COLORS[3] if not BW else "#cccccc", edgecolor="black", hatch="///")
    ax.bar(xs + w / 2, sub["FNR_MissedChurn_%"], width=w, label="FNR (Missed Churn %)",
           color=COLORS[1], edgecolor="black")
    ax.set_xticks(xs); ax.set_xticklabels(sub["Stratum"], rotation=10)
    ax.set_ylabel(tt("Tỷ lệ lỗi (%)", "Error Rate (%)")); ax.set_title(title)
    ax.legend(frameon=True, fontsize=8)
plt.tight_layout()
save_figure(fig, "fig_04_error_analysis")
plt.show()

# %% [markdown]
# ---
# ## Bước 7 - Giải thích mô hình với TreeSHAP (100% khách hàng, Độ ổn định đa fold + Spearman ρ, Dependence 2×3 & Waterfall)
#
# - Hàm `extract_positive_shap()` hỗ trợ an toàn **RandomForest**, **XGBoost 3.x** (fallback native C++ `pred_contribs=True` tránh lỗi `base_score='[5E-1]'` của SHAP 0.49) và **LightGBM 4.x**.
# - Giải thích toàn bộ **100% khách hàng** trên mọi fold (không cắt mẫu 4.000 dòng, đảm bảo Bước 8.2 không bị thiếu khách hàng nào).
# - Lưu ý thang đo: SHAP của `RandomForest` ở thang xác suất (`base_value ≈ 0,50` do `class_weight='balanced'`); SHAP của `XGBoost`/`LightGBM` ở thang log-odds (`expit(base + sum(SHAP)) == predict_proba`).

# %%
def extract_positive_shap(model, X_eval: pd.DataFrame, X_bg: pd.DataFrame = None):
    '''Trích xuất shap.Explanation cho lớp dương (churn=1) an toàn trên RF, XGBoost 3.x & LightGBM 4.x.'''
    engine = "shap.TreeExplainer"
    try:
        explainer = shap.TreeExplainer(model)
        sv_raw = explainer(X_eval)
        vals = sv_raw.values
        base = sv_raw.base_values
        if vals.ndim == 3:
            vals_pos = vals[:, :, 1]
            base_pos = base[:, 1] if np.ndim(base) == 2 else np.full(len(X_eval), float(base[1]))
        else:
            vals_pos = vals
            base_pos = base if np.ndim(base) == 1 else np.full(len(X_eval), float(base))
    except Exception:
        if hasattr(model, "get_booster"):
            engine = "xgboost_native_pred_contribs"
            dmat = xgb.DMatrix(X_eval, feature_names=list(X_eval.columns))
            contribs = model.get_booster().predict(dmat, pred_contribs=True)
            vals_pos = contribs[:, :-1]
            base_pos = contribs[:, -1]
        else:
            engine = "shap.Explainer_fallback"
            bg = (
                X_bg.sample(min(150, len(X_bg)), random_state=SEED_REPRESENTATIVE)
                if X_bg is not None
                else X_eval.sample(min(150, len(X_eval)), random_state=SEED_REPRESENTATIVE)
            )
            explainer = shap.Explainer(
                lambda arr: model.predict_proba(pd.DataFrame(arr, columns=X_eval.columns))[:, 1],
                bg.values,
            )
            sv_raw = explainer(X_eval.values)
            vals_pos = sv_raw.values
            base_pos = (
                sv_raw.base_values
                if np.ndim(sv_raw.base_values) == 1
                else np.full(len(X_eval), float(sv_raw.base_values))
            )

    return shap.Explanation(
        values=np.asarray(vals_pos, dtype=float),
        base_values=np.asarray(base_pos, dtype=float),
        data=X_eval.values,
        feature_names=list(X_eval.columns),
    ), engine


SHAP_STORE = {}
SHAP_ENGINE_USED = None
for r in FR_TREE:
    X_ev = r["Xte_imp"] if (SHAP_MAX_ROWS is None or len(r["Xte_imp"]) <= SHAP_MAX_ROWS) else r["Xte_imp"].sample(SHAP_MAX_ROWS, random_state=SEED_REPRESENTATIVE)
    sv_f, eng = extract_positive_shap(r["model_s0"], X_ev, r["Xtr_imp"])
    SHAP_ENGINE_USED = eng
    SHAP_STORE[r["fold"]] = {"X": X_ev, "sv": sv_f}

rep_rec = FR_TREE[REP_FOLD_POS]
Xrep = SHAP_STORE[rep_rec["fold"]]["X"]
sv_rep = SHAP_STORE[rep_rec["fold"]]["sv"]
labels_rep = [fl(c) for c in SET_B_COLS]
Xrep_l = Xrep.rename(columns=dict(zip(SET_B_COLS, labels_rep)))
sv_rep_l = shap.Explanation(values=sv_rep.values, base_values=sv_rep.base_values, data=Xrep.values, feature_names=labels_rep)

print(
    f"TreeSHAP model: {BEST_TREE_MODEL} | Engine: {SHAP_ENGINE_USED} | "
    f"Fold đại diện: F{rep_rec['fold']} ({rep_rec['test_c'].date()}, n={len(Xrep):,}) | "
    f"Base value TB = {float(np.mean(sv_rep.base_values)):.4f}"
)

# 7.1 & 7.2: Độ ổn định |SHAP| toàn bộ 14 biến qua mọi fold chính + Spearman rho
shap_by_fold = {}
for r in FR_TREE:
    sv_f = SHAP_STORE[r["fold"]]["sv"]
    shap_by_fold[f"F{r['fold']}_{r['test_c'].strftime('%Y-%m')}"] = np.abs(sv_f.values).mean(axis=0)

shap_stab_df = pd.DataFrame(shap_by_fold, index=SET_B_COLS)
fold_cols = list(shap_by_fold.keys())

top5_counts = {c: 0 for c in SET_B_COLS}
for fc in fold_cols:
    for feat in shap_stab_df[fc].sort_values(ascending=False).head(5).index:
        top5_counts[feat] += 1

rep_col_key = f"F{rep_rec['fold']}_{rep_rec['test_c'].strftime('%Y-%m')}"
shap_stab_df["SHAP_RepFold"] = shap_stab_df[rep_col_key]
shap_stab_df["Mean_AllFolds"] = shap_stab_df[fold_cols].mean(axis=1)
shap_stab_df["SD_AllFolds"] = shap_stab_df[fold_cols].std(axis=1, ddof=SD_DDOF)
shap_stab_df["Top5_Count"] = [f"{top5_counts[c]}/{N_FOLD_PRIMARY}" for c in SET_B_COLS]
shap_stab_df = shap_stab_df.sort_values("Mean_AllFolds", ascending=False)
shap_stab_df.insert(0, "Rank", range(1, len(shap_stab_df) + 1))

spearman_corrs = [
    float(spearmanr(shap_stab_df[fold_cols[i]], shap_stab_df[fold_cols[i + 1]]).statistic)
    for i in range(len(fold_cols) - 1)
]
SPEARMAN_MEAN = float(np.mean(spearman_corrs))
print(f"Tương quan hạng Spearman giữa các fold liên tiếp: TB = {SPEARMAN_MEAN:.4f} (min={np.min(spearman_corrs):.4f}, max={np.max(spearman_corrs):.4f})")

save_table(shap_stab_df.reset_index().rename(columns={"index": "Feature"}), "table_08_shap_stability_all14.csv")
print(f"\n=== BẢNG 8: ĐỘ ỔN ĐỊNH |SHAP| TOÀN BỘ 14 BIẾN QUA {N_FOLD_PRIMARY} FOLD KHÔNG CHỒNG LẤN ===")
display(shap_stab_df[["Rank", "SHAP_RepFold", "Mean_AllFolds", "SD_AllFolds", "Top5_Count"]].round(4))

# Hình 3: Beeswarm (fold đại diện) + Độ ổn định đa fold (tất cả 14 biến)
fig = plt.figure(figsize=(13.5, 5.8))
ax1 = fig.add_subplot(1, 2, 1)
plt.sca(ax1)
shap.summary_plot(sv_rep_l.values, Xrep_l, show=False, max_display=14, plot_size=None, **({"cmap": BW_CMAP} if BW else {}))
ax1.set_title(tt(f"(a) SHAP Beeswarm ({BEST_TREE_MODEL}, {rep_rec['test_c'].date()})",
                 f"(a) SHAP Beeswarm ({BEST_TREE_MODEL}, {rep_rec['test_c'].date()})"))

ax2 = fig.add_subplot(1, 2, 2)
plot_s = shap_stab_df.sort_values("Mean_AllFolds", ascending=True)
ax2.barh([fl(c) for c in plot_s.index], plot_s["Mean_AllFolds"], xerr=plot_s["SD_AllFolds"],
         color="#777777" if BW else COLORS[0], edgecolor="black", linewidth=0.4, ecolor="black", capsize=3)
ax2.set_xlabel(tt(f"Mean |SHAP| (± SD qua {N_FOLD_PRIMARY} fold)", f"Mean |SHAP| (± SD across {N_FOLD_PRIMARY} folds)"))
ax2.set_title(tt(f"(b) Độ ổn định SHAP đa fold (Spearman ρ={SPEARMAN_MEAN:.3f})",
                 f"(b) Cross-Fold SHAP Stability (Spearman ρ={SPEARMAN_MEAN:.3f})"))
plt.tight_layout()
save_figure(fig, "fig_03_shap_global_and_stability")
plt.show()

# %%
# 7.3. Dependence Plot 2x3 (6 cặp: kiểm chứng Tenure dư thừa + phi tuyến Recency/Frequency/Monetary)
fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.2))
dep_pairs = [
    ("Tenure", "Recency"),
    ("Tenure", "Frequency"),
    ("Tenure", "RepeatPurchaseRatio"),
    ("Recency", "ActiveMonths"),
    ("Frequency", "Recency"),
    ("Monetary", "Frequency"),
]
for ax, (feat_x, feat_c) in zip(axes.ravel(), dep_pairs):
    plt.sca(ax)
    shap.dependence_plot(
        fl(feat_x), sv_rep.values, Xrep_l, interaction_index=fl(feat_c), ax=ax, show=False,
        **({"cmap": BW_CMAP} if BW else {})
    )
    ax.set_title(f"SHAP({fl(feat_x)}) × {fl(feat_c)}", fontsize=9)
fig.suptitle(tt(f"Phân tích SHAP Dependence 6 cặp đặc trưng ({BEST_TREE_MODEL}, {rep_rec['test_c'].date()})",
                f"SHAP Dependence Plots Across 6 Feature Pairs ({BEST_TREE_MODEL}, {rep_rec['test_c'].date()})"), y=1.01)
plt.tight_layout()
save_figure(fig, "fig_03b_shap_dependence_6pairs")
plt.show()

print("Tương quan Pearson của Tenure trên tập Test đại diện:")
print(Xrep[["Tenure", "Recency", "Frequency", "RepeatPurchaseRatio"]].corr()["Tenure"].drop("Tenure").round(4))

# 7.4. Local Waterfall (Cao nhất, Thấp nhất, Sát ngưỡng)
cal_rep_fn = CAL_MODELS[rep_rec["fold"]][BEST_CALIBRATOR_NAME]
rep_idx_arr = Xrep.index.values
raw_rep = rep_rec["test_score_s0"][rep_idx_arr]
cal_rep = cal_rep_fn(raw_rep)
thr_raw_rep = optimal_f1_threshold(rep_rec["y_val"], rep_rec["val_score_s0"])
thr_cal_rep = optimal_f1_threshold(rep_rec["y_val"], cal_rep_fn(rep_rec["val_score_s0"]))
ids_rep = rep_rec["ids_test"][rep_idx_arr]
y_rep = rep_rec["y_test"][rep_idx_arr]

cases = [
    ("Highest_Risk", int(np.argmax(raw_rep))),
    ("Lowest_Risk", int(np.argmin(raw_rep))),
    ("Borderline", int(np.argmin(np.abs(raw_rep - thr_raw_rep)))),
]
local_rows = []
for case_lbl, i in cases:
    cid = int(ids_rep[i])
    r_sc, c_pr, act = float(raw_rep[i]), float(cal_rep[i]), int(y_rep[i])
    s_vals = pd.Series(sv_rep.values[i], index=SET_B_COLS)
    top_pos = s_vals[s_vals > 0].sort_values(ascending=False)
    top_neg = s_vals[s_vals < 0].sort_values(ascending=True)
    local_rows.append({
        "Case": case_lbl, "Customer_ID": cid,
        "Raw_Score": round(r_sc, 4), "Calibrated_Prob": round(c_pr, 4), "Risk_Score_100": round(c_pr * 100, 1),
        "Raw_Thr": round(thr_raw_rep, 4), "Cal_Thr": round(thr_cal_rep, 4), "Actual_Churn": act,
        "Frequency": int(Xrep.iloc[i]["Frequency"]), "ActiveMonths": int(Xrep.iloc[i]["ActiveMonths"]),
        "Recency": int(Xrep.iloc[i]["Recency"]), "Monetary_GBP": round(float(Xrep.iloc[i]["Monetary"]), 2),
        "Top_Positive_SHAP": f"{top_pos.index[0]} (+{top_pos.iloc[0]:.4f})" if len(top_pos) else "None (All <= 0)",
        "Top_Negative_SHAP": f"{top_neg.index[0]} ({top_neg.iloc[0]:.4f})" if len(top_neg) else "None",
    })
    plt.figure(figsize=(8.2, 4.8))
    shap.plots.waterfall(sv_rep_l[i], show=False, max_display=10)
    fig_w = plt.gcf()
    plt.title(f"{case_lbl} - Customer {cid} (RiskScore={c_pr*100:.1f}, Raw={r_sc:.3f}, Actual={act})", fontsize=9.5)
    plt.tight_layout()
    save_figure(fig_w, f"fig_04b_waterfall_{case_lbl.lower()}_{cid}")
    plt.show()

local_cases_df = pd.DataFrame(local_rows)
save_table(local_cases_df, "table_09_local_cases.csv")
print("=== BẢNG 9: BA TRƯỜNG HỢP GIẢI THÍCH CỤC BỘ (WATERFALL) ===")
display(local_cases_df)

# %% [markdown]
# ---
# ## Bước 8 - Đường cong Ưu tiên Ngân sách `Top-K% CLV` (đa fold) & Khung Hỗ trợ Quyết định (`DRIVER_MAP`)
#
# 1. **Đường cong `Top-K% CLV` đa fold (trung bình + dải min–max qua mọi fold không chồng lấn):**
#    - Trọng số kinh tế: **`CLV_proxy = Monetary / max(Tenure/30.44, 1) × 12`** (chuẩn hóa chi tiêu theo năm; không phải đặc trưng đầu vào của mô hình).
#    - So sánh đầy đủ **6 chiến lược**: (a) `CLV_Weighted_Risk (CalProb × CLV_proxy)`, (b) **`CLV_Only (CLV_proxy)`** (đối chứng thuần giá trị khách hàng), (c) `Model_Risk_Score (CalProb)`, (d) `Baseline_Recency`, (e) `Random_Baseline`, và (f) **`Oracle_UpperBound`** (trần lý thuyết biết trước ai churn).
# 2. **Bảng hỗ trợ quyết định cấp từng khách hàng (`100%` khách trên fold đại diện):**
#    - Ánh xạ `DRIVER_MAP` 14 luật + bảo vệ ca khách an toàn (`all SHAP ≤ 0`).
#    - *Lưu ý học thuật:* `DRIVER_MAP` là khung gợi ý nghiệp vụ CRM khởi tạo, cần tham vấn chuyên gia ngành/thử nghiệm A/B thực tế trước khi triển khai thương mại.

# %%
# ==============================================================================
# 8.1. ĐƯỜNG CONG ƯU TIÊN NGÂN SÁCH TOP-K% CLV (TRUNG BÌNH + MIN-MAX ĐA FOLD)
# ==============================================================================
KS_GRID = np.arange(1, 101)
K_REPORT = [5, 10, 15, 20, 30, 40, 50, 75, 100]


def eval_topk_arrays(y, order, clv):
    n = len(y)
    idx = np.clip(np.ceil(KS_GRID / 100.0 * n).astype(int) - 1, 0, n - 1)
    cum_clv = np.cumsum((clv * y)[order])
    cum_ch = np.cumsum(y[order])
    tot_clv = max(float((clv * y).sum()), 1e-12)
    tot_ch = max(float(y.sum()), 1.0)
    return cum_clv[idx] / tot_clv * 100.0, cum_ch[idx] / tot_ch * 100.0, cum_ch[idx] / (idx + 1) * 100.0


STRAT_KEYS = [
    "CLV_Weighted_Risk (CalProb x CLV_proxy)",
    "CLV_Only (CLV_proxy)",
    "Model_Risk_Score (Calibrated_Prob)",
    "Baseline_Recency",
    "Oracle_UpperBound",
]
clv_curves = {k: [] for k in STRAT_KEYS}
rec_curves = {k: [] for k in STRAT_KEYS}
prec_curves = {k: [] for k in STRAT_KEYS}
base_prevalences = []

for r in FR_TREE:
    y = r["y_test"]
    clv = r["clv_test"]
    rec = r["recency_test"]
    p_cal = CAL_MODELS[r["fold"]][BEST_CALIBRATOR_NAME](r["test_score_s0"])
    base_prevalences.append(float(np.mean(y)))

    orders = {
        "CLV_Weighted_Risk (CalProb x CLV_proxy)": np.argsort(-(p_cal * clv), kind="mergesort"),
        "CLV_Only (CLV_proxy)": np.argsort(-clv, kind="mergesort"),
        "Model_Risk_Score (Calibrated_Prob)": np.argsort(-p_cal, kind="mergesort"),
        "Baseline_Recency": np.argsort(-rec, kind="mergesort"),
        "Oracle_UpperBound": np.argsort(-(clv * y), kind="mergesort"),
    }
    for k, ord_idx in orders.items():
        c_cap, rc_cap, pr_cap = eval_topk_arrays(y, ord_idx, clv)
        if k == "Oracle_UpperBound":
            _, rc_cap, pr_cap = eval_topk_arrays(y, np.argsort(-y, kind="mergesort"), clv)
        clv_curves[k].append(c_cap)
        rec_curves[k].append(rc_cap)
        prec_curves[k].append(pr_cap)

mean_prev = float(np.mean(base_prevalences)) * 100.0
topk_rows = []
for K in K_REPORT:
    k_i = K - 1
    topk_rows.append({
        "Top_K_%": K, "Strategy": "Random_Baseline",
        "AtRisk_CLV_Capture_%": float(K), "AtRisk_CLV_Min_%": float(K), "AtRisk_CLV_Max_%": float(K),
        "Lift_CLV@K": 1.0, "Churn_Recall@K_%": float(K), "Precision@K_%": round(mean_prev, 2),
    })
    for k in STRAT_KEYS:
        arr_c = np.array([a[k_i] for a in clv_curves[k]])
        arr_r = np.array([a[k_i] for a in rec_curves[k]])
        arr_p = np.array([a[k_i] for a in prec_curves[k]])
        topk_rows.append({
            "Top_K_%": K, "Strategy": k,
            "AtRisk_CLV_Capture_%": round(float(arr_c.mean()), 2),
            "AtRisk_CLV_Min_%": round(float(arr_c.min()), 2),
            "AtRisk_CLV_Max_%": round(float(arr_c.max()), 2),
            "Lift_CLV@K": round(float(arr_c.mean() / K), 3),
            "Churn_Recall@K_%": round(float(arr_r.mean()), 2),
            "Precision@K_%": round(float(arr_p.mean()), 2),
        })

TOPK_DF = pd.DataFrame(topk_rows)
save_table(TOPK_DF, "table_12_topk_clv_curve.csv")
print(f"=== BẢNG 12: ĐƯỜNG CONG ƯU TIÊN NGÂN SÁCH TOP-K% CLV (TB {N_FOLD_PRIMARY} FOLD - TẠI K = 10%, 20%, 30%) ===")
display(TOPK_DF[TOPK_DF["Top_K_%"].isin([10, 20, 30])][["Top_K_%", "Strategy", "AtRisk_CLV_Capture_%", "Lift_CLV@K", "Churn_Recall@K_%", "Precision@K_%"]])
_el10 = TOPK_DF[(TOPK_DF["Top_K_%"] == 10) & (TOPK_DF["Strategy"] == "CLV_Weighted_Risk (CalProb x CLV_proxy)")].iloc[0]
_co10 = TOPK_DF[(TOPK_DF["Top_K_%"] == 10) & (TOPK_DF["Strategy"] == "CLV_Only (CLV_proxy)")].iloc[0]
print(
    f"Đối chứng CLV_Only @ Top-10%: CLV_Only bắt {_co10['AtRisk_CLV_Capture_%']:.2f}% (Precision {_co10['Precision@K_%']:.2f}%) "
    f"vs Expected Loss bắt {_el10['AtRisk_CLV_Capture_%']:.2f}% (Precision {_el10['Precision@K_%']:.2f}%) "
    f"-> Mô hình đóng góp thêm +{_el10['AtRisk_CLV_Capture_%'] - _co10['AtRisk_CLV_Capture_%']:.2f} điểm % CLV "
    f"và +{_el10['Precision@K_%'] - _co10['Precision@K_%']:.2f} điểm % Precision@10%."
)
print("Lưu ý quản trị: Nếu Lift_CLV@K của Model_Risk_Score < 1, xếp chỉ theo xác suất churn sẽ dồn ngân sách vào nhóm khách giá trị thấp; ưu tiên theo Expected Loss (CalProb × CLV_proxy) mới tối ưu doanh thu giữ chân.")

# ==============================================================================
# 8.2. KHUNG HỖ TRỢ QUYẾT ĐỊNH CẤP TỪNG KHÁCH HÀNG (DRIVER_MAP 14 LUẬT - 100% KHÁCH)
# ==============================================================================
DRIVER_MAP = {
    "Frequency":           ("Mua hàng quá ít lần",                     'Gửi ưu đãi "mua lần 2" & gợi ý sản phẩm bổ sung ngay sau đơn đầu tiên'),
    "ActiveMonths":        ("Ít tháng có hoạt động mua",               "Chương trình onboarding 90 ngày đầu: email nhắc + mã giảm giá theo mốc thời gian"),
    "Recency":             ("Lâu không quay lại mua",                  'Email/SMS "win-back" cá nhân hóa kèm ưu đãi giới hạn thời gian'),
    "Monetary":            ("Tổng chi tiêu thấp",                      "Gợi ý bundle / upsell sản phẩm liên quan để tăng giá trị đơn hàng"),
    "RepeatPurchaseRatio": ("Tỷ lệ quay lại thấp",                     "Mời tham gia chương trình khách hàng thân thiết (loyalty / tích điểm)"),
    "AvgOrderValue":       ("Giá trị dòng hàng trung bình thấp",       "Gợi ý combo/sản phẩm giá trị cao hơn phù hợp lịch sử mua"),
    "NumProducts":         ("Ít đa dạng sản phẩm đã mua",              "Gợi ý cross-sell danh mục sản phẩm chưa từng mua"),
    "SpendingTrend":       ("Xu hướng chi tiêu giảm",                  "Khảo sát lý do + ưu đãi cá nhân hóa để khôi phục mức chi tiêu trước đó"),
    "FrequencyTrend":      ("Xu hướng tần suất mua giảm",              "Nhắc nhở định kỳ + gợi ý sản phẩm sắp cần mua lại theo chu kỳ trước"),
    "CancelRate":          ("Tỷ lệ hủy đơn cao",                       "CSKH chủ động liên hệ tìm hiểu nguyên nhân hủy đơn, cải thiện trải nghiệm"),
    "Tenure":              ("Đặc điểm vòng đời khách hàng",            "Khách mới → onboarding; khách lâu năm giảm tương tác → khảo sát hài lòng"),
    "AvgInterval":         ("Nhịp độ mua thưa (khoảng cách đơn dài)",  "Nhắc nhở theo chu kỳ mua hàng cá nhân hóa (dựa trên AvgInterval)"),
    "IntervalStd":         ("Nhịp độ mua không ổn định",               "Ưu đãi linh hoạt, không ràng buộc chu kỳ cố định"),
    "Is_UK":               ("Yếu tố địa lý (UK/ngoài UK)",             "Cân nhắc ưu đãi vận chuyển/địa phương hóa riêng cho nhóm ngoài UK"),
}
assert set(DRIVER_MAP) == set(SET_B_COLS)


def top_positive_drivers(shap_row, feature_names=SET_B_COLS, n: int = 2):
    vals_pos = {k: float(v) for k, v in zip(feature_names, shap_row) if v > 0}
    if not vals_pos:
        return [], False
    return sorted(vals_pos.items(), key=lambda kv: kv[1], reverse=True)[:n], True


clv_rep = rep_rec["clv_test"][rep_idx_arr]
mon_rep = rep_rec["monetary_test"][rep_idx_arr]
rec_rep = rep_rec["recency_test"][rep_idx_arr]

records = []
safe_count = 0
for i in range(len(Xrep)):
    drivers, has_pos = top_positive_drivers(sv_rep.values[i], SET_B_COLS, n=2)
    if has_pos:
        d1_name, d1_val = drivers[0]
        d2_name = drivers[1][0] if len(drivers) > 1 else None
        lbl, act = DRIVER_MAP[d1_name]
    else:
        d1_name, d1_val, d2_name = None, 0.0, None
        lbl = "Khách hàng an toàn (không có yếu tố đẩy churn lên)"
        act = "Không cần can thiệp giữ chân - theo dõi định kỳ"
        safe_count += 1

    r_sc = float(raw_rep[i])
    c_pr = float(cal_rep[i])
    clv_v = float(clv_rep[i])
    records.append({
        "Customer_ID": int(ids_rep[i]),
        "Actual_Churn": int(y_rep[i]),
        "Recency": float(rec_rep[i]),
        "Monetary_GBP": round(float(mon_rep[i]), 2),
        "CLV_Proxy_Annual_GBP": round(clv_v, 2),
        "Raw_Score": round(r_sc, 4),
        "Calibrated_Prob": round(c_pr, 4),
        "Risk_Score_100": round(c_pr * 100.0, 2),
        "Expected_Loss_GBP": round(c_pr * clv_v, 2),
        "Risk_Level": "CAO" if r_sc >= thr_raw_rep else "THAP",
        "Driver_1": d1_name,
        "Driver_1_SHAP": round(d1_val, 4),
        "Driver_2": d2_name,
        "Business_Label": lbl,
        "Recommended_Action": act,
    })

DECISION_DF = pd.DataFrame(records).sort_values("Expected_Loss_GBP", ascending=False).reset_index(drop=True)
DECISION_DF.insert(0, "Priority_Rank", range(1, len(DECISION_DF) + 1))
save_table(DECISION_DF, "table_10_customer_decision_support.csv")

high_risk = DECISION_DF[DECISION_DF["Risk_Level"] == "CAO"]
tot_exp_loss = max(float(high_risk["Expected_Loss_GBP"].sum()), 1e-9)
SEG_DF = high_risk.groupby("Business_Label").agg(
    So_khach_hang=("Customer_ID", "count"),
    Risk_Score_100_TB=("Risk_Score_100", "mean"),
    CLV_Proxy_Tong_GBP=("CLV_Proxy_Annual_GBP", "sum"),
    Expected_Loss_Tong_GBP=("Expected_Loss_GBP", "sum"),
    Actual_Churn_Rate=("Actual_Churn", "mean"),
).sort_values("So_khach_hang", ascending=False).reset_index()
SEG_DF["Ty_le_KH_%"] = (SEG_DF["So_khach_hang"] / max(len(high_risk), 1) * 100).round(1)
SEG_DF["Ty_le_Ton_That_%"] = (SEG_DF["Expected_Loss_Tong_GBP"] / tot_exp_loss * 100).round(1)
SEG_DF["Actual_Churn_%"] = (SEG_DF["Actual_Churn_Rate"] * 100).round(1)
SEG_DF["Risk_Score_100_TB"] = SEG_DF["Risk_Score_100_TB"].round(1)
SEG_DF["CLV_Proxy_Tong_GBP"] = SEG_DF["CLV_Proxy_Tong_GBP"].round(1)
SEG_DF["Expected_Loss_Tong_GBP"] = SEG_DF["Expected_Loss_Tong_GBP"].round(1)
save_table(SEG_DF, "table_11_high_risk_segments.csv")

print(f"\nFold đại diện Test={rep_rec['test_c'].date()} | Tổng KH={len(DECISION_DF):,} (100% tập Test) | Rủi ro CAO={len(high_risk):,} ({len(high_risk)/len(DECISION_DF)*100:.1f}%) | Khách an toàn (all SHAP<=0)={safe_count}")
print("=== BẢNG 11: PHÂN KHÚC KHÁCH HÀNG RỦI RO CAO THEO DRIVER SHAP CHÍNH ===")
display(SEG_DF[["Business_Label", "So_khach_hang", "Ty_le_KH_%", "Risk_Score_100_TB", "Expected_Loss_Tong_GBP", "Ty_le_Ton_That_%", "Actual_Churn_%"]])

# Hình 5: 3 khung - (a) Top-K% CLV Capture đa fold, (b) Top-K% Churn Recall, (c) Phân khúc rủi ro cao
fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.6))
strat_styles = [
    ("CLV_Weighted_Risk (CalProb x CLV_proxy)", tt("Tổn thất kỳ vọng (Prob × CLV)", "Expected Loss (Prob × CLV)"), COLORS[2], "-", 2.1),
    ("CLV_Only (CLV_proxy)",                    tt("Chỉ theo CLV (CLV_proxy)", "CLV Proxy Only"), COLORS[4], (0, (3, 1, 1, 1)), 1.8),
    ("Model_Risk_Score (Calibrated_Prob)",      tt("Theo Risk Score", "Model Risk Score"), COLORS[0], "--", 1.7),
    ("Baseline_Recency",                        "Baseline Recency", COLORS[3] if not BW else "#888888", "-.", 1.5),
    ("Oracle_UpperBound",                       tt("Lý tưởng (Oracle)", "Oracle (Upper Bound)"), COLORS[1], (0, (5, 1)), 1.4),
]

for ax_idx, (store, ylab, ttl) in enumerate([
    (clv_curves, tt("Tỷ lệ CLV khách churn bắt được (%)", "At-Risk CLV Captured (%)"), tt("(a) Đường cong Top-K% CLV", "(a) Top-K% CLV Curve")),
    (rec_curves, tt("Recall khách churn (%)", "Churn Recall (%)"), tt("(b) Đường cong Top-K% Recall", "(b) Top-K% Churn Recall")),
]):
    ax = axes[ax_idx]
    for s_key, s_lbl, col, ls, lw in strat_styles:
        arr = np.array(store[s_key])
        mu = arr.mean(axis=0)
        ax.plot([0] + list(KS_GRID), [0] + list(mu), color=col, linestyle=ls, linewidth=lw, label=s_lbl)
        ax.fill_between(KS_GRID, arr.min(axis=0), arr.max(axis=0), color=col, alpha=0.10)
    ax.plot([0, 100], [0, 100], color="black", linestyle=":", linewidth=1.2, label=tt("Ngẫu nhiên", "Random"))
    ax.set_xlabel(tt("Top-K% khách hàng được chọn", "Top-K% Customers Targeted"))
    ax.set_ylabel(ylab); ax.set_title(ttl); ax.set_xlim(0, 100); ax.set_ylim(0, 103)
    ax.legend(loc="lower right", frameon=True, fontsize=7.5)

seg_plot = SEG_DF.sort_values("So_khach_hang", ascending=True)
axes[2].barh(seg_plot["Business_Label"], seg_plot["So_khach_hang"], color="#777777" if BW else COLORS[0], edgecolor="black", linewidth=0.5)
for i_b, (_, r_b) in enumerate(seg_plot.iterrows()):
    axes[2].text(r_b["So_khach_hang"] + max(seg_plot["So_khach_hang"]) * 0.015, i_b, f"{r_b['Ty_le_KH_%']:.1f}%", va="center", fontsize=8)
axes[2].set_xlabel(tt("Số khách hàng rủi ro cao", "High-Risk Customers"))
axes[2].set_title(tt(f"(c) Phân khúc rủi ro cao (n={len(high_risk):,})", f"(c) High-Risk Segments (n={len(high_risk):,})"))
axes[2].set_xlim(0, max(seg_plot["So_khach_hang"]) * 1.22)
plt.tight_layout()
save_figure(fig, "fig_05_topk_clv_and_segments")
plt.show()

# ==============================================================================
# 8.3. BIỂU ĐỒ TOP-K% CLV TÓM TẮT (BẢN MÀU & BẢN ĐEN TRẮNG - 6 CHIẾN LƯỢC)
# ==============================================================================
def plot_paper_figure6(topk_df: pd.DataFrame, bw_mode: bool = False, stem: str = "fig_06_topk_clv_color"):
    ks_bar = [10, 20, 30]
    strats_bar = [
        ("Random_Baseline", "Random", "#D9D9D9" if bw_mode else "#BFBFBF", ""),
        ("Model_Risk_Score (Calibrated_Prob)", "Risk score", "#EAEAEA" if bw_mode else "#F2B880", "///"),
        ("Baseline_Recency", "Recency baseline", "#BDBDBD" if bw_mode else "#9EC5E5", "\\\\\\"),
        ("CLV_Only (CLV_proxy)", "CLV proxy only", "#8C8C8C" if bw_mode else "#B39DDB", "---"),
        ("CLV_Weighted_Risk (CalProb x CLV_proxy)", "Expected loss (p×CLV)", "#4D4D4D" if bw_mode else "#2E8B57", "xxx"),
        ("Oracle_UpperBound", "Oracle (upper bound)", "#FFFFFF", "..."),
    ]
    with plt.rc_context({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "axes.edgecolor": "#333333",
        "axes.linewidth": 0.8,
        "xtick.color": "#111111",
        "ytick.color": "#111111",
        "text.color": "#111111",
        "axes.labelcolor": "#111111",
        "svg.fonttype": "none",
    }):
        x_pos = np.arange(len(ks_bar))
        bar_w = 0.132
        fig6, ax6 = plt.subplots(figsize=(5.8 if bw_mode else 5.4, 3.2 if bw_mode else 3.05))
        for i_s, (skey, slabel, scol, shatch) in enumerate(strats_bar):
            vals = [topk_df[(topk_df["Top_K_%"] == k) & (topk_df["Strategy"] == skey)]["AtRisk_CLV_Capture_%"].values[0] for k in ks_bar]
            offset = (i_s - 2.5) * bar_w
            bars = ax6.bar(x_pos + offset, vals, width=bar_w, color=scol, edgecolor="#111111", linewidth=0.8, hatch=shatch, label=slabel)
            if skey in ("CLV_Only (CLV_proxy)", "CLV_Weighted_Risk (CalProb x CLV_proxy)", "Oracle_UpperBound"):
                for b, v in zip(bars, vals):
                    v_disp = np.floor(v * 10 + 0.5 + 1e-9) / 10.0
                    y_off = 1.6 if "Weighted" not in skey else 2.0
                    ax6.text(
                        b.get_x() + b.get_width() / 2, v + y_off, f"{v_disp:.1f}%",
                        ha="center", va="bottom",
                        fontsize=7.3 if not bw_mode else 7.6,
                        fontweight="bold" if "Weighted" in skey else "normal",
                        bbox=dict(facecolor="white", alpha=0.85, edgecolor="none", pad=0.4),
                    )
        ax6.set_xticks(x_pos)
        ax6.set_xticklabels([f"Top {k}%" for k in ks_bar], fontsize=9.5, fontweight="bold")
        ax6.set_ylim(0, 102)
        ax6.set_yticks([0, 20, 40, 60, 80, 100])
        ax6.tick_params(axis="y", labelsize=9.0)
        ax6.set_ylabel("Churned CLV proxy captured (%)", fontsize=9.5)
        ax6.legend(loc="upper center", bbox_to_anchor=(0.5, 1.24), ncol=3, frameon=False, fontsize=8.3, columnspacing=0.9, handlelength=1.7)
        ax6.spines["top"].set_visible(False)
        ax6.spines["right"].set_visible(False)
        ax6.grid(axis="y", linestyle=":", alpha=0.45)
        ax6.set_axisbelow(True)
        save_figure(fig6, stem)
        fig6.savefig(FIGURES_DIR / f"{stem}.svg", format="svg", bbox_inches="tight", pad_inches=0.05)
        plt.show()


plot_paper_figure6(TOPK_DF, bw_mode=False, stem="fig_06_topk_clv_color")
plot_paper_figure6(TOPK_DF, bw_mode=True, stem="fig_06_topk_clv_bw")

# %% [markdown]
# ---
# ## Tổng kết & Bản kê tái lập (`manifest.json`)

# %%
all_tables = sorted(TABLES_DIR.glob("*.csv"))
all_figs_pdf = sorted(FIGURES_DIR.glob("*.pdf"))
all_figs_png = sorted(FIGURES_DIR.glob("*.png"))

manifest = {
    "generated_at": pd.Timestamp.now().isoformat(),
    "elapsed_seconds": round(time.time() - T0_GLOBAL, 1),
    "smoke_test": SMOKE_TEST,
    "data_source": DATA_SOURCE_DESC,
    "config": {
        "LANG": LANG, "BW": BW, "FIG_DPI": FIG_DPI,
        "WINDOW_DAYS": WINDOW_DAYS, "STEP_DAYS": STEP_DAYS, "MIN_HISTORY_DAYS": MIN_HISTORY_DAYS,
        "SEEDS": list(SEEDS), "SD_DDOF": SD_DDOF, "N_JOBS": N_JOBS, "N_BOOT": N_BOOT,
        "SHAP_MAX_ROWS": SHAP_MAX_ROWS, "ALPHA": ALPHA,
    },
    "selected": {
        "best_ml_model": BEST_MODEL_NAME,
        "tree_model_for_ablation_shap_step8": BEST_TREE_MODEL,
        "calibrator": BEST_CALIBRATOR_NAME,
        "shap_engine": SHAP_ENGINE_USED,
        "shap_spearman_mean": round(SPEARMAN_MEAN, 4),
    },
    "packages": {
        "python": platform.python_version(),
        "pandas": pd.__version__, "numpy": np.__version__,
        "scikit-learn": sklearn.__version__, "xgboost": xgb.__version__,
        "lightgbm": lgb.__version__, "shap": shap.__version__,
        "scipy": scipy.__version__, "statsmodels": statsmodels.__version__,
        "matplotlib": plt.matplotlib.__version__, "seaborn": sns.__version__,
    },
    "row_counts": {"raw": int(len(df_raw)), "clean": int(len(df_clean)), "customers_clean": int(df_clean["Customer ID"].nunique())},
    "primary_non_overlapping_folds": [[str(x.date()) for x in f] for f in FOLDS_PRIMARY],
    "hyperparameter_grids": {k: v["grid"] for k, v in MODEL_CONFIGS.items()},
    "tables_csv": [p.name for p in all_tables],
    "figures_pdf": [p.name for p in all_figs_pdf],
}
(OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

print("=" * 76)
print("HOÀN TẤT PIPELINE CHUẨN - PHƯƠNG ÁN CHÍNH (BƯỚC 1 -> BƯỚC 8)")
print(f"Chế độ chạy         : {'SMOKE TEST (DỮ LIỆU GIẢ)' if SMOKE_TEST else 'DỮ LIỆU THẬT'} | LANG={LANG} | BW={BW}")
print(f"Tổng thời gian chạy : {time.time() - T0_GLOBAL:.1f} giây")
print(f"Fold chính          : {N_FOLD_PRIMARY} fold KHÔNG chồng lấn (p_min Wilcoxon = {P_MIN_PRIMARY:.4f})")
print(f"Mô hình tốt nhất    : {BEST_MODEL_NAME} | Mô hình cây (Ablation/SHAP/Bước 8): {BEST_TREE_MODEL}")
print(f"Calibrator chốt     : {BEST_CALIBRATOR_NAME} | SHAP engine: {SHAP_ENGINE_USED} | Spearman ρ={SPEARMAN_MEAN:.4f}")
print(f"Số bảng CSV đã xuất : {len(all_tables)} (tại {TABLES_DIR.resolve()})")
for p in all_tables:
    print(f"   - {p.name}")
print(f"Số hình xuất bản    : {len(all_figs_pdf)} cặp PNG ({FIG_DPI} dpi) + PDF vector (tại {FIGURES_DIR.resolve()})")
for p in all_figs_pdf:
    print(f"   - {p.stem}.pdf / .png")
print("=" * 76)
