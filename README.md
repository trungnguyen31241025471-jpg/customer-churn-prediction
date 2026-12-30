# Dự đoán rời bỏ khách hàng thương mại điện tử bằng học máy có thể giải thích

Đề tài nghiên cứu khoa học sinh viên (Nhóm 3): xây dựng quy trình dự đoán rời bỏ khách hàng (customer churn) có thể giải thích cho thương mại điện tử phi hợp đồng trên bộ dữ liệu **UCI Online Retail II**, đi từ dữ liệu giao dịch thô đến bảng gợi ý hành động giữ chân ở cấp từng khách hàng.

## Nội dung chính của bài làm

- **Tự tạo nhãn churn từ giao dịch thô:** dùng cửa sổ dự báo 90 ngày sau mốc cắt và kiểm tra right-censoring (không dùng cột nhãn gán sẵn).
- **Đánh giá theo thời gian (Walk-Forward Validation):** trục chính gồm **5 fold không chồng lấn** (mốc Test cách nhau đúng 90 ngày, từ `15/09/2010` đến `10/09/2011`); giữ riêng thiết kế 8 fold hàng tháng chồng lấn ở phần kiểm tra độ nhạy để đối chiếu.
- **Đặc trưng và kiểm chứng:** 14 đặc trưng hành vi chia thành 6 nhóm (RFM cơ bản, vòng đời, nhịp độ mua, xu hướng, mức độ gắn kết, địa lý), kèm phân tích loại bỏ từng nhóm đặc trưng (ablation) và kiểm tra hiệu chỉnh điểm rủi ro (calibration).
- **Giải thích SHAP và ưu tiên ngân sách:** dùng TreeSHAP cho toàn bộ tập Test qua các fold, kết hợp bảng quy tắc gợi ý hành động (`DRIVER_MAP`, 14 luật) và xếp hạng ưu tiên theo tổn thất kỳ vọng (`risk score × CLV proxy`).

## Dữ liệu

| Mục | Giá trị |
|---|---|
| Nguồn | UCI Online Retail II (01/12/2009 - 09/12/2011) |
| Dữ liệu thô | 1.067.371 dòng × 8 cột |
| Sau làm sạch | 776.854 dòng, 5.853 khách hàng, 41 quốc gia (UK chiếm 90,07%) |

Dữ liệu thô **không** đưa lên GitHub (đã cấu hình trong `.gitignore`). Xem hướng dẫn tải tại [`data/README.md`](data/README.md).

## Kết quả chính

Đánh giá trên **5 fold walk-forward không chồng lấn** (trung bình ± độ lệch chuẩn, 3 seed cho các mô hình cây):

| Mô hình | ROC-AUC | PR-AUC | F1 | Brier |
|---|---|---|---|---|
| **Random Forest** | **0,782 ± 0,031** | 0,807 ± 0,108 | **0,788 ± 0,076** | **0,193 ± 0,020** |
| Logistic Regression | 0,780 ± 0,030 | **0,809 ± 0,106** | 0,778 ± 0,070 | 0,204 ± 0,023 |
| XGBoost | 0,776 ± 0,033 | 0,802 ± 0,111 | 0,786 ± 0,076 | 0,198 ± 0,023 |
| LightGBM | 0,776 ± 0,034 | 0,800 ± 0,113 | 0,786 ± 0,074 | 0,199 ± 0,024 |
| Baseline (chỉ Recency) | 0,726 ± 0,052 | 0,771 ± 0,133 | 0,759 ± 0,091 | 0,279 ± 0,044 |

Một số kết quả rút ra:

- Bốn mô hình học máy có hiệu năng gần tương đương nhau (chênh ROC-AUC dưới `0,007`) và đều vượt Baseline Recency ở cả `5/5` fold. Vì chỉ có `5` fold không chồng lấn nên p-value nhỏ nhất của kiểm định Wilcoxon hai phía là `0,0625`; nhóm báo cáo số fold thắng và khoảng tin cậy bootstrap thay vì kết luận ý nghĩa thống kê ở mức `p < 0,05`.
- Nhóm đặc trưng mở rộng giúp tăng khoảng `+0,009` ROC-AUC so với bộ RFM cơ bản, phần lớn đến từ nhóm gắn kết (`Engagement`) và nhịp độ mua (`Cadence`).
- Theo SHAP, ba biến quan trọng và ổn định nhất qua cả `5/5` fold là `ActiveMonths`, `Monetary` và `Frequency` (tương quan thứ hạng giữa các fold: Spearman ρ = `0,874`; `Is_UK` thấp nhất `0,0007`).
- Platt scaling và Isotonic không làm giảm Brier score trên tập Test (raw `0,1934` so với Platt `0,1991` và Isotonic `0,1995`) do tỷ lệ churn thay đổi mạnh giữa các giai đoạn (`42,5%` đến `69,8%`). Vì vậy đầu ra được dùng làm điểm xếp hạng rủi ro (`risk score`) thay vì xác suất tuyệt đối.
- Về ưu tiên ngân sách giữ chân ở **Top 10%** khách hàng (trung bình 5 fold): xếp theo tổn thất kỳ vọng (`Platt-scaled risk score × CLV proxy`) giữ lại được **40,3%** giá trị khách rời bỏ (Precision `49,6%`), cao hơn xếp chỉ theo `CLV proxy` (**33,2%**, Precision `26,1%`) và xếp chỉ theo điểm rủi ro (**3,0%**).
- Tại fold đại diện (`12/06/2011`, `4.952` khách hàng), bảng hỗ trợ quyết định ánh xạ yếu tố SHAP đẩy rủi ro lớn nhất của từng khách hàng sang hành động gợi ý trong `DRIVER_MAP`.

## Cấu trúc thư mục

```text
customer-churn-prediction/
├── data/                    # dữ liệu thô (bị .gitignore) + hướng dẫn tải
├── notebooks/
│   ├── 00_canonical_pipeline_step1_to_step8.ipynb   # notebook chính chạy trọn Bước 1-8
│   ├── 00_canonical_pipeline_step1_to_step8.py      # bản script .py tương ứng
│   ├── 01_eda_tien_xu_ly.ipynb ... 04_shap_*.ipynb  # các bản tách bước giai đoạn đầu
│   └── archive/                                     # bản cũ, thử nghiệm
├── src/                     # script Python hỗ trợ
├── docs/
│   ├── figures/eda/         # biểu đồ EDA
│   ├── 01-tong-quan/        # tổng quan đề tài, research gap, lộ trình
│   ├── 02-ly-thuyet/        # tài liệu nền tảng kiến thức
│   ├── 04-cong-cu/          # hướng dẫn công cụ và GitHub
│   ├── 06-tai-lieu-tham-khao/   # tổng hợp tài liệu tham khảo
│   └── 07-bao-cao-gui-thay/     # báo cáo tiến độ
├── requirements.txt
└── README.md
```

## Cách chạy thử

1. Clone repo và cài các thư viện cần thiết (khuyến nghị Python 3.10):
   ```bash
   git clone https://github.com/trungnguyen31241025471-jpg/customer-churn-prediction.git
   cd customer-churn-prediction
   pip install -r requirements.txt
   ```
2. Tải bộ dữ liệu **UCI Online Retail II** và đặt vào `data/online_retail_II.csv` theo hướng dẫn tại [`data/README.md`](data/README.md).
3. Chạy file thực nghiệm chính (gộp trọn từ Bước 1 đến Bước 8):
   - **Cách 1 (Jupyter Notebook):** mở `notebooks/00_canonical_pipeline_step1_to_step8.ipynb` rồi chọn **Kernel → Restart & Run All** (thời gian chạy trên dữ liệu thật khoảng 12-15 phút; bảng CSV và hình sẽ xuất vào `results/canonical/`).
   - **Cách 2 (chạy trực tiếp bằng Python):**
     ```bash
     cd notebooks
     python 00_canonical_pipeline_step1_to_step8.py
     ```
   - **Chạy kiểm tra nhanh code không cần tải dữ liệu (dữ liệu giả, ~1 phút):** đặt biến môi trường `CHURN_SMOKE=1` trước khi chạy (kết quả xuất riêng vào `results/canonical_SMOKE/`, chỉ dùng kiểm tra mã nguồn).

> *Ghi chú:* Các notebook `01_eda_tien_xu_ly.ipynb` đến `04_shap_ho_tro_quyet_dinh.ipynb` là phiên bản tách bước ở giai đoạn đầu (trước khi nhóm gộp lại thành quy trình 5 fold không chồng lấn). Toàn bộ số liệu trong bản báo cáo hiện tại được lấy từ `notebooks/00_canonical_pipeline_step1_to_step8.ipynb`.

## Thư viện sử dụng

Python 3.10; `pandas`, `numpy`, `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `scipy`, `statsmodels`, `matplotlib`, `seaborn`, `jupyter`, `openpyxl`.

## Hạn chế và hướng phát triển

- Số lượng fold không chồng lấn bị giới hạn ở `n = 5` trong khung dữ liệu 2 năm nên chưa đủ lực cho kiểm định có ý nghĩa thống kê cổ điển.
- `CLV proxy` hiện tính theo doanh thu gộp quy năm, chưa tính biên lợi nhuận; `DRIVER_MAP` mới là khung quy tắc gợi ý ban đầu, chưa qua thử nghiệm A/B thực tế.
- Hướng phát triển tiếp theo: hiệu chỉnh xác suất trong điều kiện dịch chuyển phân phối nhãn, giải thích phản thực (counterfactual), mô hình uplift khi có dữ liệu can thiệp, và kiểm chứng trên thêm bộ dữ liệu thương mại điện tử khác.
