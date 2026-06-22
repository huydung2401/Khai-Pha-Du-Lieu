import os
import json
import logging
import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

logger = logging.getLogger(__name__)

CONFIG = {
    "dtypes": {
        "user_id":       "Int64",
        "product_id":    "Int32",
        "price":         "float32",
        "event_type":    "object",
        "brand":         "object",
        "category_code": "object",
        "user_session":  "object",   # ← thêm vào để dedup_subset hoạt động
    },
    "required_cols": [
        "user_id", "product_id", "price",
        "event_time", "event_type", "user_session"   # ← thêm user_session
    ],
    # Winsor theo percentile thay vì hardcode cứng
    "winsor_price_pct":  99.5,       # loại bỏ top 0.5% giá bất thường
    "price_min":         0.5,        # tối thiểu 0.5$ để loại hàng free/lỗi
    "dedup_subset":      ["user_session", "product_id", "event_time"],
    "output_clean":      "output/clean_purchase_data.csv",
    "output_features":   "output/customer_features.csv",
    "output_scaled":     "output/scaled_features.csv",
    "output_meta":       "output/cleaning_report.json",
}


# ─────────────────────────────────────────────
# 1. LOAD & CLEAN
# ─────────────────────────────────────────────
def load_and_clean(filepath: str) -> pd.DataFrame:
    """Đọc events.csv, lọc purchase, làm sạch, trả về DataFrame."""
    logger.info("Bắt đầu làm sạch dữ liệu...")

    # --- Kiểm tra file tồn tại ---
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Không tìm thấy file: {filepath}")

    report = {
        "raw_rows": 0,
        "purchase_rows": 0,
        "invalid_time_removed": 0,
        "invalid_price_removed": 0,
        "null_rows_removed": 0,
        "duplicates_removed": 0,
        "final_rows": 0,
    }

    # --- Validate cột tồn tại trước khi đọc toàn bộ ---
    header = pd.read_csv(filepath, nrows=0)
    missing = set(CONFIG["required_cols"]) - set(header.columns)
    if missing:
        raise ValueError(f"File thiếu các cột bắt buộc: {missing}")

    # --- Đọc theo chunk để tránh tràn RAM ---
    chunk_list = []
    for chunk in pd.read_csv(
        filepath, chunksize=500_000, dtype=CONFIG["dtypes"], low_memory=False
    ):
        report["raw_rows"] += len(chunk)

        # Chỉ giữ purchase
        chunk = chunk[chunk["event_type"] == "purchase"].copy()
        if chunk.empty:
            continue

        # Parse thời gian
        before = len(chunk)
        chunk["event_time"] = pd.to_datetime(chunk["event_time"], utc=True, errors="coerce")
        chunk.dropna(subset=["event_time"], inplace=True)
        report["invalid_time_removed"] += before - len(chunk)

        # Điền null brand / category (trước dropna để không mất dòng này)
        chunk["brand"]         = chunk["brand"].fillna("unknown")
        chunk["category_code"] = chunk["category_code"].fillna("unknown")

        # Drop null ở cột quan trọng
        before = len(chunk)
        chunk.dropna(subset=["user_id", "product_id", "price", "user_session"], inplace=True)
        report["null_rows_removed"] += before - len(chunk)

        chunk_list.append(chunk)

    if not chunk_list:
        raise ValueError("Không có dòng purchase nào sau khi lọc.")

    df = pd.concat(chunk_list, ignore_index=True)
    report["purchase_rows"] = len(df)

    # --- Winsorize giá theo percentile (sau khi có toàn bộ data) ---
    price_upper = float(np.percentile(df["price"].dropna(), CONFIG["winsor_price_pct"]))
    before = len(df)
    df = df[(df["price"] >= CONFIG["price_min"]) & (df["price"] <= price_upper)]
    report["invalid_price_removed"] = before - len(df)

    # --- Deduplicate ---
    before = len(df)
    df.drop_duplicates(subset=CONFIG["dedup_subset"], inplace=True)
    report["duplicates_removed"] = before - len(df)

    report["final_rows"] = len(df)

    # --- Lưu báo cáo & clean data ---
    _save_json(report, CONFIG["output_meta"])
    _save_csv(df, CONFIG["output_clean"])

    logger.info(
        f"Làm sạch xong: {report['raw_rows']:,} raw → {report['final_rows']:,} purchase "
        f"(bỏ {report['duplicates_removed']:,} dup, {report['invalid_price_removed']:,} giá lỗi)"
    )
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Tạo customer-level features từ clean purchase data.

    Sửa so với phiên bản cũ:
    - Brand_Diversity / Category_Diversity dùng nunique() thay count()
      → trước đây hầu hết KH = 1, gây cụm lớn 61%
    - Thêm log1p(Frequency), log1p(Monetary) để giảm skewness
    - Thêm Price_Std, Price_Max, Weekend_Ratio, Session_Count
    """
    logger.info("Bắt đầu feature engineering...")

    now = df["event_time"].max()  # mốc thời gian tương đối trong dataset
    grp = df.groupby("user_id")

    features = pd.DataFrame({
        # ── RFM cơ bản ──────────────────────────────────────────────
        "Recency":    grp["event_time"].apply(lambda x: (now - x.max()).days),
        "Frequency":  np.log1p(grp["price"].count()),          # log1p giảm skew
        "Monetary":   np.log1p(grp["price"].sum()),

        # ── Basket value ────────────────────────────────────────────
        "Avg_Basket_Value": grp["price"].mean(),
        "Price_Std":        grp["price"].std().fillna(0),      # độ phân tán giá
        "Price_Max":        grp["price"].max(),

        # ── Diversity — ĐÃ SỬA: nunique() thay count() ─────────────
        "Brand_Diversity":    grp["brand"].nunique(),
        "Category_Diversity": grp["category_code"].nunique(),

        # ── Temporal behaviour ──────────────────────────────────────
        "Weekend_Ratio": grp["event_time"].apply(
            lambda x: (x.dt.dayofweek >= 5).mean()
        ),

        # ── Session behaviour ───────────────────────────────────────
        "Session_Count": grp["user_session"].nunique(),
        "Purchase_Days": grp["event_time"].apply(
            lambda x: x.dt.date.nunique()
        ),
        "Purchase_Months": grp["event_time"].apply(
            lambda x: x.dt.to_period("M").nunique()
        ),
    }).reset_index()

    _save_csv(features, CONFIG["output_features"])
    logger.info(f"Feature engineering xong: {len(features):,} khách hàng, {features.shape[1]-1} features")
    return features


# ─────────────────────────────────────────────
# 3. SCALING
# ─────────────────────────────────────────────
def scale_features(
    df: pd.DataFrame,
    exclude_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, RobustScaler]:
    """
    Scale features bằng RobustScaler (chịu outlier tốt hơn StandardScaler).
    Trả về (df_scaled, scaler) để tái sử dụng scaler khi predict.
    """
    if exclude_cols is None:
        exclude_cols = ["user_id"]

    feature_cols = [c for c in df.columns if c not in exclude_cols]

    # =====================================
    # Giảm ảnh hưởng outlier
    # =====================================
    for col in feature_cols:

        q1 = df[col].quantile(0.01)
        q99 = df[col].quantile(0.99)

        df[col] = df[col].clip(q1, q99)

    scaler = RobustScaler()

    scaled_arr = scaler.fit_transform(df[feature_cols])

    df_scaled = pd.DataFrame(scaled_arr, columns=feature_cols)
    df_scaled.insert(0, "user_id", df["user_id"].values)

    _save_csv(df_scaled, CONFIG["output_scaled"])
    logger.info(f"Scaling xong: {len(feature_cols)} features đã chuẩn hóa")
    return df_scaled, scaler


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def _save_csv(df: pd.DataFrame, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    logger.info(f"Đã lưu: {path}")


def _save_json(data: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)
    logger.info(f"Đã lưu: {path}")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s"
    )
    try:
        df_clean    = load_and_clean("data/events.csv")
        df_features = build_features(df_clean)
        df_scaled, scaler = scale_features(df_features)
        logger.info("Pipeline hoàn thành.")
    except Exception as e:
        logger.error(f"Pipeline crashed: {e}", exc_info=True)
        raise