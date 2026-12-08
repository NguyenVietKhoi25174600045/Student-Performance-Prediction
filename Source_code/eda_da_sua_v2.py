# EDA chỉ trên Train; sử dụng CSV đã xử lý ở mục 3.2.1.
import argparse
import json
import os
from pathlib import Path
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

MODULE, PRESENTATION = "BBB", "2014J"
TARGET_ASSESSMENT_NO = 5          # TMA 5
CUTOFF_DAY = 152  # Mốc quan sát, không phải ngày đến hạn TMA 5 (201).

sns.set_style("whitegrid")
plt.rcParams.update({
    "font.family": "DejaVu Sans",   # tương đương Times New Roman, hỗ trợ tiếng Việt
    "font.size": 12,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "figure.dpi": 120,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})



# ----------------------------------------------------------------------------
# 1. Nạp dữ liệu
# ----------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "EDA_ket_qua_moi"

def find_csv(explicit=None):
    name = "students_clean_da_sua.csv"
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if path.is_file():
            return path
        raise SystemExit(f"Không tìm thấy CSV: {path}")
    candidates = [BASE_DIR.parent / "Dataset" / name, BASE_DIR / name, BASE_DIR.parent / "Mục 3.1 và 3.2.1" / name, BASE_DIR.parent / name, Path.cwd() / name]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    matches = sorted(BASE_DIR.parent.rglob(name))
    if len(matches) == 1:
        return matches[0].resolve()
    if len(matches) > 1:
        raise SystemExit("Có nhiều bản CSV đã sửa. Hãy chỉ định --clean-csv với đường dẫn chính xác:\n" + "\n".join(map(str, matches)))
    raise SystemExit(f"Không tìm thấy {name}. Hãy đặt file CSV đã sửa cạnh file Python hoặc trong thư mục Mục 3.1 và 3.2.1, hoặc truyền --clean-csv đường_dẫn.")

def savefig(name):
    plt.savefig(OUTPUT_DIR / "figures" / f"{name}.png")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-csv", default=None, help="Đường dẫn CSV đã sửa")
    args = ap.parse_args()
    (OUTPUT_DIR / "figures").mkdir(parents=True, exist_ok=True)
    csv_path = find_csv(args.clean_csv)
    print(f"Đang đọc: {csv_path}")
    full = pd.read_csv(csv_path).sort_values("id_student").reset_index(drop=True)
    assert full.id_student.is_unique and full.TMA5_score.notna().all()
    train, rest = train_test_split(full, test_size=0.30, random_state=42)
    val, test = train_test_split(rest, test_size=0.50, random_state=42)
    pd.concat([x[["id_student"]].assign(split=k) for k,x in [("train",train),("validation",val),("test",test)]]).to_csv(OUTPUT_DIR / "split_ids.csv", index=False)
    df = train.copy()
    df.to_csv(OUTPUT_DIR / "students_eda_input.csv", index=False)
    y = "TMA5_score"
    out = {"n_rows": int(len(df)), "n_cols": int(df.shape[1])}

    # ---- 2.1 Thống kê mô tả ----
    num_cols = df.select_dtypes("number").columns.drop("id_student").tolist()
    cat_cols = df.select_dtypes(exclude="number").columns.tolist()
    desc = df[num_cols].describe().T
    desc["skew"] = df[num_cols].skew()
    desc["missing"] = df[num_cols].isna().sum()
    desc.round(2).to_csv(OUTPUT_DIR / "describe_numeric.csv")
    out["describe"] = desc.round(2).to_dict(orient="index")
    out["missing_total"] = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    out["categorical"] = {c: df[c].value_counts(dropna=False).to_dict() for c in cat_cols}

    # ---- 2.2 Phân bố điểm TMA 5 ----
    s = df[y]
    out["target"] = {
        "mean": s.mean(), "median": s.median(), "std": s.std(), "min": s.min(), "max": s.max(),
        "q1": s.quantile(.25), "q3": s.quantile(.75), "skew": s.skew(), "kurtosis": s.kurt(),
        "n_zero": int((s == 0).sum()), "n_100": int((s == 100).sum()),
        "n_below_40": int((s < 40).sum()), "n_ge_80": int((s >= 80).sum()),
        "shapiro_p": float(stats.shapiro(s)[1]),
    }
    iqr = out["target"]["q3"] - out["target"]["q1"]
    lo, hi = out["target"]["q1"] - 1.5 * iqr, out["target"]["q3"] + 1.5 * iqr
    out["target"]["iqr_lower"], out["target"]["iqr_upper"] = lo, hi
    out["target"]["n_outliers"] = int(((s < lo) | (s > hi)).sum())

    # Hình 3.1 Histogram
    fig, ax = plt.subplots(figsize=(7, 4.2))
    sns.histplot(s, bins=20, kde=True, color="#4C72B0", edgecolor="white", ax=ax)
    ax.axvline(s.mean(), color="#C44E52", ls="--", lw=1.6, label=f"Trung bình = {s.mean():.1f}")
    ax.axvline(s.median(), color="#55A868", ls="-.", lw=1.6, label=f"Trung vị = {s.median():.1f}")
    ax.set_xlabel("Điểm TMA 5 (thang 100)")
    ax.set_ylabel("Số sinh viên")
    ax.legend()
    savefig("hinh_3_1_histogram_tma5")

    # Hình 3.2 Boxplot điểm TMA 5 theo trình độ học vấn
    edu_order = ["No Formal quals", "Lower Than A Level", "A Level or Equivalent", "HE Qualification", "Post Graduate Qualification"]
    edu_order = [e for e in edu_order if e in df.highest_education.unique()]
    edu_vi = {"No Formal quals": "Không có\nbằng cấp", "Lower Than A Level": "Dưới\nA Level",
              "A Level or Equivalent": "A Level\ntương đương", "HE Qualification": "Đại học",
              "Post Graduate Qualification": "Sau đại học"}
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    sns.boxplot(data=df, x="highest_education", y=y, order=edu_order, color="#8FB4D9", fliersize=3, ax=ax)
    ax.set_xticks(range(len(edu_order)))
    ax.set_xticklabels([edu_vi[e] for e in edu_order])
    ax.set_xlabel("Trình độ học vấn cao nhất")
    ax.set_ylabel("Điểm TMA 5")
    savefig("hinh_3_2_boxplot_hocvan")
    grp = [df.loc[df.highest_education == e, y] for e in edu_order]
    out["edu"] = {e: {"n": int(len(g)), "median": float(g.median()), "mean": float(g.mean())} for e, g in zip(edu_order, grp)}
    out["edu_kruskal_p"] = float(stats.kruskal(*grp)[1])

    # Hình 3.3 Boxplot theo nhóm tuổi và giới tính
    age_order = ["0-35", "35-55", "55<="]
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.8), gridspec_kw={"width_ratios": [1.5, 1]})
    sns.boxplot(data=df, x="age_band", y=y, order=age_order, color="#E8B88A", fliersize=3, ax=axes[0])
    axes[0].set_xlabel("Nhóm tuổi")
    axes[0].set_ylabel("Điểm TMA 5")
    sns.boxplot(data=df.assign(gt=df.gender.map({"F": "Nữ", "M": "Nam"})), x="gt", y=y, order=["Nữ", "Nam"],
                color="#9ACBB5", fliersize=3, ax=axes[1])
    axes[1].set_xlabel("Giới tính")
    axes[1].set_ylabel("")
    plt.tight_layout()
    savefig("hinh_3_3_boxplot_tuoi_gioi_tinh")
    grp = [df.loc[df.age_band == a, y] for a in age_order]
    out["age"] = {a: {"n": int(len(g)), "median": float(g.median()), "mean": float(g.mean())} for a, g in zip(age_order, grp)}
    out["age_kruskal_p"] = float(stats.kruskal(*grp)[1])

    # ---- 2.3 Quan hệ giữa điểm và các đặc trưng ----
    tma_prev = [c for c in df.columns if c.startswith("TMA") and c.endswith("_score") and c != "TMA5_score"]
    # TMA 1 có trọng số 0 (bài luyện tập) và điểm gần như nhị phân (0 hoặc 100) nên KHÔNG đưa vào điểm trung bình;
    # điểm trung bình chỉ tính trên TMA 2-4 (các bài có trọng số).
    t1 = df["TMA1_score"].dropna()
    out["tma1"] = {"share_100": float((t1 == 100).mean()), "share_0_to_5": float((t1 <= 5).mean()),
                   "share_binary_like": float(((t1 <= 5) | (t1 >= 95)).mean()), "std": float(t1.std())}
    avg_cols = [c for c in tma_prev if c != "TMA1_score"]
    df["avg_tma_prev"] = df[avg_cols].mean(axis=1)   # trung bình TMA 2-4 (bỏ NaN)
    r_avg = df[["avg_tma_prev", y]].dropna()
    out["avg_vs_target"] = {
        "n": int(len(r_avg)),
        "pearson": float(r_avg.corr().iloc[0, 1]),
        "spearman": float(r_avg.corr(method="spearman").iloc[0, 1]),
    }
    # Hình 3.5 Scatter: điểm TB các TMA trước vs TMA 5
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    sns.regplot(ci=None, data=r_avg, x="avg_tma_prev", y=y, scatter_kws={"alpha": .35, "s": 14, "color": "#4C72B0"},
                line_kws={"color": "#C44E52", "lw": 2}, ax=ax)
    ax.set_xlabel("Điểm TB các TMA trước (TMA 2–4)")
    ax.set_ylabel("Điểm TMA 5")
    ax.text(0.04, 0.95, f"r = {out['avg_vs_target']['pearson']:.2f}", transform=ax.transAxes, va="top", fontsize=12,
            bbox=dict(boxstyle="round", fc="white", ec="gray"))
    savefig("hinh_3_5_scatter_diem_trung_binh")

    # Hình 3.6 Scatter: tổng lượt click (log) vs TMA 5
    df["log_clicks"] = np.log1p(df["total_clicks_pre_TMA5"])
    out["clicks_vs_target"] = {
        "pearson_raw": float(df[["total_clicks_pre_TMA5", y]].corr().iloc[0, 1]),
        "spearman": float(df[["total_clicks_pre_TMA5", y]].corr(method="spearman").iloc[0, 1]),
        "pearson_log": float(df[["log_clicks", y]].corr().iloc[0, 1]),
        "clicks_median": float(df.total_clicks_pre_TMA5.median()), "clicks_mean": float(df.total_clicks_pre_TMA5.mean()),
        "clicks_max": float(df.total_clicks_pre_TMA5.max()), "clicks_skew": float(df.total_clicks_pre_TMA5.skew()),
        "n_zero_clicks": int((df.total_clicks_pre_TMA5 == 0).sum()),
    }
    fig, ax = plt.subplots(figsize=(4.8, 3.9))
    sns.regplot(ci=None, data=df, x="log_clicks", y=y, scatter_kws={"alpha": .35, "s": 14, "color": "#55A868"},
                line_kws={"color": "#C44E52", "lw": 2}, ax=ax)
    ax.set_xlabel("ln(1 + tổng lượt truy cập VLE)")
    ax.set_ylabel("Điểm TMA 5")
    ax.text(0.04, 0.95, f"r (Pearson) = {out['clicks_vs_target']['pearson_log']:.2f}", transform=ax.transAxes, va="top",
            fontsize=12, bbox=dict(boxstyle="round", fc="white", ec="gray"))
    savefig("hinh_3_6_scatter_luot_truy_cap")

    # Hình 3.7 Heatmap tương quan
    heat_cols = [y, "avg_tma_prev"] + [c for c in tma_prev] + ["total_clicks_pre_TMA5", "active_days_pre_TMA5"] + \
                [c for c in df.columns if c.startswith("clicks_") and c != "clicks_vs_target"] + \
                ["studied_credits", "num_of_prev_attempts", "active_sites_pre_TMA5", "vle_records_pre_TMA5"]
    heat_cols = list(dict.fromkeys([c for c in heat_cols if c in df.columns]))
    corr = df[heat_cols].corr()
    corr.round(3).to_csv(OUTPUT_DIR / "correlation_matrix.csv")
    out["corr_with_target"] = corr[y].drop(y).sort_values(ascending=False).round(3).to_dict()
    label_map = {y: "TMA 5 (mục tiêu)", "avg_tma_prev": "TB TMA 2–4", "TMA1_score": "TMA 1", "TMA2_score": "TMA 2",
                 "TMA3_score": "TMA 3", "TMA4_score": "TMA 4", "total_clicks_pre_TMA5": "Tổng click", "active_days_pre_TMA5": "Số ngày hoạt động",
                 "clicks_forumng": "Click forum", "clicks_homepage": "Click homepage", "clicks_oucontent": "Click nội dung",
                 "clicks_resource": "Click tài nguyên", "clicks_subpage": "Click subpage", "clicks_quiz": "Click quiz",
                 "studied_credits": "Số tín chỉ", "num_of_prev_attempts": "Số lần học lại", "active_sites_pre_TMA5": "Số tài nguyên", "vle_records_pre_TMA5": "Số bản ghi"}
    cm = corr.rename(index=label_map, columns=label_map)
    fig, ax = plt.subplots(figsize=(10.5, 8.4))
    mask = np.triu(np.ones_like(cm, dtype=bool), k=1)
    sns.heatmap(cm, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1, linewidths=.4,
                annot_kws={"size": 8}, cbar_kws={"shrink": .8}, ax=ax)
    plt.xticks(rotation=45, ha="right")
    savefig("hinh_3_7_heatmap_tuong_quan")

    # Hình 3.4 Boxplot theo imd_band + số lần học lại
    # Lưu ý: trong dữ liệu gốc nhãn "10-20" không có dấu % (lỗi định dạng của OULAD)
    imd_order = ["0-10%", "10-20", "20-30%", "30-40%", "40-50%", "50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]
    imd_order = [o for o in imd_order if o in df.imd_band.dropna().unique()]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [2.4, 1]})
    sns.boxplot(data=df, x="imd_band", y=y, order=imd_order, color="#B6A1D1", fliersize=2.5, ax=axes[0])
    axes[0].set_xlabel("Nhóm chỉ số thiếu thốn khu vực (IMD; 0–10% = thiếu thốn nhất)")
    axes[0].set_ylabel("Điểm TMA 5")
    axes[0].tick_params(axis="x", rotation=35)
    dfa = df.assign(prev=df.num_of_prev_attempts.clip(upper=2).map({0: "0", 1: "1", 2: "≥ 2"}))
    sns.boxplot(data=dfa, x="prev", y=y, order=["0", "1", "≥ 2"], color="#E3A6A1", fliersize=2.5, ax=axes[1])
    axes[1].set_xlabel("Số lần học lại học phần")
    axes[1].set_ylabel("")
    plt.tight_layout()
    savefig("hinh_3_4_boxplot_imd_hoc_lai")
    grp = [df.loc[df.imd_band == i, y] for i in imd_order]
    out["imd"] = {i: {"n": int(len(g)), "median": float(g.median())} for i, g in zip(imd_order, grp)}
    out["imd_kruskal_p"] = float(stats.kruskal(*grp)[1])
    out["imd_missing"] = int((df.imd_band.isna() | df.imd_band.eq("Unknown")).sum())
    out["prev_attempts"] = {k: {"n": int(len(g)), "mean": float(g[y].mean()), "median": float(g[y].median())}
                            for k, g in dfa.groupby("prev")}

    # Các biến nhị phân/ít nhóm khác (chỉ tính số liệu, không vẽ thêm)
    for c in ["gender", "disability"]:
        out[c] = {k: {"n": int(len(g)), "mean": float(g[y].mean()), "median": float(g[y].median())} for k, g in df.groupby(c)}
        a, b = [g[y].values for _, g in df.groupby(c)]
        out[c + "_mannwhitney_p"] = float(stats.mannwhitneyu(a, b)[1])
    out["region_range"] = {"min_median": float(df.groupby("region")[y].median().min()),
                           "max_median": float(df.groupby("region")[y].median().max())}
    out["n_outliers_lt_lower"] = int((df[y] < out["target"]["iqr_lower"]).sum())
    out["n_with_all_prev_tma"] = int(df[tma_prev].notna().all(axis=1).sum())
    out["n_missing_tma_prev"] = {c: int(df[c].isna().sum()) for c in tma_prev}

    with open(OUTPUT_DIR / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2, default=lambda x: x.item() if hasattr(x, "item") else str(x))
    print(f"Hoàn tất. Kết quả: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
