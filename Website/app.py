
from pathlib import Path
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

education_labels = {
    "No Formal quals": "Không có bằng cấp chính thức",
    "Lower Than A Level": "Trình độ dưới A-Level",
    "A Level or Equivalent": "A-Level hoặc tương đương",
    "HE Qualification": "Có bằng cấp đại học",
    "Post Graduate Qualification": "Có bằng cấp sau đại học"
}
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "Dataset"
SOURCE = ROOT / "Source_code"
EDA = SOURCE / "EDA_ket_qua_moi"
TRAIN = SOURCE / "Training_ket_qua_moi"
EVALUATION = SOURCE / "Evaluation_ket_qua_moi"

MODELS = {
    "Baseline": "Baseline.joblib",
    "Linear Regression": "LinearRegression.joblib",
    "Decision Tree": "DecisionTree.joblib",
    "Random Forest": "RandomForest.joblib"
}

@st.cache_data
def load_data():
    return pd.read_csv(DATA / "students_clean_da_sua.csv")

@st.cache_data
def load_results():
    return pd.read_csv(EVALUATION / "results.csv")

@st.cache_resource
def load_model(name):
    return joblib.load(TRAIN / MODELS[name])

def show_image(path):
    if path.exists():
        st.image(str(path))
    else:
        st.warning(f"Không tìm thấy hình: {path.name}")

def show_table(path):
    if path.exists():
        st.dataframe(pd.read_csv(path), hide_index=True)
    else:
        st.warning(f"Không tìm thấy file: {path.name}")

st.sidebar.title("🎓 SPP SYSTEM")
st.sidebar.caption("UNETI - Nhóm 6")

page = st.sidebar.radio(
    "DANH MỤC CHỨC NĂNG",
    [
        "Tổng quan",
        "Phân tích dữ liệu",
        "Dự đoán kết quả",
        "Đánh giá mô hình",
        "Giới thiệu"
    ]
)

st.sidebar.divider()
st.sidebar.info(
    "Học phần: Nhập môn Trí tuệ nhân tạo\n\n"
    "Đề tài: Dự đoán kết quả học tập của sinh viên"
)

try:
    df = load_data()
    results = load_results()
except Exception as e:
    st.error(f"Lỗi đọc dữ liệu: {e}")
    st.stop()

if page == "Tổng quan":
    st.title("🎓 STUDENT PERFORMANCE PREDICTION")
    st.subheader("Hệ thống hỗ trợ dự đoán kết quả học tập")

    st.write(
        "Ứng dụng học máy trong phân tích và dự đoán "
        "điểm TMA 5 của sinh viên trên bộ dữ liệu OULAD."
    )

    a, b, c, d = st.columns(4)
    a.metric("Số sinh viên", f"{len(df):,}")
    b.metric("Đặc trưng đầu vào", 23)
    c.metric("Mô hình đánh giá", 4)
    d.metric("Mẫu kiểm tra", 188)

    st.divider()
    st.subheader("So sánh RMSE trên tập Test")

    fig = px.bar(
        results,
        x="model",
        y="RMSE",
        color="model",
        text_auto=".3f",
        labels={
            "model": "Mô hình",
            "RMSE": "Sai số RMSE"
        }
    )

    st.plotly_chart(fig, use_container_width=True)

    st.success(
        "Linear Regression được lựa chọn "
        "dựa trên RMSE của tập Validation."
    )

    st.subheader("Kết quả thực nghiệm")
    st.dataframe(results, hide_index=True)

    st.info(
        "Phạm vi nghiên cứu: BBB - 2014J, "
        "mốc quan sát ngày 152, dự đoán điểm TMA 5."
    )

elif page == "Phân tích dữ liệu":
    st.title("📊 Phân tích dữ liệu khám phá")

    st.subheader("Thông tin bộ dữ liệu")
    a, b = st.columns(2)
    a.metric("Số dòng", df.shape[0])
    b.metric("Số cột", df.shape[1])

    st.subheader("Thống kê mô tả trên tập Train")
    show_table(EDA / "describe_numeric.csv")

    st.subheader("Biểu đồ phân tích dữ liệu")

    figures = EDA / "figures"
    images = sorted(figures.glob("*.png"))

    if images:
        for i in range(0, len(images), 2):
            cols = st.columns(2)
            for col, img in zip(cols, images[i:i + 2]):
                with col:
                    show_image(img)
    else:
        st.warning("Chưa tìm thấy biểu đồ EDA.")

elif page == "Dự đoán kết quả":
    st.title("🔮 Dự đoán điểm TMA 5")

    st.info(
        "Chọn một mẫu từ dữ liệu nghiên cứu "
        "để minh họa khả năng dự đoán của mô hình."
    )

    try:
        model = load_model("Linear Regression")
        features = list(model.feature_names_in_)

        if not set(features).issubset(df.columns):
            st.error("Đặc trưng không khớp với mô hình.")
            st.stop()

        X = df[features].copy()
    except Exception as e:
        st.error(f"Không thể nạp mô hình: {e}")
        st.stop()

    sample = st.number_input(
        "Chọn mẫu sinh viên",
        min_value=1,
        max_value=len(X),
        value=1,
        step=1
    )

    row = X.iloc[int(sample) - 1]
    student = row.to_dict()

    labels = {
        "gender": "Giới tính",
        "region": "Khu vực cư trú",
        "highest_education": "Trình độ học vấn",
        "imd_band": "Nhóm IMD",
        "age_band": "Nhóm tuổi",
        "disability": "Tình trạng khuyết tật",
        "num_of_prev_attempts": "Số lần học lại",
        "studied_credits": "Số tín chỉ",
        "TMA1_score": "Điểm TMA 1",
        "TMA2_score": "Điểm TMA 2",
        "TMA3_score": "Điểm TMA 3",
        "TMA4_score": "Điểm TMA 4",
        "total_clicks_pre_TMA5": "Tổng lượt nhấp VLE",
        "active_days_pre_TMA5": "Số ngày hoạt động",
        "active_sites_pre_TMA5": "Số tài nguyên truy cập",
        "vle_records_pre_TMA5": "Số bản ghi tương tác"
    }

    derived = {
        "prior_TMA_mean",
        "prior_TMA_count",
        "prior_TMA_std",
        "TMA1_score_missing",
        "TMA2_score_missing",
        "TMA3_score_missing",
        "TMA4_score_missing"
    }

    with st.form(f"prediction_form_{sample}"):
        cols = st.columns(2)
        editable_features = [
            f for f in features if f not in derived
        ]

        for i, f in enumerate(editable_features):
            with cols[i % 2]:
                label = labels.get(f, f)

                if pd.api.types.is_numeric_dtype(X[f]):
                    if f in [
                        "TMA1_score", "TMA2_score",
                        "TMA3_score", "TMA4_score"
                    ]:
                        missing = st.checkbox(
                            f"Chưa có {label}",
                            value=bool(pd.isna(row[f])),
                            key=f"{sample}_{f}_missing"
                        )

                        value = st.number_input(
                            label,
                            min_value=0.0,
                            max_value=100.0,
                            value=0.0 if pd.isna(row[f])
                            else float(row[f]),
                            disabled=missing,
                            key=f"{sample}_{f}"
                        )

                        student[f] = np.nan if missing else value
                    else:
                        value = 0.0 if pd.isna(row[f]) else float(row[f])

                        student[f] = st.number_input(
                            label,
                            min_value=0.0,
                            value=value,
                            step=1.0,
                            key=f"{sample}_{f}"
                        )
                else:
                    options = sorted(
                        X[f].fillna("Unknown").astype(str).unique()
                    )

                    current = (
                        "Unknown" if pd.isna(row[f])
                        else str(row[f])
                    )

                    student[f] = st.selectbox(
                        label,
                        options,
                        index=options.index(current),
                        format_func = lambda x: education_labels.get(x, x),
                        key=f"{sample}_{f}"
                    )

        submitted = st.form_submit_button(
            "DỰ ĐOÁN KẾT QUẢ HỌC TẬP",
            use_container_width=True
        )

    if submitted:
        scores = pd.Series(
            [student[f"TMA{i}_score"] for i in range(1, 5)],
            dtype=float
        )

        student["prior_TMA_mean"] = scores.mean()
        student["prior_TMA_count"] = scores.count()
        student["prior_TMA_std"] = scores.std(ddof=1)

        for i in range(1, 5):
            key = f"TMA{i}_score"
            student[f"{key}_missing"] = int(
                pd.isna(student[key])
            )

        input_df = pd.DataFrame([student])[features]

        try:
            prediction = float(model.predict(input_df)[0])

            st.divider()
            st.subheader("Kết quả dự đoán")

            st.metric(
                "Điểm TMA 5 - Linear Regression",
                f"{prediction:.2f} / 100"
            )

            comparison = []

            for name in MODELS:
                pred = float(
                    load_model(name).predict(input_df)[0]
                )

                comparison.append({
                    "Mô hình": name,
                    "Điểm dự đoán": pred
                })

            comparison = pd.DataFrame(comparison)

            fig = px.bar(
                comparison,
                x="Mô hình",
                y="Điểm dự đoán",
                color="Mô hình",
                text_auto=".2f"
            )

            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(comparison, hide_index=True)

            if prediction < 40:
                st.warning("Điểm dự đoán thuộc nhóm dưới 40.")
            elif prediction < 60:
                st.warning("Điểm dự đoán thuộc nhóm 40 đến dưới 60.")
            elif prediction < 80:
                st.info("Điểm dự đoán thuộc nhóm 60 đến dưới 80.")
            else:
                st.success("Điểm dự đoán thuộc nhóm từ 80 trở lên.")

            if not 0 <= prediction <= 100:
                st.warning("Mô hình cho điểm ngoài thang 0–100.")

            st.caption(
                "Đây là kết quả dự đoán thử nghiệm, "
                "không phải điểm học tập chính thức."
            )

        except Exception as e:
            st.error(f"Lỗi dự đoán: {e}")

elif page == "Đánh giá mô hình":
    st.title("📈 Đánh giá hiệu suất mô hình")

    st.subheader("Kết quả trên tập Test")
    st.dataframe(results, hide_index=True)

    st.subheader("So sánh các chỉ số đánh giá")

    metric = st.selectbox(
        "Chọn chỉ số",
        ["MAE", "MSE", "RMSE", "R2"]
    )

    if metric in results.columns:
        fig = px.bar(
            results,
            x="model",
            y=metric,
            color="model",
            text_auto=".3f"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Điểm thực tế và điểm dự đoán")
    show_image(EVALUATION / "fig_actual_pred.png")

    st.subheader("Độ quan trọng của đặc trưng")
    show_image(EVALUATION / "fig_importance.png")

    st.subheader("Phân bố sai số")
    show_image(EVALUATION / "fig_residuals.png")

    st.subheader("Sai số theo nhóm điểm")
    show_table(EVALUATION / "errors_groups.csv")

    st.warning(
        "Random Forest tốt nhất trên tập Test, "
        "nhưng Linear Regression được lựa chọn "
        "theo kết quả Validation."
    )

else:
    st.title("ℹ️ Giới thiệu đề tài")

    st.markdown("""
    ### Trường Đại học Kinh tế - Kỹ thuật Công nghiệp
    **Khoa Khoa học Ứng dụng**

    **Học phần:** Nhập môn Trí tuệ nhân tạo

    **Đề tài:** Ứng dụng học máy trong phân tích
    và dự đoán kết quả học tập của sinh viên.

    ### Thành viên nhóm 6

    1. Nguyễn Viết Khôi
    2. Lê Chí Thanh
    3. Nguyễn Thế Sơn
    4. Nguyễn Huy Hoàng Gia
    5. Trần Đức Nghĩa
    6. Ngô Mạnh Thắng

    ### Công nghệ sử dụng

    Python, Streamlit, Pandas, NumPy,
    Scikit-learn, Plotly và Joblib.
    """)

    st.markdown(
        "[Mã nguồn GitHub]"
        "(https://github.com/NguyenVietKhoi25174600045/"
        "Student-Performance-Prediction)"
    )

    st.markdown(
        "[Bài báo khoa học về OULAD]"
        "(https://doi.org/10.1038/sdata.2017.171)"
    )

    st.markdown(
        "[Nguồn dữ liệu OULAD]"
        "(https://archive.ics.uci.edu/dataset/349/"
        "open+university+learning+analytics+dataset)"
    )

    st.warning(
        "Website là sản phẩm nghiên cứu thử nghiệm. "
        "Mô hình chưa được kiểm chứng trên sinh viên UNETI "
        "và không được sử dụng để quyết định điểm chính thức."
    )

st.divider()
st.caption(
    "© 2026 - Nhóm 6 | UNETI | "
    "Student Performance Prediction System"
)