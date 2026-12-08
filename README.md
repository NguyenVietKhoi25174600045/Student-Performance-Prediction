# STUDENT PERFORMANCE PREDICTION

## 1. Giới thiệu đề tài

Ứng dụng học máy trong phân tích và dự đoán kết quả học tập của sinh viên.

- Trường: Đại học Kinh tế - Kỹ thuật Công nghiệp (UNETI)
- Khoa: Khoa học Ứng dụng
- Học phần: Nhập môn Trí tuệ nhân tạo
- Lớp: DHKL19A1HN

## 2. Thành viên thực hiện

1. Nguyễn Viết Khôi
2. Nguyễn Huy Hoàng Gia
3. Trần Đức Nghĩa
4. Lê Chí Thanh
5. Nguyễn Thế Sơn
6. Ngô Mạnh Thắng

## 3. Bộ dữ liệu

Open University Learning Analytics Dataset (OULAD).

- Học phần: BBB
- Kỳ học: 2014J
- Số sinh viên sau tiền xử lý: 1251
- Số đặc trưng đầu vào: 23
- Biến mục tiêu: TMA5_score
- Mốc quan sát: Ngày 152
- Train/Validation/Test: 70/15/15

Nguồn dữ liệu chính thức:
https://research.stem.open.ac.uk/ouanalyse/dataset/

Nguồn tải dữ liệu thay thế (UCI Machine Learning Repository):
https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset

Bài báo khoa học gốc:
https://doi.org/10.1038/sdata.2017.171

Giấy phép dữ liệu: CC BY 4.0
https://creativecommons.org/licenses/by/4.0/

Dữ liệu đã được nhóm lọc, tích hợp và xây dựng
đặc trưng phục vụ mục đích nghiên cứu.

## 4. Các mô hình sử dụng

- Baseline
- Linear Regression
- Decision Tree Regressor
- Random Forest Regressor

## 5. Kết quả thực nghiệm trên tập Test

| Model | MAE | MSE | RMSE | R2 |
|---|---:|---:|---:|---:|
| Baseline | 11.589 | 201.969 | 14.212 | -0.017 |
| Linear Regression | 7.916 | 111.214 | 10.546 | 0.440 |
| Decision Tree | 8.158 | 114.112 | 10.682 | 0.426 |
| Random Forest | 7.796 | 105.047 | 10.249 | 0.471 |

Linear Regression được lựa chọn trên tập Validation.
Random Forest đạt hiệu suất cao nhất trên tập Test.

## 6. Công nghệ sử dụng

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- SciPy
- Joblib

## 7. Hướng dẫn chạy chương trình

Yêu cầu môi trường: Python 3.14 đã được kiểm thử.

Di chuyển vào thư mục Source_code:

    cd Source_code

Cài đặt thư viện:

    python -m pip install -r requirements.txt

Chạy lần lượt:

    python preprocessing_da_sua.py
    python eda_da_sua_v2.py
    python train_models_da_sua.py
    python evaluation_da_sua.py

## 8. Hạn chế

Nghiên cứu giới hạn trong một học phần và một kỳ học.
Dữ liệu không cung cấp thời điểm công bố điểm TMA.
Kết quả dự đoán chỉ mang tính hỗ trợ tham khảo.

## 9. Mục đích sử dụng

Sản phẩm phục vụ học tập và nghiên cứu trong
học phần Nhập môn Trí tuệ nhân tạo tại UNETI.