# Dự đoán mức độ tham gia hoạt động xã hội của sinh viên

## 1. Chuẩn bị
Cần Python 3.10 trở lên. Mở PowerShell trong thư mục này:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## 2. Chuẩn bị dữ liệu Google Form
Xuất Google Form thành CSV UTF-8 và lưu tên `du_lieu_khao_sat.csv` cùng thư mục.

Đổi tên cột đúng như sau (giữ dấu tiếng Việt):

- Tuổi
- Giới tính
- Năm học hiện tại
- Thời gian học trung bình mỗi ngày
- Thời gian rảnh trung bình mỗi tuần
- Tham gia CLB
- Khuyến khích bạn bè
- Hỗ trợ nhà trường
- Mức độ quan tâm
- Số hoạt động trong 3 tháng

Cột Họ và tên và dấu thời gian có thể tồn tại trong file nhưng không dùng để dự đoán.

Các cột giờ phải là số giờ (ví dụ `5`, `12`), không nhập `5 giờ` hoặc các khoảng như `3-5 giờ`.
Ba cột mức độ phải là số nguyên từ 1 đến 5. Số hoạt động là số nguyên không âm.
Giới tính, năm học, tham gia CLB phải sử dụng cùng cách ghi như trên giao diện, ví dụ `Nam`, `Nữ`, `Năm 1`, `Năm 2`, `Có`, `Không`. Nếu Google Form đang dùng cách ghi khác, cần chuẩn hóa trước khi huấn luyện.

**Quy tắc nhãn minh họa, cần thống nhất với giảng viên:** 0–2 hoạt động = Thấp; 3–5 = Trung bình; từ 6 = Cao. Thay đổi hàm `nhan()` trong `train_model.py` nếu nhóm chọn quy tắc khác.

## 3. Huấn luyện và chạy
```powershell
python train_model.py
python -m streamlit run app.py
```

Mở địa chỉ Streamlit hiển thị trong terminal (thường là http://localhost:8501).

## 4. Ghi chú khoa học dữ liệu
- Mô hình chỉ được huấn luyện từ dữ liệu khảo sát thật, không có kết quả dự đoán giả.
- Nếu dữ liệu ít hoặc nhãn mất cân bằng, kết quả kiểm tra có thể không ổn định. Nên thu thập nhiều phiếu, đủ cả ba mức; dùng đánh giá chéo phân tầng khi có thể.
- Chia train/test trước khi khớp bước xử lý dữ liệu; pipeline đã thực hiện điều này.
- Không công bố dữ liệu cá nhân hoặc họ tên sinh viên.
- Đối chiếu lại đơn vị giờ, lựa chọn trong Google Form và tên cột trước khi chạy.
