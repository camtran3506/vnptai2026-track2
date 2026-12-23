**Mốc thời gian & Quy định nộp bài**

- **Vòng 1 (Public Test):** kết thúc ngày **30/12/2026**.
- **Vòng 2 (Private Test):** nhận bài từ **00h00 đến 23h59 ngày 31/12/2026**; BTC bắt đầu chấm từ **01/01/2027**.
- **Gói nộp Vòng 2:** định dạng **ZIP** gồm Docker image, mã nguồn và hướng dẫn tái lập kết quả (chi tiết định dạng, cấu trúc, entrypoint sẽ có trong tài liệu _Docker Instructions_ cập nhật sau).
- **Báo cáo kỹ thuật:** dài tối đa **5 trang**, trình bày theo mẫu/hướng dẫn của BTC.

**Giới hạn API (Rate Limit) & Quota**

- **Rate Limit (áp dụng cả 2 vòng):** tối đa **20 request/phút** và **200.000 token/phút** (tính chung cho cả 3 mô hình VNPT AI). BTC giữ cố định giới hạn này để đảm bảo công bằng.
- **Quota Vòng 1:** **150 triệu token/ngày/đội** (tính tổng Input \+ Output của cả 3 mô hình), reset khi sang ngày mới theo múi giờ Việt Nam (GMT+7).
- **Quota Vòng 2:** BTC tự dùng API Key và quota riêng để chấm, không dùng hay bị ảnh hưởng bởi quota Vòng 1 của đội.

**Cơ chế chạy & Chấm điểm Vòng 2 (Private Test)**

- **Chạy song song:** BTC chạy nhiều task cùng lúc nhưng mỗi task có hạn mức API riêng, không chia sẻ lẫn nhau.
- **Giới hạn thời gian & Lỗi 429:** tối đa **10 phút/task**. Thời gian chờ và retry khi gặp lỗi Rate Limit (429) vẫn tính vào 10 phút này; BTC **không chạy lại** task bị lỗi 429\.
- **Tiêu chí chấm điểm:** ngoài độ chính xác, **hiệu quả sử dụng token** là một tiêu chí tính điểm (cần tối ưu số token, số bước xử lý và số lượt gọi API).

**Quy định về Công cụ & Phần cứng**

- Chỉ được gọi **3 mô hình VNPT AI** qua gateway của BTC.
- Chỉ được dùng công cụ, thư viện **mã nguồn mở chạy trên CPU**.
- **Cấm** dùng mô hình tự host và mọi dịch vụ/API của bên thứ ba.
- Phần cứng vòng Private có giới hạn, cần cân nhắc tránh dùng thư viện quá nặng làm tăng thời gian chạy.
