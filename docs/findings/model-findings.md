- **Điều kiện bắt buộc dùng** v-flash **(35B, 128K context, có Code):**
  - **Proof:** Là model duy nhất có cửa sổ ngữ cảnh **128K tokens** và được gắn nhãn chuyên biệt cho **Lập trình (Code)**, nhưng **không hỗ trợ Tool Calling và Video**.
  - **Routing:** Chỉ định tuyến sang v-flash cho các tác vụ lá (leaf tasks) không cần gọi công cụ tiếp, ví dụ: đọc toàn bộ log/file PDF/CSV lớn (\>50K tokens) để trích xuất thông tin, hoặc viết đoạn script Python/Bash xử lý dữ liệu rồi trả code về cho Harness tự chạy.

- **Điều kiện bắt buộc dùng** v-pro **(400B, 64K context, Reasoning \+ Tool Calling):**
  - **Proof:** Quy mô tham số lớn nhất (400B) kèm khả năng suy luận đa bước và gọi công cụ.
  - **Routing:** Dùng cho **Orchestrator / Planner** ở bước đầu tiên (đọc đề bài tiếng Việt, chia nhỏ thành DAG các bước con) và **Verifier / Debugger** (khi một lệnh shell hoặc thao tác web bị lỗi liên tiếp 2 lần cần phân tích nguyên nhân sâu).

- **Điều kiện dùng** v-swift **(120B, 64K context, Multimodal \+ Tool Calling):**
  - **Proof:** Cân bằng giữa tham số lớn (120B) và đầy đủ tính năng tương tác môi trường (Ảnh, Video, Tool Calling).
  - **Routing:** Dùng làm **Worker mặc định** cho vòng lặp ReAct (chạy lệnh shell, tương tác trình duyệt/GUI, đọc ảnh chụp màn hình) để tối ưu tốc độ thực thi trong giới hạn thời gian của container.
