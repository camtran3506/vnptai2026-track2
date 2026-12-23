Không phải do hết thời gian của task, lỗi **Rate Limit Exceeded (HTTP 429\)** xảy ra là do bạn đã gửi **quá nhiều request (RPM)** hoặc tiêu thụ **quá nhiều token trong một phút (TPM)** so với hạn mức API mà BTC cấp cho từng model, chứ không liên quan đến thời gian tối đa của task (lỗi hết giờ của task thường là Timeout ).

Các model lớn như v-pro (400B) và v-swift (120B) tốn rất nhiều tài nguyên GPU nên BTC thường bóp **RPM/TPM của 2 con này thấp hơn rất nhiều** so với v-flash (35B).

### **3 nguyên nhân chính gây ra lỗi Rate Limit trong vòng lặp Agent**

- **Bắn request quá dồn dập (RPM limit):** Vòng lặp ReAct (Think \-\> Tool Call \-\> Observe) chạy quá nhanh, gửi liên tục nhiều request trong vài giây mà không có khoảng nghỉ ( sleep ).
- **Phình to ngữ cảnh (TPM limit):** Bạn gửi kèm toàn bộ lịch sử chat (conversation history) hoặc output dài của các lệnh shell (như ls \-la , cat file lớn, DOM của web) vào mỗi lượt gọi v-pro / v-swift , làm tổng số token/phút vượt trần chỉ sau 2–3 vòng lặp.

**Gọi song song (Concurrency):** Nếu harness của bạn chạy nhiều luồng/sub-agent cùng lúc gọi chung một API key vào v-pro hoặc v-swift , giới hạn sẽ chạm trần ngay lập tức.
