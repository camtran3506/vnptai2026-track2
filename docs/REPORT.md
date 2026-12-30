# Báo cáo Kỹ thuật — VNPT AI Hackathon 2026 (Track 2: The Builder)

> **Bản nháp (cần xuất thành `bao_cao_ky_thuat.pdf`, tối đa 5 trang trước khi nộp Vòng 2 ngày 31/12/2026).**
> **Kiểm tra đủ 5 mục bắt buộc của BTC:** Thông tin đội · Tổng quan harness · Thành phần bên ngoài · Kết quả Vòng 1 · Cam kết.

---

## 1. Thông tin đội thi

- **Email tài khoản đăng ký:** `camtran3506@gmail.com`
- **Tên đội:** `Aureon`
- **Danh sách thành viên:**
  1. `Nguyễn Cẩm Trân` — `Nhóm trưởng` 
  2. `Nguyễn Đại Trường Danh` — `Thành viên` 
  3. `Dương Phan Minh Trí` — `Thành viên`
  4. `Phạm Hùng` — `Thành viên`
  5. `Trần Lưu Tuyết Trân` — `Thành viên` 

---

## 2. Tổng quan Harness (`VnptAgent`)

### 2.1. Kiến trúc & luồng xử lý 1 task
`VnptAgent` kế thừa `harbor.agents.base.BaseAgent`, chạy bất đồng bộ hoàn toàn (`AsyncOpenAI`, không dùng framework nặng như LangGraph) trong một vòng lặp kiểm soát trực tiếp gồm 4 pha:

1. **Khởi tạo & Khám phá môi trường không tốn token (`probe.py`):** quét cấu trúc `/app`, công cụ có sẵn, sự tồn tại của `.session`/`.gui_token`, tự động nhận diện chế độ task (`none`, `gui_x11`, `gui_desktop`) và chụp hash các file chỉ-đọc (`readonly_snapshot`) để đối chiếu chống sửa đổi trái phép.
2. **Vòng lặp hành động định tuyến theo vai trò (`graph.py` + `models.py`):**
   - Mỗi bước được phân loại `StepRole` (`bulk_ingest`, `cli_routine`, `gui_grounding`, `logic_synthesis`, `pre_mutation_check`, `critic`) để chọn model phù hợp.
   - **Nén ngữ cảnh 2 tầng (`trajectory.py`):** *Tier 1* Observation Masking (giữ nguyên cấu trúc cặp `tool_calls`/`tool`, loại ảnh cũ khỏi lịch sử, cắt gọn output cũ) và *Tier 2* Soft Token Ceiling, giữ nguyên đề bài/policy và ghi atomic `trajectory.json` sau mỗi bước (che secret `[REDACTED]`).
   - **An toàn hình ảnh & khôi phục lỗi:** validate crop theo pixel ảnh gốc (`MIN_CROP_SIDE_PX=32`, pad nền trắng nếu quá nhỏ, từ chối tọa độ ngoài biên/chuẩn hóa `[0,1]`) và recovery HTTP `400`/`500` lỗi xử lý ảnh (trần 3 lần/task).
3. **Điều phối hạn mức (`ratelimit.py`) & chịu lỗi gateway (`graph.py`):**
   - **Vòng 1 (`tiered`):** sliding-window 6:5:4 khớp hạn mức `20 RPM / 200K TPM` chung toàn key.
   - **Vòng 2 (`VNPT_RATE_LIMIT_MODE=shared`):** 1 bucket chung **`27 RPM / 275K TPM`** cho mỗi task (trong trần **`30 RPM / 300K TPM / 5 request đồng thời`** của BTC), bỏ trần riêng theo tier và tắt congestion-switch để tránh hạ cấp model không cần thiết.
   - **Chịu lỗi nội bộ khi BTC không retry Vòng 2:** mở rộng retry trong chế độ `shared` (`max_rate_limit_retries=12`, `max_transient_retries=3/model`, tối đa 2 chu kỳ phục hồi outage với backoff có trần), không ném lỗi thô làm crash trial ở bước 0 và luôn flush `trajectory.json` an toàn.
4. **Kiểm chứng 2 tầng & các lớp bảo vệ an toàn:**
   - *Layer 1 (deterministic, 0 token):* kiểm tra sự tồn tại/schema file output, encoding tiếng Việt, series đánh số, cảnh báo form HTML xác nhận 2 bước, và bất biến `readonly_hashes`.
   - *Layer 2 (Independent Critic):* gọi `v-pro` kiểm tra độc lập bằng chứng/quy chế (gồm kiểm tra `service_mutation_count` khi `has_session_cookie=True`) trước khi chấp nhận `finish`.
   - *An toàn GUI & fallback:* thực thi nghiêm ngặt quy tắc **100% screen-only** (chặn gọi `gui.local:8000` qua shell và chặn đọc/truy vấn trực tiếp SQLite/DB ngoài `/app/files/` và `/tmp/` khi `gui_mode != "none"`), auto-pause sau thao tác dropdown (`Down`/`Up` + `Return`) trước click nộp (`gui.py`), và chặn model yếu (`v-swift`/`v-flash`) tự gọi `finish()` khi `v-pro` đang sở hữu task (`graph.py`).

### 2.2. Cách sử dụng 3 mô hình BTC cung cấp
Harness **parse động `VNPTAI_MODELS` theo tên/tier** (không hardcode model ID; luôn chọn `v-swift` làm `primary` kể cả khi Vòng 2 đặt `VNPTAI_MODELS=v-flash,v-swift,v-pro` và `model_connection.model_id=v-flash`):

| Mô hình | Vai trò chính trong `VnptAgent` |
|---|---|
| **`v-flash`** (128K ctx) | `bulk_ingest` (đọc/quét hàng loạt dữ liệu thô, `tool_choice="required"`) và offload ngữ cảnh rất dài (`> 32K` tokens). |
| **`v-swift`** (64K ctx) | Worker mặc định (`primary`) cho hầu hết thao tác CLI, xử lý web/API và script Python. |
| **`v-pro`** (64K ctx) | `logic_synthesis`, `pre_mutation_check`, `gui_grounding` (định vị chính xác UI), leo thang gỡ kẹt, và Independent `critic`. |

### 2.3. Cách tương tác với môi trường task & tối ưu container Vòng 2
- **CLI / File / Web app:** hoàn toàn qua `environment.exec`, `upload_file`, `download_file` với 10 tools gọn (`run_shell`, `read_file`, `write_file`, `edit_file`, `view_image`, `inspect_pdf`, `ocr_files`, `finish`, `gui_screenshot`, `gui_act`) kèm thư viện Python stdlib `kit_helpers` (`.xlsx`, HTTP session/pagination, giải mã TCVN3/VNI/CP1258, `parse_vnd`/`parse_date`).
- **Offline Hybrid OCR (`ocr.py`, `htr_convtext.py`, 0 vision tokens):** chạy CPU ONNX cục bộ trong container harness (`PP-OCRv5_mobile_det` + `VietOCR INT8` cho chữ in + `HTR-ConvText INT8` cho chữ viết tay + phát hiện checkbox `☑`/`☒`, dấu đỏ). Tự động đọc giới hạn CPU qua **cgroup v1/v2** (`workers * intra_op_threads <= eff_cpus`, tức `(2, 1)` trên 2 vCPU / 4 GB RAM), khóa `OMP/OPENBLAS/OPENCV_FOR_THREADS_NUM=1`, và loại bỏ các model ONNX phụ trong `.dockerignore` để image gọn (~430 MiB gzipped).
- **GUI (100% screen-only):** tương tác độc quyền qua `gui_screenshot` (vẽ lưới tọa độ pixel gốc + crosshair điểm click cuối) và `gui_act` (batch hành động, `clear_field`, đo `pixel_diff_ratio`/`roi_diff_ratio`).

---

## 3. Thành phần bên ngoài & giấy phép

Toàn bộ thư viện runtime được ghim tại `requirements.txt` ở gốc gói nộp (không cài `torch` trong image):

| Thành phần | Phiên bản (`requirements.txt`) | Giấy phép | Vai trò / Phần đội tự phát triển |
|---|---|---|---|
| **Harbor** | `harbor==0.27.0` | Apache-2.0 | Framework đánh giá & `BaseAgent` / `BaseEnvironment` (BTC cung cấp trong starter kit). |
| **openai** (Python SDK) | `>=1.50` | Apache-2.0 | Client `AsyncOpenAI` gọi gateway OpenAI-compatible của BTC. |
| **Pillow** | `>=10.0` | HPND / MIT-CMU | Xử lý crop/resize/pad ảnh, vẽ lưới tọa độ & tính pixel diff. |
| **ONNX Runtime** | `>=1.18` | MIT | Chạy inference CPU offline cho pipeline OCR/HTR. |
| **rapidocr-onnxruntime** | `>=1.4` | Apache-2.0 | Hỗ trợ detection `PP-OCRv5_mobile_det`. |
| **opencv-python-headless**, **numpy**, **pypdfium2**, **pyyaml** | `>=4.9`, `>=1.26`, `>=4.30`, `>=6.0` | Apache-2.0 / BSD / MIT | Tiền xử lý ảnh không GUI, render PDF sang ảnh, parse YAML. |
| **Weights OCR cục bộ** (7 file core: `PP-OCRv5_mobile_det`, `VietOCR INT8`, `HTR-ConvText INT8` + vocab) | INT8 quantized | Apache-2.0 / MIT | Đóng gói offline trong `/harness/ocr_models` (loại bỏ bản FP32 264 MB và model phụ). |

*Phần đội tự phát triển 100%:* kiến trúc định tuyến `VnptAgent`, `ratelimit.py` (tiered V1 + shared V2), `trajectory.py` (2-tier compaction & secret redaction), `gui.py` (screen-only controller, crop guard & dropdown auto-pause), `helpers_bundle.py`, tầng Critic 2 lớp, guard an toàn GUI/fallback, và tích hợp Hybrid OCR nhận diện cgroup.

---

## 4. Kết quả Vòng 1 (Public-100)

| Batch | Cấu hình chính | Hoàn tất (`finish_tool`) | Điểm Public-100 | Ghi chú |
|---|---|---:|---:|---|
| `b01_swift_rev` | `v-swift` + Reviewer (`d72f2f8`) | 61/100 | **48.1** | Mốc đầu tiên; phát hiện 3 cụm lỗi `policy_service_error`, GUI `repeat_loop`, timeout ảnh |
| *(nhóm)* | `VnptAgent v2.2.0` (`42c6867`) | — | **63.4** | Bổ sung `probe.py`, `gui.py`, adaptive routing |
| `b0039` | `VnptAgent v5.0.0` (`nct@4872756`, `-n 2`, tiered) | 70/100 | **67.5** | Role-routed ReAct + Hybrid OCR + 6:5:4; `pace_wait` mean `181.3s` |
| **`b0042`** | **`nct@4872756` + PR 1 (`-n 1`, tiered)** | **85/100** | **`75.0`** | `0` exceptions, `0` HTTP 500, `pace_wait` mean `99.9s` (`-46.4%`), `crop_adjusted=2` |
| `[Batch cuối]` | `[COMMIT FREEZE]` | `[.../100]` | **`[ĐIỀN ĐIỂM CUỐI]`** | `[Cập nhật ngày 30/12 trước khi xuất PDF]` |

*(Ghi nhận cải tiến chính từ `b0042`: giải tỏa nghẽn `pace_wait` giúp toàn bộ CLI của `d1/d2/d3/d4/d6` đạt `100% finish_tool`; 15 bài chưa finish còn lại gồm 9 GUI và 6 CLI `d5` đều do trần V1 `52K` `v-pro` — sẽ được gỡ bỏ hoàn toàn ở Vòng 2 với bucket chung `275K` TPM.)*

---

## 5. Cam kết tuân thủ thể lệ

Đội chúng tôi cam kết:
1. Chỉ sử dụng **3 mô hình AI do BTC cung cấp** (`v-flash`, `v-swift`, `v-pro`) thông qua gateway của BTC; **tuyệt đối không** sử dụng bất kỳ mô hình hoặc dịch vụ AI bên ngoài nào.
2. Không truy cập mạng ngoài trong môi trường chấm, không đọc file host, không can thiệp Grader/container hay thay đổi giới hạn tài nguyên.
3. Không hardcode API key, gateway URL hay model ID trong mã nguồn, `code.zip` hoặc Docker image; không ghi sẵn đáp án (hard-code) cho bất kỳ nhiệm vụ nào.
4. Mọi tác vụ GUI đều được thực hiện **100% qua màn hình** (ảnh chụp và thao tác chuột/bàn phím).
