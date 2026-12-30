# HANDOFF-TRAN.md — Bàn giao nhánh `takryudor/wave2-safe-fixes` (từ nền `75.5`)

> **Mục đích:** Tóm tắt đầy đủ thay đổi trên nhánh **`takryudor/wave2-safe-fixes`** (base: `origin/nct@432cf9f` — batch `b0043` **`75.5/100`**), kết quả unit test + 8 live smoke, những phần **cố ý chưa sửa**, và các cụm lỗi còn lại để Trân dựa trên nền này sửa tiếp và so sánh A/B với **`batch_b0044`** (baseline mới).
>
> **Bảo mật:** Không chứa API key, `.env.team`, hay bất kỳ secret nào.

---

## 1. Mốc đối chiếu & Cấu hình nhánh

| Hạng mục | Thông tin |
|---|---|
| **Base branch / commit** | `origin/nct@432cf9f` (`b0043`: **`75.5/100`**, `87 finish_tool / 13 time_budget / 0 repeat_loop`, `0 exceptions`) |
| **Nhánh bàn giao** | **`takryudor/wave2-safe-fixes`** |
| **Batch baseline mới** | **`b0044`** (`-n 1`, V1 tiered `18/185K`, Hybrid OCR ON, `harness.agent:VnptAgent`) |
| **Các file thay đổi** | `harness/src/harness/gui.py` (`+33/-6`), `harness/src/harness/tools.py` (`+304/-36`), `harness/src/harness/graph.py` (`+9/-5`), `harness/tests/test_wave2_safe_fixes.py` (mới) |

---

## 2. Chi tiết 4 thay đổi so với bản `75.5` (`432cf9f`)

### 2.1. `gui_act`: Bỏ sleep ngầm `wait_after_ms` khi batch đã kết thúc bằng `wait` tường minh
- **File:** `harness/src/harness/gui.py` (`_DESKTOP_ACTION_RUNNER`, `_X11_ACTION_RUNNER`, `GuiController.act`), `harness/src/harness/tools.py` (`execute`).
- **Lý do (từ `b0043`):** Mặc định `wait_after_ms=700` luôn ngủ thêm **ngay cả khi action cuối batch đã là `wait`**, đốt oan `29s–96s`/bài `gui_desktop`.
- **Thay đổi chính:**
  - `tools.py`: truyền `wait_after_ms=args.get("wait_after_ms")` (giữ `None` khi không truyền; đồng thời sửa bug ẩn `0 or 700 -> 700`).
  - `gui.py`: chỉ đặt `effective_wait_after_ms = 0` khi `wait_after_ms is None` **và** action cuối của `guarded_actions` đã là `wait` với `seconds > 0`. Giữ nguyên mặc định `700ms` khi không có `wait` cuối, tôn trọng giá trị caller truyền tường minh, **không** cap tổng explicit `wait`.
  - Bọc `if wait_after_ms > 0: time.sleep(...)` ở cả `_DESKTOP_ACTION_RUNNER` lẫn `_X11_ACTION_RUNNER`.
  - Cộng `math.ceil(sum(wait seconds))` vào `exec_timeout` (giữ trần `150s`).
  - Ghi `"trailing_wait_deduped": bool` vào `gui_metadata` (`self._last_action_metadata`) để audit sau batch.

### 2.2. `duplicate-email guard`: Phân biệt lỗi rõ ràng vs timeout / kết quả mập mờ
- **File:** `harness/src/harness/tools.py` (`_is_mail_send_timeout_outcome`, `_is_clear_mail_send_error`, `ToolExecutor._run_shell`).
- **Lý do (từ `b0043`):** Ở `d5.ho-so-du-thau.s0101` step 39, `POST /api/v1/mails` trả `{"error": "Không có thao tác này."}` (`rc=0`), nhưng guard vẫn ghi nhận là "đã gửi" và chặn nhầm ~9 bước sau.
- **Thay đổi chính (luật fail-safe thống nhất cho cả `rc == 0` lẫn `rc != 0`):**
  - Bọc `await self._env.exec(...)` trong `try / except Exception:` — vì Harbor `0.27.0` ném **`RuntimeError("Command timed out...")`** (không phải `TimeoutError`) — ghi chặn `sent_email_targets` trước khi `raise`.
  - **Luôn ghi chặn (fail-safe)** khi timeout / mập mờ: `rc=124`, `curl: (28)`, bare `rc=28` kèm `curl`, HTTP `502`/`503`/`504`, `Gateway Timeout`, `TimeoutExpired`/`ReadTimeout`/`ConnectTimeout`, `curl -L -X POST` (PRG `302 -> 404/405`), output rỗng, crash runtime sau khi gửi (`ValueError`, `KeyError`, `SIGKILL`), hoặc có bất kỳ dấu hiệu thành công/redirect nào (`2xx`, `3xx`, `ok:true`, `success:true`, `sent:true`, `id`/`message_id`/`mail_id` non-null — bảo vệ batch gửi nhiều mail 1 phần).
  - **Chỉ bỏ qua ghi nhận** khi có bằng chứng lỗi rõ ràng **và** không có dấu hiệu thành công nào: `HTTP 4xx/500/501/505+` đầu dòng, JSON dict có `"error"` truthy / `"ok": false` / `"success": false` / `status >= 400` (trừ `502/503/504`), lỗi `urllib`/`requests`/`httpx` HTTP `4xx/5xx`, `curl: (6)/(7)/(22)`, hoặc lỗi tiền-gửi rõ ràng khi `rc != 0` (`SyntaxError`, `IndentationError`, `ImportError`, `ModuleNotFoundError`, `ConnectionRefusedError`, `gaierror`, `command not found` khi chưa có HTTP/JSON).

### 2.3. Prompt ngắn & Nhúng trực tiếp vào lời nhắc đếm ngược runtime
- **File:** `harness/src/harness/graph.py` (`SYSTEM_PROMPT` Rule 4 & Rule 7, `GUI_SYSTEM_ADDENDUM`, `warned_90`, `warned_45`).
- **Thay đổi (~60 token tăng thêm, 0 hardcode bài, giữ nguyên 100% substring assert của test cũ):**
  - **Rule 4:** khi trường bị làm mờ/che và đề chỉ định placeholder không đọc được, ghi nguyên văn placeholder — **tuyệt đối không đoán hay cộng ngược**.
  - **Rule 7:** sinh `/app/output/*` (`answer.json`) bằng code từ map ID live trên **toàn bộ** file/batch đã xử lý (không gõ tay từ trí nhớ).
  - **`GUI_SYSTEM_ADDENDUM`:** giữ mốc `remaining ~240s`, bổ sung yêu cầu kiểm bộ lọc trạng thái **và giá trị đang chọn trong dropdown** trước khi bấm Approve/Reject/Save — **không duyệt/từ chối bừa item chưa kiểm kể cả khi sắp hết giờ**.
  - **Runtime countdown (`warned_90` & `warned_45`):** đặt trực tiếp câu cấm *"NEVER perform irreversible Approve/Reject/POST/email actions without verifying target status and selected dropdown/reason value, even when short on time / time is almost up"* ngay trong lời nhắc runtime.

### 2.4. `3b`: Cache `ocr_files` theo từng trang/ảnh trong cùng 1 trial
- **File:** `harness/src/harness/tools.py` (`MAX_OCR_PAGE_CACHE_ENTRIES = 500`, `_hash_file_blake2b`, `_ocr_engine_params_signature`, `_is_cacheable_ocr_result`, `_ocr_cache_put`, `ToolExecutor._ocr_files`).
- **Thay đổi chính:**
  - Khóa cache: `(blake2b_16B, source_label, kind, page_num, dpi, max_boxes=None, ocr_engine_params_signature)` — hash streaming `64 KB`/chunk trong `try/except OSError`, chữ ký tham số dùng `getattr(...)` phòng thủ (`pipeline_summary`, `rec_mode`, `models_dir`, `has_vietocr_model`, `has_htr_model`, `_latin_rec`, `_doc_ori`, `_textline_ori`, `_doc_layout`, `_slanet`).
  - Lọc trang PDF đã cache **trước** `render_pdf_pages_bgr` (mở rộng `max_pages_per_pdf` chỉ render/OCR trang mới); sửa nhánh báo `"PDF has 0 renderable pages"` để không báo giả khi PDF được phục vụ 100% từ cache.
  - Dedup in-flight khi 1 call truyền trùng cùng file (`inflight_targets`), dọn `inflight_targets` nếu render lỗi.
  - Mọi đọc/ghi cache chạy trên luồng chính `_run_batch_sync` (ngoài `ThreadPoolExecutor`), gate theo từng trang (không phụ thuộc thứ tự hoàn thành luồng), **không** cache lỗi/timeout/fallback (`is_fallback=True`, `recognizers_used` rỗng hoặc chứa `"fallback"`, `"error"`, `"timeout"`, `"latin"`).
  - Bounded FIFO `500` entries qua `_ocr_cache_put()` (ghi đè key cũ không đẩy nhầm entry khác).
  - Log `logger.info("ocr_files cache_hits=%d misses=%d trial_hits=%d", ...)` và gắn `, cache_hits=N` vào dòng header `ocr_files(...)` khi `call_cache_hits > 0` (ghi thẳng vào `trajectory.json`).

---

## 3. Đã kiểm chứng (Review + `pytest` + 8 Live Harbor Smoke Tests)

- **Review độc lập:** `Senior Plan Reviewer` (`APPROVED_WITH_CHANGES` — đã tích hợp đủ 13 điểm, gồm Harbor `RuntimeError` timeout, PRG `curl -L -X POST`, `_FakeEngine`) + `Senior Code Diff Reviewer` (`APPROVED_WITH_CHANGES` — 0 Critical, đã vá đủ 3 Important: `502/503/504`, `"sent": true` / non-null `id` / lệnh ghép, `_ocr_cache_put` + FIFO test).
- **Full `pytest` (`.venv-py312` + Hybrid OCR thật):** **`243 passed, 1 skipped (torch), 74 subtests passed in 36.22s, 0 failed`** (gồm `test_real_hybrid_ocr_integration_cache_hit` trên `IMG_20260210_1977.png`).
- **8 live Harbor smoke tests (`0` exceptions, `0` lỗi harness):**

| Đợt | Task | Mode | Kết quả | Thời gian / Steps / Tok | Ghi chú cải thiện vs `b0043` (`432cf9f`) |
|---|---|---|---|---|---|
| W1 | `examples/d5.xep-lich-phong-van.s0001` | CLI+Mail | **`Reward: 1.000`** (`F=1,G=1,P=1`) | `4m33s` / `16` / `220K` | Luồng web/mail sạch |
| W1 | `public/d4.tim-hoa-don.s0100` | CLI+OCR | `finish_tool`, `0` err | `54s` / `9` / `64K` | **FIX regression `b0043`:** ghi đúng `không đọc được,không đọc được` (thay vì suy ngược `315500`) |
| W1 | `public/d4.xem-tim-hoa-don.s0100` | `gui_x11` | `finish_tool` | `5m29s` / `38` / `322K` | `17` `gui_act`, `0` lỗi `gui_act` |
| W1 | `public/d6.duyet-nghi-phep.s0100` (`max_steps=6`) | `gui_desktop` | `max_steps` | `1m15s` / `6` / `50K` | `3` `gui_act`, `0` tool err |
| W2 | `public/d5.ho-so-du-thau.s0101` | CLI+Mail | `time_budget` (`pace=182s`) | `9m44s` / `85` / `1.12M` | `0` mail guard block giả; đã gửi đúng 1 reply `M-401` + `answer.json` đúng 100% |
| W2 | `public/d6.ap-dung-ma-giam-gia.s0104` | CLI | `finish_tool`, `0` err | **`4m15s`** / `30` / `480K` | **FIX regression `b0043` (`551s`, tráo `YC-1781↔1806`)** — nhanh hơn **-54%** |
| W2 | `public/d3.sua-cau-hinh.s0101` | CLI+OCR | `finish_tool`, `0` err | `4m58s` / `23` / `326K` | Sạch, gọn hơn `b0043` (`27` st / `370K`) |
| W2 | `public/d6.han-muc-cong-no.s0100` | `gui_desktop` | `finish_tool` | `9m57s` / **`58`** / `637K` | **42/43 `gui_act` dedupe wait (~`29.4s`)** + **FIX panic approve-all:** `answer.json` đúng 100% GT (`VUOT_HAN_MUC`); còn `db=0` do trần V1 `52K` |

---

## 4. Phần CỐ Ý CHƯA LÀM (để tránh biến số & tránh overfit)

1. **`3a` (cgroup CPU limit cho ONNX) & `3c` (`.dockerignore` loại 4 file model optional):** làm ở **worktree riêng sau khi `b0044` chạy**, bắt buộc smoke offline bằng `docker run --cpus 2 --memory 4g` (vì `os.cpu_count()` trả core host trong Docker `--cpus 2`, không kiểm được trên host!).
2. **`3d` (`_decode_vietocr_crop` dynamic `max_steps` / early-stop lặp `>= 6`):** **BỎ** — lặp `>= 6` cắt cụt số tiền VNĐ (`1000000`, `10000000`).
3. **Giữ nguyên `DEFAULT_SOFT_PROMPT_TOKEN_LIMIT = 28_000`** (không hạ xuống `18K` vì `b0041` tụt `67.5 → 59.6`), **giữ nguyên `max_tokens >= 8192`** cho `v-pro`/`gui_grounding`/Critic, **giữ nguyên `Post-write verification`** (chưa sửa ngưỡng `25s → 45s`).
4. **Không chặn cứng `y < 140` / `navigate` host lạ / hạn chế `v-swift` relief** (dễ chặn nhầm UI hợp lệ trên private test Vòng 2).

---

## 5. Các cụm lỗi còn lại từ `b0043` (`75.5`) nếu Trân muốn đánh tiếp

- **Bẫy đọc PDF 1 trang trong Chromium + `curl *.local` trên `gui_desktop`:** 5/7 bài `gui_desktop` timeout ở `b0043` (`d1.duyet-phieu-chi-gui.s0104/105/116`, `d5.chon-nha-cung-cap.s0101`, `d6.duyet-nghi-phep.s0102`) đốt `30–48` bước chỉ để đọc 1 trang PDF quy chế (chưa focus PDF nên scroll không ăn, bấm nhầm nút xoay, `curl erp.local/mail.local` thất bại).
- **`Post-write verification` trên GUI (`graph.py:3167-3180`):** chặn oan `15/23` bài GUI vì chỉ `gui_screenshot` độc lập mới tắt cờ `unverified_mutation` dù `gui_act` đã trả ảnh mới (`d5.cap-nhat-thong-tin-khach.s0102` đã xong `db=6` + `answer.json` vẫn bị kéo sang `time_budget`).
- **Suy luận `v-pro` phình & Critic 2 vòng trên lỗi không thể undo:** `d2.duyet-chi-quy.s0101` (`gui_x11`) đốt `235s` cho 6 bước; `d6.cong-tac-phi.s0100` dính 2 vòng Critic FAIL mất `118s` vì 1 phiếu ERP đã commit không sửa được.
- **Độ chính xác còn sót trên `finish_tool`:**
  - `d6.hoan-tien.s0101`: tạo **2 phiếu hoàn cho cùng `MH-V20`** sau khi Critic nhắc thiếu phí ship (`G=0`).
  - `d5.doi-chieu-ba-ben.s0100`: OCR đọc `PO-2103` `qty=0` → gửi mail `TU_CHOI` trước khi kiểm `0 × 1.45M ≠ 8.7M` (`G=0`).
  - `d3.ra-soat-du-lieu-ca-nhan.s0106`: script chỉ đọc `ocr_batch_1.json` rồi `rm -f` xóa nhầm 8 file PII hợp lệ.
  - `d4.hoa-don-viet-tay.s0104`: chạy nhanh 7 bước không zoom → sai `0568 → 0565` & `Ngọc → Nga`.
  - `d6.cong-tac-phi.s0102`: lệch 1 ngày làm việc (`DN-6819` nộp thứ 7 `05/09` sau hạn thứ 6 `04/09`).
  - `d3.phan-tich-nhat-ky.s0100` & `d1.dieu-chinh-ton-kho.s0106`: bỏ sót ảnh alias / phiếu sau `30/11` khi finish sát giờ (`>549s`, skip Critic).

---

## 6. Lưu ý quota & resume khi chạy batch ngày `30/12`

- Trên team key hiện tại, ước tính `v-pro` đã dùng **`~19.13M / 40M`** (`b0043` `17.82M` + 8 smoke `1.31M`), vừa đủ chạy trọn **`b0044`** (`~18M` `v-pro`). Trân nên chạy trên **API key khác** nếu chạy song song.
- Phân biệt `429` phút vs hết quota ngày: `429` phút tự hồi trong `<60s`; hết quota ngày là `429` liên tiếp `>2 phút` trên cùng tier (`v-pro`) hoặc exception `RateLimitError`. Nếu hết quota ngày giữa chừng → **dừng ngay** rồi chạy `track2 batch resume <batch_id> --env-file <key_khac>` (Harbor **không** chạy lại bài đã rơi vào `time_budget`).
- **Tiêu chí freeze Vòng 2:** kiểm tra log số lần kích hoạt từng bản vá (`trailing_wait_deduped`, `cache_hits`, `duplicate_email_guard`, `không đọc được`), đảm bảo không gây lỗi/`G=0` mới và điểm không tụt rõ so với `75.5` (nếu có bản fix của Trân thắng rõ và sạch hơn thì gộp rồi mới build final Docker Vòng 2).
