# VNPT AI Hackathon 2026 — Track 2: The Builder (`VnptAgent`)

Hướng dẫn dựng Docker image và đóng gói bài nộp Vòng 2 (Private Test) đúng theo tài liệu `SUBMISSION GUIDELINE - Vòng 2 (Private Test) - Phiên bản 1.0 - 12/2026`.

## 1. Cấu trúc mã nguồn nộp bài

```text
.
├── submission.json              # {"agent_import_path": "harness.agent:VnptAgent"}
├── Dockerfile                   # Dựng image linux/amd64, Python 3.12, WORKDIR /harness
├── .dockerignore                # Loại trừ kit/, .env*, docs/, weights phụ/FP32
├── requirements.txt             # harbor==0.27.0 + các thư viện runtime offline
├── README.md                    # Tài liệu hướng dẫn dựng image
├── bao_cao_ky_thuat.pdf         # Báo cáo kỹ thuật tối đa 5 trang (đặt tại gốc ZIP khi nộp)
├── harness/
│   ├── src/harness/             # COPY -> /harness/harness trong image và harness/ trong code.zip
│   ├── ocr_models/              # 7 file OCR/HTR core offline (COPY -> /harness/ocr_models)
│   ├── scripts/
│   │   ├── download_ocr_models.py
│   │   └── pack_submission.py
│   └── tests/
```

Lưu ý đối chiếu BTC:
- `code.zip:/harness/...` khớp **từng file, từng byte** với `image:/harness/harness/...`.
- `submission.json` nằm ở gốc `code.zip`, khai báo `{"agent_import_path": "harness.agent:VnptAgent"}`.

## 2. Chuẩn bị weights OCR offline (7 file core)

Image sử dụng Hybrid CPU OCR hoàn toàn offline (không cần mạng lúc chạy, không cần `torch`). Nếu máy chưa có `harness/ocr_models/`, tải và export INT8 bằng:

```bash
python harness/scripts/download_ocr_models.py --export-htr-onnx --quantize-int8
```

7 file core được giữ lại khi build Docker (các file FP32/PyTorch/tùy chọn đều đã loại trong `.dockerignore`):
1. `ppocrv5_mobile_det.onnx`
2. `encoder_w8.onnx`
3. `decoder_init_w8.onnx`
4. `decoder_step_w8.onnx`
5. `vocab.txt`
6. `htr_convtext_vnondb_int8.onnx`
7. `htr_convtext_vocab.txt`

## 3. Dựng và tự kiểm Docker image (Mục 7 tài liệu BTC)

> Trên Windows, chạy toàn bộ các lệnh Docker dưới đây trong terminal **WSL (Ubuntu)**, không chạy trong PowerShell hay CMD.

1. Dựng image:

```bash
docker build --platform linux/amd64 -t harness:v1 .
```

2. Tự kiểm import lớp agent với đầy đủ giới hạn môi trường Vòng 2 (không mạng, hệ thống file chỉ đọc, `uid 65534`, 2 vCPU, 4 GB RAM):

```bash
docker run --rm --network none --read-only --user 65534:65534 \
  --tmpfs /tmp:size=1g --tmpfs /work:size=1g -e HOME=/work \
  --cap-drop ALL --security-opt no-new-privileges --memory 4g --cpus 2 \
  -e LITELLM_LOCAL_MODEL_COST_MAP=True --entrypoint python harness:v1 -c "
import importlib, importlib.metadata, platform
from harbor.agents.base import BaseAgent
m, c = 'harness.agent:VnptAgent'.split(':')
cls = getattr(importlib.import_module(m), c)
assert issubclass(cls, BaseAgent), 'lớp agent phải là lớp con BaseAgent'
print('OK', platform.python_version(), 'harbor', importlib.metadata.version('harbor'))
"
docker image inspect -f '{{.Architecture}} {{.Config.WorkingDir}}' harness:v1
```

Kết quả mong đợi: `OK 3.12.x harbor 0.27.0` và `amd64 /harness`.

3. Xuất image:

```bash
docker save harness:v1 | gzip > image.tar.gz
```

## 4. Kiểm tra repo và đóng gói `code.zip`

1. Xuất `docs/REPORT.md` thành `bao_cao_ky_thuat.pdf` (tối đa **5 trang**) và đặt tại gốc repo.
2. Kiểm tra tuân thủ tĩnh (không cần build Docker, không gọi API):

```bash
python3 harness/scripts/pack_submission.py --verify-only
```

3. Đóng gói `code.zip` (tối đa 1 GB, tự động quét secret và kiểm tra khớp file):

```bash
python3 harness/scripts/pack_submission.py --output code.zip
```

4. Tính mã `sha256` cho cả hai file nộp lên Google Drive:

```bash
sha256sum image.tar.gz code.zip
```

## 5. Lưu ý tuân thủ thể lệ

- Không bao giờ đưa API key, file `.env.team` hoặc thư mục `kit/` vào `code.zip` hay Docker image.
- Không dùng `VOLUME`, `ENTRYPOINT`, hoặc `CMD` trong `Dockerfile`.
- Không hardcode URL gateway, API key hay model ID; harness đọc động `self.model_connection` và `VNPTAI_MODELS` (kể cả khi `v-flash` đứng đầu danh sách ở Vòng 2).
- Chỉ dùng 3 mô hình do BTC cung cấp; mọi tác vụ GUI thực hiện 100% qua màn hình (`gui_screenshot` / `gui_act`).
