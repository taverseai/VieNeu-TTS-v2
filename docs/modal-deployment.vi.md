# Triển khai VieNeu-TTS API và giọng LoRA trên Modal

Chạy các lệnh từ gốc repo bằng PowerShell. Không cần GPU trên máy cá nhân.
Source hiện tại được đóng gói từ máy lên Modal, không cần push GitHub và không
cần notebook hoặc Cloudflare Tunnel. Modal cấp HTTPS endpoint sau khi deploy.

## Thành phần

| Thành phần | Nơi lưu |
| --- | --- |
| `src/`, `apps/` | Modal Image, từ source local |
| Môi trường Python 3.12 và CUDA | Image, cài theo `uv.lock` bằng `Image.uv_sync` |
| Adapter LoRA và preset | Volume `vieneu-voices`, mount tại `/voice-data` |
| Cache backbone, codec, speaker encoder | Volume `vieneu-model-cache`, mount tại `/model-cache` |
| Registry giọng/API state | Volume `<tên-app>-state`, mount tại `/state` |
| `VIENEU_API_KEY` | Modal Secret `vieneu-api` |

Entrypoint là `deploy/modal_tts.py`, phục vụ lại FastAPI trong
`apps/openai_speech.py`. Profile dùng `pnnbao-ump/VieNeu-TTS-v3-Turbo`, subfolder
`update`, backbone chung và LoRA nạp khi giọng được chọn lần đầu.
Profile không streaming: OpenAI SDK cần `extra_body={"stream": False}`.

## 1. Cài CLI và đăng nhập

```powershell
python -m pip install "modal==1.7.0"
$env:PYTHONUTF8 = "1"
$env:MODAL_IMAGE_BUILDER_VERSION = "2025.06"
python -m modal setup
python -m modal profile list
```

Hoàn tất đăng nhập trong trình duyệt. Không chia sẻ hoặc commit file
`~/.modal.toml`. Dùng `python -m modal` để tránh phụ thuộc PATH của Windows.
Workspace `taverse-ai` có builder mặc định cũ `2024.10`; đặt biến builder ở
trên trong mỗi PowerShell dùng deploy để tương thích CLI 1.7.0, không cần đổi
cấu hình chung của workspace.

## 2. Chuẩn bị và upload giọng

Mỗi giọng là thư mục con trực tiếp của `finetune/voices/` (hoặc thư mục truyền
qua `--source`):

```text
voices/
  viet-thao/
    voices_v3_turbo.json
    adapter/
      adapter_config.json
      adapter_model.safetensors
      voice_adapter.json          # Giữ nếu có
      tokenizer.json              # Giữ nếu có
      tokenizer_config.json       # Giữ nếu có
      special_tokens_map.json     # Giữ nếu có
```

Adapter cần đúng backbone/subfolder, LoRA thuần với `bias=none`, không có
`modules_to_save` hoặc `extra_trainable.safetensors`. Tên preset phải duy nhất,
speaker embedding đủ 192 chiều. Nếu chỉ có training bundle ZIP, import giọng
thành cấu trúc trên trước khi dùng script này.

```powershell
python scripts/modal_upload_voices.py --dry-run
python scripts/modal_upload_voices.py
python -m modal volume ls vieneu-voices /voices
```

Script stage các file theo danh sách cho phép vào thư mục tạm, kiểm tra toàn bộ
giọng rồi mới upload. Không upload `merged/`, checkpoint train, audio dataset,
ZIP hoặc môi trường Python. Không sửa các giọng gốc và không ghi đè dữ liệu
đã upload. Có thể dùng `--source D:\Data\my-voices` để chọn bộ giọng khác.

## 3. Cache model và API key

```powershell
python -m modal volume create vieneu-model-cache
```

Nếu Volume đã tồn tại, dùng lại; không cần tạo lại. Model được tải vào cache
trong lần khởi động đầu, nên lần đầu có thể mất vài phút. Chỉ định HF token
bằng Secret bổ sung nếu sau này dùng model riêng tư.

Trong Modal Dashboard → Secrets, tạo Secret **`vieneu-api`** chứa biến
**`VIENEU_API_KEY`** là chuỗi ngẫu nhiên mạnh. Đây là API key để client gọi TTS,
khác token đăng nhập Modal. Không điền key trực tiếp vào source hoặc lệnh có
thể được lưu vào lịch sử shell.

Nếu agent thực hiện lần triển khai đầu, có thể sinh key bằng `secrets.token_urlsafe(32)`
và tạo Secret qua Python SDK; giữ bản key local tại
`.runtime/modal-api-key.txt` để người dùng lấy cấu hình client. Thư mục
`.runtime/` đã được gitignore. Không in key ra log và không thay Secret hiện có.

## 4. Chạy thử và triển khai

Workspace cần được Modal cho phép dùng GPU. Nếu CLI báo
`Please add a payment method to use T4 GPU functions`, chủ tài khoản phải thêm
phương thức thanh toán trong Dashboard → Settings → Billing trước khi deploy.
Build image và upload Volume thành công chưa có nghĩa API đã deploy thành công.

```powershell
python -m modal serve deploy/modal_tts.py
```

`serve` là phiên tạm, dừng bằng Ctrl+C. Triển khai lâu dài:

```powershell
python -m modal deploy deploy/modal_tts.py
```

Chờ build thành công, ghi lại URL HTTPS mà CLI trả về. Không cần giữ terminal
mở sau `deploy`. Deployment tồn tại kể cả khi GPU đã scale về 0.

Mặc định: T4, RAM 8 GiB, tối đa một container GPU, `min_containers=0`,
`scaledown_window=300`. GPU khởi động khi có request; request đầu sau lúc nghỉ
có cold start. GPU và tài nguyên trong thời gian giữ container chờ vẫn tính phí.
Thời gian khởi động/function được đặt 1200 giây; mỗi tác vụ TTS tối đa 90 giây.

Tùy chỉnh trước khi deploy:

```powershell
$env:VIENEU_MODAL_GPU = "L4"
$env:VIENEU_MODAL_MIN_CONTAINERS = "1"
python -m modal deploy deploy/modal_tts.py
```

Chỉ giữ `min_containers=1` nếu cần phản hồi nhanh và chấp nhận chi phí GPU chờ.
Chưa bật xử lý đồng thời nhiều request/container vì profile LoRA hiện xử lý
một tác vụ TTS tại một thời điểm. Chưa tăng `max_containers` vì registry và
trạng thái giọng cần cơ chế đồng bộ khi có nhiều process/container.

## 5. Kiểm tra endpoint

```powershell
python scripts/modal_smoke_test.py https://<endpoint>.modal.run --voice "Alan" --voice "Việt Thảo" --voice "Alan"
```

Script đọc key từ `.runtime/modal-api-key.txt`, kiểm tra 401, capabilities,
danh sách giọng và tạo WAV thật. Đổi `--key-file` nếu key ở file khác. Kết quả
lưu vào `.runtime/modal-smoke-report.json` và `.runtime/modal-sample-*.wav`.
Lặp lại giọng đầu sau giọng thứ hai giúp kiểm tra việc chuyển adapter.

- `GET /health`: chờ container/model khởi động, kiểm tra trạng thái.
- `GET /v1/tts/capabilities`: có Bearer key; kiểm tra `shared_backbone`,
  `supports_voice_refresh`, `supports_streaming=false` và backbone repo.
- `GET /v1/voices`: có Bearer key; lấy ID giọng thật thay vì tên thư mục.
- `POST /v1/tts`: có Bearer key, body
  `{"text":"Xin chào, đây là VieNeu trên Modal.","voice":"<ID>","format":"wav"}`.
- Gọi `/v1/voices` không có key phải trả 401.

Voice-Pro dùng URL gốc và key. OpenAI SDK dùng URL gốc thêm `/v1`, model lấy
từ capabilities, ID giọng từ `/v1/voices`, `response_format="wav"` và
`extra_body={"stream": False}`.

## 6. Cập nhật source hoặc LoRA

Sửa source: chạy lại `modal deploy`. Script chỉ đưa `src/` và `apps/` lên Image;
không đưa `.env`, `.venv`, `.runtime/` hoặc toàn bộ repo lên.

Cập nhật LoRA bằng một đường dẫn release mới, tránh thay weights mà process
đang dùng đã nạp vào GPU:

```powershell
python scripts/modal_upload_voices.py --remote-path /releases/voices-v2
$env:VIENEU_MODAL_VOICES_PATH = "/releases/voices-v2"
python -m modal deploy deploy/modal_tts.py
```

Đường dẫn được ghi vào Image; cấu hình mới khiến container mới mount dữ liệu
đã upload. Chỉ gọi `/v1/voices/refresh` không tự reload Modal Volume và không
đảm bảo thay thế adapter đã cache. Dùng release mới rồi redeploy cho cập nhật
LoRA; giữ release cũ để rollback bằng cách deploy lại với đường dẫn cũ.
Giữ nguyên `VIENEU_MODAL_VOICES_PATH` trong các lần deploy source sau đó nếu
muốn tiếp tục dùng release đã chọn.

Muốn server độc lập thứ hai: đặt `$env:VIENEU_MODAL_APP = "vieneu-tts-2"`,
chọn đường dẫn bộ giọng rồi deploy. App có Volume state riêng, hiện dùng chung
Volume cache/giọng và Secret `vieneu-api`. Muốn key riêng, sửa tên Secret trong
entrypoint tương ứng. Thêm custom domain sau khi endpoint mặc định đã chạy;
không tự chuyển DNS của endpoint Kaggle đang dùng.

## 7. Dừng và theo dõi

Xem deployment, logs, container và chi phí trong Modal Dashboard. Muốn dừng
dịch vụ hoàn toàn, dùng `python -m modal app stop vieneu-tts`. Không xóa Volume
khi chỉ muốn dừng GPU. Giọng/API state đã commit vẫn nằm trong Volume.

## Tham khảo

- [Modal Images và upload code local](https://modal.com/docs/guide/images)
- [Modal Volume và model weights](https://modal.com/docs/guide/model-weights)
- [Upload dữ liệu bằng CLI](https://modal.com/docs/cli/latest/volume)
- [Modal Secrets](https://modal.com/docs/guide/secrets)
- [FastAPI và deploy](https://modal.com/docs/guide/webhooks)
- [Cold start và GPU chờ](https://modal.com/docs/guide/cold-start)
- [HTTPS URL và custom domain](https://modal.com/docs/guide/webhook-urls)
