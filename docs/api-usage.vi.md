# Hướng dẫn sử dụng API VieNeu-TTS

Tài liệu dành cho ứng dụng gọi API để chuyển văn bản thành audio. Áp dụng cho
server local, Docker và notebook Colab hoặc Kaggle có Cloudflare Tunnel.

## 1. Thông tin cần có

| Thông tin | Ví dụ |
|---|---|
| Server URL | `http://127.0.0.1:8000` hoặc URL HTTPS notebook in ra |
| API key | Giá trị `VIENEU_API_KEY` của server / key đã nhập trong notebook |
| Voice ID | Lấy từ `GET /v1/voices`, trường `data[].id` |

Server URL **không chứa `/v1`**. Ví dụ `https://your-tunnel.trycloudflare.com`.
Nếu dùng OpenAI SDK, base URL của SDK mới thêm `/v1`.

Các endpoint `/v1/*` dùng header:

```http
Authorization: Bearer YOUR_API_KEY
```

Với Colab, cần chạy cell khởi động đến khi thấy **SẴN SÀNG**. Khi mở lại tunnel,
cập nhật URL mới trong ứng dụng. Xem [hướng dẫn Colab](colab-api.vi.md).
Với Kaggle, xem [notebook và hướng dẫn gắn Dataset giọng LoRA](../notebooks/VieNeu_TTS_API_Kaggle.ipynb).
Để tự chạy server, xem [cấu hình và triển khai](voice-pro-api.vi.md).

## 2. Các endpoint

| Phương thức | Đường dẫn | Mục đích |
|---|---|---|
| GET | `/health` | Kiểm tra server sẵn sàng; không cần Bearer key |
| GET | `/v1/models` | Model/checkpoint và runtime đang chạy |
| GET | `/v1/voices` | Danh sách giọng và ID để tổng hợp |
| POST | `/v1/voices/refresh` | Nhập giọng LoRA mới và cập nhật danh sách trên backbone chung |
| GET | `/v1/tts/capabilities` | Định dạng, giới hạn, tham số đang hỗ trợ |
| POST | `/v1/tts` | Tạo file MP3, WAV hoặc FLAC hoàn chỉnh |
| POST | `/v1/audio/speech` | Giao diện tương thích OpenAI; hỗ trợ WAV/PCM |
| POST | `/v1/voices` | Upload mẫu để đăng ký giọng; chỉ khi model cho phép |

`/v1/tts`, capability và chế độ `stream:false` yêu cầu server bật
`VIENEU_VOICE_PRO_ENABLED=1`. Notebook đã bật cấu hình này.

## 3. Lấy danh sách giọng

Với backbone LoRA dùng chung, danh sách gồm cả giọng SDK và các adapter đã nạp
metadata. Sau khi quản trị viên thêm bundle giọng trên server, gọi
`POST /v1/voices/refresh` với cùng Bearer key (không cần body), rồi lấy lại danh
sách. Response cập nhật cũng có `data`, `adapter_voices` và `errors`.
Capability `supports_voice_refresh` cho biết server có hỗ trợ thao tác này.

```http
GET /v1/voices
Authorization: Bearer YOUR_API_KEY
```

Ví dụ phản hồi rút gọn:

```json
{
  "object": "list",
  "data": [
    {
      "id": "Alan",
      "name": "Alan",
      "locale": "vi-VN",
      "formats": ["mp3", "wav", "flac"]
    }
  ]
}
```

Đọc mảng **`data`**, lấy **`id`** để gửi vào `voice`. Không dùng nhãn có dấu ⭐
hoặc phần mô tả của dropdown Web làm ID.

Danh sách gồm preset SDK cộng giọng đi kèm checkpoint như Web, giọng nổi bật
được xếp trước. Giọng checkpoint ghi đè nếu trùng tên. Giọng người dùng lưu riêng
trên máy Web không tự đồng bộ sang Colab. Nếu chỉ thấy Alan trên bản API cũ,
cập nhật source server rồi khởi động lại; chỉ đổi notebook không đủ.

Trong notebook có cell **Lấy danh sách voices từ API** để thực hiện bước này.

## 4. Tạo audio bằng POST /v1/tts

Gửi JSON UTF-8 với `Content-Type: application/json`. Body tối thiểu:

```json
{
  "text": "Xin chào, đây là giọng nói được tạo từ API.",
  "voice": "Alan"
}
```

`Alan` là ví dụ; thay bằng ID thực tế của server. Khi thành công, response là
**bytes audio**, không phải JSON chứa URL hoặc chuỗi base64. Mặc định là MP3.

### Tham số

| Tên | Bắt buộc | Mặc định | Giá trị / ý nghĩa |
|---|---|---|---|
| `text` | Có | — | Plain text, không rỗng; tối đa theo capability, trần 20.000 Unicode code point |
| `voice` | Có | — | ID giọng từ `/v1/voices` |
| `format` | Không | `mp3` | `mp3`, `wav`, `flac` |
| `temperature` | Không | `0.8` | Số từ `0` đến `2`, điều khiển sampling của model |
| `max_chars` | Không | `256` | Số nguyên `64–512`, ngưỡng chia text thành chunk nội bộ |
| `rate` | Không | `0` | `-90–200`, phần trăm đổi tốc độ; `20` tương ứng hệ số tempo `1.2` |
| `volume` | Không | `0` | `-100–100`, phần trăm đổi biên độ; `-100` tắt tiếng, `100` nhân đôi |
| `pitch` | Không | `0` | `-400–400` **cent**, `100` cent = 1 bán âm |

Gửi số dưới dạng JSON number, ví dụ `"temperature": 0.7`, không dùng chuỗi
`"0.7"`. Schema không nhận trường lạ.

`max_chars` không phải giới hạn toàn request. API tự chia đoạn nội bộ; tăng/giảm
giá trị có thể thay đổi cách nối câu và kết quả tổng hợp. Temperature không phải
âm lượng hay tốc độ; cùng request vẫn có thể sinh audio khác nhau giữa các lần.

Backbone, device, đường dẫn checkpoint và batch size được quản lý phía server;
không gửi chúng trong body `/v1/tts`. Xem [cấu hình backbone](backbones.vi.md).
Đổi checkpoint cần khởi động lại server.

Ví dụ đầy đủ:

```json
{
  "text": "Xin chào! Hôm nay bạn muốn nghe câu chuyện nào?",
  "voice": "Alan",
  "format": "wav",
  "temperature": 0.7,
  "max_chars": 256,
  "rate": 10,
  "volume": 0,
  "pitch": 0
}
```

### Định dạng đầu ra và chống clipping

| Format | Content-Type | Audio |
|---|---|---|
| `mp3` | `audio/mpeg` | Mono 48 kHz, 192 kbit/s |
| `wav` | `audio/wav` | Mono 48 kHz, PCM 16-bit |
| `flac` | `audio/flac` | Mono 48 kHz, 16-bit |

File audio tự cân biên độ theo quy tắc của Web: sau hiệu ứng/resample, nếu peak
vượt `0.98` thì giảm đều toàn bản ghi về mức đó trước encode. Audio nhỏ không
được tăng âm lượng. Không chuẩn hóa riêng từng chunk. Cân peak có thể làm mức
tăng `volume` thực tế thấp hơn yêu cầu; MP3 có thể có peak khác sau decode do nén.
Không áp lại cùng hiệu ứng ở client nếu muốn giữ kết quả API.

Response thành công có `Content-Length`, `X-Request-Id`, `X-Sample-Rate` và
`X-Audio-Duration` (giây). Nếu gửi `Accept`, header phải cho phép format đã chọn;
ví dụ `Accept: audio/wav` khi `format=wav`.

## 5. Ví dụ cURL

Các lệnh dưới dùng cú pháp Bash, phù hợp terminal Linux/macOS hoặc cell Colab
`%%bash`. Trên Windows có thể dùng `curl.exe` với JSON lưu trong file UTF-8 và
`--data-binary @request.json`.

```bash
export API_URL="http://127.0.0.1:8000"
read -rsp "API key: " API_KEY; echo
export API_KEY

# Danh sách giọng
curl --fail-with-body -sS "$API_URL/v1/voices" \
  -H "Authorization: Bearer $API_KEY"

# Giới hạn thực tế
curl --fail-with-body -sS "$API_URL/v1/tts/capabilities" \
  -H "Authorization: Bearer $API_KEY"

# Tạo WAV; chỉ giữ file khi request thành công
if curl --fail -sS "$API_URL/v1/tts" \
  -H "Authorization: Bearer $API_KEY" \
  -H "Content-Type: application/json" \
  -H "Accept: audio/wav" \
  --data-binary '{"text":"Xin chào từ API.","voice":"Alan","format":"wav","temperature":0.8}' \
  --output speech.wav.part; then
  mv speech.wav.part speech.wav
else
  rm -f speech.wav.part
fi
```

Với Colab, thay `API_URL` bằng URL HTTPS notebook in ra.

## 6. Ví dụ Python

Ví dụ dùng `requests` (cài bằng `pip install requests` nếu môi trường chưa có).
Thiết lập biến môi trường `VIENEU_API_URL` và `VIENEU_API_KEY` trước khi chạy.
Trong Colab, có thể lấy URL/key từ các biến notebook `PUBLIC_URL`, `API_KEY`.

```python
import os
from pathlib import Path

import requests

api_url = os.environ["VIENEU_API_URL"].rstrip("/")
api_key = os.environ["VIENEU_API_KEY"]
headers = {"Authorization": f"Bearer {api_key}"}

cap_response = requests.get(
    f"{api_url}/v1/tts/capabilities", headers=headers, timeout=(5, 30)
)
cap_response.raise_for_status()
capabilities = cap_response.json()

voice_response = requests.get(
    f"{api_url}/v1/voices", headers=headers, timeout=(5, 30)
)
voice_response.raise_for_status()
voices = voice_response.json()["data"]
for voice in voices:
    print(voice["id"], "—", voice["name"])
if not voices:
    raise RuntimeError("Server chưa có giọng nào.")

voice_id = voices[0]["id"]  # Hoặc chọn một ID từ danh sách vừa in.
response = requests.post(
    f"{api_url}/v1/tts",
    headers={**headers, "Accept": "audio/wav"},
    json={
        "text": "Xin chào, đây là audio tạo bằng Python.",
        "voice": voice_id,
        "format": "wav",
        "temperature": 0.8,
        "max_chars": 256,
    },
    timeout=(5, capabilities["request_timeout_seconds"] + 30),
)
if response.status_code != 200:
    raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
if response.headers.get("Content-Type", "").split(";", 1)[0] != "audio/wav":
    raise RuntimeError("Server không trả WAV như yêu cầu.")
if not response.content:
    raise RuntimeError("Audio rỗng.")

Path("speech.wav").write_bytes(response.content)
print("Đã lưu speech.wav; request:", response.headers.get("X-Request-Id"))
```

Ví dụ lưu toàn bộ response trong RAM; khi tích hợp request audio lớn, có thể
đọc response bằng `iter_content` vào file tạm, rồi đổi tên khi tải hoàn tất.
Timeout của client không thay đổi timeout của server hoặc tunnel.

## 7. Giao diện tương thích OpenAI

Với checkpoint local trong notebook, **bắt buộc gửi `stream:false`**. Endpoint
OpenAI mặc định bật streaming, trong khi các profile Alan/Đạt Phi hiện tắt nó.

```http
POST /v1/audio/speech
Authorization: Bearer YOUR_API_KEY
Content-Type: application/json
```

```json
{
  "model": "MODEL_ID_FROM_V1_MODELS",
  "input": "Xin chào từ giao diện tương thích OpenAI.",
  "voice": "Alan",
  "response_format": "wav",
  "stream": false,
  "temperature": 0.8,
  "max_chars": 256
}
```

Lấy model ID từ `/v1/models`, trường `data[0].id`. Model thực tế do server chọn
khi startup; trường `model` trong request không nạp checkpoint khác.

Khác biệt cần nhớ:

| `/v1/tts` | `/v1/audio/speech` với `stream:false` |
|---|---|
| Văn bản là `text` | Văn bản là `input` |
| Định dạng là `format` | Định dạng là `response_format` |
| MP3/WAV/FLAC | WAV/PCM |
| Có `rate`, `volume`, `pitch` | `speed` và `instructions` được nhận nhưng bỏ qua |
| Luôn trả file hoàn chỉnh | Cần gửi `stream:false` |

Để dễ lưu và phát audio, dùng WAV. PCM là dữ liệu mẫu s16le mono không có header;
cần biết `sample_rate`, mặc định 48.000 Hz. Cân biên độ tự động cũng áp dụng cho
OpenAI `stream:false`; streaming trực tiếp không đo peak toàn bản ghi.

## 8. Đăng ký giọng bằng mẫu audio

Trước tiên kiểm tra `voice_cloning_supported` trong capability. Các checkpoint
local hiện **không cho upload để clone giọng**; vẫn dùng được các preset SDK
và giọng đi kèm như Web.

Trên model gốc có bật cloning, gửi multipart tới `POST /v1/voices` với `name`,
`file` và tùy chọn `denoise`, `description`, `locale`, `gender`. File tối đa
20 MiB; hỗ trợ WAV/MP3/FLAC/OGG/M4A. Chuẩn bị mẫu sạch khoảng 3–8 giây.
Lấy ID trả về (dạng `usr_...` khi bật profile Voice-Pro) để dùng làm `voice`.
Không ghi đè tên/alias của preset có sẵn.

## 9. Giới hạn và xử lý lỗi

Luôn đọc `/v1/tts/capabilities` trên instance đang dùng:

| Giới hạn | Server mặc định | Notebook Colab hiện tại |
|---|---|---|
| Văn bản / request | 20.000 Unicode code point | 20.000 |
| JSON body | 262.144 byte (256 KiB) | 256 KiB |
| Timeout xử lý | 300 giây | 90 giây |
| Thời lượng audio tối đa | 600 giây | 90 giây |
| Dung lượng file tối đa | 64 MiB | 64 MiB |

Proxy/tunnel có thể timeout trước API. Với văn bản dài, chia thành nhiều request
ngắn và ghép audio ở ứng dụng. Không gửi SSML; API nhận plain text. Các profile
local chạy inference tuần tự; gửi nhiều request song song không đồng nghĩa model
xử lý cùng lúc.

| HTTP | Ý nghĩa thường gặp | Cách xử lý |
|---|---|---|
| 400 | JSON/tham số sai; streaming hoặc cloning không được hỗ trợ | Kiểm tra kiểu, phạm vi và capability |
| 401 | Thiếu hoặc sai API key | Kiểm tra Bearer key |
| 404 | Không có voice ID; route Voice-Pro chưa bật | Lấy lại `/v1/voices`, kiểm tra cấu hình server |
| 406 | `Accept` không khớp format | Đổi header hoặc bỏ `Accept` |
| 413 | Vượt giới hạn text/body/audio/file | Chia request ngắn hơn |
| 415 | Sai Content-Type | Dùng `application/json` cho `/v1/tts` |
| 429 | Hết chỗ xử lý hoặc hàng đợi | Chờ theo `Retry-After`, giảm số request đồng thời |
| 500 | Tổng hợp hoặc encode audio thất bại | Ghi request ID, kiểm tra log server |
| 503 | Engine, bộ encode hoặc storage không sẵn sàng | Kiểm tra `/health` và log |
| 504 | Quá thời gian xử lý | Chia text ngắn hơn, kiểm tra tải và timeout |

Lỗi từ `/v1/tts` có dạng:

```json
{
  "error": {
    "code": "voice_not_found",
    "type": "invalid_request_error",
    "message": "The requested voice does not exist.",
    "param": "voice",
    "request_id": "tts_example"
  }
}
```

Lỗi từ proxy có thể là HTML; các route OpenAI có thể có schema lỗi khác.
Kiểm tra HTTP status và Content-Type trước khi ghi thành file audio. Khi retry
lỗi mạng, `429` hoặc `5xx`, dùng backoff và giới hạn số lần; retry có thể tạo lại
audio khác và không có bảo đảm exactly-once.

## 10. Tài liệu liên quan

- [Chạy server và kết nối Voice-Pro](voice-pro-api.vi.md).
- [Danh sách backbone và checkpoint local](backbones.vi.md).
- [Notebook và cấu hình Colab](colab-api.vi.md).
- [OpenAPI cho giao diện Voice-Pro](openapi.voice-pro.yaml).
