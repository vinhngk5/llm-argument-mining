# Hướng dẫn tự khởi chạy ArguScore + Ollama trên Colab GPU

Kiến trúc khi chạy:

```mermaid
flowchart LR
    A["Trình duyệt<br/>http://127.0.0.1:8765"] --> B["Web App ArguScore<br/>(FastAPI, máy local, CPU)"]
    B -- "HTTPS /v1/chat/completions" --> C["Tunnel<br/>(trycloudflare.com / lhr.life)"]
    C --> D["Ollama server :11434<br/>(Colab T4 GPU, qwen2.5:7b-instruct)"]
```

- **Máy local** chỉ chạy Web App (nhẹ, CPU).
- **Colab GPU** chạy mô hình LLM bằng Ollama, mở ra Internet qua tunnel HTTPS.

---

## 0. Chuẩn bị (chỉ làm 1 lần)

```bash
cd ~/Workspace/Project/llm-argument-mining
git checkout feat/llm-aes

# Colab CLI (đã cài sẵn ở ~/.local/bin/colab). Nếu máy mới:
uv tool install google-colab-cli

# Kiểm tra đăng nhập Colab CLI (lần đầu sẽ mở trình duyệt để đăng nhập Google)
colab sessions
```

---

## Cách A — Dùng Colab CLI từ terminal (khuyên dùng)

### A1. Tạo máy Colab GPU

```bash
colab new -s arguscore-ollama --gpu T4
```

> Nếu báo lỗi `400` → tài khoản hết quota GPU, thử lại sau hoặc dùng `--gpu L4`.

### A2. Chạy notebook (cài Ollama → tải model → mở tunnel)

```bash
colab exec -s arguscore-ollama --timeout 1200 -f notebooks/colab_ollama_server.ipynb
```

- Lần đầu mất khoảng **3–4 phút** (tải model 45s + nạp vào GPU ~2 phút).
- Luôn giữ `--timeout 1200`, nếu không CLI sẽ báo `no message from the kernel for 30s`.
- Cuối cùng sẽ in ra khung như sau — **copy lại 2 dòng này**:

```
======================================================================
DÁN VÀO BẢNG ⚙ LLM Settings TRÊN ARGUSCORE:
Base URL : https://xxxx-xxxx-xxxx.trycloudflare.com/v1
Model ID : qwen2.5:7b-instruct
API Key  : (để trống)
======================================================================
```

> Lệnh `colab exec` kết thúc nhưng **Ollama và tunnel vẫn chạy nền trên Colab** cho đến khi bạn `colab stop`.
> Có thể bỏ file `notebooks/colab_ollama_server_output.ipynb` được sinh ra (không cần commit).

### A3. Kiểm tra tunnel từ máy local (tùy chọn)

```bash
curl -s https://xxxx-xxxx-xxxx.trycloudflare.com/v1/models
# → {"object":"list","data":[{"id":"qwen2.5:7b-instruct",...}]}
```

---

## Cách B — Dùng giao diện Colab trên trình duyệt

1. Mở https://colab.research.google.com → `File → Upload notebook` → chọn `notebooks/colab_ollama_server.ipynb`.
2. `Runtime → Change runtime type → T4 GPU` → Save.
3. `Runtime → Run all` (Ctrl+F9). Chờ cell 5 in ra `Base URL` và `Model ID`.
4. Giữ tab Colab mở trong lúc test (đóng tab lâu, Colab có thể ngắt runtime).

---

## 1. Khởi động Web App trên máy local

Mở một terminal mới:

```bash
cd ~/Workspace/Project/llm-argument-mining
PYTHONPATH=src .venv/bin/uvicorn llm_aes.web.app:app --host 127.0.0.1 --port 8765
```

> Nếu báo cổng đã bị chiếm: `fuser -k 8765/tcp` rồi chạy lại.

Mở trình duyệt: **http://127.0.0.1:8765** → nhấn **Ctrl+Shift+R** (xóa cache giao diện cũ).

## 2. Kết nối LLM

1. Bấm **⚙ LLM Settings** (góc phải trên).
2. Điền:

   | Trường | Giá trị |
   |---|---|
   | Base URL | URL in ra ở bước A2, **có đuôi `/v1`** |
   | Model | `qwen2.5:7b-instruct` (**không** phải `Qwen/Qwen2.5-7B-Instruct`) |
   | API Key | để trống |
   | Pipeline | `pure_llm_2step` |

3. Bấm **Test Connection** → phải thấy `qwen2.5:7b-instruct` trong danh sách → **Save & Apply**.
4. Badge trên header chuyển sang **● Ready · pure_llm_2step**.

> Settings được lưu ở `.llm_aes_settings.json`. Mỗi lần mở tunnel mới URL sẽ **đổi**, nhớ cập nhật lại Base URL.

## 3. Chấm thử

1. Dán bài luận vào ô bên trái → **Submit for scoring**.
2. Thời gian: bài ngắn ~15s, bài ~450 từ ~30–40s.
3. Kết quả: bên phải là điểm tổng + rubric + feedback + latency từng bước; bên trái các câu được tô màu theo vai trò lập luận, rê chuột vào để xem loại span và mức hiệu quả.

---

## 4. Tắt toàn bộ khi xong (quan trọng)

```bash
# Tắt máy Colab (Ollama + tunnel tắt theo) — tránh tốn compute units
colab stop -s arguscore-ollama
colab sessions            # phải in: No active sessions found on server.

# Tắt Web App local: Ctrl+C ở terminal uvicorn, hoặc:
fuser -k 8765/tcp
```

Nếu dùng Cách B: trên Colab chọn `Runtime → Disconnect and delete runtime`.

---

## 5. Xử lý lỗi thường gặp

| Hiện tượng trên giao diện | Nguyên nhân | Cách xử lý |
|---|---|---|
| `LLM Not Configured` / HTTP 503 ngay lập tức | Chưa điền Base URL | Làm bước 2 |
| `HTTP 404 ... model ... not found` | Sai tên model | Dùng đúng `qwen2.5:7b-instruct` (Test Connection để xem tên) |
| `HTTP 502` / `HTTP 530` / `Could not reach LLM server` | Tunnel chết hoặc URL cũ | Mở lại tunnel (mục dưới) và cập nhật Base URL |
| `quick tunnel provisioning failed with status 429` | Cloudflare chặn IP Colab | Notebook tự chuyển sang localhost.run; hoặc đặt `TUNNEL_PROVIDER = "ngrok"` + `NGROK_TOKEN` |
| `requests to your tunnel have been slowed` | localhost.run free bị bóp băng thông | Đổi sang `cloudflared` hoặc `ngrok` |
| Timeout khi chấm bài rất dài | Cloudflare cắt request > ~100s | Dùng ngrok, hoặc model nhỏ hơn (`qwen2.5:3b-instruct`) |
| `colab exec` báo `no message from the kernel for 30s` | Thiếu `--timeout` | Thêm `--timeout 1200` |

### Mở lại riêng tunnel (Ollama vẫn đang chạy)

Chạy lại notebook — Ollama đã chạy và model đã tải nên chỉ mất vài giây cho các cell 1–4, cell 5 sẽ tạo tunnel mới:

```bash
colab exec -s arguscore-ollama --timeout 1200 -f notebooks/colab_ollama_server.ipynb
```

### Đổi model

Sửa `OLLAMA_MODEL` trong cell 2 của notebook (ví dụ `qwen3:4b`, `qwen2.5:3b-instruct`), chạy lại, rồi cập nhật trường **Model** trong ⚙ LLM Settings cho khớp.
