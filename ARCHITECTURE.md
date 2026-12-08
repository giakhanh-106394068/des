# Kiến trúc Fable Robot + Edge VLM

Tài liệu này mô tả kiến trúc hệ thống: phần mô phỏng đã có trong repo và phần mở rộng edge VLM trên Arduino UNO Q.
Cách cài/chạy xem `README.md`; quy tắc làm việc xem `AGENT.MD`.

**Trạng thái (08/12/2026):** phía PC (mô phỏng → planning → safety → controller) đã có code. Phần board đã có code
và đã chạy thử **trên PC x86**: service HTTP, perception, gọi llama-server với SmolVLM thật, benchmark giai đoạn A
(`edge/`, `scripts/vlm_stage_a.py`). **Chưa chạy gì trên board**: mọi số đo trong tài liệu này là của PC, chưa có
latency/RAM của board. Phía PC đã có client (`runtime/edge_client.py`) và nút chạy VLM trong web UI, trên laptop hoặc
UNO Q. Popup kết quả chạy tiếp plan một bước: lập kế hoạch với pose khối do perception đo rồi thực thi qua validator
(mục 8). Chưa có executor nhiều bước (mục 10).

## 1. Mục tiêu

UR3e trong MuJoCo nhận một câu lệnh ngôn ngữ cùng ảnh camera. Arduino UNO Q (Qualcomm QRB2210, Debian) chạy VLM và
perception tại chỗ, không dùng cloud. PC chạy mô phỏng, IK, motion planning, safety và thực thi.

Câu hỏi cần trả lời: một VLM ~500M tham số trên board edge có đủ để lập task plan cho robot không, với latency và
RAM bao nhiêu, và tỉ lệ thành công đầu-cuối là bao nhiêu.

| Phase | Nội dung | Trạng thái |
|---|---|---|
| 1. Edge VLM runtime | llama.cpp + SmolVLM-500M trên UNO Q, benchmark | Script trong `edge/setup/` đã chạy trên PC x86; **chưa chạy trên board** |
| 2. Communication | Service HTTP trên board, client trên PC | Một phần: `edge/server.py` + `runtime/edge_client.py` có test; web UI gọi service trên laptop (đã chạy với SmolVLM và LFM2.5-VL thật) hoặc UNO Q (**chưa thử**, chưa có board) |
| 3. MuJoCo env | UR3e, 2F-85, camera RGB và RGB-D, khối, ô thả | **Đã có**: scene `rgb_sorting_table`, `rgb_sorting_wall`, ... |
| 4. Skill library | IK analytic/numerical, A*, RRT, expert gắp-thả 8 giai đoạn | **Đã có** |
| 5. Task integration | Kiểm tra task plan, executor nhiều bước | Một phần: `ground_command` kiểm màu/ô, `tasks/plan.py` có plan chuẩn để chấm điểm; web UI chạy plan một bước với đích từ perception (`plan_vlm`); chưa có executor nhiều bước |
| 6. Closed loop | Kiểm tra kết quả, recovery, replan | Một phần: expert lập lại giai đoạn sau STOP; chưa có vòng chụp lại → hỏi lại board |
| 7. Benchmark | Accuracy, latency, success rate | Một phần: `summary.json` của expert; `scripts/vlm_stage_a.py` (task plan); perception đo bằng test; chưa có success rate đầu-cuối |

## 2. Phân chia PC / board

| UNO Q (Linux trên QRB2210) | PC (Ubuntu) |
|---|---|
| **VLM**: llama-server + SmolVLM, chỉ nghe `127.0.0.1`. Ảnh + câu lệnh → task plan JSON (khối màu nào, ô nào, thứ tự) | **Mô phỏng MuJoCo**: vật lý, render RGB/depth (sau này: UR3e và camera thật) |
| **Perception**: mask theo màu + depth → pose khối trong hệ `world` | **Client**: gửi ảnh, depth, intrinsics, `world_T_cam`, câu lệnh |
| **Service edge**: nhận request, gọi perception và llama-server, gộp kết quả | **Kiểm tra task plan** theo cảnh |
| | **IK + motion planning** (A*/RRT, kiểm tra va chạm, tham số hóa thời gian) |
| | **SafetyValidator, ActionQueue, controller, executor nhiều bước** |
| | **Kiểm tra kết quả, replan, web UI, log, benchmark** |

Nguyên tắc:

1. **VLM không nằm trong vòng điều khiển.** Vòng điều khiển 25 Hz chạy trên PC. Board trả kết quả chậm chỉ làm
   robot chờ lâu hơn, không làm mất an toàn.
2. **VLM quyết định *cái gì*, hình học quyết định *ở đâu*.** Không dùng tọa độ do VLM sinh ra: khối chỉ 35 × 40 mm,
   cần sai số vài mm.
3. **IK đi cùng motion planning trên PC.** Planner gọi IK ngay trong vòng tìm đường
   (`self.kin.inverse` ở `planning/cartesian.py`); tách IK sang board thì mỗi lần gọi IK phải qua mạng.
4. **Safety độc lập, ở phía thực thi.** Mọi action, kể cả từ plan dựa trên kết quả của board, đều qua
   `SafetyValidator`; action không hợp lệ bị từ chối, không bị clip.
5. **Board không cần MuJoCo hay FK.** PC gửi sẵn pose camera. Với robot thật, PC tính pose này bằng
   FK cộng hand-eye calibration.

## 3. Hiện trạng phía PC

Cấu trúc thư mục xem `README.md`. Luồng dữ liệu của một episode:

```
config.yaml + configs/  ──►  RunConfig (config.py: từ chối khóa lạ và tổ hợp không hợp lệ)
                                   │
Environment (simulation/environment.py) dựng một lần:
  MuJoCoSimulator · MuJoCoRobot · Gripper · CameraRig · Task · Kinematics · CollisionChecker · Planner · Controller
                                   │
run_episode (runtime/inference.py), mỗi bước điều khiển:
  env.reset(seed, instruction|color|drop_zone|layout)        ← luôn reset ở đầu episode
  observe() ─► validate_observation ─► ActionQueue.next_action ─► Policy.predict_action_chunk(obs)   (gọi đồng bộ)
            ─► SafetyValidator.check(action) ─► env.step(action) ─► task.evaluate()
```

- **Policy contract** (`policies/base.py`): `predict_action_chunk(obs)` trả về chunk action tuyệt đối
  `[q1..q6, gripper]`, dài 1..`chunk_size` (50); queue chạy `execution_horizon` (10) action rồi hỏi lại.
- **Expert gắp-thả** (`policies/pick_place_expert.py`): 8 giai đoạn `pre-grasp → descend → close → lift →
  transfer → lower → open → retreat`. Mỗi giai đoạn được lập từ state đo được sau giai đoạn trước. Đích lấy từ
  `self.target = env.task`, là pose thật của khối trong mô phỏng (đặc quyền).
- **Câu lệnh** (`tasks/language.py`): `read_instruction` chỉ nhận câu khớp nguyên văn một mẫu, ví dụ
  "Pick up the {color} block and place it in the {zone} zone". `ground_command` kiểm màu/ô có trong cảnh. Mỗi
  episode chỉ có **một** khối đích và **một** ô thả (`BlockCommand`).
- **Web UI** (`webui/session.py`): một thread sở hữu `Environment`. Lệnh "plan" chạy thử toàn bộ chuỗi gắp-thả
  một cách đồng bộ trong thread đó. Lệnh "execute" từ chối plan nếu robot hoặc khối đã dịch chuyển kể từ lúc lập.

## 4. Luồng một lần thực hiện (thiết kế)

```
PC                                                     UNO Q
1  đưa tay về tư thế quan sát (home)
2  render eih: RGB + depth; K, world_T_cam cùng thời điểm
3  POST /v1/plan  ───────────────────────────────────►  4  giải mã, kiểm input
                                                        5a perception: khối → pose trong world
                                                        5b llama-server: ảnh + câu lệnh → task plan (JSON schema)
   ◄────────────────────────────────────────────────  6  plan + objects + timings
7  kiểm tra plan với cảnh và với các khối board thấy
8  với mỗi bước:
     (từ bước 2) chụp lại → POST /v1/perceive (không gọi VLM) → pose khối mới
     đích ước lượng → expert gắp-thả (IK + A*/RRT) → SafetyValidator → controller
     kiểm tra bước; lệch hoặc thất bại → replan (giới hạn số lần) hoặc hủy
```

VLM chỉ chạy một lần cho cả plan. Trước mỗi bước sau đó, board chỉ chạy lại perception (nhanh): việc thả khối
trước có thể làm xê dịch các khối còn lại.

## 5. Giao tiếp PC ↔ board (v0, `edge/server.py`)

**Transport:** HTTP/1.1 trên TCP. Service edge nghe `127.0.0.1:8090` trên board; llama-server nghe `127.0.0.1:8080`
và không ra ngoài board. Đường vật lý, chọn một:

- `adb forward tcp:8090 tcp:8090` qua cáp USB-C: không cần Wi-Fi, không mở cổng ra LAN. Khuyến nghị khi phát triển
  (cần thử trên board).
- SSH tunnel qua Wi-Fi: `ssh -N -L 8090:127.0.0.1:8090 arduino@<ip>`.
- LAN trực tiếp (`0.0.0.0`): chỉ trong mạng tin cậy, cần thêm xác thực nếu dùng lâu dài.

Không dùng UART thuần: riêng depth 320 × 240 đã 154 KB chưa nén, mất ~13 s ở 115200 baud; và phải tự viết đóng khung, CRC, timeout, ghép
request/response. UART trên UNO Q để dành cho giao tiếp Linux ↔ STM32.

| Endpoint | Làm gì |
|---|---|
| `GET /health` | `{"status": "ok", "busy": false, "api_version": "0", "prompt_version": "v5"}`; 503 khi llama-server không trả lời |
| `POST /v1/plan` | Perception + VLM: task plan và pose các khối |
| `POST /v1/perceive` | Chỉ perception: pose các khối |

**Request** (`multipart/form-data`, ảnh gửi dạng binary, không base64):

- `rgb`: PNG. Không dùng JPEG: nén màu của JPEG làm nhòe biên khối nhỏ, ảnh hưởng ngưỡng màu.
- `depth`: PNG 16-bit, cùng lưới pixel với `rgb`. Bắt buộc; không bao giờ nén có mất mát.
- `meta`: JSON

```json
{
  "api_version": "0",
  "request_id": "b2c1…",
  "instruction": "Pick up the red block and place it in the green zone",
  "captured_at_s": 12.34,
  "camera": {"key": "eih", "width": 320, "height": 240, "fx": 308.6, "fy": 308.6, "cx": 160, "cy": 120,
             "depth_unit_m": 0.001, "world_T_cam": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]},
  "scene": {"colors": ["red", "green", "blue"], "zones": ["red", "green", "blue"],
            "block_size_m": [0.035, 0.040, 0.035], "surface_z_m": 0.0}
}
```

Các giá trị số trong ví dụ chỉ để minh họa; PC lấy chúng từ `CameraRig.describe()` / `intrinsics()`,
`CameraRig.optical_pose("eih", "rgb")` và profile scene/robot.

**Response 200:**

```json
{
  "api_version": "0",
  "request_id": "b2c1…",
  "frame": "world",
  "plan": {"steps": [{"color": "red", "zone": "green"}]},
  "objects": [{"color": "red", "position_m": [-0.449, 0.093, 0.0175], "yaw_rad": 0.54, "pixels": 812,
               "top_pixels": 560, "extent_m": [0.035, 0.040], "color_share": 0.97}],
  "timings_ms": {"decode": 0, "perception": 0, "vlm": 0, "vlm_server": {"prompt_n": 0, "prompt_ms": 0,
                 "predicted_n": 0, "predicted_ms": 0}, "total": 0},
  "model": {"prompt_version": "v5", "usage": {"prompt_tokens": 0, "completion_tokens": 0}}
}
```

- `vlm` là thời gian chờ llama-server; `vlm_server` là trường `timings` do llama-server trả về.
- `model` của service chưa có tên file model và bản build llama.cpp, vì alias `edge-vlm` giống nhau cho mọi model.
  `scripts/vlm_stage_a.py` lấy hai thông tin này từ `GET /props` của llama-server (`model_path`, `build_info`).
- `/v1/perceive` trả về như trên nhưng không có `plan`, `model` và thời gian của VLM.

**Lỗi:**

- `400`: input sai: thiếu phần, ảnh không phải PNG, depth không phải 16-bit, sai kích thước, `world_T_cam` không
  phải phép biến đổi cứng, câu lệnh của `/v1/plan` không phải tiếng Anh (có ký tự ngoài ASCII).
- `413`: request lớn hơn 16 MiB.
- `422`: VLM không cho ra plan hợp lệ.
- `502`: llama-server lỗi.
- `503`: đang bận. Mỗi lúc chỉ một request, không xếp hàng.
- `504`: VLM quá thời gian (`EDGE_VLM_TIMEOUT_S`, mặc định 120 s).

Thân lỗi: `{"request_id", "error"}`.

## 6. Hệ tọa độ và dữ liệu

- `world` là hệ base của bộ điều khiển UR, đơn vị m, rad; quaternion wxyz (`types.py`, `AGENT.MD`). Mặt bàn ở
  `surface_height_m` (hiện bằng 0).
- Camera dùng hệ quang học OpenCV (x phải, y xuống, z phía trước). `CameraRig.optical_pose(key, stream)` trả về
  `world_T_cam` (4×4). `intrinsics(fovy, w, h)` trả về `fx = fy`, tâm ảnh ở giữa.
- Depth: `uint16`, đơn vị `unit_m` (mặc định 1 mm), 0 = không hợp lệ, căn theo ảnh màu (`aligned_to_colour: true`)
  nên dùng chung K với RGB. Nhiễu 1% có seed (`cameras.reset(seed)`), nên kết quả tái lập được.
- Camera eih gắn trên tay: `world_T_cam` phụ thuộc góc khớp, phải lấy cùng thời điểm với ảnh
  (`Observation.timestamp`). Extrinsics trong config hiện là giá trị tạm, chưa hiệu chuẩn; trong mô phỏng thì
  chính xác tuyệt đối.
- Hai camera dùng chung `width × height` (`CameraRigProfile`): tăng độ phân giải cho VLM là tăng chi phí render cả hai.
- **Đã kiểm bằng render (seed 42, 320 × 240):**
  - e2h: mỗi khối chỉ khoảng 10 px, quá nhỏ cho VLM.
  - eih ở tư thế home: nhìn gần từ trên xuống, thấy rõ cả 3 khối (khoảng 30–40 px); hai ngón kẹp che hai góc trên.

  Theo comment ở `configs/robots/ur3e.yaml`, vùng sinh khối được chọn để eih thấy từ home; mình chưa kiểm tra điều
  này với mọi seed. Ô thả (`place_y` 0,12–0,28 m) có thể nằm ngoài khung hình của eih: vị trí ô lấy từ config (bản đồ
  tĩnh), không lấy từ perception.
  → **Dùng eih ở tư thế home cho cả perception lẫn VLM.**

## 7. Perception (board)

Code ở `edge/perception.py`. Chỉ dùng numpy, không dùng MuJoCo/OpenCV, để cùng một code chạy trên board và chạy được
trong pytest trên PC; Pillow chỉ dùng trong `server.py` để giải mã PNG.

1. Back-project mọi pixel có depth hợp lệ bằng K ra hệ camera, rồi đổi sang `world` bằng `world_T_cam`.
2. Giữ các điểm cao hơn mặt bàn từ 8 mm đến chiều cao khối + 20 mm. Mặt bàn và ô thả phẳng nằm dưới dải này; ngón
   kẹp gần camera eih nằm trên. Không cần mask riêng cho ngón kẹp: trên 100 cảnh đo không có phát hiện thừa.
3. Tách thành các blob liên thông 8 lân cận trên ảnh; bỏ blob dưới 30 pixel.
4. Gán màu theo đa số phiếu hue trong blob (S ≥ 0,35, lệch hue ≤ 25°). Không màu nào chiếm quá 50% thì là
   `unknown`. Hue của đỏ, xanh lá, xanh dương đo từ ảnh render; cam, vàng, tím chưa đo. Camera thật phải đo lại.
5. Mặt trên: các điểm cách độ cao mặt trên khối dưới 4 mm. Dưới 30 điểm (khối bị che, chỉ thấy mặt bên) thì không
   trả về khối đó, không đoán vị trí.
6. Tìm hình chữ nhật có diện tích nhỏ nhất chứa các điểm mặt trên, quét góc mỗi bước 1°, cắt 2% điểm ở hai đầu
   mỗi trục.
   - Tâm xy là tâm hình chữ nhật, không phải trung bình các điểm: mặt bên phía camera kéo trung bình lệch về một cạnh.
   - z = trung vị độ cao mặt trên − ½ chiều cao khối.
   - Yaw là hướng cạnh ngắn, trong [−π/2, π/2).
7. Output: `color`, `position_m`, `yaw_rad`, `pixels`, `top_pixels`, `extent_m`, `color_share`.

**Đo trên mô phỏng** (`rgb_sorting_table`, seed 0–99, eih ở home, 320 × 240, depth nhiễu 1%):

| Chỉ số | Kết quả |
|---|---|
| Tìm đủ khối, đúng màu | 300/300 khối; không cảnh nào thừa hoặc thiếu khối |
| Sai số xy | trung bình 1,84 mm, p95 2,70 mm, max 3,37 mm |
| Sai số z | max 0,61 mm |
| Sai số yaw (mod 90°) | p50 2,1°, p95 5,0°, max 6,6° |
| Nhầm cạnh 35/40 mm (lệch 90°) | 10/300 khối (3,3%) |
| Thời gian, PC i7-9850H | p50 79 ms, max 86 ms; trên board chưa đo |

So với pose thật chỉ để chấm điểm; ground truth không đưa vào executor, theo quy ước của `Observation.extras`.
Test: `tests/test_edge_perception.py` (5 seed, có biên an toàn so với số đo trên).

## 8. Task plan và thực thi trên PC

Schema được sinh theo từng request từ `scene.colors` và `scene.zones`, gửi cho llama-server qua `response_format`
(json_schema) để grammar ép output (`edge/task_planner.py`). Với llama.cpp commit `5e070c0`, mọi output đều là JSON
đúng schema (xem kết quả giai đoạn A bên dưới):

```json
{"type": "object", "additionalProperties": false, "required": ["steps"],
 "properties": {"steps": {"type": "array", "minItems": 1, "maxItems": 3,
   "items": {"type": "object", "additionalProperties": false, "required": ["color", "zone"],
             "properties": {"color": {"enum": ["red", "green", "blue"]},
                            "zone": {"enum": ["red", "green", "blue"]}}}}}}
```

Schema chỉ bảo đảm cú pháp. PC còn kiểm: màu và ô có trong cảnh (theo luật của `ground_command`), màu có trong
`objects` mà board thấy, không lặp màu. Sai thì hủy, không chạy một phần.

Executor chạy lần lượt từng bước:

1. Lấy pose khối: bước đầu dùng kết quả của `/v1/plan`, các bước sau gọi `/v1/perceive`.
2. Tính đích ước lượng: pre-grasp từ `BlockTask.pregrasp_poses_at(pose)`, tâm ô thả từ config.
3. Chạy expert gắp-thả với đích ước lượng qua `ActionQueue` + `SafetyValidator`, như hiện nay.
4. Kiểm tra bước (sau này bằng perception; trong mô phỏng chấm thêm bằng ground truth). Lỗi thì replan, giới hạn số
   lần, rồi hủy.

**Vị trí code:**

| Thành phần | Vị trí | Trạng thái |
|---|---|---|
| Service, perception, gọi llama-server | `edge/server.py`, `edge/perception.py`, `edge/task_planner.py` | **Đã có**, test trên PC. Gói riêng, không import `fable_robot`/MuJoCo |
| Plan chuẩn + chấm điểm (giai đoạn A) | `src/fable_robot/tasks/plan.py` | **Đã có**: dùng `read_instruction` làm baseline |
| Benchmark task plan | `scripts/vlm_stage_a.py` | **Đã có**: gọi thẳng llama-server |
| HTTP client của PC | `src/fable_robot/runtime/edge_client.py` | **Đã có**: stdlib `urllib` + numpy + Pillow; mọi lỗi (không kết nối, timeout, HTTP 4xx/5xx, reply sai dạng) thành `EdgeClientError` |
| Gọi VLM từ web UI | `webui/session.py` (`vlm_plan`), `static/app.js` (popup) | **Đã có**: chọn laptop hoặc UNO Q; worker gửi request, mô phỏng vẫn chạy; popup hiện câu trả lời VLM và chuỗi khối kỹ năng sinh từ nó: phát hiện vật → tiếp cận vật (motion plan) → gắp vật → tới điểm thả (motion plan) → thả vật → về home |
| Chạy plan một bước từ web UI | `webui/session.py` (`plan_vlm`, `execute_plan`), `tasks/blocks.py` (`PerceivedTarget`) | **Đã có**: người dùng bấm Lập kế hoạch rồi Thực thi. Khối và ô theo VLM; đích gắp là pose perception, tâm ô từ config; expert chạy thử cả chuỗi trong mô phỏng, rồi thực thi đúng chuỗi action đó qua validator. Mỗi stage của expert thuộc một khối kỹ năng (`PICK_PLACE_SKILLS`); telemetry báo khối đang lập kế hoạch/thực thi và khối gây lỗi. Chỉ từ cảnh vừa reset (khối còn ở chỗ reset đặt) |
| Tự khởi động service trên laptop | `src/fable_robot/runtime/edge_local.py` | **Đã có**: llama-server + service edge là tiến trình con của web UI, log trong thư mục run |
| Kiểm tra plan với cảnh và `objects` | `_vlm_review` trong `webui/session.py` | Một phần, chỉ để hiển thị: màu/ô có trong cảnh, khối được nhìn thấy, không lặp khối, cảnh đổi từ lúc chụp, so với cách đọc theo luật (`baseline_plan`). Executor sẽ cần bản dùng chung, ví dụ trong `tasks/plan.py` |
| Executor nhiều bước | `src/fable_robot/runtime/executor.py` (đề xuất) | Chưa có. Bên trên vòng episode hiện có |
| Cấu hình host/port/timeout | `configs/webui.yaml`: `vlm_laptop_url`, `vlm_board_url`, `vlm_timeout_s`, `vlm_laptop_*` | **Đã có**: loader chỉ nhận URL `http://host:port`; tự khởi động chỉ với URL loopback |

### Kết quả giai đoạn A trên PC (chưa phải board)

Câu gắp-thả một bước tiếng Anh (mục 11), prompt v5.

Cấu hình đo:

- Model: SmolVLM-500M-Instruct Q8_0 + mmproj Q8_0 (ggml-org); LFM2.5-VL-450M Q8_0 + mmproj Q8_0 (LiquidAI).
- llama.cpp `b13094-5e070c036` (commit `5e070c0360bf0e32d2d2c4c8ff4f360f6dd2a566`), PC i7-9850H, `THREADS=4`,
  `CTX=2048`.
- `temperature` 0, `max_tokens` 128, ép JSON schema.
- Dữ liệu: 20 cảnh `rgb_sorting_table`, seed 2000–2019, ảnh eih 320 × 240; mỗi cảnh 3 câu khác nhau, tổng 60 câu.
  Cả hai model chạy trên cùng dataset `outputs/runs/20261208-195055_vlm_stage_a/dataset`.

| Model | Đúng | Ảnh mới: latency p50 / p95 | Ảnh mới: token prompt (thời gian) | Token ra | Kết quả |
|---|---|---|---|---|---|
| SmolVLM-500M Q8_0 | 51/60 (85%) | 4,28 / 4,50 s | 149 (3,8 s) | 15 | `outputs/runs/20261208-195055_vlm_stage_a` |
| **LFM2.5-VL-450M Q8_0** | **60/60 (100%)** | **1,41 / 1,44 s** | 202 (1,0 s) | 16 | `outputs/runs/20261208-195303_vlm_stage_a` |

- "Ảnh mới": 19 request mà ảnh khác với request ngay trước, đúng như khi robot gửi một khung hình mới. Hai
  `summary.json` trên được ghi trước khi script tách hai nhóm; số trong bảng tính lại từ `results.jsonl` bằng
  `summarize` hiện tại.
- Câu thứ 2 và 3 của cùng cảnh dùng lại ảnh: SmolVLM lấy cả phần ảnh từ KV cache nên chỉ mất 0,56 s; LFM vẫn
  1,40 s. Con số này không phản ánh lúc chạy thật.
- Mọi output đều là JSON hợp lệ và đúng một bước. 9 câu sai của SmolVLM đều là nhầm màu hoặc nhầm ô.
- **KV cache với LFM:** `cached_tokens` gần bằng 0 ở mọi request, kể cả khi đặt
  `LLAMA_ARG_CHECKPOINT_MIN_SPACING_NT=0` để llama-server được tạo context checkpoint. Giả thuyết, chưa kiểm: LFM2
  là kiến trúc lai (tích chập + attention), nên trạng thái không quay về được một prefix. Dù vậy, với ảnh mới LFM
  vẫn nhanh hơn SmolVLM trên PC, vì phần tốn thời gian là xử lý ảnh, không phải phần prompt cố định.
- Prompt v1–v4 (còn câu tiếng Việt và câu "xếp hết") đã bỏ. Dataset cũ bị `scripts/vlm_stage_a.py` từ chối.

**Kết luận tạm:** trên PC, LFM2.5-VL-450M tốt hơn SmolVLM-500M ở cả độ chính xác (100% so với 85%) và latency với
ảnh mới (1,4 s so với 4,3 s). Tỉ lệ latency trên Cortex-A53 có thể khác; cần đo trên board trước khi chốt model.

## 9. Thời gian và lỗi

$$T = T_{\text{truyền}} + T_{\text{perception}} + T_{\text{vision}} + T_{\text{prefill}} + n_{\text{out}} \cdot t_{\text{token}}$$

- **Không có đảm bảo cứng.** Debian không phải RTOS; nhiệt độ có thể làm hạ xung CPU; model mmap đọc nguội từ eMMC.
  Cam kết ở dạng thống kê: p50/p95/p99/max trên ≥ 100 request liên tiếp, tách lần chạy nguội và đã warm-up, ghi
  riêng từng thành phần cùng nhiệt độ và xung CPU.
- **Chặn trên:**
  - `maxItems` cộng `enum` làm JSON hợp lệ dài nhất có độ dài hữu hạn: đếm bằng `/tokenize` rồi đặt `max_tokens`.
  - Cố định độ phân giải và prompt, `temperature` 0.
  - `--mlock` (kèm `LimitMEMLOCK=infinity` trong systemd), không swap.
  - Request warm-up có ảnh sau khi khởi động.
  - `--parallel 1`, service trả 503 khi bận.
- **Phía PC:**
  - Timeout = p99 đo được × hệ số an toàn. Quá hạn thì robot giữ nguyên (hold sẵn có), rồi thử lại hoặc hủy.
  - Kết quả về muộn phải được kiểm tra lại: robot và khối còn như lúc chụp, như `_execute_plan` đang làm.
- **Mô phỏng không phạt latency:** `ActionQueue.next_action` gọi policy đồng bộ, thời gian mô phỏng dừng trong lúc
  chờ board. Vì vậy success rate trong mô phỏng không phản ánh latency; phải báo latency riêng.

**Đã đo trên PC i7-9850H** (cấu hình như mục 8; không dùng được để suy ra số của board, vì kiến trúc CPU khác):

| Thành phần | Kết quả |
|---|---|
| Giải mã PNG trong service | 6–14 ms (2 request) |
| Perception | p50 79 ms (100 cảnh, mục 7) |
| VLM, ảnh mới (prompt v5, mục 8) | SmolVLM p50 4,28 s, p95 4,50 s; LFM2.5-VL p50 1,41 s, p95 1,44 s (19 request mỗi model) |
| Token mỗi request ảnh mới | SmolVLM: 149 token prompt (3,8 s), 15 token ra (0,46 s). LFM: 202 token prompt (1,0 s), 16 token ra (0,36 s) |
| `/v1/plan` đầu-cuối qua service, SmolVLM, prompt v3 | tổng 3,7–3,9 s, trong đó VLM 3,6–3,8 s (2 request) |

Các con số p50 công bố trước đây cho benchmark giai đoạn A (1,9 s với SmolVLM) đã trộn lẫn các request dùng lại
ảnh từ cache; từ nay script báo riêng nhóm ảnh mới.

## 10. Đánh giá: kiến trúc hiện tại đã sẵn sàng chưa?

**Phase 1–2: không bị chặn.** Hai phase này chạy trên board cùng một client độc lập. Repo chỉ cần cung cấp ảnh
thử (mode `simulation` lưu sẵn `eih.png`).

**Phase 3–7 (tích hợp): nền móng hợp lý nhưng chưa sẵn sàng.**

Điểm có thể dùng lại ngay:

| Điểm | Ở đâu | Dùng cho |
|---|---|---|
| Safety độc lập với policy/planner | `safety/validator.py`, `run_episode` | Plan dựa trên perception vẫn bị kiểm như cũ |
| `Observation` có RGB, depth `uint16`, timestamp; `extras` đặc quyền tách riêng | `types.py` | Dữ liệu gửi board; ranh giới ground truth |
| Mô hình camera | `intrinsics()`, `optical_pose()` | Back-projection trên board |
| Chỗ nối đích ước lượng | `self.target` trong hai expert; `pregrasp_poses_at(pose)` | Thay pose thật bằng pose perception |
| Kiểm màu/ô | `ground_command` | Kiểm task plan |
| Cảnh tái lập | `env.reset(seed, layout=...)`, `task.describe()["layout"]` | Bộ benchmark và ground truth |
| Chặn plan cũ, STOP | `_execute_plan`, `stop_requested` | Kết quả board về muộn |
| Mở rộng policy | `create_policy` báo `NotImplementedError` cho loại lạ | Chỗ thêm loại policy mới |

**Phải sửa trước khi tích hợp** (theo thứ tự ưu tiên):

1. **Không chạy được nhiều bước liên tiếp.** `run_episode` luôn gọi `env.reset` (robot về home, khối được đặt lại);
   `BlockCommand` chỉ có một khối và một ô. Cần đổi khối đích mà không reset vật lý (ví dụ task tự đổi lệnh trên
   cảnh hiện tại) và một vòng thực thi bên trên episode.
2. **Đích vẫn là pose thật: đã xử lý cho expert gắp-thả khi chạy kết quả VLM.** `PerceivedTarget` (`tasks/blocks.py`)
   có cùng giao diện (`pregrasp_poses`, `object_pose()`, `goal_position_m()`, `release_closing_axis()`), dựng từ pose
   perception; web UI đặt nó vào `policy.target`. Expert reaching và nút Lập kế hoạch thường vẫn dùng pose thật.
   Kiểm thử: perception lệch 60 mm thì lần chạy thử thất bại vì kẹp trượt khối (`tests/test_webui.py`).
3. **Gọi board sẽ chặn web UI: đã xử lý cho nút VLM.** Thread sở hữu môi trường chỉ chụp ảnh và dựng request; một
   worker không chạm `Environment` gửi đi, kết quả về qua hàng đợi `vlm_results` và được kiểm trong `tick()`. Trong
   lúc chờ, mô phỏng, telemetry và STOP vẫn chạy. Executor sau này dùng lại cơ chế này. Chế độ headless thì chặn
   được, vì thời gian mô phỏng cũng dừng.
4. **Còn thông tin đặc quyền ngoài đích:** `CollisionChecker` chép `qpos` thật của mô phỏng, nên planner thấy đúng
   vị trí mọi khối; luật tiếp xúc dùng `target_geom_id` thật. Expert gắp-thả còn đo transform kẹp, kiểm tra tuột khối
   và độ nâng bằng pose thật. Lần chạy thử của web UI dùng chính vật lý mô phỏng để xác nhận plan trước khi thực thi.
   Trong mô phỏng có thể chấp nhận, nhưng phải ghi rõ trong kết quả benchmark. Với robot thật, mô hình va chạm phải
   lấy từ perception.

**Rủi ro thiết kế:**

- **Ở giai đoạn A, VLM chưa giải quyết vấn đề thật nào** (xem mục 11). Câu lệnh mẫu đã được `read_instruction`
  phân tích một cách tất định, và màu chính là định danh khối. Chỉ đến giai đoạn B VLM mới có việc mà luật không làm
  được.
- **Ảnh nhỏ:** e2h 320 × 240 không đủ cho VLM (mục 6).
- **SmolVLM-500M nhầm màu hoặc ô** ở 9/60 câu một bước tiếng Anh (mục 8, prompt v5, đo trên PC); LFM2.5-VL-450M
  đúng 60/60. Độ chính xác trên board phải giống PC (cùng file model, temperature 0), nhưng chưa kiểm.
- **Yaw ±90°:** nhầm cạnh 35/40 mm ở 3,3% số khối (mục 7). Khi đó expert kẹp ngang cạnh 40 mm; chưa thử xem
  2F-85 có kẹp được không.
- **Ô thả ngoài khung hình eih:** dùng bản đồ tĩnh từ config. Nếu muốn perception cả ô thả thì cần thêm tư thế quan sát.

**Kết luận:** tách lớp rõ, safety độc lập, cảnh tái lập được: đủ làm nền. Bắt đầu Phase 1–2 ngay; trước khi tích
hợp cần làm mục 1–3 ở trên, và chốt cách xử lý mục 4.

## 11. Quyết định đã chốt (08/12/2026)

- Phần cứng: Arduino UNO Q bản **4 GB** (người dùng xác nhận). RAM không phải giới hạn chính với model
  450–500M; giới hạn chính là CPU (vision encoder, prefill).
- Board chạy VLM + perception; PC chạy IK, motion planning, safety, executor, mô phỏng.
- Giao tiếp HTTP, request/response; đường vật lý `adb forward` qua USB-C hoặc Wi-Fi qua SSH tunnel; không dùng UART.
- llama-server chỉ nghe loopback trên board; chỉ service edge nhận request từ PC.
- Model đầu tiên: SmolVLM-500M-Instruct Q8_0 (ggml-org); lưu commit llama.cpp cùng mọi kết quả benchmark.
- Output VLM bị ép bằng JSON schema; tọa độ luôn lấy từ perception, không lấy từ VLM.
- **VLM chỉ nhận câu gắp-thả một bước tiếng Anh** (người dùng chốt): bỏ câu tiếng Việt và câu "xếp hết theo màu".
  Prompt v5 không có bảng từ tiếng Việt và ví dụ "xếp hết"; service trả 400 với câu có ký tự ngoài ASCII; baseline
  (`tasks/plan.py`) từ chối hai loại câu đã bỏ. `read_instruction` của phần mô phỏng vẫn nhận câu tiếng Việt như trước.
- Không cam kết thời gian cứng: báo p50/p95/p99 và dùng timeout + hold phía PC.
- **Web UI có hai nơi chạy VLM** (người dùng yêu cầu): laptop (`http://127.0.0.1:8090`, service + llama-server chạy
  ngay trên PC) và Arduino UNO Q (`http://127.0.0.1:8091`, cổng forward tới :8090 của board). Cùng service
  `edge/server.py`, cùng API, chỉ khác URL.
- **Popup VLM là chuỗi khối kỹ năng và điều khiển được robot** (người dùng yêu cầu, 08/12/2026; thay cho "chỉ hiển
  thị"): kết quả VLM sinh chuỗi phát hiện vật → tiếp cận vật (motion plan) → gắp vật → tới điểm thả (motion plan) →
  thả vật → về home, mỗi khối có trạng thái và số liệu riêng. Người dùng bấm Lập kế hoạch rồi Thực thi, robot không
  tự chạy. Chỉ plan một bước; đích gắp lấy từ perception, tâm ô thả từ config; mọi action vẫn qua `SafetyValidator`.
- **Chế độ laptop tự khởi động** (người dùng yêu cầu, không muốn mở nhiều terminal): khi service chưa trả lời,
  web UI chạy llama-server (qua `run_server.sh`) và `python -m edge.server` thành tiến trình con, rồi tắt chúng khi web
  UI dừng. Service đã chạy sẵn thì dùng luôn, không tắt. Model của laptop mặc định là LFM2.5-VL-450M (đúng 60/60 trên
  PC); model cho board vẫn chờ số đo trên board.
- **Vai trò VLM theo hai giai đoạn:**
  - **A (hiện tại):** VLM chỉ là đối tượng để đo: nó làm đúng việc luật đang làm (3 khối khác màu, câu gắp-thả một
    bước tiếng Anh theo mẫu). Đo độ chính xác so với parser + luật làm baseline, cùng latency và RAM trên board.
    Schema `{color, zone}` như mục 8.
  - **B (sau khi A chạy đầu-cuối):** thêm một khối trùng màu. Màu không còn là định danh, nên VLM phải phân biệt
    bằng vị trí hoặc quan hệ ("khối đỏ gần robot hơn"). Perception đánh số các vật trên ảnh; VLM chọn `object_id`,
    không sinh tọa độ; schema thêm `status: ok | infeasible | ambiguous`. Cần sửa repo trước: `BlockTask`
    (`blocks.py:41`, `rng.choice(..., replace=False)`) và `ground_command` (`language.py:87`) đang bắt buộc màu
    duy nhất.

### Model VLM cho UNO Q (đề xuất, chưa đo trên board)

Trên 4 nhân Cortex-A53 chỉ có CPU, chi phí bị chi phối bởi vision encoder (tỉ lệ với số tham số × số patch) và tốc
độ prefill. Một bài đo của bên thứ ba trên UNO Q 4 GB với model text ~1B Q4_0 cho kết quả: đọc prompt ~10 token/s,
sinh ~4,5–5 token/s. Vì vậy prompt phải ngắn; phần cố định đặt trước để llama-server dùng lại KV cache, còn ảnh và
câu lệnh đặt sau cùng.

| Model | Encoder | Vai trò |
|---|---|---|
| SmolVLM-500M-Instruct (ggml-org) | SigLIP 93M, ảnh được đưa về 512 px | Baseline của giai đoạn A, được llama.cpp hỗ trợ chính thức. Trên PC (mục 8): đúng 51/60, ảnh mới 4,3 s |
| LFM2.5-VL-450M (LiquidAI, GGUF chính thức; Q8_0 379 MB + mmproj Q8_0 103 MB, Q4_0 219 MB) | SigLIP2 NaFlex 86M, giữ độ phân giải gốc | Ứng viên so sánh chính. Trên PC (mục 8): đúng 60/60, ảnh mới 1,4 s; không dùng lại được KV cache với llama.cpp b13094. Hãng nói có grounding, có ích cho giai đoạn B. Model card không liệt kê tiếng Việt. Giấy phép LFM Open License v1.0 |
| SmolVLM-256M-Instruct (ggml-org) | Cùng encoder 93M | Dự phòng khi prefill/decode quá chậm: LLM nhỏ hơn, nhưng vision không nhanh hơn |
| InternVL3-1B/2B, Qwen2/2.5-VL, Moondream2, Gemma 3/4 | 300M trở lên, hoặc LLM ≥ 1B | Không dùng trên A53: encoder hoặc prefill quá chậm |

Lượng tử hóa: thử Q8_0 và Q4_0 cho phần LLM; giữ `mmproj` ở độ chính xác cao hơn.

## 12. Câu hỏi mở

- Phiên bản Debian/Python trên board; CPU có `asimddp` không (`lscpu`).
- eih có phủ hết vùng sinh khối với mọi seed không: kiểm bằng cách chiếu các góc vùng sinh vào ảnh.
- Tăng độ phân giải camera cho VLM hay giữ 320 × 240: đánh đổi độ chính xác với chi phí render và encode.
- Cách đổi khối đích không reset (sửa mục 10.1): task tự đổi lệnh hay executor dựng lệnh mới.
- Danh sách câu lệnh và đáp án chuẩn cho benchmark task planning (giai đoạn A; giai đoạn B có khối trùng màu).
- Điều khoản LFM Open License v1.0 có phù hợp với mục đích dùng LFM2.5-VL không.
- Chốt model cho board: trên PC, LFM2.5-VL tốt hơn cả độ chính xác lẫn latency (mục 8); cần số đo trên board, cùng
  việc xem lại giấy phép LFM ở trên, rồi mới đổi quyết định "model đầu tiên" ở mục 11.
- Số token ảnh thực tế của từng model với ảnh 320 × 240 (xem log của llama-server; LFM2.5-VL chỉnh được bằng
  `--image-max-tokens`).
