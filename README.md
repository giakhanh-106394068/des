# Fable Robot

![Giao diện Fable Robot với mô phỏng UR3e, hai camera và bảng điều khiển sáu khớp](docs/dashboard.png)

Nền mô phỏng UR3e tách từ ARM-vla: mô hình MuJoCo của UR3e + Robotiq 2F-85 + hai camera RealSense D435i
(`e2h` nhìn từ bàn, `eih` gắn cổ tay), FK/IK, lập kế hoạch chuyển động (không gian khớp, A* Cartesian, RRT hai chiều),
bộ kiểm tra an toàn, hai task (reaching, pick_place) với expert viết sẵn, và web UI cục bộ.

Đơn vị trong code: m, rad, s; quaternion wxyz; thứ tự khớp J1..J6 của UR3e.

## Chạy nhanh trên Windows

Bản giao diện này tích hợp [Fable_bootcamp của MinhPT1202](https://github.com/MinhPT1202/Fable_bootcamp/tree/minhpt). Mở PowerShell trong thư mục chứa `main.py`, dùng Python 3.11 trở lên và chạy một lần:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Mở **Start.bat** để chạy mô phỏng. Giữ cửa sổ đó mở khi dùng [dashboard](http://127.0.0.1:8765). Khi cập nhật backend, dừng phiên cũ bằng Ctrl+C trước khi mở lại.

**Thử VLM.** Trong Cấu hình, đặt lại cảnh. Vào Nhiệm vụ AI, chọn nguồn xử lý, nhập một lệnh như `Pick up the red block and place it in the red zone` nếu cảnh có khối và ô tương ứng. Bấm **Chạy VLM**, xem kết quả, lập kế hoạch rồi nhấn **Thực thi**. Mỗi lần xử lý một lệnh gắp và đặt.

Mô phỏng cơ bản không cần UNO Q. Để chạy VLM trên Windows, đặt bộ llama.cpp cho Windows (gồm `llama-server.exe` và DLL đi kèm) trong `%USERPROFILE%\edge_vlm_pc\llama.cpp\build\bin` hoặc thư mục con `Release`. Đặt hai file GGUF trong `%USERPROFILE%\edge_vlm_pc\models` theo tên trong [configs/webui.yaml](configs/webui.yaml). Các file này không được cài bằng pip. Nếu dùng UNO Q, xem [hướng dẫn edge](edge/README.md).

## Cài đặt

```bash
conda activate humanoid                  # hoặc một môi trường Python >= 3.11 bất kỳ
pip install "mujoco>=3.3,<4" "numpy<3" PyYAML Pillow        # lõi mô phỏng
pip install fastapi==0.162.7 uvicorn==0.54.0 websockets     # web UI
pip install pytest                                          # test
```

Không cần cài gói: `main.py` và pytest tự thêm `src/` vào `sys.path` (muốn cài thì `pip install -e ".[webui,dev]"`).
Không cần GPU, mạng hay trọng số AI.

## Chạy

Sửa `SETTINGS` trong [main.py](main.py) (hoặc [config.yaml](config.yaml)) rồi:

```bash
python main.py
```

| `mode` | Làm gì |
|---|---|
| `webui` (mặc định) | Server ở http://127.0.0.1:8765, mở bằng trình duyệt |
| `simulation` | Kiểm tra mô phỏng: render hai camera, đóng/mở gripper, ghi `report.json` |
| `expert` | Chạy expert qua vòng lặp policy → hàng đợi → kiểm tra an toàn → môi trường. Có viewer MuJoCo: chạy liên tục; `headless: True`: chạy `episodes` cảnh (seed, seed+1, ...) và ghi `summary.json` |

Kết quả ghi vào `outputs/runs/<thời gian>_ur3e_<mode>/` (config đã resolve, `scene.xml`, kết quả).

Ghi đè trường bằng `set`, ví dụ `"set": ["webui.port=8770", "task.pregrasp_offset_m=0.12"]`;
`"print_config": True` in config đã resolve rồi thoát. Khoá lạ và tổ hợp không hợp lệ (ví dụ pick_place với planner
`expert`) bị từ chối khi nạp config.

## Profile

Mỗi loại một thư mục trong [configs/](configs/), chọn theo tên trong `config.yaml`:

- `scenes/`: `rgb_sorting_table` (3 khối, 3 ô thả), `rgb_sorting_wall` (thêm tường ngăn), `obstacles`, `tabletop`
- `planners/`: `expert` (nội suy khớp), `cartesian_astar`, `bidirectional_rrt`
- `kinematics/`: `analytic` (8 nghiệm dạng đóng) hoặc `numerical` (DLS nhiều seed)
- `tasks/`: `reaching` (đưa TCP tới 100 mm trên khối), `pick_place` (gắp khối, thả vào ô; cần A* hoặc RRT)
- `cameras/`: `front_rgb_wrist_d435i` (mặc định), `front_center_rgb_wrist_d435i` (e2h đặt đối diện robot)
- `robots/`, `grippers/`, `controllers/`, `simulators/`, `policies/`, `safety.yaml`, `webui.yaml`

`J6_frames` trong `config.yaml` thay vị trí camera, gripper và TCP so với flange J6 bằng giá trị đã hiệu chuẩn.

## Web UI

Một trang: khung nhìn mô phỏng (kéo chuột trái xoay, chuột phải/Shift dời, lăn để phóng to; overlay đường plan,
cây tìm kiếm, vật cản nới rộng, đích của task), hai camera, nhật ký, và các phần:

- **Cấu hình**: chọn scene, task, planner, kinematics, camera, seed rồi dựng lại cảnh
- **Nhiệm vụ**: nhập câu lệnh, ví dụ "Pick up the red block and place it in the green zone" hoặc
  "Gắp khối đỏ và đặt vào ô xanh lá" (reaching: "Move above the red block"). **Chạy VLM** gửi ảnh RGB-D eih và
  câu lệnh tiếng Anh trong ô (ô trống thì dùng câu lệnh của cảnh) tới service VLM; xem mục dưới
- **Lập kế hoạch**: chỉnh tham số planner, Lập kế hoạch → xem trước → Thực thi; So sánh chạy mọi planner trên cùng cảnh
- **Điều khiển**: đặt góc khớp, vị trí/hướng flange (IK), Home, đóng/mở gripper; plan có thể nhắm tới flange đích này
- **Trạng thái**: pose flange, sai số bám, tiếp xúc cấm, kết quả validator, chuyển động đang chạy, vị trí khối,
  câu lệnh và kết quả task

**DỪNG** (hoặc phím Esc) xoá hàng đợi và giữ robot tại chỗ. Server chỉ nghe trên 127.0.0.1 vì không có đăng nhập.

### VLM trong web UI

Chọn nơi chạy rồi bấm **Chạy VLM**. Mô phỏng vẫn chạy trong lúc chờ. Perception và VLM chạy ở board/laptop; khi có
kết quả, popup hiện câu trả lời của VLM (gắp khối nào, đặt vào ô nào, so với cách đọc câu theo luật) và chuỗi kỹ năng
sinh từ câu trả lời đó. Mỗi kỹ năng là một khối có trạng thái và số liệu riêng:

1. **Phát hiện vật** (perception): pose khối VLM chọn trong hệ `world`, yaw, sai số so với mô phỏng (chỉ để đánh giá).
2. **Tiếp cận vật** (motion plan): tới tư thế tiền-gắp trên khối; planner, số waypoint, thời gian lập và chạy.
3. **Gắp vật** (pick): hạ thẳng, đóng kẹp, nhấc lên.
4. **Tới điểm thả** (motion plan): mang khối tới trên ô thả.
5. **Thả vật** (place): hạ vào ô, mở kẹp, rút lên; ghi lượng xoay cổ tay khi thả.
6. **Về home** (không gian khớp).

Khối 2–6 chạy trên PC. **Lập kế hoạch chuyển động** cho expert gắp-thả chạy thử cả chuỗi với khối và ô VLM chọn; khối
đang chạy thử sáng lên, và nếu thất bại thì khối gây lỗi được đánh dấu. Đích gắp là pose perception đo, không phải pose
thật; tâm ô lấy từ cấu hình cảnh. **Thực thi** cho robot chạy đúng chuỗi action đã chạy thử, từng action qua validator,
từng khối chuyển từ đang thực thi sang xong; DỪNG/Esc hủy. Sau cùng mô phỏng chấm kết quả. Chỉ chạy plan một bước.

Robot không tự chạy: phải bấm **Lập kế hoạch** rồi **Thực thi** trong popup. Lập kế hoạch cần các khối còn nằm đúng chỗ
reset đặt, cả lúc chụp lẫn lúc bấm; muốn chạy lại sau khi thực thi thì Reset cảnh rồi chạy VLM lại. **Xem kết quả**
mở lại popup. Địa chỉ đặt trong `configs/webui.yaml`.

- **laptop** (`vlm_laptop_url`, `http://127.0.0.1:8090`): cần build llama.cpp và tải model một lần theo
  `edge/README.md`, với `EDGE_ROOT=~/edge_vlm_pc`. Sau đó không cần mở thêm terminal.
  - Lần bấm đầu, web UI tự chạy llama-server (:8080, model `vlm_laptop_model`, mặc định LFM2.5-VL-450M) và service
    edge (:8090). Cả hai tắt khi web UI dừng.
  - Log của hai tiến trình nằm trong thư mục run: `llama-server.log`, `edge-server.log`.
  - Nếu hai service đã chạy sẵn, web UI dùng luôn và không tắt chúng.
  - Muốn tự chạy bằng tay thì đặt `vlm_laptop_autostart: false`. Khi không kết nối được, popup lỗi hiện các lệnh
    cần chạy, kèm nút Copy.

- **Arduino UNO Q** (`vlm_board_url`, `http://127.0.0.1:8091`): chạy llama-server và service trên board theo
  `edge/README.md` (bước 5 và 7). Trên PC, forward cổng bằng `adb forward tcp:8091 tcp:8090`, hoặc
  `ssh -N -L 8091:127.0.0.1:8090 arduino@<ip>`.

## Cấu trúc

```
main.py, config.yaml     điểm vào và lựa chọn profile
configs/                 profile YAML
assets/                  URDF/mesh gốc của hãng (không sửa), MJCF sinh ra, metadata, giấy phép
scripts/urdf_to_mjcf.py  sinh assets/robots/ur3e/robot.xml từ URDF
scripts/vlm_stage_a.py   benchmark giai đoạn A của VLM (llama-server trên board hoặc PC); xem edge/README.md
src/fable_robot/
  config.py              dataclass profile, nạp và kiểm tra config
  robots/ simulation/    MuJoCoRobot, simulator, dựng cảnh, ngẫu nhiên hoá, môi trường
  kinematics/            FK/IK (dạng đóng và số), Jacobian, phép biến đổi
  planning/              planner khớp, A* và RRT Cartesian, kiểm tra va chạm, tham số hoá thời gian
  controllers/ grippers/ cameras/ safety/
  tasks/ policies/       reaching, pick_place, expert viết sẵn
  runtime/               vòng lặp, hàng đợi action, chỉ số, các mode, client của service VLM
  webui/                 FastAPI + WebSocket, trang tĩnh
tests/                   pytest
edge/                    code chạy trên Arduino UNO Q (service HTTP, perception, VLM qua llama.cpp); xem edge/README.md
```

Sinh lại mô hình (chỉ khi đổi URDF hoặc tham số chuyển đổi): `python scripts/urdf_to_mjcf.py ur3e`.

## Test

```bash
python -m pytest                 # khoảng 3-4 phút trên CPU
python -m pytest -m "not slow"   # bỏ các lần chạy đầu-cuối
```

## Giới hạn đã biết

- Chỉ mô phỏng; không có adapter phần cứng hay kết nối robot thật.
- `cartesian_astar` trên cảnh `obstacles` (task reaching) không tìm được đường IK liên tục ở một số seed
  (đã gặp 48, 501, 503: `no_continuous_ik`); ARM-vla cho kết quả y hệt. Episode đó được báo là lỗi lập kế hoạch,
  robot không chạy.
- Chỉ có expert viết sẵn; không có VLA, thu dữ liệu, huấn luyện hay đánh giá (những phần đó vẫn ở ARM-vla).
- VLM (web UI) chỉ chạy plan một bước, từ cảnh vừa reset; chưa có executor nhiều bước hay vòng chụp lại rồi lập lại
  kế hoạch (`ARCHITECTURE.md` mục 8, 10). Lần chạy thử dùng chính vật lý mô phỏng, và bộ kiểm tra va chạm vẫn thấy pose
  thật của mọi khối, nên kết quả chưa phản ánh robot thật. Chế độ Arduino UNO Q chưa được thử vì chưa có board.

## Nguồn gốc

Tách từ ARM-vla (commit `08efa62` cộng các thay đổi chưa commit ngày 2026-12-08), giữ phần UR3e, mô phỏng, lập kế
hoạch và web UI. Đã bỏ: FR5, A2 Ultra, SmolVLA, dataset/huấn luyện/đánh giá, Qwen/VLM và nhận dạng, kitting/behavior
tree, teleop Quest/XR, khay/vùng đệm, Pinocchio. Giấy phép mô hình: [assets/licenses/](assets/licenses/).
