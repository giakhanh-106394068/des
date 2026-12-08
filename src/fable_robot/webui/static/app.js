"use strict";
// Fable Robot web UI: page state, REST commands (/api/command), the WebSocket stream (telemetry text + JPEG frames)
// and the 3D viewer. Units on screen: mm and degrees; the server converts to m and rad. Page text is Vietnamese;
// server messages stay English, planner failure codes get a Vietnamese explanation here.

const UI = {info: null, tele: null, ws: null, loading: false, filled: false, vlmPending: null, vlmShown: null,
  vlmPlanning: false, vlmChainKey: null};
const $ = (id) => document.getElementById(id);
const decoding = {};      // tên khung -> đang giải mã một JPEG
const latestFrame = {};   // tên khung -> JPEG mới nhất chờ giải mã (khung cũ hơn bị bỏ)
let lastMessage = "";

const STATES = {starting: "đang khởi động", ready: "sẵn sàng", planning: "đang lập kế hoạch", moving: "đang di chuyển",
  error: "lỗi", halted: "đã dừng", disconnected: "mất kết nối"};
const COMMANDS = {move_joints: "Di chuyển khớp", home: "Về home", move_flange: "Di chuyển flange", gripper: "Gripper",
  instruction: "Áp dụng lệnh", reset: "Reset cảnh", configure: "Áp dụng cấu hình", set_planner: "Áp dụng planner",
  plan: "Lập kế hoạch", execute_plan: "Thực thi kế hoạch", clear_plan: "Xóa kế hoạch",
  compare_planners: "So sánh planner", vlm_plan: "Chạy VLM", plan_vlm: "Lập kế hoạch theo VLM"};
const PLANNER_KEYS = ["speed_scale", "min_clearance_m", "via_height_m"];
const CARTESIAN_KEYS = ["timeout_s", "resolution_m", "inflation_m", "attempts"];

// lệnh khởi động service VLM bằng tay (server gửi theo config) -> tiêu đề hiện trong popup lỗi
const COMMAND_TITLES = {
  llama: "Terminal 1: llama-server (nạp model)",
  edge: "Terminal 2: service edge (perception + gọi VLM)",
  check: "Kiểm tra: phải trả \"status\": \"ok\"",
  board_llama: "Trên board, terminal 1: llama-server",
  board_edge: "Trên board, terminal 2: service edge",
  forward_adb: "Trên PC: forward cổng qua cáp USB (adb)",
  forward_ssh: "Hoặc qua Wi-Fi: SSH tunnel (thay <ip> bằng IP của board)",
};
const SWATCH = {red: "#d93a3a", green: "#3fb24a", blue: "#3a6fd9", yellow: "#e0c030", orange: "#e08a2a",
  purple: "#9a4fd0", black: "#111111"};

// mã lý do thất bại của planner -> [tên ngắn, cách xử lý]
const HOME_FIRST = "Bấm Về home rồi lập kế hoạch lại; nếu vẫn lỗi, dùng planner expert (đi trong không gian khớp).";
const PLAN_REASONS = {
  no_continuous_ik: ["không có IK liên tục dọc đường đi", "Robot gần vùng kỳ dị hoặc hướng tool khác xa hướng đích. " +
    HOME_FIRST],
  tcp_path_deviation: ["TCP lệch khỏi đường thẳng", "Thường do gần vùng kỳ dị. " + HOME_FIRST],
  tcp_path_blocked: ["đường TCP bị chặn", "Giảm S2 inflation, tăng via height hoặc đổi cảnh."],
  body_collision_or_clearance: ["thân robot quá sát vật", "Giảm khoảng hở tối thiểu hoặc đổi tư thế xuất phát."],
  start_body_collision_or_clearance: ["tư thế xuất phát quá sát vật", "Nâng robot lên hoặc bấm Về home trước."],
  invalid_start_or_retreat: ["không lùi ra được từ tư thế hiện tại", "Nâng robot hoặc bấm Về home."],
  invalid_goal_or_approach: ["không tiếp cận được đích", "Đoạn tiếp cận thẳng xuống đích bị chặn hoặc đích quá thấp."],
  no_cartesian_path: ["không tìm được đường", "Tăng thời gian tối đa hoặc số lần thử, hoặc giảm S2 inflation."],
  rrt_iteration_budget: ["RRT hết số vòng lặp", "Tăng thời gian tối đa hoặc số lần thử."],
  astar_expansion_budget: ["A* hết số nút mở rộng", "Tăng ô lưới A* hoặc thời gian tối đa."],
  no_free_endpoint_voxel: ["điểm đầu/cuối nằm trong vật cản nới rộng", "Giảm S2 inflation."],
  blocked_cartesian_endpoint: ["điểm đầu/cuối nằm trong vật cản nới rộng", "Giảm S2 inflation."],
  planning_timeout: ["hết thời gian lập kế hoạch", "Tăng thời gian tối đa hoặc xuất phát gần đích hơn (Về home)."],
  trajectory_exceeds_episode: ["quỹ đạo dài hơn giới hạn thời gian của task", "Tăng hệ số tốc độ rồi Áp dụng planner."],
  reference_joint_limit: ["chạm giới hạn khớp", HOME_FIRST],
  execution_joint_limit: ["chạm giới hạn khớp khi chạy thử", HOME_FIRST],
  reference_rate_limit: ["vượt giới hạn vận tốc/gia tốc", "Giảm hệ số tốc độ."],
  execution_path_blocked: ["va chạm khi chạy thử", "Tăng via height hoặc đổi tư thế xuất phát."],
  execution_clearance: ["quá sát vật khi chạy thử", "Tăng via height hoặc giảm khoảng hở tối thiểu."],
  execution_tracking_error: ["bám quỹ đạo kém khi chạy thử", "Giảm hệ số tốc độ."],
  start_differs_from_measured_joints: ["robot vẫn đang chuyển động", "Đợi robot dừng hẳn rồi lập kế hoạch lại."],
  no_collision_free_ik: ["không có IK không va chạm tại đích", "Đích ngoài tầm với hoặc mọi nghiệm IK đều va chạm."],
  path_in_collision: ["đường khớp bị va chạm", "Dùng planner cartesian_astar hoặc bidirectional_rrt để vòng qua vật cản."],
  insufficient_clearance: ["khoảng hở không đủ", "Giảm khoảng hở tối thiểu hoặc dùng planner Cartesian."],
};

function errorText(text) {
  // "planning with <planner> failed: <code> (candidate routes: a, b)" -> câu tiếng Việt kèm cách xử lý
  const match = /failed: ([a-z0-9_]+)/.exec(text || "");
  if (!match || !PLAN_REASONS[match[1]]) return text;
  const [short, hint] = PLAN_REASONS[match[1]];
  return `Lập kế hoạch thất bại: ${short} (${match[1]}).\n${hint}`;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = text;
  return node;
}

function fmt(v, digits = 1) {
  return (v === null || v === undefined || Number.isNaN(Number(v))) ? "–" : Number(v).toFixed(digits);
}

function fillSelect(select, values, current) {
  select.replaceChildren(...values.map((v) => Object.assign(el("option", "", v), {value: v})));
  if (current !== undefined && current !== null) select.value = current;
}

function renderKV(box, entries) {
  box.replaceChildren();
  for (const [key, value, cls] of entries) {
    const cell = el("span", cls || "", value instanceof Node ? null : value);
    if (value instanceof Node) cell.append(value);  // ví dụ chip màu
    box.append(el("b", "", key), cell);
  }
}

function toast(text, level = "info") {
  const box = $("toast");
  box.textContent = text;
  box.className = "show " + level;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { box.className = level; }, level === "error" ? 9000 : 2500);
}

async function api(name, args = {}) {
  const res = await fetch("/api/command", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify({name, args}),
  });
  let body;
  try { body = await res.json(); } catch (e) { body = {ok: false, error: `HTTP ${res.status}`}; }
  if (!res.ok || !body.ok) {
    const msg = body.error || `HTTP ${res.status}`;
    toast(errorText(msg), "error");
    throw new Error(msg);
  }
  return body.result;
}

async function run(name, args = {}, note = "") {
  if (note) toast(note);
  const label = COMMANDS[name] || name;
  try {
    const result = await api(name, args);
    if (result && result.duration_s !== undefined) toast(`${label}: ${fmt(result.duration_s, 1)} s`, "ok");
    else toast(`${label}: xong`, "ok");
    return result;
  } catch (e) {
    return null;  // lỗi đã hiện trong toast và trong nhật ký của server
  }
}

function sendWS(message) {
  if (UI.ws && UI.ws.readyState === WebSocket.OPEN) UI.ws.send(JSON.stringify(message));
}

// ---------- dựng trang theo thông tin phiên ----------

async function loadSession() {
  const res = await fetch("/api/session");
  UI.info = await res.json();
  build(UI.info);
}

function build(info) {
  const sel = info.selection || {};
  for (const kind of ["scene", "task", "planner", "kinematics", "camera"]) {
    fillSelect($("cfg-" + kind), (info.options || {})[kind] || [], sel[kind]);
  }
  $("cfg-seed").value = sel.seed ?? 0;
  if (info.robot) $("robot-name").textContent = `${info.robot.name} + ${info.robot.gripper}`;
  if (info.task) {
    $("task-examples").replaceChildren(...info.task.examples.map((s) => Object.assign(el("option"), {value: s})));
  }
  if (info.planner) {
    const p = info.planner.params;
    for (const k of PLANNER_KEYS) $("pp-" + k).value = p[k];
    const cart = p.cartesian;
    document.querySelectorAll("#planner-params .cart").forEach((n) => { n.hidden = !cart; });
    if (cart) for (const k of CARTESIAN_KEYS) $("pc-" + k).value = cart[k];
  }
  if (info.robot) buildJoints(info.robot);
  if (info.cameras) buildCams(info.cameras);
  if (info.vlm) {
    const select = $("vlm-backend");
    const current = select.value;
    select.replaceChildren(...info.vlm.backends.map((b) =>
      Object.assign(el("option", "", `${b.label} (${b.url}${b.autostart ? ", tự khởi động" : ""})`), {value: b.key})));
    if (current) select.value = current;
  }
}

function buildJoints(robot) {
  const box = $("joints");
  const head = el("tr");
  for (const h of ["Khớp", "Đo (°)", "Đích (°)", "Giới hạn (°)"]) head.append(el("th", "", h));
  box.replaceChildren(head);
  robot.joints.forEach((j, i) => {
    const row = el("tr");
    const input = Object.assign(el("input"), {type: "number", step: "1", id: "jt-" + i,
      min: fmt(j.lo_deg, 0), max: fmt(j.hi_deg, 0)});
    const cell = el("td");
    const slider = Object.assign(el("input"), {
      type: "range", min: input.min, max: input.max, step: "0.1", id: "angle-" + i
    });
    slider.setAttribute("aria-label", "Góc đích " + j.name);
    input.setAttribute("aria-label", "Độ " + j.name);
    slider.oninput = () => { input.value = slider.value; };
    input.oninput = () => { slider.value = input.value; };
    cell.append(slider, input);
    row.append(el("td", "", j.name), el("td", "", "–"), cell, el("td", "muted", `${fmt(j.lo_deg, 0)} … ${fmt(j.hi_deg, 0)}`));
    row.children[0].title = j.name;
    row.children[0].textContent = "J" + (i + 1);
    row.children[1].id = "jm-" + i;
    box.append(row);
  });
  UI.filled = false;  // điền lại ô đích từ telemetry kế tiếp
}

function buildCams(cameras) {
  const box = $("cams");
  box.replaceChildren(...cameras.map((key) => {
    const card = el("div", "cam");
    const role = key === "eih" ? "Camera cổ tay" : key === "e2h" ? "Camera toàn cảnh" : "camera";
    const canvas = Object.assign(el("canvas"), {id: "cam-" + key, width: 320, height: 240});
    card.append(el("div", "title", `${key} · ${role} RGB`), canvas);
    return card;
  }));
}

// ---------- cập nhật theo telemetry ----------

function takeJoints(t) {
  t.q_deg.forEach((v, i) => { const input = $("jt-" + i); if (input) $("angle-" + i).value = input.value = fmt(v, 1); });
}

function takeFlange(t) {
  const [x, y, z] = t.flange.xyz_mm;
  const [r, p, w] = t.flange.rpy_deg;
  [["fl-x", x], ["fl-y", y], ["fl-z", z], ["fl-r", r], ["fl-p", p], ["fl-w", w]].forEach(([id, v]) => {
    $(id).value = fmt(v, 1);
  });
}

function flangeArgs() {
  const v = (id) => Number($(id).value);
  return {xyz_mm: [v("fl-x"), v("fl-y"), v("fl-z")], rpy_deg: [v("fl-r"), v("fl-p"), v("fl-w")]};
}

function onTelemetry(t) {
  UI.tele = t;
  if ((!UI.info || t.version !== UI.info.version) && !UI.loading) {
    UI.loading = true;
    loadSession().finally(() => { UI.loading = false; });
  }
  const state = $("state");
  const name = t.halted ? "halted" : t.state;
  state.textContent = STATES[name] || name;
  state.className = "pill " + t.state;
  renderLog(t.messages || []);
  if (t.q_deg === undefined) return;
  $("clock").textContent = `t = ${fmt(t.sim_time_s, 1)} s · RTF ${fmt(t.rtf, 2)} · seed ${t.seed}`;
  if (!UI.filled && $("jt-0")) {
    takeJoints(t);
    takeFlange(t);
    UI.filled = true;
  }
  t.q_deg.forEach((v, i) => { const cell = $("jm-" + i); if (cell) cell.textContent = fmt(v, 1); });
  const busy = t.state !== "ready" || t.halted;
  document.querySelectorAll(".right button").forEach((b) => { b.disabled = busy; });
  renderVlm(t.vlm, busy);
  renderTask(t.task);
  renderPlan(t.plan);
  $("grip-state").textContent = `đo ${fmt(t.gripper, 2)} · lệnh ${fmt(t.gripper_cmd, 2)} (0 mở, 1 đóng)`;
  const safety = Object.entries(t.safety || {}).map(([k, v]) => `${k} ${v}`).join(", ");
  renderKV($("status"), [
    ["Flange XYZ (mm)", t.flange.xyz_mm.map((v) => fmt(v, 1)).join(", ")],
    ["Flange RPY (°)", t.flange.rpy_deg.map((v) => fmt(v, 1)).join(", ")],
    ["Sai số bám (°)", fmt(t.tracking_error_deg, 2)],
    ["Tiếp xúc cấm", t.contacts.length ? t.contacts.join(", ") : "không", t.contacts.length ? "bad" : "ok"],
    ["Bước va chạm", String(t.collision_steps), t.collision_steps ? "bad" : ""],
    ["Validator", safety || "–"],
    ["Chuyển động", t.motion ? `${t.motion.label}, còn ${fmt(t.motion.remaining_s, 1)} s` : "đứng yên"],
    ["Khối", t.blocks.map((b) => `${b.color} (${fmt(b.x_mm, 0)}, ${fmt(b.y_mm, 0)})`).join(" · ")],
  ]);
}

function renderTask(task) {
  if (!task) return;
  const m = task.metrics || {};
  const rows = [["Câu lệnh", task.instruction], ["Khối đích", task.target_color]];
  if (task.drop_zone) rows.push(["Ô thả", task.drop_zone]);
  rows.push(["Thành công", m.success ? "có" : "chưa", m.success ? "ok" : ""]);
  if (m.position_error_m !== undefined) rows.push(["Sai số vị trí (mm)", fmt(m.position_error_m * 1000, 1)]);
  renderKV($("task-info"), rows);
}

function renderPlan(plan) {
  if (!plan) {
    renderKV($("plan-info"), [["Kế hoạch", "chưa có"]]);
    return;
  }
  const rows = [["Planner", plan.planner], ["Số bước", `${plan.steps} (${fmt(plan.duration_s, 1)} s)`],
    ["Đường TCP (m)", fmt(plan.tcp_path_m, 3)], ["Thời gian lập (s)", fmt(plan.planning_time_s, 2)]];
  if (plan.route) rows.push(["Tuyến", plan.route]);
  if (plan.grasp_target) {
    rows.push(["Đích gắp", plan.grasp_target === "perception" ? "pose perception đo (kết quả VLM)"
      : "pose thật trong mô phỏng"]);
  }
  if (plan.stages) rows.push(["Giai đoạn", plan.stages]);
  if (plan.rrt_nodes) rows.push(["Nút RRT", String(plan.rrt_nodes)]);
  if (plan.astar_expanded) rows.push(["Ô A* đã mở", String(plan.astar_expanded)]);
  rows.push(["Đã thực thi", plan.executed ? "có" : "chưa"]);
  renderKV($("plan-info"), rows);
}

// ---------- VLM: trạng thái và popup kết quả ----------

function renderVlm(v, busy) {
  const running = !!v && v.state === "running";
  $("vlm-run").disabled = busy || running;
  $("vlm-show").disabled = !v || running;
  let status = "";
  if (running && v.phase === "starting") status = `đang khởi động VLM trên ${v.label} (nạp model)… ${fmt(v.elapsed_s, 1)} s`;
  else if (running) status = `đang chạy trên ${v.label}… ${fmt(v.elapsed_s, 1)} s`;
  else if (v && v.state === "done") status = `lần ${v.id}: ${v.steps.length} nhiệm vụ, ${fmt(v.round_trip_s, 1)} s`;
  else if (v && v.state === "error") status = `lần ${v.id}: lỗi`;
  $("vlm-status").textContent = status;
  if (v && !running && UI.vlmPending === v.id) {  // chỉ tự mở popup cho request do tab này gửi
    UI.vlmPending = null;
    showVlm(v);
  } else if (v && v.state === "done" && UI.vlmShown === v.id && !$("vlm-modal").hidden) {
    renderVlmChain(v, UI.tele);  // trạng thái các khối kỹ năng theo telemetry
  }
}

function button(text, className, disabled, onClick) {
  const node = el("button", className, text);
  node.disabled = disabled;
  node.addEventListener("click", onClick);
  return node;
}

function chip(color) {
  const node = el("span", "chip");
  const swatch = el("i");
  swatch.style.background = SWATCH[color] || "#888";
  node.append(swatch, document.createTextNode(color));
  return node;
}

async function copyText(text) {
  try {
    await navigator.clipboard.writeText(text);
    toast("Đã copy lệnh", "ok");
  } catch (e) {
    toast("Trình duyệt không cho copy tự động: bôi đen lệnh rồi Ctrl+C", "error");
  }
}

function commandBlock(c) {
  const box = el("div", "cmd");
  const row = el("div", "cmd-row");
  const copy = el("button", "", "Copy");
  copy.addEventListener("click", () => copyText(c.command));
  row.append(el("pre", "", c.command), copy);
  box.append(el("div", "cmd-title", COMMAND_TITLES[c.key] || c.key), row);
  return box;
}

function kvBox(entries) {
  const box = el("div", "kv");
  renderKV(box, entries);
  return box;
}

function ms(value) {
  return value === undefined || value === null ? "–" : `${fmt(value, 0)} ms`;
}

function showVlm(v) {
  UI.vlmShown = v.id;
  UI.vlmChainKey = null;
  const failed = v.state === "error";
  $("vlm-title").textContent = failed ? `VLM lỗi · ${v.label}` : `Nhiệm vụ VLM · ${v.label}`;
  const parts = [kvBox([["Câu lệnh", v.instruction], ["Service", v.url], ["Khứ hồi", `${fmt(v.round_trip_s, 2)} s`]])];
  if (failed) {
    parts.push(el("p", "bad pre", v.error));
    const backend = ((UI.info && UI.info.vlm && UI.info.vlm.backends) || []).find((b) => b.key === v.backend);
    if (backend) {
      const intro = backend.autostart
        ? "Web UI đã thử tự khởi động llama-server và service edge trên laptop nhưng không được (lỗi ở trên). " +
          "Có thể chạy tay, mỗi lệnh trong một terminal:"
        : backend.key === "uno_q" ? "Chạy service trên board, rồi forward cổng về PC:" : "Chạy service rồi kiểm tra:";
      parts.push(el("h3", "", "Cách khởi động"), el("p", "muted", intro), ...backend.commands.map(commandBlock));
    }
  } else {
    const t = v.timings_ms || {};
    const model = v.model || {};
    const usage = model.usage || {};
    // kết quả inference: gắp khối nào, đặt vào ô nào; so với cách đọc câu theo luật
    const answer = el("div", "vlm-answer");
    v.steps.forEach((s, i) => {
      const line = el("p");
      line.append(el("b", "", `VLM${v.steps.length > 1 ? ` bước ${i + 1}` : ""}:`), " gắp khối ", chip(s.color),
        " → đặt vào ô ", chip(s.zone), el("span", "muted", ` (${ms(t.vlm)})`));
      answer.append(line);
    });
    if (v.rule_steps) {
      const same = JSON.stringify(v.rule_steps) === JSON.stringify(v.steps);
      const rule = el("p", same ? "ok" : "bad");
      rule.append(same ? "Khớp với cách đọc câu theo luật: " : "Khác với cách đọc câu theo luật: ");
      v.rule_steps.forEach((s, i) => rule.append(i ? ", " : "", chip(s.color), " → ", chip(s.zone)));
      answer.append(rule);
    } else {
      answer.append(el("p", "muted", "Câu ngoài các dạng mẫu: không có cách đọc theo luật để so sánh."));
    }
    if (v.warnings.length) {
      const list = el("ul", "warn-list");
      for (const w of v.warnings) list.append(el("li", "", w));
      answer.append(list);
    }
    parts.push(answer, el("h3", "", "Chuỗi kỹ năng sinh từ kết quả VLM"),
      Object.assign(el("div"), {id: "vlm-chain"}));
    // chi tiết: bảng perception và thời gian của service, thu gọn mặc định
    const table = el("table");
    const head = el("tr");
    for (const h of ["Màu", "X (mm)", "Y (mm)", "Yaw (°)", "Sai số xy so với mô phỏng (mm)"]) head.append(el("th", "", h));
    table.append(head);
    for (const o of v.objects) {
      const row = el("tr");
      const cell = el("td");
      cell.append(chip(o.color));
      row.append(cell, ...[fmt(o.x_mm, 1), fmt(o.y_mm, 1), fmt(o.yaw_deg, 1), fmt(o.error_mm, 1)]
        .map((text) => el("td", "", text)));
      table.append(row);
    }
    parts.push(details(`Perception: ${v.objects.length} khối nhìn thấy (hệ world)`, table,
      el("p", "muted", "Sai số so với pose thật của mô phỏng chỉ để đánh giá, không dùng để điều khiển robot.")));
    parts.push(details("Thời gian của service",
      kvBox([["Giải mã ảnh", ms(t.decode)], ["Perception", ms(t.perception)], ["VLM", ms(t.vlm)],
        ["Tổng trong service", ms(t.total)], ["Khứ hồi từ PC", ms(v.round_trip_s * 1000)],
        ...(v.startup_s ? [["Khởi động service trên laptop", `${fmt(v.startup_s, 1)} s`]] : []),
        ["Prompt", `${model.prompt_version ?? "–"} · token vào ${usage.prompt_tokens ?? "–"}, ` +
          `ra ${usage.completion_tokens ?? "–"}`]])));
  }
  $("vlm-body").replaceChildren(...parts);
  if (!failed) renderVlmChain(v, UI.tele);
  $("vlm-modal").hidden = false;
}

function details(title, ...body) {
  const box = el("details", "more");
  box.append(el("summary", "", title), ...body);
  return box;
}

async function planVlm(id) {
  UI.vlmPlanning = true;
  if (UI.tele && UI.tele.vlm) renderVlmChain(UI.tele.vlm, UI.tele);
  try {
    await run("plan_vlm", {id}, "Đang chạy thử chuỗi gắp-thả theo kết quả VLM…");
  } finally {
    UI.vlmPlanning = false;
  }
}

// khối kỹ năng sau "phát hiện vật", theo PICK_PLACE_SKILLS của server
const MOTION_SKILLS = ["approach", "pick", "transfer", "place", "home"];
const SKILL_LABELS = {wait: "chờ lập kế hoạch", passed: "chạy thử: qua", planning: "đang chạy thử…",
  planned: "đã lập kế hoạch", done: "xong", bad: "lỗi ở khối này", ok: "xong"};

// trạng thái từng khối chuyển động: wait | passed | planning | planned | run | done | bad
function skillStates(v, t, plan) {
  const m = v.motion || null;
  const states = {};
  const upTo = (current, here) => MOTION_SKILLS.forEach((k, i) => {
    states[k] = i < current ? "passed" : i === current ? here : "wait";
  });
  if (UI.vlmPlanning) upTo(Math.max(0, MOTION_SKILLS.indexOf(t.planning_skill)), "planning");
  else if (m && m.state === "failed") upTo(Math.max(0, MOTION_SKILLS.indexOf(m.skill)), "bad");
  else if (m && m.state === "planned" && plan) {
    const progress = plan.run;
    for (const b of plan.skills) {
      let s = "planned";
      // dừng giữa khối (validator từ chối, DỪNG): khối đó lỗi, các khối sau giữ "đã lập kế hoạch"
      if (progress && progress.done >= b.start + b.steps) s = "done";
      else if (progress && progress.done >= b.start) s = progress.end === null ? "run" : "bad";
      states[b.key] = s;
    }
  } else MOTION_SKILLS.forEach((k) => { states[k] = "wait"; });
  return states;
}

function skillCard(no, title, kind, status, label, lines) {
  const card = el("div", "skill sk-" + status);
  const head = el("div", "skill-head");
  head.append(el("span", "skill-no", String(no)), el("b", "", title));
  card.append(head, el("div", "skill-kind", kind), el("div", "skill-state", label));
  for (const line of lines) {
    const row = el("div", "skill-line");
    row.append(...(Array.isArray(line) ? line : [line]));
    card.append(row);
  }
  return card;
}

// chuỗi khối kỹ năng sinh từ kết quả VLM: phát hiện vật -> tiếp cận (motion plan) -> gắp -> tới điểm thả
// (motion plan) -> thả -> về home; trạng thái theo telemetry (chạy thử, thực thi, kết quả)
function renderVlmChain(v, t) {
  const box = $("vlm-chain");
  if (!box || !t || t.q_deg === undefined) return;
  const busy = t.state !== "ready" || t.halted;
  const m = v.motion || null;
  const plan = v.plan_current ? t.plan : null;
  const progress = plan && plan.run;  // tiến độ thực thi; không đặt tên run: che hàm run()
  const metrics = (t.task && t.task.metrics) || {};
  const key = JSON.stringify([v.id, busy, m, v.plan_current, plan && plan.executed, progress, UI.vlmPlanning,
    t.planning_skill, metrics.success, fmt(metrics.error_xy_m * 1000, 0), t.task && t.task.task]);
  if (key === UI.vlmChainKey) return;
  UI.vlmChainKey = key;
  if (v.steps.length !== 1) {
    box.replaceChildren(el("p", "bad", `Plan có ${v.steps.length} bước: chưa có executor nhiều bước, chỉ chạy được ` +
      "plan một bước."));
    return;
  }
  const step = v.steps[0];
  const planner = (UI.info && UI.info.planner && UI.info.planner.name) || "planner";
  const states = skillStates(v, t, plan);
  const blocks = {};
  for (const b of (plan ? plan.skills : [])) blocks[b.key] = b;
  const label = (k) => {
    const b = blocks[k];
    if (states[k] === "run") return `đang thực thi ${fmt(100 * (progress.done - b.start) / Math.max(1, b.steps), 0)}%`;
    if (states[k] === "bad" && progress) return progress.end === "rejected" ? "validator từ chối" : "dừng ở khối này";
    return SKILL_LABELS[states[k]];
  };
  const timing = (b) => (b ? [`lập ${fmt(b.planning_time_s, 2)} s · chạy ${fmt(b.duration_s, 1)} s`] : []);
  const route = (b) => (b && b.route ? [`${b.route}, ${b.waypoints ?? "–"} waypoint`] : []);

  // 1. phát hiện vật: kết quả perception của khối VLM chọn
  const o = v.objects.find((x) => x.color === step.color);
  const detect = o
    ? skillCard(1, "Phát hiện vật", `perception · ${v.label}`, "ok", "thấy khối", [
      [chip(o.color), ` (${fmt(o.x_mm, 0)}, ${fmt(o.y_mm, 0)}) mm`], `yaw ${fmt(o.yaw_deg, 1)}°`,
      `sai số ${o.error_mm === null ? "–" : fmt(o.error_mm, 1) + " mm"} · ${ms((v.timings_ms || {}).perception)}`])
    : skillCard(1, "Phát hiện vật", `perception · ${v.label}`, "bad", `không thấy khối ${step.color}`, []);
  const zoneLine = (text) => [text, chip(step.zone)];
  const cards = [detect,
    skillCard(2, "Tiếp cận vật", `motion plan · ${planner}`, states.approach, label("approach"),
      blocks.approach ? [...route(blocks.approach), ...timing(blocks.approach)] : ["tới tư thế tiền-gắp trên khối"]),
    skillCard(3, "Gắp vật", "pick: hạ · kẹp · nhấc", states.pick, label("pick"),
      blocks.pick ? [`nhấc ${fmt((blocks.pick.lift_m || 0) * 1000, 0)} mm`, ...timing(blocks.pick)]
        : ["hạ thẳng, đóng kẹp, nhấc lên"]),
    skillCard(4, "Tới điểm thả", `motion plan · ${planner}`, states.transfer, label("transfer"),
      [zoneLine("trên ô "), ...route(blocks.transfer), ...timing(blocks.transfer)]),
    skillCard(5, "Thả vật", "place: hạ · mở · rút", states.place, label("place"),
      blocks.place ? [zoneLine("vào ô "), `xoay cổ tay ${fmt(blocks.place.turn_deg, 0)}°`, ...timing(blocks.place)]
        : [zoneLine("hạ vào ô "), "mở kẹp, rút lên"]),
    skillCard(6, "Về home", "không gian khớp", states.home, label("home"),
      blocks.home ? [`chạy ${fmt(blocks.home.duration_s, 1)} s`] : ["về tư thế home"])];
  const flow = el("div", "flow");
  cards.forEach((card, i) => flow.append(...(i ? [el("span", "flow-arrow", "→"), card] : [card])));

  // điều khiển và kết quả của cả chuỗi
  const bar = el("div", "row chain-bar");
  const notes = [];
  if (t.task && t.task.task !== "pick_place") {
    notes.push(el("p", "bad", "Chỉ chạy được với task pick_place (đổi trong mục Cấu hình rồi chạy lại VLM)."));
  } else if (!o) {
    notes.push(el("p", "bad", `Perception không thấy khối ${step.color}: không lập kế hoạch được.`));
  } else if (UI.vlmPlanning) {
    bar.append(el("span", "", "Đang chạy thử cả chuỗi trong mô phỏng; robot chưa chuyển động…"));
  } else if (!plan || (m && m.state === "failed")) {
    bar.append(button(m ? "Lập kế hoạch lại" : "Lập kế hoạch chuyển động", "primary", busy, () => planVlm(v.id)),
      el("span", "muted", "Chạy thử cả chuỗi trong mô phỏng; đích gắp là pose perception, tâm ô lấy từ cấu hình."));
    if (m && m.state === "failed") notes.push(el("p", "bad pre", errorText(m.error)));
    else if (m && m.state === "planned") notes.push(el("p", "muted", "Kế hoạch trước không còn được giữ (đã lập " +
      "kế hoạch khác, đổi cảnh hoặc đã thực thi rồi reset)."));
  } else if (!plan.executed) {
    bar.append(button("Thực thi", "primary", busy, () => run("execute_plan", {vlm_id: v.id})),
      el("span", "muted", `${plan.steps} bước (${fmt(plan.duration_s, 1)} s); từng action qua validator, ` +
        "DỪNG/Esc hủy."));
  } else if (progress && progress.end === null) {
    bar.append(el("span", "", `Đang thực thi… còn ${fmt(t.motion ? t.motion.remaining_s : 0, 1)} s`));
  } else if (progress && progress.end !== "done") {
    const why = progress.reason ? `${progress.end}: ${progress.reason}` : progress.end;
    notes.push(el("p", "bad", `Thực thi dừng giữa chừng (${why}); robot giữ reference cuối.`));
  } else if (metrics.success) {
    notes.push(el("p", "ok", `Kết quả (mô phỏng chấm): thành công, khối nằm trọn trong ô, đã nhả và đứng yên; ` +
      `lệch tâm ô ${fmt(metrics.error_xy_m * 1000, 1)} mm.`));
  } else {
    const failed = ["lifted", "inside", "on_table", "released", "settled"].filter((k) => !metrics[k]);
    notes.push(el("p", "bad", `Kết quả (mô phỏng chấm): chưa đạt (${failed.join(", ") || "–"}); lệch tâm ô ` +
      `${fmt(metrics.error_xy_m * 1000, 1)} mm.`));
  }
  box.replaceChildren(flow, bar, ...notes);
}

function renderLog(messages) {
  const newest = messages.length ? messages[messages.length - 1] : null;
  const key = newest ? `${messages.length}|${newest.time}|${newest.text}` : "";
  if (key === lastMessage) return;
  lastMessage = key;
  $("log").replaceChildren(...[...messages].reverse().map((m) => {
    const item = el("li", m.level);
    item.append(el("time", "", m.time), document.createTextNode(m.text));
    return item;
  }));
}

// ---------- khung hình và khung nhìn ----------

function showFrame(name, blob) {
  latestFrame[name] = blob;
  if (decoding[name]) return;
  decoding[name] = true;
  const next = latestFrame[name];
  latestFrame[name] = null;
  createImageBitmap(next).then((bitmap) => {
    const canvas = name === "viewer" ? $("viewer") : $("cam-" + name);
    if (canvas) {
      if (canvas.width !== bitmap.width || canvas.height !== bitmap.height) {
        canvas.width = bitmap.width;
        canvas.height = bitmap.height;
      }
      canvas.getContext("2d").drawImage(bitmap, 0, 0);
      if (name === "viewer") frames++;
    }
    bitmap.close();
  }).catch((error) => console.warn(`frame ${name}: ${error}`)).finally(() => {
    decoding[name] = false;
    if (latestFrame[name]) showFrame(name, latestFrame[name]);
  });
}

function connect() {
  UI.ws = new WebSocket(`ws://${location.host}/ws`);
  UI.ws.binaryType = "arraybuffer";
  UI.ws.onopen = sendOverlay;
  UI.ws.onmessage = (event) => {
    if (typeof event.data === "string") {
      onTelemetry(JSON.parse(event.data));
      return;
    }
    const bytes = new Uint8Array(event.data);
    const n = bytes[0];
    const name = new TextDecoder().decode(bytes.subarray(1, 1 + n));
    showFrame(name, new Blob([bytes.subarray(1 + n)], {type: "image/jpeg"}));
  };
  UI.ws.onclose = () => {
    $("state").textContent = STATES.disconnected;
    $("state").className = "pill disconnected";
    setTimeout(connect, 1000);
  };
}

function setupViewer() {
  const canvas = $("viewer");
  let drag = null;
  let sum = {dx: 0, dy: 0};
  let scheduled = false;
  canvas.addEventListener("contextmenu", (event) => event.preventDefault());
  canvas.addEventListener("mousedown", (event) => {
    drag = {action: event.button === 2 || event.shiftKey ? "pan" : "rotate", x: event.clientX, y: event.clientY};
    event.preventDefault();
  });
  window.addEventListener("mouseup", () => { drag = null; });
  window.addEventListener("mousemove", (event) => {
    if (!drag) return;
    const height = canvas.clientHeight || 1;
    sum.dx += (event.clientX - drag.x) / height;
    sum.dy += (event.clientY - drag.y) / height;
    drag.x = event.clientX;
    drag.y = event.clientY;
    if (scheduled) return;
    scheduled = true;
    const action = drag.action;
    setTimeout(() => {  // gộp chuyển động chuột ~30 ms một lần để không làm ngập WebSocket
      if (sum.dx || sum.dy) sendWS({type: "view", action, dx: sum.dx, dy: sum.dy});
      sum = {dx: 0, dy: 0};
      scheduled = false;
    }, 30);
  });
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    sendWS({type: "view", action: "zoom", dx: 0, dy: Math.sign(event.deltaY) * 0.05});
  }, {passive: false});
}

function sendOverlay() {
  sendWS({type: "overlay", plan: $("ov-plan").checked, s2: $("ov-s2").checked, task: $("ov-task").checked,
    search: $("ov-search").checked});
}

// ---------- nút bấm ----------

function plannerArgs() {
  const params = {};
  for (const k of PLANNER_KEYS) params[k] = Number($("pp-" + k).value);
  if (UI.info && UI.info.planner && UI.info.planner.params.cartesian) {
    params.cartesian = {};
    for (const k of CARTESIAN_KEYS) params.cartesian[k] = k === "attempts" ? parseInt($("pc-" + k).value, 10)
      : Number($("pc-" + k).value);
  }
  return {name: UI.info ? UI.info.planner.name : undefined, params};
}

function planTarget() {
  const target = document.querySelector('input[name="plan-target"]:checked').value;
  return target === "task" ? {target} : {target, ...flangeArgs()};
}

function setupButtons() {
  $("stop").addEventListener("click", () => {
    fetch("/api/stop", {method: "POST"}).then(() => toast("Đã gửi DỪNG: robot giữ các khớp đo được"));
  });
  window.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      event.preventDefault();
      $("stop").click();
    }
  });
  $("cfg-apply").addEventListener("click", () => {
    const args = {seed: parseInt($("cfg-seed").value, 10) || 0};
    for (const kind of ["scene", "task", "planner", "kinematics", "camera"]) args[kind] = $("cfg-" + kind).value;
    run("configure", args, "Đang dựng lại mô phỏng…");
  });
  $("cfg-reset").addEventListener("click", () => run("reset", {seed: parseInt($("cfg-seed").value, 10) || 0}));
  $("cfg-random").addEventListener("click", () => run("reset", {random: true}));
  $("task-apply").addEventListener("click", () => run("instruction", {text: $("task-text").value}));
  $("planner-apply").addEventListener("click", () => run("set_planner", plannerArgs()));
  $("plan").addEventListener("click", () => run("plan", planTarget(), "Đang lập kế hoạch…"));
  $("plan-exec").addEventListener("click", () => run("execute_plan"));
  $("plan-clear").addEventListener("click", () => run("clear_plan"));
  $("plan-compare").addEventListener("click", async () => {
    const result = await run("compare_planners", planTarget(), "Đang so sánh các planner…");
    if (!result) return;
    const box = $("compare");
    const head = el("tr");
    for (const h of ["Planner", "Kết quả", "Số bước", "Đường TCP (m)", "Lập (s)"]) head.append(el("th", "", h));
    box.replaceChildren(head, ...result.rows.map((r) => {
      const row = el("tr");
      const why = r.success ? "được" : (PLAN_REASONS[r.reason] ? PLAN_REASONS[r.reason][0] : r.reason);
      [r.planner, why, r.steps ?? "–", fmt(r.tcp_path_m, 3), fmt(r.planning_time_s, 2)]
        .forEach((v) => row.append(el("td", "", String(v))));
      return row;
    }));
  });
  $("joints-take").addEventListener("click", () => { if (UI.tele) takeJoints(UI.tele); });
  $("joints-move").addEventListener("click", () => {
    const n = UI.info.robot.dof;
    const q = Array.from({length: n}, (_, i) => Number($("jt-" + i).value));
    run("move_joints", {q_deg: q});
  });
  $("home").addEventListener("click", () => run("home"));
  $("flange-take").addEventListener("click", () => { if (UI.tele) takeFlange(UI.tele); sendTarget(); });
  $("flange-move").addEventListener("click", () => run("move_flange", flangeArgs(), "Đang lập kế hoạch…"));
  document.querySelectorAll("#flange input").forEach((input) => input.addEventListener("input", sendTarget));
  $("vlm-run").addEventListener("click", async () => {
    // câu trong ô Nhiệm vụ; ô trống thì dùng câu lệnh của cảnh hiện tại
    const text = $("task-text").value.trim() || (UI.tele && UI.tele.task ? UI.tele.task.instruction : "");
    const select = $("vlm-backend");
    const label = select.selectedOptions.length ? select.selectedOptions[0].textContent : select.value;
    try {
      const result = await api("vlm_plan", {backend: select.value, instruction: text});
      UI.vlmPending = result.id;
      toast(`Đã gửi ảnh eih + câu lệnh tới ${label}; đang chờ VLM…`);
    } catch (e) {
      // lỗi đã hiện trong toast và trong nhật ký của server
    }
  });
  $("vlm-show").addEventListener("click", () => { if (UI.tele && UI.tele.vlm) showVlm(UI.tele.vlm); });
  $("vlm-stop").onclick = () => $("stop").click();
  $("vlm-close").addEventListener("click", () => { $("vlm-modal").hidden = true; });
  $("vlm-modal").addEventListener("click", (event) => {
    if (event.target === $("vlm-modal")) $("vlm-modal").hidden = true;  // bấm ra ngoài hộp thoại
  });
  $("grip-open").addEventListener("click", () => run("gripper", {value: 0}));
  $("grip-close").addEventListener("click", () => run("gripper", {value: 1}));
  ["ov-plan", "ov-s2", "ov-task", "ov-search"].forEach((id) => $(id).addEventListener("change", sendOverlay));
}

function sendTarget() {
  sendWS({type: "target", target: flangeArgs()});  // trục mờ của flange đích trong khung nhìn
}

window.addEventListener("DOMContentLoaded", () => {
  setupViewer();
  setupButtons();
  loadSession().then(connect);
});

let frames = 0, sampledAt = performance.now();
setInterval(() => {
  const now = performance.now();
  $("fps").textContent = Math.round(frames * 1000 / (now - sampledAt)) + " FPS";
  frames = 0;
  sampledAt = now;
}, 1000);

const panels = [...document.querySelectorAll(".right > section")];
const tools = [...document.querySelectorAll("nav button")];
const icons = [
  "M4 6h16M4 12h16M4 18h16M8 3v6m8 0v6m-6 0v6",
  "M12 2l3 7 7 3-7 3-3 7-3-7-7-3 7-3Z",
  "M5 17V9a4 4 0 0 1 8 0v6a3 3 0 0 0 6 0V5m-3 3 3-3 3 3M3 17h4v4H3Z",
  "M2 12h5l3-8 4 16 3-8h5",
  "M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"
];
tools.forEach((button, i) => {
  button.insertAdjacentHTML("afterbegin", '<svg aria-hidden="true" viewBox="0 0 24 24"><path d="' + icons[i] + '"/></svg>');
  button.onclick = () => {
    panels.forEach((panel, k) => { panel.hidden = k !== Number(button.dataset.panel); });
    tools.forEach(b => b.setAttribute("aria-pressed", String(b === button)));
  };
});
tools[0].click();
$("level").onchange = () => {
  const basic = $("level").value === "basic";
  document.body.classList.toggle("basic", basic);
  if (basic) document.querySelector('[name="plan-target"][value="task"]').checked = true;
};
$("level").onchange();
$("expand").onclick = () => {
  const wide = document.body.classList.toggle("wide");
  $("expand").setAttribute("aria-pressed", String(wide));
  $("expand").textContent = wide ? "Thu gọn" : "Mở rộng";
};
