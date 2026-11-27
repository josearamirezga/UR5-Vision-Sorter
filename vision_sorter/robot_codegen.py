"""Generate the bounded CB3 controller from immutable taught action records."""
from __future__ import annotations
import re
from .control import LOAD
from .pose_visit import script_routes, script_group, script_worker

def numbers(values):return "["+",".join(f"{v:.15g}" for v in values)+"]"
def generate(m,settings):
    actions=m["actions"]
    lines=[
        "# Generated from the November 17 taught export. No arbitrary PC motion commands.",
        "# Motion and automatic commissioning guards must be enabled on the pendant after checks.",
        "global vs_motion_commissioned = False","global vs_auto_commissioned = False",
        "global vs_discard_commissioned = "+("True" if m["discard"]["commissioned"] else "False"),
        'global vs_pc_ip = "'+settings["pc_ip"]+'"',
        "global vs_control_port = "+str(settings["port"]),
        "global vs_vision_port = "+str(settings["vision_port"]),
        "global vs_sensor_di = 0","global vs_conveyor_do = 4","global vs_stop_delay = 1.0",
        "global vs_settle = 0.5","global vs_age = 0.0","global vs_clock = 0.0",
        "global vs_conveyor_armed = False","global vs_belt_stopped = True",
        "global vs_sensor_state = 0","global vs_belt_state = 0",
        "global vs_seq = 0","global vs_state = 0","global vs_step = 0","global vs_last = 0",
        "global vs_load = 0","global vs_fed = 0","global vs_cyl = 0","global vs_cube = 0",
        "global vs_discard = 0","global vs_class = 0","global vs_request = 0","global vs_reason = 0",
        "global vs_route = 0","global vs_mode = -1","global vs_armed = False",
        "global vs_busy = False","global vs_done = False","global vs_error = 0",
        "global vs_active = 0","global vs_target = 0","global vs_finishing = False",
        "global vs_drain = False","global vs_history = False","global vs_reversing = False",
        "global vs_origin_q = [0,0,0,0,0,0]","global vs_origin_pose = p[0,0,0,0,0,0]",
        "global vs_back_q = [0,0,0,0,0,0]","global vs_back_pose = p[0,0,0,0,0,0]",
        "global vs_back_step = 0","global vs_back_type = 0","global vs_motion_type = 0",
        "global vs_worker_handle = 0","global vs_visit = 0","global vs_visit_from = 0","global vs_visit_return = False",
        "global cont_1 = 0","global cont_2 = 0","global cont_3 = 0",
        "global pose_1 = p[0,0,0,0,0,0]","global pose_2 = p[0,0,0,0,0,0]",
        "global pose_3 = p[0,0,0,0,0,0]"]
    lines += [script_group(), script_routes(), """
def vs_lv(v):
  if vs_mode != 1:
    if v > 0.05:
      return 0.05
    end
  end
  return v
end
def vs_la(a):
  if vs_mode != 1:
    if a > 0.2:
      return 0.2
    end
  end
  return a
end
def vs_jv(v):
  if vs_mode != 1:
    if v > 0.25:
      return 0.25
    end
  end
  return v
end
def vs_ja(a):
  if vs_mode != 1:
    if a > 0.5:
      return 0.5
    end
  end
  return a
end

# Single conveyor writer; CB3 sync() is a documented 125 Hz / 8 ms physical tick.
# Use sync rather than a 20 ms sleep, which would quantize to 24 ms and drift timers.
thread vs_io_loop():
  local present_for = 0.0
  while True:
    global vs_age = vs_age + 0.008
    global vs_clock = vs_clock + 0.008
    local present = get_standard_digital_in(vs_sensor_di)
    if present:
      present_for = present_for + 0.008
    else:
      present_for = 0.0
    end
    local allowed = vs_conveyor_armed and vs_visit == 0 and vs_age < 2.0 and vs_state < 4
    local running = allowed and (not present or present_for < vs_stop_delay)
    global vs_sensor_state = 0
    global vs_belt_state = 0
    if present:
      global vs_sensor_state = 1
    end
    if running:
      global vs_belt_state = 1
    end
    set_standard_digital_out(vs_conveyor_do, running)
    global vs_belt_stopped = not running
    sync()
  end
end

def vs_telemetry():
  local msg = "("
  local values = [vs_seq,vs_state,vs_step,vs_last,vs_load,vs_fed,vs_cyl,vs_cube,vs_discard,vs_class,vs_request,vs_reason,vs_sensor_state,vs_belt_state,vs_visit,vs_visit_group()]
  local i = 0
  while i < 16:
    if i > 0:
      msg = str_cat(msg, ",")
    end
    msg = str_cat(msg, values[i])
    i = i + 1
  end
  msg = str_cat(msg, ")")
  if not socket_send_string(msg, "vs_control"):
    return False
  end
  return socket_send_byte(10, "vs_control")
end

def vs_abort(reason):
  global vs_conveyor_armed = False
  global vs_target = 0
  if vs_busy:
    if not vs_done:
      kill vs_worker_handle
    end
    if vs_motion_type == 2:
      stopl(1.0)
    else:
      stopj(2.0)
    end
    if vs_motion_type == 3:
      rq_stop("1")
    end
  end
  global vs_visit = 0
  global vs_visit_return = False
  global vs_busy = False
  global vs_history = False
  global vs_reason = reason
  global vs_state = 4
  if reason != 0:
    global vs_state = 5
  end
end

def vs_inspect():
  sleep(vs_settle)
  if vs_request >= 2000000000:
    global vs_error = 120
    return 0
  end
  global vs_request = vs_request + 1
  global vs_class = 0
  local msg = str_cat("CAPTURE ", vs_request)
  if not socket_send_string(msg, "vs_vision"):
    global vs_error = 121
    return 0
  end
  if not socket_send_byte(10, "vs_vision"):
    global vs_error = 121
    return 0
  end
  local reply = socket_read_ascii_float(3, "vs_vision", timeout=5.0)
  if reply[0] != 3:
    global vs_error = 106
    return 0
  end
  if reply[1] != vs_request:
    global vs_error = 122
    return 0
  end
  local shape = reply[2]
  local status = reply[3]
  if status == 0 and (shape == 1 or shape == 2):
    global vs_class = shape
  elif status == 10 and shape == 0:
    global vs_class = 0
  elif shape == 0 and status >= 1 and status <= 9 and floor(status) == status:
    if vs_mode != 2:
      global vs_error = 100 + status
    end
    return 0
  else:
    global vs_error = 123
    return 0
  end
  if vs_mode == 2:
    return 0
  end
  if shape == 1:
    if vs_cyl >= 6:
      global vs_error = 14
    else:
      global vs_route = 1
    end
  elif shape == 2:
    if vs_cube >= 6:
      global vs_error = 14
    else:
      global vs_route = 2
    end
  elif vs_discard_commissioned:
    global vs_route = 3
  else:
    global vs_error = 13
  end
  return 0
end
""".strip()]
    for key,p in m["pallets"].items():
        counter=p["counter"];logical={"source":"vs_fed","cylinder":"vs_cyl","cube":"vs_cube"}[key]
        lines.append(f"def vs_prepare_{key}():")
        lines.append(f"  global {counter} = {logical}")
        lines.extend("  global "+s for s in p["prepare"])
        lines.append("end")
    barriers=[a["id"] for a in actions if a["barrier"]]
    lines.append("def vs_barrier(n):\n  return "+" or ".join(f"n == {i}" for i in barriers)+"\nend")
    lines.append("def vs_kind(n):")
    for value,kind in ((1,"movej"),(2,"movel"),(3,"grip")):
        ids=[a["id"] for a in actions if a["kind"]==kind]
        lines.append("  if "+" or ".join(f"n == {i}" for i in ids)+f":\n    return {value}\n  end")
    lines.append("  return 0\nend")
    reversible=[a["id"] for a in actions if a["kind"] in ("movej","movel") and not a.get("pallet") and not a.get("commit") and a["id"] not in (49,50,54)]
    lines.append("def vs_reversible(n):\n  return "+" or ".join(f"n == {i}" for i in reversible)+"\nend")
    lines.append("def vs_next(n):")
    lines.append("""
  if n == 27 and vs_mode == 2:
    return 56
  elif n == 28:
    if vs_mode == 2:
      return 56
    end
    return 29
  elif n == 32 and vs_finishing:
    return 57
  elif n == 36:
    if vs_route == 1:
      return 37
    elif vs_route == 2:
      return 43
    elif vs_route == 3:
      return 49
    end
    return 0
  elif n == 42 or n == 48 or n == 54:
    return 55
  elif n == 55:
    if vs_mode == 2 or vs_finishing or vs_cyl + vs_cube + vs_discard >= 12:
      return 0
    end
    return 1
  elif n == 57:
    return 55
  end
  return n + 1
end
def vs_reachable(target):
  if target < 1 or target > 55 or vs_step == 0:
    return False
  end
  local n = vs_step
  local i = 0
  while i < 58:
    if n == target:
      return True
    end
    if n == 28 and vs_route == 0:
      return False
    end
    if n == 55 or n == 56:
      return False
    end
    n = vs_next(n)
    i = i + 1
  end
  return False
end
""".strip())
    lines.append("def vs_run_action(n):")
    for a in actions:
        lines.append(("  if " if a["id"]==1 else "  elif ")+f'n == {a["id"]}:')
        if a["id"] in (4,37,43):lines.append("    vs_prepare_"+a["pallet"]+"()")
        if a["id"]==2:lines.append("    global vs_conveyor_armed = True")
        code=a["code"]
        if a["id"]==13:
            code="""local elapsed = 0.0
while not get_standard_digital_in(vs_sensor_di) or not vs_belt_stopped:
  if elapsed >= 30.0:
    global vs_error = 130
    return 0
  end
  sleep(0.05)
  elapsed = elapsed + 0.05
end"""
        elif a["id"]==28:code="vs_inspect()"
        elif a.get("route")=="discard" and a["kind"]=="movel":
            if a["preview_only"]:
                code="global vs_error = 13"
            else:code=f"movel(p{numbers(a['pose'])}, a=vs_la(1.2), v=vs_lv(0.25))"
        if a["kind"] in ("movej","movel") and code.startswith(("movej","movel")):
            prefix="j" if a["kind"]=="movej" else "l"
            code=re.sub(r"a=([0-9.eE+-]+)",rf"a=vs_{prefix}a(\1)",code)
            code=re.sub(r"v=([0-9.eE+-]+)",rf"v=vs_{prefix}v(\1)",code)
            code=re.sub(r", r=[0-9.eE+-]+",", r=0.0",code)
        if not code:code="sync()"
        lines.extend("    "+s for s in code.splitlines())
        if a.get("load_after") is not None:lines.append(f'    global vs_load = {LOAD[a["load_after"]]}')
    lines.append("  end\n  return 0\nend")
    lines.append("""
def vs_at_visit_origin(saved):
  local actual = get_actual_joint_positions()
  local i = 0
  while i < 6:
    if actual[i] - saved[i] > 0.005 or actual[i] - saved[i] < -0.005:
      return False
    end
    i = i + 1
  end
  return True
end""".strip())
    lines.append(script_worker())
    lines.append("""
thread vs_worker():
  if vs_reversing:
    if vs_back_type == 2:
      movel(vs_back_pose, a=0.2, v=0.05)
    else:
      movej(vs_back_q, a=0.5, v=0.25)
    end
  else:
    vs_run_action(vs_active)
  end
  global vs_done = True
end

def vs_start_action():
  if vs_step == 0 or vs_step == 56 or vs_busy or vs_state >= 4:
    return False
  end
  if vs_step == 1 and vs_fed >= 12:
    vs_abort(12)
    return False
  end
  if vs_step == 49 and not vs_discard_commissioned:
    vs_abort(13)
    return False
  end
  global vs_active = vs_step
  global vs_origin_q = get_actual_joint_positions()
  global vs_origin_pose = get_actual_tcp_pose()
  global vs_motion_type = vs_kind(vs_step)
  global vs_done = False
  global vs_error = 0
  global vs_busy = True
  global vs_state = 1
  global vs_worker_handle = run vs_worker()
  return True
end

def vs_finish_action():
  join vs_worker_handle
  global vs_busy = False
  if vs_error != 0:
    vs_abort(vs_error)
    return 0
  end
  if vs_visit != 0:
    global vs_visit = 0
    global vs_visit_return = False
    global vs_state = 0
    return 0
  end
  if vs_reversing:
    global vs_reversing = False
    global vs_step = vs_back_step
    global vs_history = False
    global vs_state = 0
    return 0
  end
  if vs_active == 12:
    global vs_fed = vs_fed + 1
  end
  if vs_active == 55 and vs_mode != 2 and not vs_finishing:
    if vs_load != 0 or vs_cyl + vs_cube + vs_discard >= vs_fed:
      vs_abort(15)
      return 0
    end
    if vs_route == 1:
      global vs_cyl = vs_cyl + 1
    elif vs_route == 2:
      global vs_cube = vs_cube + 1
    elif vs_route == 3:
      global vs_discard = vs_discard + 1
    else:
      vs_abort(16)
      return 0
    end
  end
  global vs_history = vs_reversible(vs_active)
  if vs_history:
    global vs_back_step = vs_active
    global vs_back_type = vs_motion_type
    global vs_back_q = vs_origin_q
    global vs_back_pose = vs_origin_pose
  end
  global vs_last = vs_active
  global vs_step = vs_next(vs_active)
  global vs_state = 0
  if vs_finishing and (vs_active == 8 or vs_active == 12 or vs_active == 22 or vs_active == 26 or vs_active == 36):
    global vs_step = 0
    global vs_drain = False
  end
  if vs_step == 0:
    global vs_state = 2
    global vs_conveyor_armed = False
  end
  if vs_active == 55:
    global vs_route = 0
    global vs_class = 0
  end
  if vs_target == vs_active:
    global vs_target = 0
  end
  return 0
end

def vs_reject(reason):
  global vs_reason = reason
  global vs_state = 3
end

def vs_command(op, arg):
  if op == 7:
    vs_abort(0)
    return 0
  end
  if op == 0:
    return 0
  end
  if vs_state >= 4 or vs_state == 2:
    return 0
  end
  if vs_visit != 0:
    if op == 11 and arg == vs_visit and vs_state == 0 and not vs_visit_return:
      global vs_state = 1
      global vs_visit_return = True
    end
    return 0
  end
  if vs_busy:
    global vs_reason = 1
    return 0
  end
  global vs_state = 0
  global vs_reason = 0
  if op == 10:
    local group = vs_visit_group()
    local legs = vs_visit_path(group, arg)
    if legs[0] == 0:
      vs_reject(17)
    else:
      global vs_visit_from = group
      global vs_visit = arg
      global vs_visit_return = False
      global vs_done = False
      global vs_error = 0
      global vs_motion_type = vs_kind(legs[0])
      global vs_busy = True
      global vs_state = 1
      global vs_worker_handle = run vs_visit_worker()
    end
  elif op == 11:
    vs_reject(17)
  elif op == 9:
    if vs_mode != -1 or arg != 1:
      vs_reject(2)
    else:
      global vs_armed = True
    end
  elif op == 6 or op == 5:
    if vs_mode != -1 or not vs_armed or not vs_motion_commissioned:
      vs_reject(3)
      return 0
    end
    if op == 6 and arg != 0 and arg != 1:
      vs_reject(4)
      return 0
    end
    if op == 6 and arg == 1 and not vs_auto_commissioned:
      vs_reject(5)
      return 0
    end
    if op == 5:
      global vs_mode = 2
      global vs_step = 23
    else:
      global vs_mode = arg
      global vs_step = 1
    end
  elif op == 4:
    global vs_conveyor_armed = False
    if vs_load == 1:
      vs_reject(7)
      return 0
    end
    if vs_load == 2 and vs_last != 25 and vs_last != 26 and vs_last != 27 and vs_last != 28 and vs_last != 29 and vs_last != 30 and vs_step != 56:
      vs_reject(6)
      return 0
    end
    global vs_finishing = True
    global vs_target = 0
    global vs_conveyor_armed = False
    if vs_load == 2:
      if vs_last == 25 or vs_last == 30:
        global vs_step = 31
      elif vs_last == 26 or vs_last == 29:
        global vs_step = 30
      elif vs_last == 27 or vs_last == 28 or vs_step == 56:
        global vs_step = 29
      else:
        vs_reject(6)
        return 0
      end
      global vs_drain = True
    elif vs_load != 0:
      vs_reject(7)
    elif vs_last == 5:
      global vs_step = 8
      global vs_drain = True
    elif vs_last == 11:
      global vs_step = 12
      global vs_drain = True
    elif vs_last == 20 or vs_last == 21:
      global vs_step = 22
      global vs_drain = True
    elif vs_last == 24:
      global vs_step = 26
      global vs_drain = True
    elif vs_last == 31:
      global vs_step = 32
      global vs_drain = True
    elif vs_last == 34:
      global vs_step = 36
      global vs_drain = True
    else:
      global vs_step = 0
      global vs_state = 2
    end
  elif op == 2:
    if not vs_history:
      vs_reject(8)
    else:
      global vs_reversing = True
      global vs_active = vs_back_step
      global vs_motion_type = vs_back_type
      global vs_done = False
      global vs_error = 0
      global vs_busy = True
      global vs_state = 1
      global vs_worker_handle = run vs_worker()
    end
  elif op == 8:
    if vs_mode != 2 or vs_step != 56:
      vs_reject(9)
    else:
      global vs_step = 28
      vs_start_action()
    end
  elif op == 3:
    if (vs_mode != 0 and vs_mode != 2) or not vs_reachable(arg):
      vs_reject(10)
    else:
      global vs_target = arg
      vs_start_action()
    end
  elif op == 1:
    vs_start_action()
  else:
    vs_reject(11)
  end
  return 0
end
""".strip())
    home=numbers(m["home"]["joints"])
    lines.append(f"""
def vs_main():
  set_standard_digital_out(vs_conveyor_do, False)
  local q = get_actual_joint_positions()
  local home = {home}
  local i = 0
  while i < 6:
    if q[i] - home[i] > 0.03 or q[i] - home[i] < -0.03:
      popup("Move to the taught initial pose on the pendant before starting. No automatic homing.", "Known start required", False, True, True)
      halt
    end
    i = i + 1
  end
  if not socket_open(vs_pc_ip, vs_control_port, "vs_control"):
    popup("Start the PC control window and check Ethernet settings.", "Control unavailable", False, True, True)
    halt
  end
  if not socket_open(vs_pc_ip, vs_vision_port, "vs_vision"):
    socket_close("vs_control")
    popup("Vision socket unavailable.", "Vision unavailable", False, True, True)
    halt
  end
  socket_send_string("HELLO 1 {m['build_id']}", "vs_control")
  socket_send_byte(10, "vs_control")
  local io = run vs_io_loop()
  while True:
    local frame = socket_read_binary_integer(3, "vs_control", timeout=0.05)
    if frame[0] == 3:
      if frame[1] < 1 or frame[1] > 2000000000 or frame[2] < 0 or frame[2] > 11 or frame[3] < 0:
        vs_abort(140)
      elif frame[1] > vs_seq:
        global vs_age = 0.0
        global vs_seq = frame[1]
        vs_command(frame[2], frame[3])
      end
    elif frame[0] != 0:
      vs_abort(141)
    end
    if vs_age >= 2.0 and vs_state < 4:
      vs_abort(142)
    end
    if vs_busy and vs_done:
      vs_finish_action()
    end
    if not vs_busy and vs_state < 4 and vs_state != 2 and vs_step != 0 and vs_step != 56:
      if vs_mode == 1 or vs_drain or (vs_target > 0 and not vs_barrier(vs_step)):
        vs_start_action()
      end
    end
    if not vs_telemetry():
      vs_abort(143)
      sleep(0.05)
      kill io
      set_standard_digital_out(vs_conveyor_do, False)
      socket_close("vs_vision")
      socket_close("vs_control")
      halt
    end
    sync()
  end
end
""".strip())
    return "\n\n".join(lines)+"\n"
