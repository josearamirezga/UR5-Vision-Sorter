"""Motion-only excursions through taught waypoints. Group numbers describe the departure context."""
from __future__ import annotations

# Each chain is a sequence of uninterrupted taught moves. Boundaries deliberately
# exclude changes in load, sensor waits, and inspection/pallet decisions.
CHAINS = ((1,), (4,5), (8,9,10), (12,), (15,16), (18,19,20), (22,23,24),
          (26,27), (29,30), (32,33,34), (36,), (37,38), (42,55),
          (43,44), (48,55), (55,))
PATHS = {}
for chain in CHAINS:
    for start, group in enumerate(chain):
        for end in range(start,len(chain)):
            PATHS[group,chain[end]] = chain[start:end+1]

def add_chain(group, chain):
    for end,target in enumerate(chain):
        PATHS[group,target] = chain[:end+1]

# Both entry routes start at the checked initial joint pose. CamPickAppr to
# CamPickExit reverses the taught 32->57 joint transfer with the empty tool.
add_chain(58,(1,))
add_chain(58,(23,24))
add_chain(58,(23,29,27))
add_chain(58,(23,29,33,34))
add_chain(56,(29,30))   # From camera hold at PicturePoint, keep the camera gripped.
add_chain(61,(36,37,38))
add_chain(62,(36,43,44))

# PolyScope lists repeated occurrences as different rows. Preserve the approved
# approach for this departure even when the operator selects another occurrence.
SAME_POSE=((19,22,33,36),(20,34),(23,57),(24,30),(26,29,32))
for (group,target),path in list(PATHS.items()):
    for equivalent in SAME_POSE:
        if target in equivalent:
            for row in equivalent:
                PATHS.setdefault((group,row),path)

def visit_group(step, last, load, route, fed, cyl, cube, mode, blocked):
    if blocked or mode not in (0,2):
        return 0
    if (step in (1,23) and last==0 and load==0 and fed==0):
        return 58
    if step==36:
        if load==1 and route==1 and cyl<6:return 61
        if load==1 and route==2 and cube<6:return 62
        return 0
    if step in (37,38) and (route!=1 or cyl>=6):return 0
    if step in (43,44) and (route!=2 or cube>=6):return 0
    if step in (4,5,8) and fed>=12:return 0
    if step==56 and (mode!=2 or load!=2):return 0
    return step if (step,step) in PATHS or step==56 else 0

def script_routes():
    """Emit fixed-length arrays supported by CB3. Zero terminates the route."""
    width=max(map(len,PATHS.values()))+1
    lines=["def vs_visit_path(group, dest):"]
    for (group,target),path in sorted(PATHS.items()):
        padded=list(path)+[0]*(width-len(path))
        lines.extend((f"  if group == {group} and dest == {target}:",
                      f"    return {padded}", "  end"))
    lines.extend((f"  return {[0]*width}", "end"))
    return "\n".join(lines)

def script_group():
    ordinary=sorted({group for group,_ in PATHS if group<=55})
    valid=" or ".join(f"vs_step == {group}" for group in ordinary)
    return f"""def vs_visit_group():
  if not vs_armed or not vs_motion_commissioned or (vs_mode != 0 and vs_mode != 2):
    return 0
  end
  if vs_busy or vs_visit > 0 or vs_target > 0 or vs_finishing or vs_drain or (vs_state != 0 and vs_state != 3):
    return 0
  end
  if (vs_step == 1 or vs_step == 23) and vs_last == 0 and vs_load == 0 and vs_fed == 0:
    return 58
  elif vs_step == 36:
    if vs_load == 1 and vs_route == 1 and vs_cyl < 6:
      return 61
    elif vs_load == 1 and vs_route == 2 and vs_cube < 6:
      return 62
    end
    return 0
  elif (vs_step == 37 or vs_step == 38) and (vs_route != 1 or vs_cyl >= 6):
    return 0
  elif (vs_step == 43 or vs_step == 44) and (vs_route != 2 or vs_cube >= 6):
    return 0
  elif (vs_step == 4 or vs_step == 5 or vs_step == 8) and vs_fed >= 12:
    return 0
  elif vs_step == 56:
    if vs_mode == 2 and vs_load == 2:
      return 56
    end
  elif {valid}:
    return vs_step
  end
  return 0
end"""

def script_worker():
    # CB3 supports flat lists. Each generated leg keeps its own six joints and TCP pose.
    depth=max(map(len,PATHS.values()))
    code=["thread vs_visit_worker():",
          "  local legs = vs_visit_path(vs_visit_from, vs_visit)"]
    for i in range(depth):
        code.extend((f"  local q{i} = get_actual_joint_positions()",
                     f"  local p{i} = get_actual_tcp_pose()",
                     f"  if legs[{i}] != 0:",
                     f"    global vs_motion_type = vs_kind(legs[{i}])",
                     f"    vs_run_action(legs[{i}])", "  end"))
    code.extend(("  global vs_state = 0", "  while not vs_visit_return:", "    sync()", "  end"))
    for i in reversed(range(depth)):
        code.extend((f"  if legs[{i}] != 0 and vs_error == 0:",
                     f"    global vs_motion_type = vs_kind(legs[{i}])",
                     "    if vs_motion_type == 1:", f"      movej(q{i}, a=0.5, v=0.25, r=0)",
                     "    else:", f"      movel(p{i}, a=0.2, v=0.05, r=0)", "    end",
                     f"    if not vs_at_visit_origin(q{i}):", "      global vs_error = 18",
                     "    end", "  end"))
    code.extend(("  global vs_done = True", "end"))
    return "\n".join(code)

