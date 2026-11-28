"""Exercise the real desktop window in loopback-only mode and capture its own UI."""
from __future__ import annotations
import json,sys,time
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import tkinter as tk
from PIL import ImageGrab
from vision_sorter.gui import Application
from vision_sorter.control import Command,State
from vision_sorter.config import save_json

def main():
    out=ROOT/"outputs/camera_merge_preview";out.mkdir(parents=True,exist_ok=True)
    errors=[];window=tk.Tk()
    window.report_callback_exception=lambda kind,value,tb:errors.append(f"{kind.__name__}: {value}")
    def wait(predicate,timeout=8):
        deadline=time.monotonic()+timeout
        while time.monotonic()<deadline:
            window.update()
            if errors:raise RuntimeError(errors[0])
            if predicate():return
            time.sleep(.025)
        raise TimeoutError("Desktop UI did not reach expected state")
    app=None
    with patch("cv2.VideoCapture",side_effect=AssertionError("Camera access forbidden")),patch("tkinter.messagebox.askokcancel",return_value=True),patch("tkinter.messagebox.showerror",side_effect=lambda *args:errors.append(str(args))):
        try:
            app=Application(window,live=False)
            wait(lambda:app.controller and app.controller.connected and app.snapshot is not None)
            def send(op,arg=0):
                wait(lambda:not app.controller.action_pending)
                app.send(op,arg)
                wait(lambda:not app.controller.action_pending)
            wait(app.route_ready)
            app.begin_route(Command.CAMERA,0)
            wait(lambda:app.snapshot.step==23)
            for _ in range(5):send(Command.NEXT)
            wait(lambda:app.snapshot.step==56 and app.last_frame is not None)
            send(Command.INSPECT)
            wait(lambda:app.snapshot.request_id==1)
            assert app.snapshot.step==56 and app.snapshot.load==2
            window.update()
            import ctypes
            from ctypes import wintypes
            user32=ctypes.windll.user32
            user32.GetAncestor.argtypes=(wintypes.HWND,wintypes.UINT)
            user32.GetAncestor.restype=wintypes.HWND
            handle=user32.GetAncestor(window.winfo_id(),2)
            title=ctypes.create_unicode_buffer(256)
            user32.GetWindowTextW(handle,title,256)
            if title.value!="UR5 Vision | Guided setup":
                raise RuntimeError("Refusing capture of a different window")
            capture=ImageGrab.grab(window=int(handle))
            if capture.width<600 or capture.height<400:raise RuntimeError("Invalid app-window capture")
            capture.save(out/"control_window.png")
            send(Command.DONE)
            wait(lambda:app.snapshot.state==State.FINISHED)
            assert app.snapshot.load==0
            report={"build_id":app.manifest["build_id"],"passed":not errors,"ui_callback_errors":errors,"camera_view_held_at_step":56,
                    "request_id":app.snapshot.request_id,"camera_return_completed":True,
                    "camera_accessed":False,"robot_connected":False,"network":"loopback only"}
            save_json(out/"window_smoke.json",report);print(json.dumps(report,indent=2))
        finally:
            if app:app.close()
            else:window.destroy()
    return 0
if __name__=="__main__":raise SystemExit(main())
