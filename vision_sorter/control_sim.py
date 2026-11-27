"""Loopback-only robot emulator for the real two-socket PC application."""
from __future__ import annotations
import queue,socket,threading,time
from .control import Engine,State,Conveyor,decode_command
from .service import robot_exchange

class SimulatedRobot:
    def __init__(self,manifest,control_address,vision_address,*,discard=False,delay=.25):
        for address in (control_address,vision_address):
            if address[0] not in ("127.0.0.1","localhost"):raise ValueError("Simulator is restricted to loopback")
        self.manifest=manifest;self.control_address=control_address;self.vision_address=vision_address
        self.engine=Engine(manifest,discard=discard);self.delay=delay;self.stop_event=threading.Event()
        self.thread=None;self.error=None;self.results=queue.Queue();self.work=False;self.io=Conveyor()
    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True);self.thread.start()
    def stop(self):self.stop_event.set()
    def _action(self):
        active=self.engine.active
        def work():
            reply=None
            try:
                time.sleep(self.delay)
                if active==13:
                    deadline=time.monotonic()+3
                    while not self.stop_event.is_set() and (not self.engine.s.sensor or self.engine.s.belt):
                        if time.monotonic()>deadline:raise TimeoutError("Simulated belt stop timeout")
                        time.sleep(.02)
                if active==28:
                    inspection=robot_exchange(*self.vision_address,self.engine.s.request_id+1,timeout=5)
                    reply=(inspection.class_code,inspection.status)
                self.results.put(("done",reply))
            except Exception:self.results.put(("fault",106))
        self.work=True;threading.Thread(target=work,daemon=True).start()
    def run(self):
        try:
            with socket.create_connection(self.control_address,timeout=2) as sock:
                sock.settimeout(.02)
                sock.sendall(f"HELLO 1 {self.manifest['build_id']}\n".encode())
                pending=b"";last_frame=time.monotonic();last_send=0.;io_time=time.monotonic()
                while not self.stop_event.is_set():
                    try:
                        data=sock.recv(128)
                        if not data:return
                        pending+=data
                        while len(pending)>=12:
                            seq,op,arg=decode_command(pending[:12]);pending=pending[12:]
                            self.engine.command(seq,op,arg);last_frame=time.monotonic()
                    except socket.timeout:pass
                    if time.monotonic()-last_frame>2:self.engine.fault(142)
                    if self.engine.busy and not self.work:self._action()
                    try:
                        kind,value=self.results.get_nowait();self.work=False
                        if self.engine.s.state not in (State.STOPPED,State.FAULT):
                            if kind=="fault":self.engine.fault(value)
                            else:self.engine.complete(value)
                    except queue.Empty:pass
                    s=self.engine.s
                    s.sensor=int(13<=s.step<=17 and self.engine.mode in (0,1))
                    armed=self.engine.conveyor_permit and not s.visit and s.state not in (State.STOPPED,State.FAULT,State.FINISHED)
                    s.belt=int(self.io.update(s.sensor,armed,time.monotonic()-io_time));io_time=time.monotonic()
                    if self.engine.should_run():self.engine.start()
                    if time.monotonic()-last_send>=.05:
                        s.visit_group=self.engine.available_visit_group()
                        sock.sendall(self.engine.s.encode());last_send=time.monotonic()
        except (OSError,ValueError) as exc:self.error=exc

class SyntheticSource:
    """Synthetic scene selected by the UI; never invokes VideoCapture."""
    def __init__(self):self.kind="cylinder";self.frame=None;self.part_number=lambda:1
    def capture(self,*args):
        if self.frame is not None:return self.frame.copy()
        from .demo import scene
        kind=("cylinder" if self.part_number()<=6 else "cube") if self.kind=="batch" else self.kind
        return scene(kind,33,roughness=.04)
