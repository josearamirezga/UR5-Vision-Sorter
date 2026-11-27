"""Loopback executor. Runs the same supervisor as the pendant, without a motion client."""
import queue
import socket
import struct
import threading
import time
from .operator_control import Report
from .operator_flow import DROP, FIELDS, Flow, Op, Phase
from .operator_routes import catalog, routes
from .service import robot_exchange


class SimFlow(Flow):
    def __init__(self,manifest):
        vars(self).update(FIELDS)
        self.table=routes(manifest)
        self.poses=catalog(manifest)
        self.actions={a["id"]:a for a in manifest["actions"]}
        self.sequence=0

    def valid_target(self,arg):
        i=arg%1000
        return 1<=i<=len(self.poses) and arg==i+1000*self.poses[i-1].low

    def route_leg(self,path,leg):
        legs=self.table.get(path)
        if legs is None or leg>len(legs):
            return -1
        return legs[leg] if leg<len(legs) else 0

    def abort(self,reason):
        self.busy=False
        self.conveyor_armed=False
        self.belt=0
        self.reason=reason
        self.phase=Phase.FAULT if reason else Phase.STOPPED

    def sensor_ready(self):
        return bool(self.sensor)

    def launch(self,n):
        self.active=n
        self.busy=True
        if n==2:
            self.conveyor_armed=True
        elif n==28:
            self.request+=1
            self.shape=0

    def complete(self,reply=None):
        n=self.active
        self.busy=False
        if n==28:
            if reply is None or reply.request_id!=self.request:
                self.abort(122)
                return
            try:
                reply.validate(self.request)
            except ValueError:
                self.abort(123)
                return
            if reply.status in (1,2,4,9,10):
                self.pending_retry=reply.status
            elif reply.status:
                self.abort(100+reply.status)
                return
            self.shape=reply.class_code
        if n==DROP:
            if self.load!=1:
                self.abort(16)
                return
            self.load=0
        load=self.actions.get(n,{}).get("load_after")
        if load is not None:
            self.load={"empty":0,"object":1,"camera":2}[load]
        self.finished_leg(n)

    @property
    def s(self):
        return Report(self.sequence,int(self.phase),self.step,self.last,self.load,self.fed,
                      self.cyl,self.cube,self.shape,self.request,self.reason,self.sensor,
                      self.belt,self.cursor,self.pending_retry,self.active)


class OperatorRobot:
    def __init__(self,manifest,control_address,vision_address,*,delay=.10,**kwargs):
        if any(addr[0]!="127.0.0.1" for addr in (control_address,vision_address)):
            raise ValueError("Simulation requires IPv4 loopback")
        self.control_address=control_address
        self.vision_address=vision_address
        self.build=manifest["build_id"]
        self.engine=SimFlow(manifest)
        self.delay=delay
        self.stop_event=threading.Event()
        self.thread=None
        self.error=None

    def start(self):
        self.thread=threading.Thread(target=self.run,daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    def run(self):
        flow=self.engine
        results=queue.Queue()
        def capture(vision,request):
            try:
                results.put(robot_exchange(*self.vision_address,request,sock=vision))
            except (ValueError,OSError):
                results.put(None)
        try:
            with socket.create_connection(self.control_address,2) as ctrl, socket.create_connection(self.vision_address,2) as vision:
                ctrl.settimeout(.005)
                ctrl.sendall(f"HELLO 2 {self.build}\n".encode())
                pending=b""
                seen=time.monotonic()
                sent=0.
                deadline=0.
                capturing=False
                while not self.stop_event.is_set():
                    try:
                        data=ctrl.recv(256)
                        if not data:
                            return
                        pending+=data
                    except socket.timeout:
                        pass
                    while len(pending)>=12:
                        seq,op,arg=struct.unpack("!iii",pending[:12])
                        pending=pending[12:]
                        if seq>flow.sequence:
                            flow.sequence=seq
                            flow.command(Op(op),arg)
                            seen=time.monotonic()
                    now=time.monotonic()
                    flow.clock=now
                    if now-seen>2 and flow.phase not in (8,9):
                        flow.abort(142)
                    flow.sensor=int(flow.step==13)
                    flow.belt=int(flow.conveyor_armed and flow.phase==1 and not flow.sensor and flow.step!=28)
                    if flow.busy and now>=deadline:
                        if capturing:
                            try:
                                reply=results.get_nowait()
                            except queue.Empty:
                                pass
                            else:
                                capturing=False
                                flow.complete(reply)
                        else:
                            flow.complete()
                    if not flow.busy:
                        flow.dispatch()
                        if flow.busy:
                            deadline=now+self.delay
                            if flow.active==28:
                                capturing=True
                                threading.Thread(target=capture,args=(vision,flow.request),daemon=True).start()
                    if now-sent>=.03:
                        ctrl.sendall(flow.s.encode())
                        sent=now
        except (ValueError,OSError) as exc:
            if not self.stop_event.is_set():
                self.error=exc
