"""Sequenced PC control transport and deterministic hardware-free reference executor."""
from __future__ import annotations
from dataclasses import dataclass
from enum import IntEnum
from collections import deque
import json,math,socket,struct,threading,time
from .config import project_path
from .sequence import action_pose
from .pose_visit import PATHS, visit_group

class Command(IntEnum):
    PING=0; NEXT=1; PREVIOUS=2; GOTO=3; DONE=4; CAMERA=5; MODE=6; STOP=7; INSPECT=8; ARM=9; VISIT=10; RETURN_VISIT=11
class State(IntEnum):
    READY=0; BUSY=1; FINISHED=2; REJECTED=3; STOPPED=4; FAULT=5
LOAD={"empty":0,"object":1,"camera":2}
def command_frame(sequence,op,argument=0):
    if not 1<=sequence<=2_000_000_000 or op not in Command or not 0<=argument<=2_000_000_000:
        raise ValueError("Invalid control command")
    return struct.pack("!iii",sequence,int(op),argument)
def decode_command(data):
    if len(data)!=12:raise ValueError("Expected three network-order 32-bit integers")
    seq,op,arg=struct.unpack("!iii",data)
    command_frame(seq,Command(op),arg)
    return seq,Command(op),arg

@dataclass
class Snapshot:
    sequence:int=0;state:int=0;step:int=0;last:int=0;load:int=0;fed:int=0
    cylinder:int=0;cube:int=0;discard:int=0;shape:int=0;request_id:int=0;reason:int=0;sensor:int=0;belt:int=0
    visit:int=0;visit_group:int=0
    def encode(self):
        return ("("+",".join(str(getattr(self,k)) for k in self.__dataclass_fields__)+")\n").encode("ascii")
    @classmethod
    def decode(cls,line):
        if not line.endswith(b"\n") or len(line)>512:raise ValueError("Invalid telemetry")
        data=json.loads(line.decode().strip().replace("(","[").replace(")","]"))
        if len(data) not in (14,16) or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or int(x)!=x for x in data):raise ValueError("Invalid telemetry fields")
        data=list(map(int,data))
        if data[1] not in range(6) or not 0<=data[2]<=57 or not 0<=data[3]<=57 or data[4] not in (0,1,2):
            raise ValueError("Invalid robot state")
        if data[12] not in (0,1) or data[13] not in (0,1) or min(data[5:9])<0 or data[5]>12 or max(data[6:8])>6 or data[9] not in (0,1,2):raise ValueError("Invalid counter/I/O state")
        if len(data)==16 and (not 0<=data[14]<=57 or data[15] not in ({0}|{g for g,_ in PATHS})):
            raise ValueError("Invalid pose visit telemetry")
        return cls(*data)

class Conveyor:
    """Reference of the sensor-first single writer; stop overrides cannot be cleared by the sensor."""
    def __init__(self,delay=1.0):self.delay=delay;self.active_for=0.
    def update(self,present,enabled,dt):
        self.active_for=self.active_for+dt if present else 0.
        return bool(enabled and (not present or self.active_for<self.delay))

class Engine:
    """Reference sequence logic. No robot motion ports or camera access."""
    def __init__(self,manifest,*,motion=True,automatic=True,discard=False):
        self.manifest=manifest;self.actions={a["id"]:a for a in manifest["actions"]}
        self.motion_allowed=motion;self.auto_allowed=automatic;self.discard_allowed=discard
        self.s=Snapshot();self.mode=-1;self.armed=False;self.busy=False;self.route=0
        self.target=0;self.finishing=False;self.drain=False;self.conveyor_permit=False;self.history=None;self.reverse=False
        self.visit_path=();self.visit_index=0;self.visit_origins=[];self.returning=False
        self.position=manifest["home"]["pose"];self.origin=None;self.active=0
    def fault(self,reason):
        self.s.visit=0;self.returning=False
        self.conveyor_permit=False;self.busy=False;self.s.state=State.FAULT;self.s.reason=reason;self.target=0
    def reject(self,reason):
        self.s.state=State.REJECTED;self.s.reason=reason
    def command(self,seq,op,arg=0):
        if seq<=self.s.sequence:return False
        self.s.sequence=seq
        if op==Command.STOP:
            self.s.visit=0;self.returning=False
            self.conveyor_permit=False
            self.busy=False;self.s.state=State.STOPPED;self.target=0;self.history=None;return True
        if op==Command.PING:return True
        if self.s.state in (State.STOPPED,State.FAULT,State.FINISHED):return False
        if self.s.visit:
            if (op==Command.RETURN_VISIT and arg==self.s.visit and not self.busy
                    and self.s.state==State.READY):
                self.returning=True;self._start_visit_leg();return True
            return False
        if self.busy:self.s.reason=1;return False
        self.s.state=State.READY;self.s.reason=0
        if op==Command.VISIT:
            path=PATHS.get((self.available_visit_group(),arg))
            if not path:self.reject(17);return False
            self.s.visit=arg;self.visit_path=path;self.visit_origins=[]
            self.returning=False;self.visit_index=0
            self._start_visit_leg();return True
        if op==Command.RETURN_VISIT:self.reject(17);return False
        if op==Command.ARM:
            if self.mode!=-1 or arg!=1:self.reject(2);return False
            self.armed=True;return True
        if op in (Command.MODE,Command.CAMERA):
            if self.mode!=-1 or not self.armed or not self.motion_allowed:self.reject(3);return False
            if op==Command.MODE and arg not in (0,1):self.reject(4);return False
            if op==Command.MODE and arg==1 and not self.auto_allowed:self.reject(5);return False
            self.mode=2 if op==Command.CAMERA else arg
            self.s.step=23 if self.mode==2 else 1
            return True
        if op==Command.DONE:
            self.conveyor_permit=False
            if self.s.load==1:self.reject(7);return False
            if self.s.load==2:
                start={25:31,26:30,27:29,28:29,29:30,30:31}.get(self.s.last)
                if self.s.step==56:start=29
                if start is None:self.reject(6);return False
                self.s.step=start;self.drain=True
            else:
                exits={5:8,11:12,20:22,21:22,24:26,31:32,34:36}
                if self.s.last in exits:self.s.step=exits[self.s.last];self.drain=True
                else:self.s.step=0;self.s.state=State.FINISHED
            self.finishing=True;self.target=0
            return True
        if op==Command.PREVIOUS:
            if not self.history or self.history["load"]!=self.s.load:self.reject(8);return False
            self.reverse=True;self.busy=True;self.active=self.history["step"];self.s.state=State.BUSY;return True
        if op==Command.INSPECT:
            if self.mode!=2 or self.s.step!=56:self.reject(9);return False
            self.s.step=28
        elif op==Command.GOTO:
            if self.mode not in (0,2) or not self._reachable(arg):self.reject(10);return False
            self.target=arg
        elif op!=Command.NEXT:
            self.reject(11);return False
        return self.start()
    def available_visit_group(self):
        s=self.s
        blocked=(not self.armed or not self.motion_allowed or self.busy or s.visit or self.target
                 or self.finishing or self.drain or s.state not in (State.READY,State.REJECTED))
        return visit_group(s.step,s.last,s.load,self.route,s.fed,s.cylinder,s.cube,self.mode,blocked)

    def _start_visit_leg(self):
        self.active=self.visit_path[self.visit_index]
        if not self.returning:self.visit_origins.append(list(self.position))
        self.busy=True;self.s.state=State.BUSY

    def _complete_visit_leg(self):
        if self.returning:
            self.position=self.visit_origins.pop()
            if self.visit_index==0:
                self.s.visit=0;self.returning=False;self.visit_path=()
                self.busy=False;self.s.state=State.READY;return
            self.visit_index-=1
        else:
            counts={"source":self.s.fed,"cylinder":self.s.cylinder,"cube":self.s.cube}
            self.position=action_pose(self.manifest,self.actions[self.active],counts)
            if self.visit_index+1==len(self.visit_path):
                self.busy=False;self.s.state=State.READY;return
            self.visit_index+=1
        self._start_visit_leg()

    def _reachable(self,target):
        if not 1<=target<=55 or not self.s.step:return False
        step=self.s.step
        for _ in range(58):
            if step==target:return True
            if step==28 and not self.route:return False
            if step in (55,56):return False
            step=self.next_id(step)
        return False
    def start(self):
        if self.busy or self.s.step in (0,56) or self.s.state in (State.FAULT,State.STOPPED,State.FINISHED):return False
        if self.s.step==1 and self.s.fed>=12:self.fault(12);return False
        if self.s.step==49 and not self.discard_allowed:self.fault(13);return False
        self.active=self.s.step;self.origin=list(self.position);self.busy=True;self.s.state=State.BUSY
        return True
    def next_id(self,step):
        if step==27 and self.mode==2:return 56
        if step==28:return 56 if self.mode==2 else 29
        if step==32 and self.finishing:return 57
        if step==36:return {1:37,2:43,3:49}.get(self.route,0)
        if step in (42,48,54):return 55
        if step==55:return 0 if self.mode==2 or self.finishing or self.s.cylinder+self.s.cube+self.s.discard>=12 else 1
        if step==57:return 55
        return step+1
    def complete(self,reply=None):
        if not self.busy:raise ValueError("No active action")
        if self.s.visit:
            self._complete_visit_leg();return
        self.busy=False
        if self.reverse:
            self.reverse=False;self.position=self.history["origin"]
            self.s.step=self.history["step"];self.history=None;self.s.state=State.READY;return
        a=self.actions[self.active];step=a["id"]
        if step==2:self.conveyor_permit=True
        if step==28:
            self.s.request_id+=1
            if reply is None:reply=(0,7)
            shape,status=reply;self.s.shape=shape;self.history=None
            if self.mode!=2:
                if status==0 and shape in (1,2):
                    if (self.s.cylinder if shape==1 else self.s.cube)>=6:self.fault(14);return
                    self.route=shape
                elif shape==0 and status==10:
                    if not self.discard_allowed:self.fault(13);return
                    self.route=3
                else:self.fault(100+status);return
        if a.get("load_after") is not None:self.s.load=LOAD[a["load_after"]]
        if a.get("commit")=="fed":
            if self.s.fed>=12:self.fault(12);return
            self.s.fed+=1
        if a.get("commit")=="complete" and self.mode!=2 and not self.finishing:
            if self.s.load!=0 or self.s.cylinder+self.s.cube+self.s.discard>=self.s.fed:self.fault(15);return
            name={1:"cylinder",2:"cube",3:"discard"}.get(self.route)
            if name is None:self.fault(16);return
            setattr(self.s,name,getattr(self.s,name)+1)
        if a["kind"] in ("movej","movel"):
            counts={"source":self.s.fed,"cylinder":self.s.cylinder,"cube":self.s.cube}
            if step==12:counts["source"]-=1
            self.position=action_pose(self.manifest,a,counts)
        if a["kind"] in ("movej","movel") and not a.get("commit") and not a.get("pallet"):
            self.history={"step":step,"origin":self.origin,"load":self.s.load}
        else:self.history=None
        self.s.last=step;self.s.step=self.next_id(step);self.s.state=State.READY
        if self.finishing and step in (8,12,22,26,36):self.s.step=0;self.drain=False
        if self.s.step==0:self.s.state=State.FINISHED;self.conveyor_permit=False
        if step==55:self.route=0;self.s.shape=0
        if self.target==step:self.target=0
    def should_run(self):
        if self.busy or self.s.visit or self.s.step in (0,56) or self.s.state in (State.STOPPED,State.FAULT,State.FINISHED):return False
        return self.mode==1 or self.drain or bool(self.target and not self.actions[self.s.step]["barrier"])

class ControlServer:
    """Second PC server. STOP bypasses queued commands; heartbeats are automatic."""
    def __init__(self,host,port,build_id,callback=None,audit_path=None,legacy_build_id=None):
        self.audit_path=project_path(audit_path) if audit_path else None
        self.legacy_build_id=legacy_build_id;self.peer_build=None
        self.last_audited=None
        self.host,self.port,self.build_id=host,port,build_id;self.callback=callback or (lambda s:None)
        self.stop_event=threading.Event();self.ready=threading.Event();self.connected=False
        self.address=None;self.error=None;self.latest=Snapshot();self.events=deque(maxlen=200)
        self.queue=deque();self.lock=threading.Lock();self.sequence=0;self.action_pending=False;self.active_sequence=0;self.client=None;self.thread=None
    def audit(self,event,**data):
        if self.audit_path:
            self.audit_path.parent.mkdir(parents=True,exist_ok=True)
            with self.audit_path.open("a",encoding="utf-8") as stream:
                stream.write(json.dumps({"time_unix":time.time(),"event":event,"build_id":self.peer_build or self.build_id,**data})+"\n")
    def send(self,op,arg=0):
        with self.lock:
            if not self.connected:raise ConnectionError("Robot control is not connected")
            if op in (Command.VISIT,Command.RETURN_VISIT) and self.peer_build!=self.build_id:
                raise ValueError("Install the PoseVisit pendant revision to use Skip to selected.")
            if op==Command.STOP:
                self.queue.clear();self.queue.appendleft((op,arg));self.action_pending=False
            else:
                if self.action_pending:raise RuntimeError("Wait for the current robot action")
                self.action_pending=True;self.active_sequence=0;self.queue.append((op,arg))
    def stop(self):
        if self.connected:
            try:self.send(Command.STOP);time.sleep(.1)
            except OSError:pass
        self.stop_event.set()
        if self.client:
            try:self.client.shutdown(socket.SHUT_RDWR)
            except OSError:pass
    def start(self):
        self.thread=threading.Thread(target=self.serve_forever,daemon=True);self.thread.start()
        if not self.ready.wait(3) or self.error:raise RuntimeError(f"Control server failed: {self.error}")
    def serve_forever(self):
        try:
            with socket.socket() as listener:
                listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                listener.bind((self.host,self.port));listener.listen(1);listener.settimeout(.1)
                self.address=listener.getsockname();self.ready.set()
                while not self.stop_event.is_set():
                    try:client,_=listener.accept()
                    except socket.timeout:continue
                    self.client=client
                    with client:
                        try:self._connection(client)
                        except (OSError,ValueError) as exc:self.events.append(str(exc))
                    self.connected=False;self.client=None;self.action_pending=False
                    with self.lock:self.queue.clear()
        except Exception as exc:self.error=exc;self.ready.set()
    def _connection(self,client):
        client.settimeout(.05);pending=b"";deadline=time.monotonic()+2
        while b"\n" not in pending:
            if time.monotonic()>deadline:raise ValueError("Control hello timeout")
            try:part=client.recv(256)
            except socket.timeout:continue
            if not part:return
            pending+=part
            if len(pending)>512:raise ValueError("Overlong hello")
        hello,pending=pending.split(b"\n",1)
        if hello==f"HELLO 1 {self.build_id}".encode():self.peer_build=self.build_id
        elif self.legacy_build_id and hello==f"HELLO 1 {self.legacy_build_id}".encode():self.peer_build=self.legacy_build_id
        else:raise ValueError("Robot/PC action manifest mismatch")
        self.audit("connected")
        self.connected=True;self.sequence=0;self.latest=Snapshot();self.action_pending=False;self.active_sequence=0
        last_send=0.;last_receive=time.monotonic()
        with self.lock:self.queue.clear()
        while not self.stop_event.is_set():
            now=time.monotonic()
            with self.lock:item=self.queue.popleft() if self.queue else None
            if item is not None or now-last_send>=.25:
                self.sequence+=1;op,arg=item or (Command.PING,0)
                client.sendall(command_frame(self.sequence,op,arg));last_send=now
                if op!=Command.PING:self.audit("command",sequence=self.sequence,command=op.name,argument=arg)
                if op not in (Command.PING,Command.STOP):self.active_sequence=self.sequence
            try:
                part=client.recv(1024)
                if not part:return
                pending+=part
                while b"\n" in pending:
                    line,pending=pending.split(b"\n",1)
                    fields=16 if self.peer_build==self.build_id else 14
                    if line.count(b",")!=fields-1:raise ValueError("Telemetry does not match the connected build")
                    s=Snapshot.decode(line+b"\n")
                    if s.sequence>self.sequence or s.sequence<self.latest.sequence:
                        raise ValueError("Stale/future control acknowledgement")
                    self.latest=s;last_receive=time.monotonic()
                    observed=tuple(getattr(s,k) for k in s.__dataclass_fields__ if k!="sequence")
                    if observed!=self.last_audited:self.audit("state",**s.__dict__);self.last_audited=observed
                    if self.active_sequence and s.sequence>=self.active_sequence and s.state!=State.BUSY:self.action_pending=False
                    self.callback(s)
                if len(pending)>512:raise ValueError("Overlong robot telemetry")
            except socket.timeout:pass
            if time.monotonic()-last_receive>2:raise ConnectionError("Robot telemetry heartbeat lost")
