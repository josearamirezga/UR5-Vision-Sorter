"""Serial inspection server with per-connection idempotency and bounded capture."""
from __future__ import annotations
from collections import OrderedDict
from datetime import datetime, timezone
from pathlib import Path
import json
import socket
import threading
import time
import uuid
import cv2
import numpy as np
from .camera import CameraError
from .config import project_path, save_json
from .protocol import Reply, parse_request, MAX_LINE
from .vision import Classifier, Result, Status

def write_image(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}")

class Inspector:
    def __init__(self, config, source, classifier=None, run_dir=None):
        self.config, self.source = config, source
        self.classifier = classifier or Classifier(config)
        self.run_dir = project_path(run_dir or config["storage"]["runs"])
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.inspections = 0

    def inspect(self, request_id, connection_id):
        self.inspections += 1
        start = time.monotonic()
        deadline = start+self.config["network"]["inspection_deadline_s"]
        folder = self.run_dir / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
                    + f"_{connection_id}_{request_id}")
        folder.mkdir()
        classifier = self.classifier
        model_info = {"classifier_method": classifier.method}
        if classifier.method == "neural":
            model_info.update(model_sha256=classifier.network.digest, min_confidence=classifier.min_confidence)
        attempts = []
        result = Result(status=Status.INTERNAL,reason="Inspection did not complete")
        for attempt in (1,2):
            image = None
            attempt_start = time.monotonic()
            try:
                remaining = deadline-time.monotonic()
                if remaining <= 0:
                    result = Result(status=Status.TIMEOUT,reason="Inspection deadline exceeded")
                else:
                    image = self.source.capture(time.monotonic(),
                        min(self.config["camera"]["timeout_s"],remaining))
                    result = classifier.classify(image)
                    if time.monotonic() >= deadline:
                        result.label,result.status,result.reason = "unknown",Status.TIMEOUT,"Inspection deadline exceeded"
            except CameraError as exc:
                result = Result(status=Status.CAMERA,reason=str(exc))
            except Exception as exc:
                result = Result(status=Status.INTERNAL,reason=f"{type(exc).__name__}: {exc}")
            record = result.record()
            record.update(**model_info, attempt=attempt,elapsed_ms=round((time.monotonic()-attempt_start)*1000,3))
            # A camera failure has no original image. Save a clearly labeled placeholder, not a fake capture.
            try:
                if image is not None:
                    write_image(folder/f"attempt_{attempt}_original.png",image)
                    annotated = classifier.annotate(image,result)
                else:
                    annotated = np.zeros((160,640,3),np.uint8)
                    cv2.putText(annotated,"NO CAMERA FRAME",(12,40),cv2.FONT_HERSHEY_SIMPLEX,0.8,(0,0,255),2)
                mask = result.mask if result.mask is not None else np.zeros(annotated.shape[:2],np.uint8)
                write_image(folder/f"attempt_{attempt}_mask.png",mask)
                write_image(folder/f"attempt_{attempt}_annotated.png",annotated)
                save_json(folder/f"attempt_{attempt}.json",record)
            except Exception as exc:
                result = Result(status=Status.INTERNAL,reason=f"Audit storage failed: {exc}")
                record = {**result.record(), **model_info}
            attempts.append(record)
            if result.status == Status.OK or time.monotonic() >= deadline:
                break
        if time.monotonic() >= deadline:
            result.label,result.status,result.reason = "unknown",Status.TIMEOUT,"Inspection deadline exceeded"
        if result.status == Status.UNRECOGNIZED_OBJECT and (len(attempts)!=2 or any(
                a["status"]!=int(Status.UNRECOGNIZED_OBJECT) for a in attempts)):
            result.label,result.status,result.reason = "unknown",Status.AMBIGUOUS,"Discard requires two valid single-object unrecognized inspections"
        summary = result.record()
        summary.update(**model_info, request_id=request_id,connection_id=connection_id,
                       configured_geometry=classifier.uses_configured_geometry,
                       elapsed_ms=round((time.monotonic()-start)*1000,3),attempts=attempts)
        save_json(folder/"inspection.json",summary)
        print(json.dumps({"request_id":request_id,"label":result.label,"status":result.status.name,
                          "elapsed_ms":summary["elapsed_ms"]}),flush=True)
        return Reply(request_id,result.code,int(result.status))

class Server:
    def __init__(self, config, inspector):
        self.config, self.inspector = config, inspector
        self.stop_event = threading.Event()
        self.ready = threading.Event()
        self.address = None
        self.error = None

    def stop(self):
        self.stop_event.set()

    def serve_forever(self):
        try:
            with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as listener:
                listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
                listener.bind((self.config["network"]["host"],self.config["network"]["port"]))
                listener.listen(1)
                listener.settimeout(0.2)
                self.address = listener.getsockname()
                self.ready.set()
                print(f"Listening on {self.address[0]}:{self.address[1]}",flush=True)
                while not self.stop_event.is_set():
                    try:
                        client,peer = listener.accept()
                    except socket.timeout:
                        continue
                    with client:
                        self._connection(client)
        except Exception as exc:
            self.error = exc
            self.ready.set()
            raise

    def _connection(self, client):
        connection_id = uuid.uuid4().hex[:8]
        cache = OrderedDict()
        highest = 0
        pending = b""
        partial_started = None
        client.settimeout(0.2)
        while not self.stop_event.is_set():
            try:
                chunk = client.recv(256)
                if not chunk:
                    return
                if not pending:
                    partial_started = time.monotonic()
                pending += chunk
                while b"\n" in pending:
                    line,pending = pending.split(b"\n",1)
                    if len(line)+1 > MAX_LINE:
                        return
                    try:
                        request_id = parse_request(line+b"\n")
                    except ValueError:
                        return  # Invalid framing: close; robot must hold rather than interpret text as numbers.
                    if request_id in cache:
                        reply = cache[request_id]
                    elif request_id <= highest:
                        reply = Reply(request_id,0,Status.INVALID_REQUEST)
                    else:
                        highest = request_id
                        try:
                            reply = self.inspector.inspect(request_id,connection_id)
                            reply.validate(request_id)
                        except Exception as exc:
                            print(f"Inspection failed closed: {exc}",flush=True)
                            reply = Reply(request_id,0,Status.INTERNAL)
                        cache[request_id] = reply
                        if len(cache)>256:
                            cache.popitem(last=False)
                    client.sendall(reply.encode())
                    partial_started = time.monotonic() if pending else None
                if len(pending) >= MAX_LINE:
                    return
            except socket.timeout:
                if partial_started is not None and time.monotonic()-partial_started > self.config["network"]["partial_request_timeout_s"]:
                    return
            except (ConnectionError,OSError):
                return

def robot_exchange(host,port,request_id,*,fragment=False,sock=None,timeout=5.0):
    deadline = time.monotonic()+timeout
    own = sock is None
    sock = sock or socket.create_connection((host,port),timeout=timeout)
    try:
        sock.settimeout(timeout)
        message = f"CAPTURE {request_id}\n".encode()
        if fragment:
            for part in (message[:3],message[3:8],message[8:]):
                sock.sendall(part)
                time.sleep(0.01)
        else:
            sock.sendall(message)
        line=b""
        while not line.endswith(b"\n"):
            remaining=deadline-time.monotonic()
            if remaining<=0:raise socket.timeout("Five-second total reply deadline exceeded")
            sock.settimeout(remaining)
            byte=sock.recv(1)
            if not byte:
                raise ConnectionError("Connection closed before a complete reply")
            line+=byte
            if len(line)>128:
                raise ValueError("Overlong reply")
        from .protocol import decode_reply
        return decode_reply(line,request_id)
    finally:
        if own:
            sock.close()
