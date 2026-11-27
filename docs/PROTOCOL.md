# Ethernet application protocols

Python listens on two configurable TCP ports. The UR5 opens both connections to the computer's Ethernet address. Offline rehearsal uses loopback. The current release is identified by `ba730511428deb59`.

| Channel | Port | Purpose |
|---|---|---|
| Inspection | 50000 | Capture request and shape result |
| Operator | 50001 | Supervised commands, acknowledgement, and robot state |

## Inspection request and response

The request is ASCII with a final LF byte.

```text
CAPTURE 17\n
```

IDs are positive integers from 1 to 2000000000. Request lines are limited to 64 bytes. The reader buffers fragmented packets until LF and closes malformed or abandoned partial requests.

The response is three numeric fields in parentheses followed by LF.

```text
(17,1,0)\n
```

The fields are request ID, class code, and status. Class `1` means cylinder, `2` means cube, and `0` means unknown. Every nonzero status requires class zero. Status zero requires an accepted cylinder or cube.

| Status | Name | Meaning |
|---|---|---|
| 0 | OK | Shape accepted |
| 1 | NO_OBJECT | No significant foreground contour |
| 2 | AMBIGUOUS | No unique acceptance or inconsistent geometry |
| 3 | CAMERA | Missing or invalid image source, frame, or region |
| 4 | MULTIPLE_OBJECTS | Multiple significant contours |
| 5 | INVALID_REQUEST | Older ID outside the retained cache |
| 6 | TIMEOUT | Inspection processing deadline exceeded |
| 7 | NOT_CALIBRATED | Required profile or background setup unavailable |
| 8 | INTERNAL | Processing or audit-storage failure |
| 9 | CLIPPED | Object touches the inspection boundary |
| 10 | UNRECOGNIZED_OBJECT | Complete single-object frames remain unrecognized |

The pendant reads three numbers with `socket_read_ascii_float` and checks the returned count, request identifier, status, and class before selecting a destination. The current operator keeps unresolved scenes for inspection retry. Historical releases included a commissioned discard proposal, which belongs to their own control logic.

The service waits for a newly read frame after the request. It allows one automatic fresh-frame retry within a four-second inspection deadline. The pendant response timeout is five seconds. Each attempt has its own audit record.

The last 256 results are cached per connection, including unknown results. A duplicate request receives its original result. An operator-requested retry uses a new ID. A fresh connection creates fresh session/cache state. Classification reports contain no robot coordinates.

## Operator handshake

The current pendant sends this ASCII line before exchanging state:

```text
HELLO 2 ba730511428deb59\n
```

Python verifies the protocol and matching build identifier. A mismatch asks the operator to load the matching pendant release. A new session clears queued commands and waits for explicit operator action.

## Commands and acknowledgements

Python sends three signed 32-bit integers in network byte order. Their values are sequence number, operation, and argument.

| Operation | Code |
|---|---|
| Heartbeat | 0 |
| Start batch | 1 |
| Pause | 2 |
| Continue | 3 |
| Full cycle stop | 4 |
| Retry inspection | 5 |
| Visit selected pose | 6 |
| Stop motion | 7 |
| Next pose | 8 |
| Previous pose | 9 |

The interface constructs arguments appropriate to the selected action and confirmation. The controller validates state, readiness, and target eligibility before acting. Use the application controls so these checks and acknowledgements remain coordinated.

The pendant returns sixteen comma-separated numbers in parentheses followed by LF. Their order is:

```text
sequence,phase,step,last,load,fed,cylinder,cube,shape,request_id,reason,sensor,belt,cursor,retry,active
```

The acknowledgement sequence must lie between the previous reported sequence and the last command sent. Python sends a heartbeat every 0.25 seconds when otherwise idle. A two-second loss of feedback terminates the operator session.

The pendant owns the motion workers, conveyor state, and placement counters. The application displays their reported progress and sends operator intent. [Operating behavior](PALLET_SORT_OPERATOR.md)

## Offline checks

`run.cmd control` starts the current interface with the virtual peer and synthetic images. `run.cmd demo` exercises the classifier and inspection connection. To test a separately running inspection server:

```powershell
.\run.cmd simulate --host 127.0.0.1 --port 50000 --count 2 --fragment --duplicate
```

The simulator validates received results before reporting the resulting sort/hold decision. [Universal Robots TCP guide](https://docs.universal-robots.com/tutorials/communication-protocol-tutorials/tcp-ip-client.html)
