"""Finite motion catalog. All approach, target and exit legs reference the 45 mm export."""
from dataclasses import dataclass
from .operator_flow import HOME, DROP


@dataclass(frozen=True)
class Pose:
    name: str
    enter: tuple
    leave: tuple
    from_previous: tuple
    to_previous: tuple
    low: bool = False


def slot_action(action, slot):
    return 1000 + 16 * action + slot


def catalog(manifest):
    poses = [Pose("Home · Punto_de_paso_8", (), (), (), ())]
    def add(name, entry, exit_path, low=False, *, via=(), back_via=()):
        previous = poses[-1]
        previous_target = previous.enter[-1] if previous.enter else HOME
        poses.append(Pose(name, tuple(entry), (*exit_path, HOME), (*via, entry[-1]),
                          (*back_via, previous_target), low))

    add("Pick_Approach", [1], [])
    def pallet(label, group, approach, transit, back, first_via):
        pallet_data = manifest["pallets"][group]
        for slot in range(pallet_data["capacity"]):
            ap, place, retreat = (slot_action(n, slot) for n in (approach, approach+1, approach+4 if group=="source" else approach+5))
            prefix = f"{label} {slot+1:02}"
            via = ()
            back_via = ()
            if slot == 0:
                via = first_via
                if group == "cube":
                    # Returning from the cube station to the last cylinder exit.
                    back_via = (55, *poses[-1].enter[:-1])
            elif slot % pallet_data["nx"] == 0:
                # Cross to a new row through the station transit, clear of occupied slots.
                via = (1,) if group == "source" else (55, 19)
                back_via = (*via, slot_action(approach, slot-1))
            add(prefix+" · approach", [*transit, ap], back, via=via, back_via=back_via)
            add(prefix+" · slot", [*transit, ap, place], [retreat, *back], True)
            add(prefix+" · exit", [*transit, ap, retreat], back)
    pallet("Source","source",4,[1],[1],())
    source_exit_approach = poses[-1].enter[:-1]
    # The final two columns list intermediate moves for Next and Previous.
    # Leave low conveyor and inspection poses linearly before a joint transfer.
    for name,enter,leave,low,via,back_via in [
        ("Conveyor feed approach · Punto_de_paso_2",[9],[],False,(),source_exit_approach),
        ("Conveyor feed · Punto_de_paso_4",[9,10],[12],True,(),(12,)),
        ("Conveyor feed exit · Punto_de_paso_5",[9,12],[],False,(),()),
        ("Conveyor pickup approach · Punto_de_paso_3",[15],[],False,(),(9,)),
        ("Conveyor pickup · Punto_de_paso_1",[15,16],[18],True,(),(18,)),
        ("Conveyor pickup exit · Punto_de_paso_6",[15,18],[],False,(),()),
        ("InspectionPAppr",[19],[],False,(),(15,)),
        ("InspectionPick",[19,20],[22],True,(),(22,)),
        ("CamPickAppr · camera dock",[23],[],False,(22,),(19,)),
        ("CamPickExit",[23,29],[23],False,(),()),
        ("PicturePoint",[23,29,27],[29,23],False,(),()),
        ("Pallet transit · Punto_de_paso_9",[55],[],False,(29,57),(57,29))]:
        add(name,enter,leave,low,via=via,back_via=back_via)
    pallet("Cylinder","cylinder",37,[19],[55],(19,))
    pallet("Cube","cube",43,[19],[55],(55,19))
    return poses


def routes(manifest):
    poses = catalog(manifest)
    table = {i:p.enter for i,p in enumerate(poses,1)}
    table.update({200+i:p.leave for i,p in enumerate(poses,1)})
    table.update({700+i:p.from_previous for i,p in enumerate(poses,1) if i > 1})
    # Route 800 + destination row starts at the immediately following row.
    table.update({800+i:p.to_previous for i,p in enumerate(poses[1:],1)})
    # Last completed batch action -> withdrawal before joint Home.
    # A held part is released at its confirmed stopped pose. A held camera is docked.
    retreat = {0:(), 1:(), 2:(), 3:(), 4:(1,), 5:(8,1), 6:(8,1),
               7:(DROP,8,1), 8:(DROP,1), 9:(DROP,), 10:(DROP,12),
               11:(12,), 12:(), 13:(), 14:(), 15:(), 16:(18,),17:(DROP,18),
               18:(DROP,),19:(DROP,),20:(DROP,22),21:(22,),22:(),23:(),
               24:(32,23),25:(31,32,23),26:(30,31,32,23),
               27:(29,30,31,32,23),28:(29,30,31,32,23),
               29:(30,31,32,23),30:(31,32,23),31:(32,23),32:(23,),
               33:(),34:(36,),35:(DROP,36),36:(DROP,),37:(DROP,55),
               38:(DROP,42,55),39:(42,55),40:(42,55),41:(42,55),42:(55,),
               43:(DROP,55),44:(DROP,48,55),45:(48,55),46:(48,55),
               47:(48,55),48:(55,),55:()}
    for n,path in retreat.items():
        # Finish a controlled stop with open fingers. Widen after withdrawal
        # from a low slot. The camera and held-part releases already open fully.
        table[400+n]=(*path, *((102,) if DROP not in path and 31 not in path else ()), HOME)
    table[600]=(HOME,)  # Ordinary batch completion preserves the 45 mm release.
    return table
