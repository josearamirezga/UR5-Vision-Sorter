"""Produce proposed silhouettes and a 3D preview from archived data only."""
from __future__ import annotations
import copy,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
sys.path.insert(0,str(ROOT))
import cv2,numpy as np
from vision_sorter.config import load,save_json
from vision_sorter.vision import Classifier
from vision_sorter.scene import annotated_preview,figure,clearance_report
from vision_sorter.sequence import load_manifest

def main():
    c=load();c=copy.deepcopy(c)
    c["vision"].update(mode="hsv_or_dark",dark_value_max=50,fill_holes=True)
    save_json(ROOT/"presets/picturepoint_silhouette.json",c)
    out=ROOT/"outputs/camera_merge_preview";out.mkdir(parents=True,exist_ok=True)
    panels=[];records=[]
    for source in sorted((ROOT/"reference/pendant_export_2026-11-17/photos").glob("*.jpg")):
        im=cv2.imread(str(source));classifier=Classifier(c,model={})
        overlay,mask,result=annotated_preview(im,c,classifier)
        cv2.imwrite(str(out/(source.stem+"_mask.png")),mask)
        cv2.imwrite(str(out/(source.stem+"_annotated.jpg")),overlay)
        cv2.imwrite(str(out/(source.stem+"_silhouette.png")),cv2.cvtColor(mask,cv2.COLOR_GRAY2BGR))
        panels.append(cv2.resize(overlay,(640,360)))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        significant=[n for n in contours if cv2.contourArea(n)>=im.shape[0]*im.shape[1]*c["vision"]["min_area_fraction"]]
        records.append({"file":source.name,"significant_contours":len(significant),"scene_status":result.status.name,
                        "foreground_fraction":float(np.count_nonzero(mask)/mask.size),"runtime_authorized":False})
        if "11_37_00" in source.name:
            checks={"black_cylinder_interior_foreground_fraction":float(np.mean(mask[650:770,830:960]>0)),
                    "white_background_foreground_fraction":float(np.mean(mask[200:800,50:270]>0))}
    while len(panels)%3:panels.append(np.full((360,640,3),245,np.uint8))
    cv2.imwrite(str(out/"reference_contact_sheet.jpg"),np.vstack([np.hstack(panels[i:i+3]) for i in range(0,len(panels),3)]))
    manifest=load_manifest();figure(manifest).savefig(out/"taught_paths.png",dpi=150)
    clearance=clearance_report(manifest);save_json(out/"discard_clearance.json",clearance)
    report={"build_id":manifest["build_id"],"proposal_only":True,"active_config_changed":False,"photos":records,"pixel_checks":checks,
            "camera_used":False,"robot_connected":False,"physical_calibration":"pending",
            "discard_clearance":clearance}
    save_json(out/"report.json",report)
    if checks["black_cylinder_interior_foreground_fraction"]<.99 or checks["white_background_foreground_fraction"]>.01:
        raise ValueError("Proposed silhouette fails known black/background photo checks")
    print(json.dumps({"reference_photos":len(records),"pixel_checks":checks,"discard_proxy_checks_passed":clearance["proxy_checks_passed"],
                      "real_discard_enabled":False,"active_config_changed":False},indent=2))
if __name__=="__main__":main()
