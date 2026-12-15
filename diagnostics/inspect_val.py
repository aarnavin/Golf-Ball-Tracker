"""Inspect the saved seed-243 model on validation only. Run on a Slurm GPU."""
from pathlib import Path
import csv
from collections import Counter
import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou, smooth

out = Path(__file__).resolve().parent
work = out.parent.parent
rows = []
seen = set()

class Inspect(DetectionValidator):
    def _process_batch(self, pred, batch):
        result = super()._process_batch(pred, batch)
        assert len(batch['cls']) == 1
        name = Path(batch['im_file']).stem
        seen.add(name)
        # Use the validator's own image coordinates and one-to-one matches.
        truth, boxes = batch['bboxes'], pred['bboxes']
        ious = box_iou(truth, boxes)[0].tolist()
        raw = (work / 'data/labels/val' / (name+'.txt')).read_text().split()
        tiny = min(map(float, raw[3:]))*416 <= 10
        for i, (score, iou, box) in enumerate(zip(pred['conf'].tolist(), ious, boxes.tolist())):
            if score < .001:
                continue
            kind = ('match' if result['tp'][i,0] else 'duplicate' if iou>=.5
                    else 'partial' if iou>0 else 'separate')
            rows.append(dict(image=name, score=score, iou=iou, kind=kind, tiny=tiny,
                             box=box, label=truth[0].tolist()))
        return result

if __name__ == '__main__':
    model = YOLO(str(work/'runs/adamw_0001_s243/weights/last.pt'))
    result = model.val(validator=Inspect, data=str(work/'data/full.yaml'), split='val',
                       device=0, imgsz=416, batch=16, workers=2, plots=False,
                       project=str(out), name='val', exist_ok=True, rect=True, half=False)
    m = result.box
    idx = smooth(m.f1_curve.mean(0),.1).argmax()
    cutoff = m.px[idx]
    print('validation',len(seen),m.mp,m.mr,m.map50,m.map,cutoff)
    assert len(seen)==300
    with (out/'predictions.csv').open('w') as f:
        w = csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    with (out/'thresholds.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['cutoff','boxes','matched','missed','duplicate','partial','separate','precision','recall','tiny_found','frames_with_multiple_boxes','fp_on_matched_frames'])
        for c in sorted([cutoff,.01,.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9]):
            keep=[r for r in rows if r['score']>=c]
            counts=Counter(r['kind'] for r in keep)
            hits={r['image'] for r in keep if r['kind']=='match'}
            tp=counts['match']
            assert tp==len(hits)
            line=[c,len(keep),tp,300-tp,counts['duplicate'],counts['partial'],counts['separate'],
                  tp/len(keep) if keep else None,tp/300,
                  sum(r['tiny'] and r['kind']=='match' for r in keep),
                  sum(n>1 for n in Counter(r['image'] for r in keep).values()),
                  sum(r['kind']!='match' and r['image'] in hits for r in keep)]
            print(line)
            w.writerow(line)
    for kind in ['separate','partial','duplicate']:
        errors=[r for r in rows if r['score']>=cutoff and r['kind']==kind]
        print(kind, 'on tiny',sum(r['tiny'] for r in errors), 'total',len(errors))
        for r in sorted(errors,key=lambda r:-r['score'])[:4]:
            print(r)
