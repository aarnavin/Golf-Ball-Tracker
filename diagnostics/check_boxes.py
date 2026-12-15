"""Validation only. Recheck default NMS and a stricter setting on saved weights."""
from pathlib import Path
from collections import Counter
import csv, json
import numpy as np
from ultralytics import YOLO
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.utils.metrics import box_iou, smooth

out = Path(__file__).resolve().parent
work = out.parent.parent

class BoxCheck(DetectionValidator):
    def init_metrics(self, model):
        super().init_metrics(model)
        self.frames = []

    def _process_batch(self, pred, batch):
        values = super()._process_batch(pred, batch)
        assert len(batch['cls']) == 1
        boxes = pred['bboxes']
        hits = box_iou(batch['bboxes'], boxes)[0]
        scores = pred['conf']
        order = scores.argsort(descending=True)
        self.frames.append((Path(batch['im_file']).stem, scores[order].tolist(),
                            hits[order].tolist(),boxes[order].tolist(), list(batch['imgsz'])))
        return values

    def get_stats(self):
        scores = super().get_stats()
        m = self.metrics.box
        assert len(self.frames) == len(set(f[0] for f in self.frames)) == 300
        cutoff = float(m.px[smooth(m.f1_curve.mean(0),0.1).argmax()])
        print('METRIC', name, self.args.iou, m.mp, m.mr, m.map50, m.map, cutoff, self.frames[0][-1])
        for i,ap in enumerate(m.all_ap[0]):
            apwriter.writerow([name,self.args.iou,round(.5+.05*i,2),ap])
        for conf in [.25,cutoff]:
            for top in [False, True]:
                total = correct = multiple = empty = extras_when_hit = 0
                for frame, scores_in, ious, coords, shape in self.frames:
                    count = sum(x >= conf for x in scores_in)
                    if top:
                        count = min(1,count)
                    matches = any(v >= .50 for v in ious[:count])
                    total += count
                    correct += int(matches)
                    multiple += int(count > 1)
                    empty += int(count == 0)
                    if matches:
                        extras_when_hit += count - 1
                    if conf == .25 and not top:
                        framewriter.writerow([name,self.args.iou,frame,count,int(matches),scores_in[:count],ious[:count],coords[:count]])
                row = [name,self.args.iou,conf,int(top),empty,300-empty-multiple,multiple,total,correct,
                       total-correct,300-correct,extras_when_hit,correct/total,correct/300]
                writer.writerow(row)
                if conf==.25:
                    print('BOXES',row)
        return scores

if __name__ == '__main__':
    with (out/'boxes.csv').open('w') as f, (out/'ap.csv').open('w') as af, (out/'frames.csv').open('w') as ff:
        writer, apwriter, framewriter = map(csv.writer, (f,af,ff))
        writer.writerow(['run','nms','conf','top_one','empty','one','multi','predictions','matches','false_pos','missed','fp_on_hit','precision','recall'])
        apwriter.writerow(['run','nms','match_iou','ap'])
        framewriter.writerow(['run','nms','image','count','match','scores','ious','boxes_padded_xyxy'])
        for condition in json.loads((work/'code/settings.json').read_text())['runs']:
            name = condition + '_s243'
            for threshold in [.70,.40]:
                model = YOLO(str(work/'runs'/name/'weights/last.pt'))
                model.val(validator=BoxCheck, data=str(work/'data/full.yaml'),split='val',device=0,
                          imgsz=416,rect=True,batch=16,workers=2,plots=False,verbose=False,
                          iou=threshold, conf=.001, project=str(out),name='val',exist_ok=True,half=False)
                f.flush()
                af.flush()
                ff.flush()
