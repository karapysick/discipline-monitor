"""CPU inference without PyTorch. Exported YOLO26/YOLO11 + YuNet/SFace."""
import ast
from pathlib import Path
from threading import RLock
import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]

class ObjectModel:
    def __init__(self, path=None):
        opt = ort.SessionOptions()
        opt.intra_op_num_threads = 2
        self.session = ort.InferenceSession(Path(path or ROOT/'models/objects.onnx').read_bytes(), sess_options=opt, providers=['CPUExecutionProvider'])
        self.names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map['names'])
        self.size = int(self.session.get_inputs()[0].shape[-1])
        self.lock = RLock()

    def __call__(self, image, confidence=.35):
        h,w = image.shape[:2]; s = self.size
        gain = min(s/w,s/h); nw,nh = round(w*gain),round(h*gain)
        left,top = (s-nw)//2,(s-nh)//2
        square = np.full((s,s,3),114,np.uint8)
        square[top:top+nh,left:left+nw] = cv2.resize(image,(nw,nh))
        tensor = np.ascontiguousarray(square[:,:,::-1].transpose(2,0,1)[None], dtype=np.float32)/255
        with self.lock:
            rows = self.session.run(None,{self.session.get_inputs()[0].name:tensor})[0][0]
        if rows.shape[-1] != 6:
            # YOLO11 export: 4 xywh rows + class scores, followed by class-aware NMS.
            pred=rows.T; scores=pred[:,4:];ids=scores.argmax(axis=1);conf=scores.max(axis=1)
            candidates=[]
            for class_id in np.unique(ids):
                indices=np.flatnonzero((ids==class_id)&(conf>=confidence))
                if not len(indices):continue
                xywh=pred[indices,:4].copy();xywh[:,:2]-=xywh[:,2:]/2
                kept=cv2.dnn.NMSBoxes(xywh.tolist(),conf[indices].tolist(),confidence,.45)
                for k in np.asarray(kept).reshape(-1):
                    idx=indices[k];x,y,bw,bh=xywh[k]
                    candidates.append([x,y,x+bw,y+bh,conf[idx],class_id])
            rows=np.asarray(candidates).reshape(-1,6)
        found=[]
        for x1,y1,x2,y2,score,cls in rows:
            if score < confidence: continue
            box=[float(np.clip((x1-left)/gain,0,w)),float(np.clip((y1-top)/gain,0,h)),float(np.clip((x2-left)/gain,0,w)),float(np.clip((y2-top)/gain,0,h))]
            if box[2]>box[0] and box[3]>box[1]:
                found.append({'label':self.names[int(cls)],'confidence':float(score),'bbox':box})
        return found

class HybridModel:
    def __init__(self):
        self.own=ObjectModel()
        self.food=ObjectModel(ROOT/'models/food_part1.onnx')
        self.base=ObjectModel(ROOT/'models/coco_part1.onnx')
    def __call__(self,image,confidence=.35):
        result=self.own(image,confidence)
        result += [dict(d,label='food') for d in self.food(image,confidence) if d['label']=='food']
        food_names={'banana','apple','sandwich','orange','broccoli','carrot','hot dog','pizza','donut','cake'}
        for d in self.base(image,confidence):
            if d['label']=='cell phone':result.append(dict(d,label='phone'))
            elif d['label'] in food_names:result.append(dict(d,label='food'))
        # Monitor aggregates each class; no bottle class is ever returned.
        return result

class Faces:
    """One gallery per browser session; never a server-wide shared gallery."""
    def __init__(self):
        # Read through Python so Windows folders containing Cyrillic also work.
        empty=np.empty(0,dtype=np.uint8)
        detector_bytes=np.frombuffer((ROOT/'models/face_detection_yunet.onnx').read_bytes(),np.uint8)
        recognizer_bytes=np.frombuffer((ROOT/'models/face_recognition_sface.onnx').read_bytes(),np.uint8)
        self.detector=cv2.FaceDetectorYN.create('onnx',detector_bytes,empty,(320,320),.85,.3,5000)
        self.recognizer=cv2.FaceRecognizerSF.create('onnx',recognizer_bytes,empty)
        self.gallery={}; self.lock=RLock()

    def find(self, image):
        with self.lock:
            h,w=image.shape[:2];self.detector.setInputSize((w,h))
            _, rows=self.detector.detect(image)
            result=[]
            for row in ([] if rows is None else rows):
                crop=self.recognizer.alignCrop(image,row)
                emb=self.recognizer.feature(crop).reshape(-1).copy()
                emb/=max(float(np.linalg.norm(emb)),1e-12)
                x,y,bw,bh=row[:4]
                result.append({'bbox':(float(x),float(y),float(x+bw),float(y+bh)),'embedding':emb,'crop':crop})
        return result

    def enroll(self,name,images):
        if not name.strip():raise ValueError('Укажите имя')
        vectors=[];preview=None
        for image in images:
            rows=self.find(image)
            if len(rows)!=1:raise ValueError('На каждой фотографии должно быть ровно одно лицо')
            vectors.append(rows[0]['embedding']);preview=rows[0]['crop']
        if not vectors:raise ValueError('Добавьте фотографии')
        mean=np.mean(vectors,axis=0);mean/=max(np.linalg.norm(mean),1e-12)
        with self.lock:self.gallery[name.strip()]={'embedding':mean,'preview':preview}

    def nearest(self,faces,object_box,threshold=.363):
        if not faces:return 'Неизвестный',None,None
        ox,oy=(object_box[0]+object_box[2])/2,(object_box[1]+object_box[3])/2
        nearest=min(faces,key=lambda f:((f['bbox'][0]+f['bbox'][2])/2-ox)**2+((f['bbox'][1]+f['bbox'][3])/2-oy)**2)
        with self.lock:
            scores=[(float(nearest['embedding']@item['embedding']),name) for name,item in self.gallery.items()]
        if not scores:return 'Неизвестный',None,nearest['crop']
        score,name=max(scores)
        return (name if score>=threshold else 'Неизвестный'),score,nearest['crop']

class SleepCue:
    def __init__(self):
        import mediapipe as mp
        self.mp=mp;self.last_closed=None;self.last_ms=-1
        options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_buffer=(ROOT/'models/face_landmarker.task').read_bytes()),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1,output_facial_transformation_matrixes=True)
        self.model=mp.tasks.vision.FaceLandmarker.create_from_options(options)
    def __call__(self,image,t):
        ms=max(self.last_ms+1,round(t*1000));self.last_ms=ms
        r=self.model.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,data=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)),ms)
        if not r.face_landmarks:return []
        h,w=image.shape[:2];p=np.array([(v.x*w,v.y*h) for v in r.face_landmarks[0]])
        def ear(ids):
            a,b,c,d,e,f=p[ids]
            return (np.linalg.norm(b-f)+np.linalg.norm(c-e))/max(2*np.linalg.norm(a-d),1e-6)
        value=(ear([33,160,158,133,153,144])+ear([362,385,387,263,373,380]))/2
        rotation=np.asarray(r.facial_transformation_matrixes[0])[:3,:3]
        pitch=np.degrees(np.arctan2(-rotation[2,1],rotation[2,2]))
        if value<.18:self.last_closed=t
        if pitch < -20 and self.last_closed is not None and t-self.last_closed<=3:
            return [{'label':'sleep_candidate','confidence':1.,'bbox':[float(p[:,0].min()),float(p[:,1].min()),float(p[:,0].max()),float(p[:,1].max())]}]
        return []
    def close(self):self.model.close()
