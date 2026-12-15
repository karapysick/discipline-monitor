"""Per-session, thread-safe state. Video time, cancellable worker, bounded clips."""
from collections import deque, Counter
from pathlib import Path
from threading import RLock, Event, Thread
import csv, io, json, time, subprocess, shutil
from urllib.parse import urlparse
import cv2
import numpy as np
from docx import Document
from .inference import SleepCue

def browser_video(path):
    dest=path.with_name(path.stem+'_web.mp4')
    executable=shutil.which('ffmpeg')
    if executable is None:
        import imageio_ffmpeg
        executable=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([executable,'-v','error','-y','-i',str(path),'-an','-c:v','libx264','-preset','fast','-crf','25','-movflags','+faststart',str(dest)],check=True)
    path.unlink();return dest

def valid_url(value):
    p=urlparse(value)
    if p.scheme not in {'http','https','rtsp','rtsps'} or not p.hostname:
        raise ValueError('Нужна прямая HTTP(S) или RTSP-ссылка на видео')
    if p.username or p.password:raise ValueError('Не помещайте пароль камеры в URL')
    return value

def word_report(events,status):
    d=Document();d.add_heading('Журнал наблюдения',0)
    d.add_paragraph('Кирилл Ярченко. Проектная работа №6, часть 2. События требуют проверки человеком; кандидат сна не доказывает сон, видимый телефон не доказывает использование.')
    d.add_paragraph('Состояние: '+status)
    table=d.add_table(rows=1,cols=5)
    for cell,text in zip(table.rows[0].cells,['Начало, с','Конец, с','Тип','Имя','Длительность, с']):cell.text=text
    for e in events:
        for cell,key in zip(table.add_row().cells,['start','end','label','person','duration']):cell.text=str(e.get(key,''))
    d.add_heading('Проверка и ограничения',1)
    d.add_paragraph('Порог уверенности и выдержка подавляют одиночные срабатывания. При нескольких людях требуется независимая проверка принадлежности предмета; ближайшее лицо — геометрическая гипотеза. Автоматические санкции недопустимы. Камера и URL требуют отдельной проверки на целевом устройстве и в целевой сети.')
    b=io.BytesIO();d.save(b);return b.getvalue()

class Job:
    def __init__(self,model,faces,folder,settings):
        self.model=model;self.faces=faces;self.folder=Path(folder);self.folder.mkdir(parents=True,exist_ok=True)
        self.settings=dict(settings);self.lock=RLock();self.stop=Event();self.thread=None
        self.events=[];self.frame=None;self.status='Готов';self.error=None;self.n=0;self.t=0;self.buffer=deque(maxlen=400)
        self.states={};self.cue=SleepCue() if 'sleep_candidate' in settings['classes'] else None
        self.previous_t=None;self.last_detections=[];self.closed=False

    def snapshot(self):
        with self.lock:return {'events':[dict(e) for e in self.events],'frame':None if self.frame is None else self.frame.copy(),'status':self.status,'error':self.error,'frames':self.n,'seconds':self.t}

    def finish_event(self,label,state):
        if not state.get('confirmed'):return
        frames=state['frames'];start=state['start'];end=state['last'];idx=len(self.events)+1
        path=self.folder/f'event_{idx:04d}.mp4'
        # Sampled file/WebRTC frames retain their source duration, not processing speed.
        dt=[b[0]-a[0] for a,b in zip(frames,frames[1:]) if b[0]>a[0]]
        fps=1/float(np.median(dt)) if dt else 10.
        fps=float(np.clip(fps,1,60));h,w=frames[0][1].shape[:2]
        writer=cv2.VideoWriter(str(path),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
        if not writer.isOpened():raise RuntimeError('Не удалось создать видеофрагмент')
        for _,frame in frames:writer.write(cv2.resize(frame,(w,h)))
        writer.release();path=browser_video(path)
        # Vote only on frames where the object/rule is present.
        votes=Counter(v for v in state['people'] if v!='Неизвестный')
        person=votes.most_common(1)[0][0] if votes and votes.most_common(1)[0][1]>=2 else 'Неизвестный'
        crop=state.get('crop');face_path=None
        if crop is not None:
            face_path=self.folder/f'face_{idx:04d}.jpg';cv2.imencode('.jpg',crop)[1].tofile(face_path)
        self.events.append({'id':idx,'label':label,'start':round(start,3),'end':round(end,3),'duration':round(end-start,3),'person':person,'clip':str(path),'face':str(face_path) if face_path else None,'score':None if label=='sleep_candidate' else round(state['peak'],4)})

    def push(self,image,t):
        with self.lock:
            if self.closed:return image
            t=max(float(t),(self.previous_t or 0)+.0001);self.previous_t=t
            detections=self.model(image,self.settings['confidence'])
            if self.cue:detections+=self.cue(image,t)
            detections=[d for d in detections if d['label'] in self.settings['classes']]
            faces=self.faces.find(image) if self.faces.gallery else []
            annotated=image.copy();present={}
            for d in detections:
                box=d['bbox'];x1,y1,x2,y2=map(int,box)
                cv2.rectangle(annotated,(x1,y1),(x2,y2),(0,210,90),2)
                cv2.putText(annotated,d['label'],(max(x1,0),max(18,y1-6)),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,210,90),1)
                name,score,crop=self.faces.nearest(faces,box,self.settings['face_threshold'])
                if d['label'] not in present or d['confidence']>present[d['label']][0]['confidence']:present[d['label']]=(d,name,crop)
            self.buffer.append((t,annotated.copy()))
            for label,(d,name,crop) in present.items():
                state=self.states.get(label)
                if state is None:
                    state={'start':t,'last':t,'peak':d['confidence'],'people':[],'frames':list(self.buffer)[-2:],'confirmed':False};self.states[label]=state
                state['last']=t;state['peak']=max(state['peak'],d['confidence']);state['people'].append(name)
                if crop is not None:state['crop']=crop
                if t-state['start']>=self.settings['dwell']:state['confirmed']=True
            for label,state in list(self.states.items()):
                if not state['frames'] or state['frames'][-1][0]<t:state['frames'].append((t,annotated.copy()))
                if t-state['last']>self.settings['buffer'] or t-state['start']>=30:
                    self.finish_event(label,state);del self.states[label]
            self.frame=annotated;self.n+=1;self.t=t
        return annotated

    def close(self):
        with self.lock:
            if self.closed:return
            for label,state in list(self.states.items()):self.finish_event(label,state)
            self.states.clear();self.closed=True
            if self.cue:self.cue.close()
            (self.folder/'events.json').write_text(json.dumps(self.events,ensure_ascii=False,indent=2))
            (self.folder/'report.docx').write_bytes(word_report(self.events,self.status))

    def start(self,source,live=False):
        if self.thread and self.thread.is_alive():return
        self.status='Обработка'
        def work():
            cap=None
            try:
                cap=cv2.VideoCapture(source)
                if not cap.isOpened():raise ValueError('Источник не открылся. Проверьте формат и доступность ссылки.')
                fps=cap.get(cv2.CAP_PROP_FPS)
                fps=fps if np.isfinite(fps) and fps>0 else 25
                is_file=cap.get(cv2.CAP_PROP_FRAME_COUNT)>0
                index=0;started=time.monotonic();attempts=0
                while not self.stop.is_set():
                    ok,frame=cap.read()
                    if not ok:
                        if is_file or not live or attempts>=3:break
                        attempts+=1;cap.release();self.stop.wait(1)
                        cap=cv2.VideoCapture(source);continue
                    if index%self.settings['skip']==0:self.push(frame,index/fps if is_file else time.monotonic()-started)
                    index+=1
                self.status='Остановлено' if self.stop.is_set() else 'Завершено'
            except Exception as exc:self.error=f'{type(exc).__name__}: {exc}';self.status='Ошибка'
            finally:
                if cap:cap.release()
                try:self.close()
                except Exception as exc:self.error=f'{type(exc).__name__}: {exc}';self.status='Ошибка сохранения'
        self.thread=Thread(target=work,daemon=True);self.thread.start()
