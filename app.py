from pathlib import Path
import io, json, tempfile, time
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from modules.inference import HybridModel, Faces
from modules.monitor import Job, valid_url, word_report

st.set_page_config(page_title='Мониторинг — Ярченко',page_icon='📹',layout='wide',initial_sidebar_state='expanded')
st.title('Мониторинг видео')
st.caption('Телефон, еда и кандидат сна. Каждое событие проверяет человек.')

@st.cache_resource
def load_model():return HybridModel()

if 'workspace' not in st.session_state:st.session_state.workspace=tempfile.mkdtemp(prefix='discipline_')
if 'faces' not in st.session_state:st.session_state.faces=Faces()
if 'job' not in st.session_state:st.session_state.job=None
faces=st.session_state.faces

with st.sidebar:
    source_kind=st.radio('Источник',['Файл','URL','Веб-камера'])
    confidence=st.slider('Уверенность',.1,1.,.35,.05)
    buffer=st.slider('Буфер после исчезновения, с',1,30,1)
    skip=st.slider('Обрабатывать каждый N-й кадр',1,5,3)
    classes=st.multiselect('Наблюдаемые классы',['phone','food','sleep_candidate'],default=['phone','food','sleep_candidate'])
    dwell=st.slider('Минимальная длительность, с',0.,5.,1.,.25)
    face_threshold=st.slider('Сходство лица',0.,1.,.363,.001)
    if st.button('Остановить') and st.session_state.job:
        st.session_state.job.stop.set()
    if st.button('Очистить журнал'):
        if st.session_state.job and not st.session_state.job.closed:st.warning('Сначала остановите обработку')
        else:st.session_state.job=None

settings=dict(confidence=confidence,buffer=buffer,skip=skip,classes=classes,dwell=dwell,face_threshold=face_threshold)
page=st.radio('Раздел',['Наблюдение','База лиц','Справка'],horizontal=True,key='page')

if page=='База лиц':
    st.subheader('Добровольная регистрация')
    name=st.text_input('Имя')
    photos=st.file_uploader('Фотографии с одним лицом',type=['jpg','jpeg','png'],accept_multiple_files=True)
    shot=None
    if st.toggle('Сделать снимок с камеры'):
        shot=st.camera_input('Снимок')
    if st.button('Зарегистрировать'):
        try:
            inputs=list(photos or [])+([shot] if shot else [])
            images=[cv2.imdecode(np.frombuffer(f.getvalue(),np.uint8),cv2.IMREAD_COLOR) for f in inputs]
            if any(im is None for im in images):raise ValueError('Не удалось прочитать изображение')
            faces.enroll(name,images);st.success('Лицо добавлено в текущую сессию')
        except Exception as exc:st.error(str(exc))
    if st.button('Скачать базу JSON'):
        data={name:item['embedding'].tolist() for name,item in faces.gallery.items()}
        st.download_button('Сохранить базу',json.dumps(data,ensure_ascii=False),file_name='faces_sface.json',mime='application/json')
    db=st.file_uploader('Загрузить базу SFace JSON',type=['json'])
    if st.button('Импортировать базу'):
        try:
            if db is None:raise ValueError('Выберите файл')
            if db.size>1000000:raise ValueError('Файл слишком большой')
            data=json.loads(db.getvalue());new={}
            if not isinstance(data,dict) or len(data)>100:raise ValueError('Некорректная база')
            for key,vector in data.items():
                a=np.asarray(vector,np.float32)
                if a.shape!=(128,) or not np.isfinite(a).all() or np.linalg.norm(a)<1e-6:raise ValueError('Ожидаются 128 чисел SFace')
                new[str(key)[:100]]={'embedding':a/np.linalg.norm(a),'preview':None}
            with faces.lock:faces.gallery.update(new)
            st.success('База импортирована')
        except Exception as exc:st.error(str(exc))
    for who,item in list(faces.gallery.items()):
        st.write(who)
        if item['preview'] is not None:st.image(item['preview'],channels='BGR',width=112)
        if st.button('Удалить',key='delete_'+who):
            with faces.lock:del faces.gallery[who]
            st.rerun()
    st.caption('База хранится только в этой сессии. Формат JSON выбран для безопасного переноса; произвольные pickle-файлы не исполняются.')

elif page=='Справка':
    st.markdown('''1. Выберите файл или прямую ссылку. Для камеры включите переключатель доступа.
2. При необходимости зарегистрируйте своё лицо в базе.
3. Нажмите «Запустить». Журнал обновляется отдельно от обработки.
4. Остановите обработку и скачайте CSV, Word и видео событий.

Модель: собственная YOLO26n, 107 кадров, классы person/phone/food. Сон оценивается отдельным правилом MediaPipe по наклону головы и недавнему закрытию глаз. Это кандидат для проверки.

Прототип объединяет события по классу в пределах кадра. При нескольких людях геометрическая близость предмета к лицу не доказывает принадлежность. Для аудитории нужны отдельные треки и ручная проверка.

Видео сохраняются H.264. Для записи требуется FFmpeg. Для камеры вне localhost нужны HTTPS и доступный STUN/TURN. Камера не включается автоматически.
''')

else:
    selected=None;live=False
    if source_kind=='Файл':
        uploaded=st.file_uploader('Видео',type=['mp4','avi','mov','mkv'])
        if uploaded:
            import hashlib
            selected=Path(st.session_state.workspace)/(hashlib.sha256(uploaded.getvalue()).hexdigest()+Path(uploaded.name).suffix.lower())
            selected.write_bytes(uploaded.getvalue());selected=str(selected)
    elif source_kind=='URL':
        url=st.text_input('Прямая ссылка HTTP(S) / RTSP')
        live=st.checkbox('Это трансляция: переподключаться при обрыве')
        if url:
            try:selected=valid_url(url)
            except ValueError as exc:st.error(str(exc))
    else:
        camera_enabled=st.toggle('Разрешить доступ к веб-камере')
        if not camera_enabled and st.session_state.job is not None and st.session_state.job.status=='Камера':
            st.session_state.job.stop.set();st.session_state.job.close()
        if camera_enabled:
            try:
                import av
                from streamlit_webrtc import webrtc_streamer, WebRtcMode
                if st.session_state.job is None or st.session_state.job.closed:
                    st.session_state.job=Job(load_model(),faces,Path(st.session_state.workspace)/str(time.time_ns()),settings)
                    st.session_state.job.status='Камера'
                job=st.session_state.job
                def callback(frame):
                    if job.stop.is_set():return frame
                    if not hasattr(job,'camera_start'):job.camera_start=time.monotonic()
                    result=job.push(frame.to_ndarray(format='bgr24'),time.monotonic()-job.camera_start)
                    return av.VideoFrame.from_ndarray(result,format='bgr24')
                context=webrtc_streamer(key='webrtc_component',mode=WebRtcMode.SENDRECV,video_frame_callback=callback,media_stream_constraints={'video':True,'audio':False},rtc_configuration={'iceServers':[{'urls':['stun:stun.l.google.com:19302']}]},async_processing=True)
                if not context.state.playing and job.n>0:job.close()
                if job.stop.is_set():job.close()
            except Exception as exc:st.error(f'Не удалось запустить камеру: {exc}')
    if source_kind!='Веб-камера' and st.button('Запустить',disabled=selected is None):
        previous=st.session_state.job
        if previous and not previous.closed:st.warning('Сначала остановите текущую обработку')
        elif not classes:st.warning('Выберите хотя бы один класс')
        else:
            try:
                job=Job(load_model(),faces,Path(st.session_state.workspace)/str(time.time_ns()),settings)
                st.session_state.job=job;job.start(selected,live=live)
            except Exception as exc:st.error(str(exc))

    @st.fragment(run_every=1)
    def dashboard():
        job=st.session_state.job
        left,right=st.columns([2,1])
        if job is None:
            left.info('Выберите источник и запустите наблюдение');return
        data=job.snapshot()
        with left:
            st.write(data['status']);st.caption(f"Кадров обработано: {data['frames']}; время источника: {data['seconds']:.1f} с")
            if data['frame'] is not None:st.image(data['frame'],channels='BGR')
            if data['error']:st.error(data['error'])
        with right:
            events=data['events'];st.metric('Событий',len(events))
            df=pd.DataFrame(events)
            if not df.empty:
                st.dataframe(df[['label','start','duration','person']],hide_index=True)
                st.bar_chart(df['label'].value_counts())
                st.download_button('Журнал CSV',df.to_csv(index=False).encode('utf-8-sig'),'events.csv','text/csv')
            st.download_button('Отчёт Word',word_report(events,data['status']),'report.docx','application/vnd.openxmlformats-officedocument.wordprocessingml.document')
            for event in events:
                path=Path(event['clip'])
                if path.exists():st.download_button(f"Видео события {event['id']}",path.read_bytes(),path.name,'video/mp4',key=f"clip_{event['id']}")
    dashboard()
