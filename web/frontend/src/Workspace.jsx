import React,{useEffect,useRef,useState} from 'react'
import {Icon,Ribbon} from './Visual'
import {Bubble,Face,Recorder,useMediaUrl} from './Media'
import {api,live,realText} from './services'
import {lookupAnswer,prompts} from './knowledge'

export const modes={
  text:{name:'Текстовый чат',icon:'chat',heading:'С чего начнём?',intro:'Задайте вопрос о React, Next.js или устройстве Контура.'},
  voice:{name:'Голосовой чат',icon:'wave',heading:'Давайте поговорим',intro:'Запишите вопрос с микрофона или выберите аудиофайл.'},
  photo:{name:'Анализ фото',icon:'photo',heading:'Что на снимке?',intro:'Добавьте изображение и задайте вопрос об объектах.'},
  avatar:{name:'ИИ-аватар',icon:'avatar',heading:'Диалог с аватаром',intro:'Выберите лицо и задайте свой вопрос голосом.'},
  mushrooms:{name:'Грибы',icon:'mushroom',heading:'Что за гриб?',intro:'Загрузите фото гриба, чтобы узнать предполагаемый вид и посмотреть справку.'},
}
const mushroomTypes=['image/jpeg','image/png','image/webp']
const avatarPresets={photo:'Фото',neutral:'Видео покоя',thinking:'Видео ожидания'}
const stages={queued:'В очереди',listening:'Распознаю речь',thinking:'Готовлю ответ',speaking:'Озвучиваю ответ',syncing:'Синхронизирую губы'}
const uid=()=>crypto.randomUUID()
export function Workspace({mode,visible,chat,commit,replaceChat,loading,lock,recording,setRecording,onBusy}) {
  const [draft,setDraft]=useState(''),[image,setImage]=useState(null),[face,setFace]=useState('neutral')
  const [stage,setStage]=useState(''),[error,setError]=useState(''),[drag,setDrag]=useState(false)
  const [profile,setProfile]=useState({url:null,clips:{}}),[uploading,setUploading]=useState(false)
  const [avatarSource,setAvatarSource]=useState('photo')
  const portraitInput=useRef(), portraitRevision=useRef(0)
  useEffect(()=>{
    if(mode!=='avatar'||!realText)return
    let mounted=true
    api.profile().then(p=>{if(mounted && !portraitRevision.current)setProfile(p)}).catch(e=>{if(mounted)setError(e.message)})
    return ()=>{mounted=false}
  },[mode])
  async function uploadPortrait(f){
    if(!f)return
    portraitRevision.current++
    setError('');setUploading(true)
    try{
      if(f.size>15*1024*1024)throw new Error('Выберите фото до 15 МБ.')
      const p=await api.portrait(f);setProfile(p)
    }catch(e){setError(e.message)}finally{setUploading(false)}
  }
  const [autoPlayId,setAutoPlayId]=useState(null)
  const [busy,setBusy]=useState(false)
  const sending=useRef(false),file=useRef(),area=useRef(),end=useRef()
  const imageURL=useMediaUrl(image), info=modes[mode]
  const isMushrooms=mode==='mushrooms'
  const hasImageInput=mode==='photo'||isMushrooms
  const [avatarJobs,setAvatarJobs]=useState([])
  const [avatarDraft,setAvatarDraft]=useState(null)
  const [autoVideo,setAutoVideo]=useState(null)
  const submittedJobs=useRef(new Set())
  const visibleRef=useRef(visible)
  visibleRef.current=visible
  const [avatarStatusError,setAvatarStatusError]=useState('')
  const avatarRevision=useRef(null)
  const polling=useRef(null)
  const serverAvatar=mode==='avatar'&&realText

  useEffect(()=>{
    if(!serverAvatar||loading)return
    const controller=new AbortController()
    let timer
    let inFlight
    function poll(){
      if(inFlight)return inFlight
      clearTimeout(timer)
      inFlight=(async()=>{
        try{
          const {jobs,revision}=await api.avatarJobs(controller.signal)
          if(controller.signal.aborted)return
          setAvatarJobs(jobs)
          const active=new Set(jobs.map(job=>job.jobId))
          for(const id of submittedJobs.current){
            if(active.has(id))continue
            const completed=await api.avatarJob(id,controller.signal)
            if(controller.signal.aborted)return
            if(completed.state==='done'||completed.state==='error'){
              submittedJobs.current.delete(id)
              if(completed.videoUrl && visibleRef.current)setAutoVideo(completed.videoUrl)
            }
          }
          if(revision!==avatarRevision.current){
            const latest=await api.getChat('avatar')
            if(controller.signal.aborted)return
            avatarRevision.current=revision
            replaceChat(latest)
          }
          setAvatarStatusError('')
        }catch{
          if(!controller.signal.aborted)setAvatarStatusError('Связь со шлюзом потеряна. Повторяю проверку.')
        }finally{
          inFlight=null
          if(!controller.signal.aborted)timer=setTimeout(poll,4000)
        }
      })()
      return inFlight
    }
    polling.current=poll
    poll()
    return ()=>{
      controller.abort()
      clearTimeout(timer)
      polling.current=null
    }
  },[serverAvatar,loading,replaceChat])
  useEffect(()=>{if(visible&&!empty)end.current?.scrollIntoView({block:'nearest'})},[visible,chat.messages.length,avatarDraft,stage,avatarJobs.length])
  useEffect(()=>{
    if(area.current){area.current.style.height='auto';area.current.style.height=Math.min(145,area.current.scrollHeight)+'px'}
  },[draft,visible])
  function choose(f) {
    if(!f)return
    if(isMushrooms&&!mushroomTypes.includes(f.type)){setError('Выберите фото в формате JPG, PNG или WebP.');return}
    if(!f.type.startsWith('image/')||!f.size||f.size>15*1024*1024) {setError('Выберите изображение размером до 15 МБ.');return}
    setImage(f);setError('')
  }
  async function submit({text=draft,audio=null}={}) {
    const question=text.trim()
    if(sending.current||loading||(mode==='text'&&!question)||(hasImageInput&&!image))return
    sending.current=true;setBusy(true);onBusy(mode,true);setError('')
    const add=(role,content)=>commit(chat,{id:uid(),role,...content})
    const userText=question||(isMushrooms?'Что за гриб?':mode==='photo'?'Что на изображении?':'Голосовой вопрос')
    const userMsg=serverAvatar ? null : add('user',{text:userText,image,audio})
    if(serverAvatar)setAvatarDraft({id:uid(),role:'user',text:userText,audio,pending:true})
    setDraft('');setImage(null)
    try{
      if(mode==='text' && realText){
        setStage('Ищу статьи и готовлю ответ');const data=await api.chat(question)
        add('assistant',{text:data.answer,sources:data.sources})
      }else if(!live && !realText){
        if(mode==='text')add('assistant',{...lookupAnswer(question),demo:true})
        if(mode==='photo')add('assistant',{text:'Изображение добавлено. После подключения YOLO здесь появятся обнаруженные объекты и их количество.',demo:true})
        if(isMushrooms)add('assistant',{text:'Запустите локальный сервер, чтобы распознать гриб.',demo:true})
        if(mode==='voice')add('assistant',{text:'Пример озвучки. Это заранее записанная реплика.',audio:'/demo-voice.wav',demo:true})
        if(mode==='avatar')add('assistant',{text:'Нажмите воспроизведение, чтобы услышать пример и увидеть движение губ.',face,demo:true})
      }else if(mode==='photo'){
        setStage('Анализирую изображение');const data=await api.photo(image,userText)
        add('assistant',{text:data.answer,counts:data.counts})
      }else if(isMushrooms){
        setStage('Определяю вид гриба')
        const {status,summary,species,alternatives}=await api.mushroom(image)
        const mushroom=status==='identified'?{species,alternatives}:undefined
        add('assistant',{text:summary,mushroom})
      }else if(mode==='voice'){
        setStage('Распознаю речь');const {text:transcript}=await api.transcribe(audio)
        if(!transcript?.trim())throw new Error('Не удалось разобрать речь. Запишите вопрос ещё раз.')
        commit(chat,{...userMsg,text:transcript})
        setStage('Ищу ответ');const data=await api.chat(transcript)
        const reply=add('assistant',{text:data.answer,sources:data.sources})
        setStage('Озвучиваю ответ');const wav=await api.speech(data.answer)
        setAutoPlayId(reply.id)
        commit(chat,{...reply,audio:wav})
      }else{
        setStage('Отправляю запись')
        const {jobId}=await api.avatar(audio,avatarSource)
        setAvatarDraft(message=>message?{...message,serverId:jobId}:null)
        submittedJobs.current.add(jobId)
        setAvatarJobs(jobs=>jobs.some(job=>job.jobId===jobId)
          ? jobs : [...jobs,{jobId,state:'queued',progress:{done:0,total:0}}])
        await polling.current?.()
      }
    }catch(e){setError(e.message||'Не удалось получить ответ.')}
    finally{setAvatarDraft(null);sending.current=false;setBusy(false);onBusy(mode,false);setStage('')}
  }
  const disabled=loading||busy
  const portrait=profile.url
  const clips=profile.clips||{}
  const messages=avatarDraft&&!chat.messages.some(message=>message.id===avatarDraft.serverId)
    ? [...chat.messages,avatarDraft] : chat.messages
  const empty=!messages.length
  const waiting=avatarJobs.length>0 || stage==='Отправляю запись'
  const video=waiting ? clips.thinking : avatarSource==='photo' ? null : clips[avatarSource]
  const poster=clips.photo||portrait
  const picker=<input ref={file} type="file" accept={isMushrooms?mushroomTypes.join(','):'image/*'} hidden onChange={e=>{choose(e.target.files[0]);e.target.value=''}}/>
  return <section className={'workspace '+(empty?'welcome':'conversation')} hidden={!visible} aria-label={info.name} onPaste={e=>{
    if(hasImageInput&&!disabled){const f=Array.from(e.clipboardData.files).find(x=>x.type.startsWith('image/'));if(f){e.preventDefault();choose(f)}}
  }}>
    <div className="work-scroll">
      {empty?<div className="intro">
        {mode==='avatar' && !realText?<Face face={face}/>:<Ribbon/>}
        <h1>{info.heading}</h1><p>{info.intro}</p>
      </div>:<div className="thread" aria-live="polite">
        {messages.map(m=><Bubble message={m} key={m.id} autoPlay={visible && m.id===autoPlayId} autoVideo={visible && !!m.video && m.video===autoVideo} onPlayed={()=>setAutoPlayId(null)}/>)}
        {stage&&<p className="processing" role="status">{stage}…</p>}
        <div ref={end}/>
      </div>}
      {serverAvatar && <div className="avatar-jobs" aria-live="polite">
        {avatarStatusError && <p className="error">{avatarStatusError}</p>}
        {avatarJobs.map((job,index)=>{
          const {done,total}=job.progress
          return <div key={job.jobId} className="avatar-job">
            <span>{stages[job.state]}{job.state==='queued' && index>0 ? ' · '+(index+1) : ''}</span>
            {job.state==='syncing' && total>0 &&
              <><progress value={done} max={total} aria-label="Готовые кадры"/><span>{done}/{total} кадров</span></>}
          </div>
        })}
      </div>}
      <div className="input-zone">
        {hasImageInput&&<div className={'drop '+(drag?'drag':'')} onDragOver={e=>{e.preventDefault();setDrag(true)}} onDragLeave={()=>setDrag(false)} onDrop={e=>{e.preventDefault();setDrag(false);if(!disabled)choose(e.dataTransfer.files[0])}}>
          {picker}{image?<><img src={imageURL||undefined} alt="Предпросмотр"/><span>{image.name||'Изображение'}</span><button aria-label="Убрать изображение" className="bare" onClick={()=>setImage(null)}><Icon name="close"/></button></>:<button className="drop-button" disabled={disabled} onClick={()=>file.current.click()}><Icon name="photo" size={24}/><b>Выбрать изображение</b><span>Перетащите или вставьте из буфера · до 15 МБ</span></button>}
        </div>}
        {isMushrooms?<div className="mushroom-tools">
          <span className="model-label"><Icon name="mushroom" size={15}/>ResNet-18</span>
          <button type="button" className="record-button" disabled={disabled||!image} onClick={()=>submit()}>Распознать гриб</button>
        </div>:['text','photo'].includes(mode)?<form className="composer" onSubmit={e=>{e.preventDefault();submit()}}>
          <textarea maxLength={mode==='photo' ? 500 : (mode==='text' && realText ? 4000 : undefined)} ref={area} rows="1" value={draft} aria-label="Ваш вопрос" placeholder={mode==='photo'?'Что хотите узнать об изображении?':'Введите ваш вопрос…'} onChange={e=>setDraft(e.target.value)} onKeyDown={e=>{if(e.key==='Enter'&&!e.shiftKey&&!e.nativeEvent.isComposing){e.preventDefault();submit()}}}/>
          <div className="compose-tools"><span className="model-label"><Icon name={mode==='text'?'stack':'photo'} size={15}/>{mode==='text'?(realText?'RAG-ассистент':'Поиск по справочнику'):'YOLO'}</span>
            <div className="send-group"><span className="keyboard-hint">Enter <span>↵</span></span><button type="submit" className="send" disabled={disabled||(mode==='text'?!draft.trim():!image)} aria-label="Отправить вопрос"><Icon name="send" size={20}/></button></div>
          </div>
        </form>:<div className="record-box">
          {mode==='avatar' && realText && <div className="portrait-picker">
            {visible && poster && (video
              ? <video key={video} className="portrait-preview" src={video} poster={poster} autoPlay muted loop playsInline
                  aria-label={waiting?'Аватар готовит ответ':'Предпросмотр видео аватара'}/>
              : <img className="portrait-preview" src={poster} alt="Ваш текущий портрет"/>)}
            {portrait && <div className="face-options" role="group" aria-label="Заготовка для ответа">
              {Object.entries(avatarPresets).map(([name,label])=><button type="button" key={name}
                aria-pressed={avatarSource===name}
                disabled={disabled||uploading||!!recording||(name!=='photo'&&!clips[name])}
                onClick={()=>setAvatarSource(name)}>{label}</button>)}
            </div>}
            <button className="secondary-button" disabled={disabled||uploading||!!recording} onClick={()=>portraitInput.current.click()}>{uploading?'Проверяю фото…':portrait?'Заменить своё фото':'Загрузить своё фото'}</button>
            <input ref={portraitInput} hidden type="file" accept="image/jpeg,image/png" onChange={e=>{uploadPortrait(e.target.files[0]);e.target.value=''}}/>
            <small>JPG или PNG · одно лицо анфас · до 15 МБ</small>
          </div>}
          {mode==='avatar'&&!realText&&<div className="face-options"  role="group" aria-label="Лицо аватара">{[['neutral','Терра'],['thinking','Индиго']].map(([value,label])=><button key={value} aria-pressed={face===value} disabled={disabled||recording===mode} onClick={()=>setFace(value)}>{label}</button>)}</div>}
          <Recorder mode={mode} disabled={disabled || (mode==='avatar' && realText && (!portrait||uploading))} onAudio={audio=>submit({audio})} onError={setError} lock={lock} recording={recording} setRecording={setRecording}/>
          <small>Запись с микрофона до 30 секунд</small>
        </div>}
        {error&&<p className="error" role="alert">{error}</p>}
        {empty&&mode==='text'&&<div className="suggestions"><h2>Примеры запросов</h2><div className="cards">{prompts.map(p=><button disabled={disabled} className="prompt" key={p.title} onClick={()=>submit({text:p.question})}>
          <div className="prompt-top"><span className="prompt-icon"><Icon name={p.icon} size={19}/></span><Icon name="arrow" size={14}/></div><b>{p.title}</b><span>{p.question}</span>
        </button>)}</div></div>}
      </div>
    </div>
  </section>
}
