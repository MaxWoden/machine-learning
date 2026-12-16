import React, {useEffect,useRef,useState} from 'react'
import {Icon} from './Visual'
import {articleById} from './knowledge'
import envelope from './voice-envelope.json'

export function useMediaUrl(media) {
  const [url,setUrl]=useState(null)
  useEffect(()=>{
    if(!(media instanceof Blob)) { setUrl(null); return }
    const value=URL.createObjectURL(media)
    setUrl(value)
    return ()=>URL.revokeObjectURL(value)
  },[media])
  return typeof media==='string'?media:url
}
export function Face({face='neutral',mouth=0}) {
  const dark=face==='thinking'
  return <svg className="face" viewBox="0 0 160 120" aria-label={dark?'Аватар Индиго':'Аватар Терра'} role="img">
    <rect width="160" height="120" rx="14" fill={dark?'#dedfec':'#f1dfd1'}/>
    <circle cx="80" cy="68" r="52" fill={dark?'#ced1e4':'#e9c9b5'}/>
    <path d="M37 122q3-28 43-29 39 1 43 29" fill={dark?'#495476':'#84543f'}/>
    <path d="M70 84h20v18q-10 8-20 0z" fill="#c48b6a"/>
    <path d="M52 48q0-30 28-30 31 0 30 33l-4 23q-3 19-25 23-22-3-26-23z" fill={dark?'#dca688':'#e6b797'}/>
    <path d={dark?'M51 62q-12-47 20-46 36-9 40 27l-3 17q-3-10-10-21-19 10-42 9z':'M51 62q-9-23 3-37 12-15 33-10 27-1 26 33l-6 10-2-22q-9 8-24 2-11 13-27 12z'} fill={dark?'#383844':'#613d30'}/>
    <path d="M62 54q5-3 10 0m17 0q5-3 10 0" fill="none" stroke="#674b3e" strokeWidth="2" strokeLinecap="round"/>
    <circle cx="68" cy="60" r="2" fill="#423630"/><circle cx="94" cy="60" r="2" fill="#423630"/>
    <path d="m81 61-2 9 4 1" fill="none" stroke="#bc8669" strokeWidth="2" strokeLinecap="round"/>
    <ellipse cx="81" cy="80" rx={6+mouth} ry={1.3+mouth*5} fill="#865044"/>
  </svg>
}
function DemoFace({face}) {
  const audio=useRef(),frame=useRef(),[mouth,setMouth]=useState(0)
  function animate() {
    setMouth(envelope[Math.floor(audio.current.currentTime*25)]||0)
    frame.current=requestAnimationFrame(animate)
  }
  function stop() { cancelAnimationFrame(frame.current);setMouth(0) }
  useEffect(()=>()=>cancelAnimationFrame(frame.current),[])
  return <div className="demo-face"><Face face={face} mouth={mouth}/><audio controls ref={audio} src="/demo-voice.wav" onPlay={()=>{cancelAnimationFrame(frame.current);animate()}} onPause={stop} onEnded={stop}/></div>
}
function Source({source}) {
  const article = articleById(source.articleId)
  if (!article) return <small className="source">{source.title} · фрагмент {source.chunk}</small>
  return <details className="article-source">
    <summary>Источник · {article.title} · фрагмент {source.chunk}</summary>
    {source.excerpt && <p>{source.excerpt}</p>}
    {article.url && <a href={article.url} target="_blank" rel="noreferrer">{article.source}</a>}
    {article.code?.map(path => <code key={path}>{path}</code>)}
  </details>
}
export function Bubble({message,autoPlay,autoVideo,onPlayed}) {
  const image=useMediaUrl(message.image), sound=useMediaUrl(message.audio)
  const species=message.mushroom?.species
  const source=species?.source
  return <article className={'bubble '+message.role}>
    <strong>{message.role==='user'?'Вы':'Контур'}{message.demo&&<small>Демо</small>}{message.pending&&<small role="status">Сохраняется…</small>}</strong>
    {image&&<img className="attachment" src={image} alt="Загруженное изображение"/>}
    {species&&<div className="mushroom-result">
      <small>Предполагаемый вид</small>
      <h2>{species.name}</h2>
      <i>{species.scientificName}</i>
      <p>{species.reference}</p>
      {source?.url&&/^https?:\/\//i.test(source.url)&&<a href={source.url} target="_blank" rel="noreferrer">{source.title}</a>}
      {message.mushroom.alternatives?.length>0&&<p>Другие варианты — {message.mushroom.alternatives.map(({name})=>name).join(', ')}.</p>}
    </div>}
    <p>{message.text}</p>
    {sound&&<audio controls src={sound} autoPlay={autoPlay && !message.pending} onPlay={autoPlay && !message.pending ? onPlayed : undefined}/>}
    {message.face&&<DemoFace face={message.face}/>}
    {message.error&&<p className="error" role="status">{message.error}</p>}
    {message.video&&<video controls playsInline autoPlay={autoVideo} loop src={message.video}/>}
    {message.sources?.map((s,i)=><Source key={i} source={s}/>)}
    {Object.entries(message.counts||{}).map(([label,count])=><small className="source" key={label}>{count} × {label}</small>)}
  </article>
}
export function Recorder({disabled,onAudio,onError,lock,mode,recording,setRecording}) {
  const rec=useRef(),stream=useRef(),clock=useRef(),active=useRef(false),file=useRef()
  const [seconds,setSeconds]=useState(0),[arming,setArming]=useState(false)
  const isMine=recording===mode
  function cleanup() {
    clearInterval(clock.current)
    stream.current?.getTracks().forEach(t=>t.stop())
    if(lock.current===mode) { lock.current=null; setRecording(null) }
  }
  useEffect(()=>{
    active.current=true
    return ()=>{active.current=false;if(rec.current?.state==='recording')rec.current.stop();cleanup()}
  },[])
  async function start() {
    if(lock.current) return
    if(!navigator.mediaDevices?.getUserMedia||!window.MediaRecorder) {onError('Запись недоступна. Прикрепите готовый аудиофайл.');return}
    lock.current=mode;setArming(true);onError('')
    try {
      const input=await navigator.mediaDevices.getUserMedia({audio:true})
      if(!active.current){input.getTracks().forEach(t=>t.stop());return}
      stream.current=input
      const type=['audio/webm;codecs=opus','audio/mp4'].find(t=>MediaRecorder.isTypeSupported(t))
      const recorder=new MediaRecorder(input,type?{mimeType:type}:undefined),chunks=[]
      rec.current=recorder
      recorder.ondataavailable=e=>{if(e.data.size)chunks.push(e.data)}
      recorder.onerror=()=>{cleanup();onError('Запись прервалась. Попробуйте ещё раз.')}
      recorder.onstop=()=>{
        cleanup()
        if(!active.current)return
        const blob=new Blob(chunks,{type:recorder.mimeType})
        if(blob.size<1024)onError('Слишком короткая запись. Запишите вопрос ещё раз.')
        else onAudio(blob)
      }
      recorder.start();setRecording(mode);setSeconds(0)
      const began=Date.now()
      clock.current=setInterval(()=>{
        const elapsed=Math.floor((Date.now()-began)/1000);setSeconds(elapsed)
        if(elapsed>=30&&recorder.state==='recording')recorder.stop()
      },200)
    } catch { cleanup();onError('Микрофон недоступен. Разрешите запись в браузере или выберите аудиофайл.') }
    finally {if(active.current)setArming(false)}
  }
  return <div className="recorder">
    <button className="record-button" disabled={disabled||arming||(!isMine&&!!recording)} onClick={()=>isMine?rec.current?.stop():start()}><Icon name={isMine?'stop':'mic'}/>{isMine?'Завершить · 0:'+String(seconds).padStart(2,'0'):arming?'Открываем микрофон…':'Записать вопрос'}</button>
    <button className="secondary-button" disabled={disabled||arming||!!recording} onClick={()=>file.current.click()}><Icon name="attach"/>Аудиофайл</button>
    <input hidden ref={file} type="file" accept="audio/*" onChange={e=>{const f=e.target.files[0];e.target.value='';if(!f)return;if(!f.size||f.size>20*1024*1024){onError('Выберите непустой аудиофайл до 20 МБ.');return}onAudio(f)}}/>
  </div>
}
