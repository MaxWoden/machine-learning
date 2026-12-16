import React,{useCallback,useEffect,useRef,useState} from 'react'
import {createRoot} from 'react-dom/client'
import {Workspace,modes} from './Workspace'
import {Icon} from './Visual'
import {api,live,realText} from './services'
import {deleteHistory,loadHistory,saveHistory,toChat} from './chatHistory'
import './style.css'

const makeChat=mode=>({id:mode==='avatar'?'avatar':crypto.randomUUID(),mode,title:'Новый чат',updated:0,messages:[]})
const dependencyNames={ollama:'Ollama',db:'PostgreSQL',whisper:'Whisper',tts:'F5-TTS',yolo:'YOLO',mushrooms:'ResNet-18'}
const localModes={text:'Локальный RAG',photo:'Локальный YOLO',voice:'Локальная речь',avatar:'Локальный аватар',mushrooms:'Локальный ResNet-18'}

function useServiceWarning() {
  const [unavailable,setUnavailable]=useState([])
  useEffect(()=>{
    if(!realText)return
    const controller=new AbortController()
    let timer
    async function check(){
      try{
        const status=await api.health(controller.signal)
        if(controller.signal.aborted)return
        const missing=Object.entries(dependencyNames).filter(([key])=>status[key]===false).map(([,name])=>name)
        if(status.db && status.chunks===0)missing.push('индекс справочника')
        setUnavailable(missing)
      }catch{
        if(!controller.signal.aborted)setUnavailable(['локальный шлюз'])
      }finally{
        if(!controller.signal.aborted)timer=setTimeout(check,15000)
      }
    }
    check()
    return ()=>{
      controller.abort()
      clearTimeout(timer)
    }
  },[])
  return unavailable
}

function App(){
  const unavailable=useServiceWarning()
  const [mode,setMode]=useState(()=>{
    const saved=sessionStorage.getItem('kontur-mode')
    return Object.hasOwn(modes,saved) ? saved : 'text'
  })
  const [nav,setNav]=useState(false),[folded,setFolded]=useState(false)
  const [selected,setSelected]=useState(()=>Object.fromEntries(Object.keys(modes).map(k=>[k,makeChat(k)])))
  const data=useRef(new Map()),[history,setHistory]=useState([]),[loading,setLoading]=useState(true)
  const [warning,setWarning]=useState(''),[recording,setRecording]=useState(null),lock=useRef(null)
  const [historyFailed,setHistoryFailed]=useState(false),[saveFailed,setSaveFailed]=useState(false)
  const pending=useRef([]), saving=useRef(null), created=useRef(new Set(['avatar']))
  const [busy,setBusy]=useState({}),[removing,setRemoving]=useState(null),dialog=useRef()
  const current=modes[mode],active=selected[mode]
  const refresh=()=>setHistory([...data.current.values()].sort((a,b)=>b.updated-a.updated))
  async function fetchHistory() {
    setLoading(true)
    setWarning('')
    try {
      const rows=await loadHistory(()=>{
        setWarning('Не удалось перенести всю старую историю. Для повтора обновите страницу.')
      })
      data.current=new Map(rows.map(chat=>[chat.id,chat]));refresh()
      created.current=new Set(['avatar',...rows.map(chat=>chat.id)])
      setHistoryFailed(false)
    } catch {
      setHistoryFailed(true)
      setWarning('Не удалось открыть историю чатов.')
    } finally {setLoading(false)}
  }
  useEffect(()=>{fetchHistory()},[])
  useEffect(()=>{sessionStorage.setItem('kontur-mode',mode)},[mode])
  useEffect(()=>{if(removing)dialog.current?.showModal()},[removing])
  useEffect(()=>{
    const escape=e=>{if(e.key==='Escape')setNav(false)}
    window.addEventListener('keydown',escape);return ()=>window.removeEventListener('keydown',escape)
  },[])
  function flush() {
    if (saving.current) return saving.current
    saving.current=(async()=>{
      try {
        while (pending.current.length) {
          const {chat,message}=pending.current[0]
          if (realText && !created.current.has(chat.id)) {
            await api.createChat({...chat,title:''})
            created.current.add(chat.id)
          }
          const saved=await saveHistory(chat,message)
          pending.current.shift()
          if(saved && !pending.current.some(item=>item.message.id===message.id)){
            const latest=data.current.get(chat.id)
            if(latest){
              data.current.set(chat.id,{...latest,messages:latest.messages.map(m=>m.id===message.id?saved:m)})
              refresh()
            }
          }
        }
        setSaveFailed(false)
      } catch {
        setSaveFailed(true)
      } finally {saving.current=null}
    })()
    return saving.current
  }
  function commit(chat,msg) {
    const prev=data.current.get(chat.id)||chat
    const older=prev.messages.find(m=>m.id===msg.id)
    const optimistic=realText?{...msg,pending:true}:msg
    const messages=older?prev.messages.map(m=>m.id===msg.id?optimistic:m):[...prev.messages,optimistic]
    const first=messages.find(m=>m.role==='user')
    const title=first?.text.trim() || prev.title
    const next={...prev,messages,updated:Date.now(),title:title.length>72?title.slice(0,71)+'…':title}
    data.current.set(chat.id,next);refresh()
    const message={...msg}
    if (older?.audio === msg.audio) delete message.audio
    if (older?.image === msg.image) delete message.image
    pending.current.push({chat:next,message})
    flush()
    return msg
  }
  const replaceChat=useCallback(chat=>{
    data.current.set(chat.id,toChat(chat))
    refresh()
  },[])
  function changeChat(chat){setSelected(s=>({...s,[chat.mode]:chat}));setMode(chat.mode);setNav(false)}
  async function openChat(chat){
    if (!realText || data.current.get(chat.id)?.messages) {
      changeChat(chat)
      return
    }
    setLoading(true)
    try{
      const latest=toChat(await api.getChat(chat.id))
      data.current.set(chat.id,latest);refresh();changeChat(latest)
    }catch{setWarning('Не удалось открыть выбранный чат.')}
    finally{setLoading(false)}
  }
  function newChat(){changeChat(makeChat(mode))}
  async function removeChat() {
    try{
      await saving.current
      await deleteHistory(removing)
      pending.current=pending.current.filter(({chat})=>chat.id!==removing.id)
      if (!pending.current.length) setSaveFailed(false)
      created.current.delete(removing.id)
      data.current.delete(removing.id);refresh()
      if(selected[removing.mode].id===removing.id)changeChat(makeChat(removing.mode))
    }catch{setWarning('Не удалось удалить диалог.')}
    setRemoving(null)
  }
  function changeBusy(key,value){setBusy(old=>({...old,[key]:value}))}
  const blocked=key=>busy[key]||recording===key
  const sideHistory=history.filter(c=>c.mode===mode&&mode!=='avatar')
  return <div className={'app '+(folded?'folded ':'')+(nav?'nav-open':'')}>
    {nav&&<button className="backdrop" aria-label="Закрыть навигацию" onClick={()=>setNav(false)}/>}
    <aside className="sidebar">
      <div className="brand"><img src="/mark.svg" alt=""/><div><b>Контур</b><span>ИИ-студия</span></div><button className="mobile-close bare" onClick={()=>setNav(false)} aria-label="Закрыть меню"><Icon name="close"/></button></div>
      <button className="new-chat" disabled={loading||historyFailed||mode==='avatar'||blocked(mode)} title={mode==='avatar'?'У аватара один постоянный диалог':undefined} onClick={newChat}><Icon name="plus" size={17}/>Новый чат</button>
      <h2 className="side-label">Режимы</h2>
      <nav aria-label="Режимы ассистента">{Object.entries(modes).map(([key,m])=><button key={key} aria-current={mode===key?'page':undefined} className={'nav-link '+(mode===key?'active':'')} onClick={()=>{setMode(key);setNav(false)}}><Icon name={m.icon}/>{m.name}{mode===key&&<i/>}</button>)}</nav>
      <div className="history"><h2 className="side-label">История чатов</h2>
        {mode==='avatar'?<span className="history-note">Один постоянный диалог</span>:sideHistory.length?sideHistory.map(c=><div key={c.id} className={'history-row '+(active.id===c.id?'selected':'')}>
          <button disabled={loading||blocked(mode)} title={c.title} onClick={()=>openChat(c)}>{c.title}</button><button disabled={loading||blocked(mode)} className="delete" aria-label={'Удалить чат «'+c.title+'»'} onClick={()=>setRemoving(c)}><Icon name="trash" size={15}/></button>
        </div>):<div className="history-note"><Icon name="history" size={15}/>Пока нет диалогов</div>}
      </div>
      <div className="sidebar-foot"><span className="foot-icon"><Icon name="device" size={18}/></span><div><b>Локальная студия</b><small>На этом устройстве</small></div></div>
    </aside>
    <main>
      <nav className="mobile-modes" aria-label="Быстрый выбор режима">
        {Object.entries(modes).map(([key,m])=><button type="button" className="nav-link" key={key}
          aria-label={m.name} aria-current={mode===key?'page':undefined} onClick={()=>setMode(key)}>
          <Icon name={m.icon} size={16}/><span>{{text:'Текст',voice:'Голос',photo:'Фото',avatar:'Аватар',mushrooms:'Грибы'}[key]}</span>
        </button>)}
      </nav>
      <header><div className="breadcrumbs"><button className="bare desktop-toggle" onClick={()=>setFolded(!folded)} aria-label={folded?'Показать боковую панель':'Скрыть боковую панель'}><Icon name="panel" size={17}/></button><button className="bare mobile-toggle" onClick={()=>setNav(true)} aria-label="Открыть меню"><Icon name="menu"/></button><span>Студия</span><em>/</em><b>{current.name}</b></div>
      <div className="mode-pill"><i/>{live?'Локальный API':realText?localModes[mode]:'Деморежим'}</div></header>
      {unavailable.length>0&&<p className="warning" role="status">Недоступны сервисы — {unavailable.join(", ")}.</p>}
      {warning&&<p className="warning" role="alert">{warning} {historyFailed&&<button onClick={fetchHistory}>Повторить</button>}</p>}
      {saveFailed&&<p className="warning" role="alert">Часть сообщений ещё не сохранена. <button onClick={flush}>Повторить сохранение</button></p>}
      {Object.keys(modes).map(k=><Workspace key={selected[k].id} chat={data.current.get(selected[k].id)||selected[k]} mode={k} visible={mode===k} commit={commit} replaceChat={replaceChat} loading={loading||historyFailed} lock={lock} recording={recording} setRecording={setRecording} onBusy={changeBusy}/>)}
    </main>
    {removing&&<dialog ref={dialog} onCancel={()=>setRemoving(null)}><h2>Удалить диалог?</h2><p>{removing.title}</p><div><button autoFocus onClick={()=>setRemoving(null)}>Отмена</button><button className="record-button" onClick={removeChat}>Удалить</button></div></dialog>}
  </div>
}
createRoot(document.getElementById('root')).render(<App/>)
