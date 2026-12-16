export const live = import.meta.env.VITE_API_MODE === 'live'

export const realText = import.meta.env.VITE_API_MODE !== 'demo'

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.status = status
  }
}

async function request(path, options={}, format='json') {
  let response
  try { response=await fetch('/api'+path,options) }
  catch { throw new Error('Не удалось связаться с локальным сервером.') }
  if (!response.ok) {
    const problem = await response.json().catch(() => null)
    if (typeof problem?.detail === 'string') throw new ApiError(problem.detail, response.status)
    if (path === '/chat' && response.status === 422) throw new Error('Проверьте ввод. Вопрос может содержать до 4000 символов.')
    if (path === '/chat' && response.status >= 500) {
      throw new Error('Локальный сервер не смог подготовить ответ. Проверьте запуск web/start.sh.')
    }
    throw new Error('Ошибка сервера ('+response.status+'). Можно попробовать ещё раз.')
  }
  if (response.status === 204) return
  if(format==='blob') return response.blob()
  if(!response.headers.get('content-type')?.includes('application/json')) throw new Error('Проверь, что локальный сервер запущен.')
  return response.json()
}
const postJson=value=>({method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(value)})
function form(fields) {
  const body=new FormData()
  for (const [key,value] of Object.entries(fields)) body.append(key,value)
  return {method:'POST',body}
}
export const api={
  health: signal=>request('/health',{signal}),
  listChats: ()=>request('/chats'),
  getChat: id=>request('/chats/'+encodeURIComponent(id)),
  createChat: (chat,importedAt)=>request('/chats',postJson({id:chat.id,kind:chat.mode,title:chat.title,imported_at:importedAt})),
  deleteChat: id=>request('/chats/'+encodeURIComponent(id),{method:'DELETE'}),
  saveMessage: (id, message, importedAt)=>saveMessage(id, message, importedAt),
  chat: message=>request('/chat',postJson({message})),
  photo: (file,question)=>request('/vision',form({file,question})),
  mushroom: file=>request('/mushrooms',form({file})),
  transcribe: file=>request('/transcribe',form({file})),
  speech: text=>request('/tts',postJson({text}),'blob'),
  profile: ()=>request("/avatar/profile"),
  portrait: file=>request("/avatar/portrait",form({file})),
  avatar: (audio,voice)=>request('/avatar/start',form({audio,voice})),
  avatarJob: (id,signal)=>request('/avatar/job/'+encodeURIComponent(id),{signal}),
  avatarJobs: signal=>request('/avatar/jobs',{signal}),
}
function saveMessage(chatId, message, importedAt) {
  const {id, role, text, audio, image, video, ...meta} = message
  const fields = {role, text, message_id:id, meta:JSON.stringify(meta)}
  if (audio instanceof Blob) fields.audio = audio
  if (image instanceof Blob) fields.image = image
  const avatarJob = typeof video === 'string' && video.match(/^\/api\/avatar\/video\/([0-9a-f-]+)$/i)
  if (avatarJob) fields.video_job = avatarJob[1]
  if (importedAt !== undefined) {
    fields.imported = 'true'
    fields.created_ms = importedAt
  }
  return request('/chats/'+encodeURIComponent(chatId)+'/messages',form(fields))
}

let database
function openStore() {
  if(!database) database=new Promise((resolve,reject)=>{
    const req=indexedDB.open('kontur-studio',1)
    req.onupgradeneeded=()=>req.result.createObjectStore('chats',{keyPath:'id'})
    req.onsuccess=()=>resolve(req.result)
    req.onerror=()=>reject(req.error)
  })
  return database
}
export async function savedChats() {
  const db=await openStore()
  return new Promise((resolve,reject)=>{
    const req=db.transaction('chats').objectStore('chats').getAll()
    req.onsuccess=()=>resolve(req.result)
    req.onerror=()=>reject(req.error)
  })
}
export async function persist(chat,remove=false) {
  const db=await openStore()
  return new Promise((resolve,reject)=>{
    const tx=db.transaction('chats','readwrite'), store=tx.objectStore('chats')
    if(remove) store.delete(chat.id)
    else store.put(chat)
    tx.oncomplete=resolve
    tx.onerror=()=>reject(tx.error)
    tx.onabort=()=>reject(tx.error)
  })
}
