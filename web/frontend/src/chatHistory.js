import {api,savedChats,persist,realText} from './services'

const migrated = 'kontur-chats-migrated'

export function toChat({kind,...chat}) {
  return {...chat,mode:kind}
}

async function migrateChats() {
  if (localStorage.getItem(migrated)) return
  const legacy = await savedChats()
  for (const chat of legacy) {
    if (!chat.messages.length) continue
    if (chat.mode !== 'avatar') {
      try { await api.createChat(chat,chat.updated) }
      catch (error) {
        if (error.status === 410) continue
        throw error
      }
    }
    const start = chat.updated - chat.messages.length
    for (const [index, original] of chat.messages.entries()) {
      // Old voice demos used a bundled URL. Bring that audio into the same server archive.
      const message = {...original}
      if (message.audio === '/demo-voice.wav') {
        message.audio = await (await fetch(message.audio)).blob()
      }
      await api.saveMessage(chat.id,message,start+index)
    }
  }
  localStorage.setItem(migrated,'1')
}

export async function loadHistory(onMigrationError) {
  if (!realText) return savedChats()
  try { await migrateChats() }
  catch (error) { onMigrationError(error) }
  const [chats, avatar] = await Promise.all([api.listChats(),api.getChat('avatar')])
  return [...chats,avatar].map(toChat)
}

export async function saveHistory(chat, message) {
  if (!realText) return persist(chat)
  return api.saveMessage(chat.id,message)
}

export async function deleteHistory(chat) {
  if (!realText) return persist(chat,true)
  await api.deleteChat(chat.id)
}
