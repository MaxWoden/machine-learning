import articles from '../../../knowledge/articles.json' with { type: 'json' }

export const prompts = [
  { icon: 'book', title: 'React', question: 'Как key влияет на состояние компонента?' },
  { icon: 'branches', title: 'Next.js', question: 'Для чего нужен layout.tsx в App Router?' },
  { icon: 'bulb', title: 'Код Контура', question: 'Где Контур хранит переписку и фотографии?' },
]

const ignored = new Set(('как какой какая какое какие какому какого где зачем почему чего что чем сколько куда откуда можно нужно надо при если через для чтобы или без про после между это этот этом того меня будет когда react next js контур контура контуре').split(' '))

function terms(text) {
  const words = text.toLowerCase().replaceAll('ё', 'е').match(/[a-zа-я0-9]+/g) || []
  return new Set(words.filter(word => word.length > 1 && !ignored.has(word)).map(word => {
    // A shared prefix handles common Russian inflections. Keep code identifiers intact.
    return /^[а-я]+$/.test(word) ? word.slice(0, 5) : word
  }))
}

const index = articles.map(article => ({
  article,
  title: terms(article.title),
  body: terms(article.text),
}))
const frequencies = new Map()
for (const {title, body} of index) {
  for (const word of new Set([...title, ...body])) {
    frequencies.set(word, (frequencies.get(word) || 0) + 1)
  }
}

export function searchArticle(question) {
  const query = terms(question)
  if (!query.size) return null
  let best = null
  let bestScore = 0
  for (const {article, title, body} of index) {
    let score = 0
    let matches = 0
    for (const term of query) {
      if (!title.has(term) && !body.has(term)) continue
      matches++
      const rarity = Math.log(1 + index.length / frequencies.get(term))
      score += rarity * (title.has(term) ? 2 : 1)
    }
    if (matches / query.size < 0.4) continue
    if (score > bestScore) {
      bestScore = score
      best = article
    }
  }
  return best
}

export function lookupAnswer(question) {
  const article = searchArticle(question)
  if (!article) return { text: 'в лекции этого нет' }
  return {
    text: article.text,
    sources: [{ title: article.title, chunk: 1, articleId: article.id }],
  }
}

export function articleById(id) {
  return articles.find(article => article.id === id)
}
