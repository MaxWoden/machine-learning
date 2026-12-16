import questions from './questions.json' with { type: 'json' }
import { searchArticle } from '../web/frontend/src/knowledge.js'

let hits = 0
let refusals = 0
const positives = questions.filter(item => item.article !== null).length
for (const item of questions) {
  const found = searchArticle(item.question)?.id ?? null
  const correct = found === item.article
  if (correct && found) hits++
  if (correct && !found) refusals++
  console.log(`${item.id}. ${correct ? '✓' : '✗'} ${found ?? 'нет материала'} (эталон: ${item.article ?? 'нет материала'})`)
}
console.log(`Источник на первом месте: ${hits}/${positives}. Верные отказы: ${refusals}/${questions.length - positives}.`)
