import {execFileSync} from 'node:child_process'
import {fileURLToPath} from 'node:url'
import {defineConfig} from 'vite'

export default defineConfig(({command,isPreview})=>{
  if(process.env.VITE_API_MODE === 'demo' || (command === 'build' && !isPreview))return {}
  const gateway=process.env.KONTUR_GATEWAY_URL || execFileSync(
    'python3',['-m','web.backend.config','--gateway-url'],
    {cwd:fileURLToPath(new URL('../..',import.meta.url)),encoding:'utf8'}
  ).trim()
  const proxy={'/api':gateway}
  return {server:{proxy},preview:{proxy}}
})
