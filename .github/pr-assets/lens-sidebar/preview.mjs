import { createServer, request as forward } from 'node:http';
import { readFileSync, existsSync } from 'node:fs';
import { resolve, extname } from 'node:path';
if (!process.env.LENS_UI_EXPORT) throw new Error('Set LENS_UI_EXPORT to the Lens UI export directory');
const sample = { user_id: 'demo-admin', user_email: 'demo@example.com', user_role: 'proxy_admin', key: 'fake-demo-only', premium_user: true, login_method: 'demo', exp: Math.floor(Date.now()/1000)+86400 };
const jwt = [Buffer.from('{"alg":"none"}').toString('base64url'), Buffer.from(JSON.stringify(sample)).toString('base64url'), 'demo'].join('.');
const fixtures = {
  '/public/litellm_blog_posts': { posts: [] },
  '/health/deployment_warnings': { warnings: [] },
  '/user/available_users': [],
  '/telemetry/settings': { enabled: false, environment_variables: [], config: {}, endpoints: [] },
  '/telemetry/ui_events/enabled': { enabled: false },
  '/organization/list': [],
  '/litellm/.well-known/litellm-ui-config': { server_root_path: '', proxy_base_url: null, admin_ui_disabled: false, ui_access_mode: 'admin' },
  '/ui/litellm-runtime-config.json': {},
  '/management/v1/users/me': { ...sample, teams: [], metadata: {}, models: [] },
  '/api/plugins': [],
  '/lens/service': { configured: true, connected: true, browser_url: 'http://127.0.0.1:3128/lens/ui/' },
  '/get/ui_theme_settings': { values: {} },
  '/health/readiness': { status: 'healthy', db: 'connected', cache: null, litellm_version: 'local-preview' },
  '/health/liveliness': { status: 'ok' },
  '/health/services': { services: [] },
  '/user/info': { user_id: sample.user_id, user_info: sample, keys: [], teams: [] },
  '/team/list': [],
  '/global/ui_settings': {},
  '/get/config/callbacks': { callbacks: [], available_callbacks: [] },
};
createServer((req,res)=>{
 const path = new URL(req.url,'http://localhost').pathname;
 console.log(req.method, path);
 res.writeHead(200,{'content-type':'application/json'});
 res.end(JSON.stringify(fixtures[path] ?? { data: [], values: {}, status: 'ok', models: [], teams: [] }));
}).listen(3130,'127.0.0.1');
const server=createServer((req,res)=>{
 if(req.url === '/start') {res.writeHead(302,{'Set-Cookie':`token=${jwt}; Path=/; SameSite=Lax`,Location:'/ui/lens?demo=true&tab=traces&agent=*'});res.end();return;}
 const url = new URL(req.url, 'http://localhost');
 if (url.pathname.startsWith('/lens/ui/')) {
  const root=resolve(process.env.LENS_UI_EXPORT);
  const relative=url.pathname.slice('/lens/ui/'.length) || 'index.html';
  const file=resolve(root, relative);
  if (!file.startsWith(root+'/') || !existsSync(file)) {res.writeHead(404).end();return;}
  const ext=extname(file);
  const types={'.html':'text/html','.js':'application/javascript','.css':'text/css','.svg':'image/svg+xml','.woff2':'font/woff2','.txt':'text/plain','.png':'image/png'};
  const raw=readFileSync(file);
  res.writeHead(200,{'content-type':types[ext]??'application/octet-stream','X-Lens-UI-Auth':'bearer-v1','cache-control':'no-store'});
  res.end(['.html','.js','.css','.txt'].includes(ext)?raw.toString().replaceAll('/__lens_ui_mount__','/lens/ui'):raw);
  return;
 }
 const proxy=forward({hostname:'127.0.0.1',port:3135,path:req.url,method:req.method,headers:req.headers}, incoming=>{res.writeHead(incoming.statusCode??502,incoming.headers);incoming.pipe(res);});
 proxy.on('error',()=>{res.writeHead(503);res.end('Preview is starting');});req.pipe(proxy);
});
server.on('upgrade',(req,socket,head)=>{
 const proxy=forward({hostname:'127.0.0.1',port:3135,path:req.url,headers:req.headers});
 proxy.on('upgrade',(response,remote,remoteHead)=>{socket.write(`HTTP/1.1 101 Switching Protocols\r\n${Object.entries(response.headers).map(([k,v])=>`${k}: ${v}\r\n`).join('')}\r\n`);remote.write(head);socket.write(remoteHead);remote.pipe(socket);socket.pipe(remote);});proxy.on('error',()=>socket.destroy());proxy.end();
});
server.listen(3128,'127.0.0.1',()=>console.log('LiteLLM dashboard preview with fixture APIs on port 3128'));
