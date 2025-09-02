
import { app, BrowserWindow, ipcMain, dialog } from 'electron';
import path from 'path';
import fs from 'fs';
import os from 'os';
import { spawn } from 'child_process';
import axios from 'axios';
import AdmZip from 'adm-zip';
import pdfParse from 'pdf-parse';

const PORT = 51111;
const HOST = '127.0.0.1';
let win;
let serverProc = null;
let serverReady = false;

// Paths
const userData = app.getPath('userData');
const runtimeDir = path.join(userData, 'runtime');
const binDir = path.join(runtimeDir, 'bin');
const modelsDir = path.join(runtimeDir, 'models');
const dataDir = path.join(userData, 'data');
const kbPath  = path.join(dataDir, 'kb.json');
const installStatePath = path.join(runtimeDir, 'install.json');

// Model & download sources
const MODEL_FILE = 'tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf';
const MODEL_URL = 'https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf';
const GITHUB_RELEASES_API = 'https://api.github.com/repos/ggml-org/llama.cpp/releases/latest';

function ensureDirs(){
  [runtimeDir, binDir, modelsDir, dataDir].forEach(d=>{ if (!fs.existsSync(d)) fs.mkdirSync(d, { recursive: true }); });
  if (!fs.existsSync(kbPath)) fs.writeFileSync(kbPath, JSON.stringify({docs:[]}), 'utf-8');
}

function getServerBinPath(){
  return path.join(binDir, process.platform === 'win32' ? 'server.exe' : 'server');
}

async function httpStreamToFile(url, outPath, onProgress){
  const resp = await axios.get(url, { responseType: 'stream', maxRedirects: 5, headers: { 'User-Agent': 'LocalRAGChat/0.2' }});
  const total = Number(resp.headers['content-length']||0);
  await new Promise((resolve, reject)=>{
    let received = 0;
    const ws = fs.createWriteStream(outPath);
    resp.data.on('data', (chunk)=>{ received += chunk.length; onProgress?.(received, total); });
    resp.data.on('error', reject);
    ws.on('error', reject);
    ws.on('finish', resolve);
    resp.data.pipe(ws);
  });
}

function sendProgress(stage, info){
  win?.webContents.send('install-progress', { stage, ...info });
}

async function downloadLatestLlamaServerZip(){
  sendProgress('server_lookup', {});
  const arch = process.arch; // 'arm64' | 'x64'
  const plat = process.platform; // 'darwin' | 'linux'
  const { data } = await axios.get(GITHUB_RELEASES_API, { headers: { 'User-Agent': 'LocalRAGChat/0.2' }});
  const assets = data.assets || [];
  const want = (plat==='darwin')
    ? (arch==='arm64' ? 'macos-arm64.zip' : 'macos-x64.zip')
    : 'linux-x64.zip';
  const asset = assets.find(a => a.name.includes('bin') && a.name.endsWith(want));
  if (!asset) throw new Error('Nem találtam megfelelő llama.cpp bináris csomagot a kiadásokban.');
  return { name: asset.name, url: asset.browser_download_url };
}

async function installIfNeeded(){
  ensureDirs();
  const state = fs.existsSync(installStatePath) ? JSON.parse(fs.readFileSync(installStatePath,'utf-8')) : { server:false, model:false };

  // 1) Llama server
  const serverPath = getServerBinPath();
  if (!fs.existsSync(serverPath)){
    const { url, name } = await downloadLatestLlamaServerZip();
    const tmpZip = path.join(os.tmpdir(), name);
    sendProgress('server_download_start', { url });
    await httpStreamToFile(url, tmpZip, (r,t)=> sendProgress('server_download_progress', { received:r, total:t }));
    sendProgress('server_unzip', {});
    const zip = new AdmZip(tmpZip);
    const tmpDir = fs.mkdtempSync(path.join(os.tmpdir(), 'llama-bin-'));
    zip.extractAllTo(tmpDir, true);
    function findServer(dir){
      const list = fs.readdirSync(dir);
      for (const f of list){
        const p = path.join(dir, f);
        const st = fs.statSync(p);
        if (st.isDirectory()) { const hit = findServer(p); if (hit) return hit; }
        else { if (f === 'server' || f === 'llama-server') return p; }
      }
      return null;
    }
    const found = findServer(tmpDir);
    if (!found) throw new Error('A csomagban nem találtam server binárist.');
    fs.copyFileSync(found, serverPath);
    fs.chmodSync(serverPath, 0o755);
    state.server = true;
    fs.writeFileSync(installStatePath, JSON.stringify(state));
  }

  // 2) Model
  const modelPath = path.join(modelsDir, MODEL_FILE);
  if (!fs.existsSync(modelPath)){
    sendProgress('model_download_start', { url: MODEL_URL });
    await httpStreamToFile(MODEL_URL, modelPath, (r,t)=> sendProgress('model_download_progress', { received:r, total:t }));
    state.model = true;
    fs.writeFileSync(installStatePath, JSON.stringify(state));
  }

  return { serverInstalled: true, modelInstalled: true, modelPath };
}

async function waitForServer(){
  for (let i=0;i<120;i++){
    try { const r = await axios.get(`http://${HOST}:${PORT}/health`); if (r.status === 200) { serverReady = true; return; } } catch {}
    await new Promise(res=>setTimeout(res, 500));
  }
  throw new Error('LLM szerver nem indult el időben');
}

function startLlamaServer(modelPath){
  const serverBin = getServerBinPath();
  if (!fs.existsSync(serverBin)) throw new Error('Hiányzik a server bináris');
  const args = ["-m", modelPath, "--host", HOST, "--port", String(PORT), "-c", "2048", "--embedding", "--no-warmup"];
  serverProc = spawn(serverBin, args, { stdio: 'ignore' });
  serverProc.on('exit', ()=>{ serverReady=false; serverProc=null; });
}

// Embedding / RAG helpers
async function embed(text){
  const r = await axios.post(`http://${HOST}:${PORT}/embedding`, { content: text });
  return r.data?.embedding || r.data?.data?.[0]?.embedding || r.data?.vector || [];
}
function cosine(a,b){ let s=0,na=0,nb=0; for(let i=0;i<a.length;i++){ s+=a[i]*b[i]; na+=a[i]*a[i]; nb+=b[i]*b[i]; } return s/(Math.sqrt(na)*Math.sqrt(nb)+1e-9); }
async function addPdfToKb(filePath){
  const buff = fs.readFileSync(filePath);
  const data = await pdfParse(buff);
  const text = (data.text||'').replace(/\s+/g,' ').trim();
  if (!text) throw new Error('PDF üresnek tűnik');
  const words = text.split(' '); const N=600, overlap=80; const chunks=[];
  for (let i=0;i<words.length;i+=(N-overlap)){
    const slice = words.slice(i, i+N).join(' '); if (slice.length<20) continue; chunks.push(slice);
  }
  const kb = JSON.parse(fs.readFileSync(kbPath,'utf-8'));
  for (const ch of chunks){ const v = await embed(ch); kb.docs.push({ text: ch, vec: v, source: filePath }); }
  fs.writeFileSync(kbPath, JSON.stringify(kb), 'utf-8');
  return { added: chunks.length };
}
async function retrieve(question, topk=5){
  const kb = JSON.parse(fs.readFileSync(kbPath,'utf-8')); if (!kb.docs?.length) return [];
  const qv = await embed(question); const scored = kb.docs.map(d=>({ score: cosine(qv,d.vec), text:d.text, source:d.source }));
  scored.sort((a,b)=>b.score-a.score); return scored.slice(0, topk);
}
async function generateAnswer(question, ctxTexts){
  const prompt = `Válaszolj magyarul tömören. Használd CSAK a kontextust; ha kevés, mondd meg.
KONTEKSTUS:
${ctxTexts.map(t=>`- ${t}`).join('\n')}

KÉRDÉS: ${question}

VÁLASZ:`;
  const r = await axios.post(`http://${HOST}:${PORT}/completion`, { prompt, temperature:0.2, stop:["</s>","KÉRDÉS:"], stream:false }, { timeout: 120000 });
  return r.data?.content || r.data?.response || r.data?.completion || '';
}
async function handleAsk(question){ const ctx = await retrieve(question,5); const answer = await generateAnswer(question, ctx.map(c=>c.text)); return { answer, ctxCount: ctx.length }; }

// Electron lifecycle
const createWindow = async () => {
  ensureDirs();
  win = new BrowserWindow({ width:980, height:740, webPreferences:{ preload: path.join(process.cwd(),'src','preload.js'), contextIsolation:true, nodeIntegration:false }});
  win.on('closed', ()=>{ win=null; });
  await win.loadFile(path.join(process.cwd(),'src','renderer','index.html'));

  try{
    sendProgress('install_start', {});
    const res = await installIfNeeded();
    sendProgress('install_done', res);
    startLlamaServer(res.modelPath);
    await waitForServer();
    win.webContents.send('status', { serverReady: true, modelPath: res.modelPath, kbSize: JSON.parse(fs.readFileSync(kbPath,'utf-8')).docs.length });
  }catch(e){
    dialog.showErrorBox('Telepítési hiba', String(e.message||e));
    win.webContents.send('install-error', { error: String(e.message||e) });
  }
};

app.whenReady().then(createWindow);
app.on('window-all-closed', ()=>{ if (process.platform !== 'darwin') app.quit(); });
app.on('before-quit', ()=>{ try{ serverProc?.kill(); }catch{} });
app.on('activate', ()=>{ if (BrowserWindow.getAllWindows().length === 0) createWindow(); });

// IPC
ipcMain.handle('select-pdf', async ()=>{
  const res = await dialog.showOpenDialog(win, { filters:[{name:'PDF',extensions:['pdf']}], properties:['openFile'] });
  if (res.canceled) return null; return res.filePaths[0];
});
ipcMain.handle('import-pdf', async (_e, fp)=> await addPdfToKb(fp));
ipcMain.handle('ask', async (_e, q)=> await handleAsk(q));
ipcMain.handle('status', async ()=>({ serverReady, modelPath: path.join(modelsDir, MODEL_FILE), kbSize: JSON.parse(fs.readFileSync(kbPath,'utf-8')).docs.length }));
