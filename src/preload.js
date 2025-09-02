
import { contextBridge, ipcRenderer } from 'electron';

contextBridge.exposeInMainWorld('api', {
  selectPdf: () => ipcRenderer.invoke('select-pdf'),
  importPdf: (p) => ipcRenderer.invoke('import-pdf', p),
  ask: (q) => ipcRenderer.invoke('ask', q),
  status: () => ipcRenderer.invoke('status'),
  onInstallProgress: (cb) => ipcRenderer.on('install-progress', (_e, data)=>cb(data)),
  onStatus: (cb) => ipcRenderer.on('status', (_e, data)=>cb(data))
});
