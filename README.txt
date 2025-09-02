
# LocalRAGChat – AutoInstall

Telepíthető, offline PDF-RAG chat app (Electron). Első indításkor automatikusan letölti:
- a `llama.cpp` szerver binárist (GitHub releases – platform/arch alapján),
- a `TinyLlama 1.1B Chat Q4_K_M` GGUF modellt (HuggingFace).

## Build (macOS/Linux)
```
npm install
npm run dist
```
macOS: `dist/LocalRAGChat-*.dmg` – nyisd meg és húzd az Appot az Applications-be.
Linux: `dist/*.AppImage` vagy `*.deb`.
