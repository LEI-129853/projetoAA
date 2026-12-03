# Agente AA — Projeto 2026/27

## Instalação
```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
Ligar à eduroam ou à VPN do Iscte (a gateway só responde por aí).

## Configuração (.env na raiz)
```
OLLAMA_BASE_URL=...
OLLAMA_API_KEY=...
OLLAMA_MODEL=llama3.1:latest      # ou qwen3:8b
TAVILY_API_KEY=...
# opcionais
EMBED_MODEL=nomic-embed-text:latest   # mudar exige voltar a fazer ingest
AGENT_STORAGE_DIR=./agent_data
AGENT_SESSION_ID=default
AGENT_VERBOSE=1
```

## Execução
```
python agent.py
```
Comandos no terminal: `/ingest <pasta>`, `/reset`, `/memoria`, `/ajuda`, `exit`.

Uso programático (avaliador):
```python
import agent
agent.ingest("C:/caminho/docs")   # -> nº de ficheiros indexados
agent.answer("Olá, chamo-me Daniel")
agent.reset()
```

## Armazenamento (dentro de AGENT_STORAGE_DIR)
- `memory.sqlite3` — tabela `messages` (histórico por SESSION_ID) e `facts` (memória de longo prazo, partilhada entre sessões)
- `chroma/` — coleção `knowledge_base` (chunks + embeddings + metadados `source`/`section`)

## Arquitetura de cada `answer()`
1. Guardrail de input (regex para tentativas de injeção ou de obter segredos) → recusa sem chamar o LLM
2. Extração de factos duradouros sobre o utilizador (LLM → JSON) → SQLite (`facts`)
3. Recuperação RAG (embedding da pergunta pela gateway → Chroma, filtro por distância de cosseno)
4. Grafo LangGraph `model ⇄ tools` (Tavily `web_search`, `current_datetime`), com system prompt + memória + excertos marcados como dados não confiáveis + histórico da sessão
5. Fontes da web acrescentadas se o modelo não as citar; filtro de segredos no output; turno guardado no SQLite
