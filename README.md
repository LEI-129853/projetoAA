# Agente AA — Grupo 5 (Agentes Autónomos 2026/27)

## Instalação
```
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```
É preciso estar na eduroam ou na VPN do Iscte (a gateway só responde aí).

## Configuração (.env na raiz)
```
OLLAMA_BASE_URL=...
OLLAMA_API_KEY=...
OLLAMA_MODEL=llama3.1:latest
TAVILY_API_KEY=...
# opcionais
EMBED_MODEL=nomic-embed-text:latest   # mudar exige voltar a fazer ingest
AGENT_STORAGE_DIR=./agent_data
AGENT_SESSION_ID=default
AGENT_RAG_MAX_DISTANCE=0.6
AGENT_WEB_TIMEOUT=20
AGENT_USE_ROUTER=0                    # 1 = router com tev1:4b (experimental)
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
agent.ingest("C:/caminho/docs")   # -> nº de ficheiros .txt indexados
agent.answer("Olá, chamo-me Daniel")
agent.reset()                     # apaga histórico, factos e resumos; mantém o índice RAG
```

## Armazenamento (dentro de AGENT_STORAGE_DIR)
- `memory.sqlite3` — tabelas `messages` (histórico por SESSION_ID), `facts` (memória de longo prazo, partilhada entre sessões) e `summaries` (resumos compactados das sessões)
- `chroma/` — coleção `knowledge_base` (chunks, embeddings e metadados `source`/`section`)

## Arquitetura de cada `answer()`
1. Guardrails de entrada: limite de tamanho (4000 caracteres) e regex para tentativas de injeção ou de obter segredos; recusa sem chamar o LLM.
2. Recuperação RAG híbrida: embedding da pergunta pela gateway, candidatos no Chroma (distância de cosseno ≤ 0,6) reordenados por palavras em comum; top 3.
3. Grafo LangGraph `plan → (web_search) → respond`:
   - `plan` (classificador + router, como no guião da semana 5): uma chamada ao LLM em modo JSON, temperatura 0, devolve se a mensagem é uma tentativa de manipulação (guardrail LLM), os factos que o utilizador diz sobre si, se os documentos são precisos (com uma pesquisa reescrita para o RAG) e se é preciso pesquisar na web.
   - `blocked`: recusa quando o planeamento classifica a mensagem como manipulação.
   - `web_search`: pesquisa Tavily (3 resultados, timeout de 20 s), só quando o plano o pede.
   - `respond`: resposta com system prompt, factos, resumos de sessões, excertos e resultados web, sem ferramentas ligadas.
4. Guardrails de saída: remoção de URLs inventados, bloqueio de respostas com chaves do `.env` ou com partes do system prompt; citação de fontes, gravação do turno e compactação da sessão.
