# 🔌 Agentes de IA com MCP

Chat em Streamlit onde um agente de IA usa ferramentas expostas por **servidores MCP (Model Context
Protocol)**: uma calculadora (transporte **stdio**) e um cadastro de clientes em SQLite (transporte
**HTTP streaming**). O mesmo par de servidores atende **dois motores de agente** — **LangGraph** e
**PydanticAI** — e um seletor na barra lateral troca entre eles.

Feito com **MCP**, **LangGraph 1.x**, **PydanticAI 2.x** e **Streamlit**, rodando em Python 3.12 com **uv**.

## Como funciona

```
                        ┌─────────────────────────────┐
  Pergunta ──▶ Agente ──┤  dsa_mcp_server_math.py     │  add, multiply      (stdio: subprocesso)
  (Streamlit)  LangGraph│                             │  + prompt de sistema
               ou       ├─────────────────────────────┤
               Pydantic │  dsa_mcp_server_database.py │  create_customer,   (HTTP: localhost:8000/mcp)
               AI       │  (SQLite dsa_clientes.db)   │  get_customer, list_clientes
                        └─────────────────────────────┘
```

- **MCP** é uma "tomada padrão": o agente descobre sozinho quais ferramentas cada servidor oferece.
- **LangGraph**: grafo `chat_node ⇄ tool_node`, com memória por `thread_id` (`MemorySaver`).
- **PydanticAI**: `Agent` com dois `MCPToolset`, memória via `message_history`.
- **Servidor de clientes**: o app o inicia sozinho (subprocesso) se não houver um no ar — é o que
  permite publicar no Streamlit Community Cloud, onde não existe "um segundo terminal".
- **Provedores**: Groq (padrão, `openai/gpt-oss-20b`), OpenAI, Anthropic, xAI (Grok) ou Ollama local.
  Só aparecem os que têm chave configurada (e o Ollama, se estiver rodando).
- Cada resposta mostra as **ferramentas MCP usadas** e um rótulo com motor · provedor · modelo.

## Rodar na sua máquina

```bash
uv sync                                    # cria o .venv a partir do pyproject.toml / uv.lock
cp .env.exemplo .env                       # e preencha pelo menos a GROQ_API_KEY (ou use o Ollama)
uv run streamlit run dsa_app_streamlit.py  # o servidor MCP de clientes sobe sozinho
```

Versões de terminal (dois terminais):

```bash
uv run python dsa_mcp_server_database.py   # terminal 1: servidor MCP de clientes (porta 8000)
uv run python dsa_app_langgraph.py         # terminal 2 (ou dsa_app_pydantic_ai.py); 'sair' encerra
```

Sem nenhuma chave, instale o [Ollama](https://ollama.com/download) e rode `ollama pull llama3.2`.
Para conferir os nomes de modelo válidos na sua conta: `uv run python dsa_lista_modelos.py`.

## Publicar no Streamlit Community Cloud

1. Em [share.streamlit.io](https://share.streamlit.io): **Create app** → este repositório, branch `main`,
   arquivo principal `dsa_app_streamlit.py`.
2. **Advanced settings** → Python **3.12** e, em **Secrets**:

   ```toml
   APP_PASSWORD = "escolha-uma-senha"
   GROQ_API_KEY = "gsk_..."
   ```

   `APP_PASSWORD` protege o app: sem a senha ninguém usa as suas chaves. Sem `APP_PASSWORD`, o app abre
   direto. Opcionais: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `XAI_API_KEY`, `GROQ_MODEL`,
   `OPENAI_MODEL`, `DSA_PROVEDOR` (provedor inicial).
3. **Deploy**. O banco de clientes começa vazio e é recriado a cada reinício do app.

> As chaves de API são senhas que gastam dinheiro: nunca as coloque no código nem no repositório. O
> `.gitignore` impede o envio do `.env`.

## Arquivos

| Arquivo | Para que serve |
|---|---|
| `dsa_app_streamlit.py` | O app web: seletor de motor e de provedor, chat, inicia o servidor de clientes |
| `dsa_app_langgraph.py` | Agente LangGraph (terminal) — `dsa_cria_grafo` é reaproveitada pelo app web |
| `dsa_app_pydantic_ai.py` | Agente PydanticAI (terminal) — `dsa_cria_agente` é reaproveitada pelo app web |
| `dsa_mcp_server_math.py` | Servidor MCP stdio: `add`, `multiply` e o prompt de sistema |
| `dsa_mcp_server_database.py` | Servidor MCP HTTP: cadastro de clientes em SQLite |
| `dsa_provedores.py` | Cria o LLM de cada provedor, repete erros passageiros e traduz mensagens de erro |
| `dsa_lista_modelos.py` | Lista os modelos que a sua conta pode usar (para o erro 404) |
| `pyproject.toml` / `uv.lock` | Dependências |
