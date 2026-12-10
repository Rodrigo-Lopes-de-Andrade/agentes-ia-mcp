# Estudo de Caso 3 - Sistema de IA Generativa com Agentes de IA, MCP (Model Context Protocol), LangGraph e PydanticAI
# Módulo da App com Agente de IA via PydanticAI

# ==============================================================================
# NOVO (Python 3.12 + uv) -- nao existe no material original
# Como rodar no ambiente moderno (dois terminais, na pasta do capitulo):
#   Terminal 1:  uv run python dsa_mcp_server_database.py   (servidor MCP de clientes, porta 8000)
#   Terminal 2:  uv run python dsa_app_pydantic_ai.py        (este app; 'sair' encerra)
# Nao e mais preciso trocar o servidor para SSE: os dois apps usam HTTP streaming (/mcp).
# ==============================================================================

# Imports
import os
import asyncio
from dotenv import load_dotenv
from pydantic_ai import Agent
# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# from pydantic_ai.mcp import MCPServerStdio, MCPServerHTTP
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: a PydanticAI 2.x removeu MCPServerStdio/MCPServerHTTP (ImportError). Agora ha uma classe so,
#   MCPToolset, que escolhe o transporte pelo argumento: StdioTransport -> stdio; URL -> HTTP.
# ==============================================================================
from pydantic_ai.mcp import MCPToolset
from fastmcp.client.transports import StdioTransport
import sys
from pathlib import Path
from dsa_provedores import (NOMES, dsa_configuracao_pydantic_ai, dsa_cria_modelo_pydantic_ai,
                            dsa_executa_com_retry, dsa_explica_erro, dsa_modelo, dsa_provedor_padrao)

# Carrega variáveis de ambiente
load_dotenv()

# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# # Configurações dos servidores MCP
# math_server = MCPServerStdio('python', args = ['dsa_mcp_server_math.py'], tool_prefix = 'math')
# cust_server = MCPServerHTTP(url = "http://localhost:8000/sse", tool_prefix = "customers")
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: tool_prefix= virou .prefixed(); 'python' virou sys.executable (o Python do .venv). A URL /sse
#   virou /mcp: o MESMO transporte do app LangGraph, entao o servidor de clientes nao precisa mais
#   ser editado para trocar de modo entre um app e outro. Funcao: cada agente ganha conexoes novas.
# ==============================================================================
# Configurações dos servidores MCP (o prefixo -- math_add, customers_list_clientes -- e posto no agente)
PASTA = Path(__file__).resolve().parent
URL_MCP_CLIENTES = os.getenv("DSA_MCP_URL", "http://localhost:8000/mcp")

def dsa_servidores_mcp():
    math_server = MCPToolset(StdioTransport(command=sys.executable, args=[str(PASTA / "dsa_mcp_server_math.py")]))
    cust_server = MCPToolset(URL_MCP_CLIENTES)
    return math_server, cust_server

# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# # Define o agente
# agent = Agent(
#     # "google-gla:gemini-2.0-flash",  # desligado pelo Google em 01/06/2026; os modelos Gemini 3 exigem versões mais novas do pydantic-ai
#     "groq:openai/gpt-oss-120b",
#     mcp_servers = [math_server, cust_server]
# )
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: 'mcp_servers=' virou 'toolsets='. O agente nasce numa funcao para o app Streamlit criar um
#   por provedor. Padrao: groq:openai/gpt-oss-20b, o mesmo modelo do Cap18. E agora usa o prompt
#   de sistema do servidor MCP, como o app LangGraph -- sem ele, MEDIMOS 0/10 acertos ao listar
#   clientes na 2a pergunta da conversa (a Groq devolve 400 tool_use_failed); com ele, 9/10.
# ==============================================================================
# Define o agente
def dsa_cria_agente(apelido=None):
    apelido = apelido or dsa_provedor_padrao()
    math_server, cust_server = dsa_servidores_mcp()

    # O MESMO prompt de sistema que o app LangGraph carrega com load_mcp_prompt: ele mora
    # no servidor MCP de matematica (@mcp.prompt). O original PydanticAI nao o usava.
    async def dsa_prompt_do_mcp() -> str:
        prompt = await math_server.get_prompt("system_prompt")
        return prompt.messages[0].content.content

    return Agent(
        dsa_cria_modelo_pydantic_ai(apelido),
        instructions = dsa_prompt_do_mcp,
        toolsets = [math_server.prefixed("math"), cust_server.prefixed("customers")],
        model_settings = dsa_configuracao_pydantic_ai(apelido),
    )


# Faz UMA pergunta ao agente, com memoria e repetindo erros passageiros.
# Armadilha medida: quando o modelo escreve uma chamada de ferramenta com JSON quebrado, a
# Groq responde '400 tool_use_failed' -- e a PydanticAI, em vez de levantar o erro, devolve o
# JSON quebrado como se fosse a RESPOSTA FINAL (finish_reason='error'). O aluno veria na tela
# algo como {"name": "customers_list_clientes", "arguments": {"":"":""}"}. Aqui
# transformamos isso de volta em erro, para o dsa_executa_com_retry tentar de novo.
async def dsa_pergunta(agent, pergunta, historico):
    async def tentativa():
        resultado = await agent.run(pergunta, message_history=historico)
        if resultado.response.finish_reason == "error":
            raise RuntimeError(f"tool_use_failed: o modelo gerou uma chamada de ferramenta invalida: {resultado.output[:200]}")
        return resultado
    return await dsa_executa_com_retry(tentativa)

# Função main
# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# async def main():
#     print("\nIniciando o Sistema com PydanticAI + MCP\n")
#     async with agent.run_mcp_servers():
#         while True:
#             pergunta = input("DSA_User: ")
#             resultado = await agent.run(pergunta)
#             print("DSA_IA:   ", resultado.output)
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: 'agent.run_mcp_servers()' foi removido: 'async with agent' abre e fecha os servidores. Ganhou
#   MEMORIA (o original esquecia tudo a cada pergunta), 'sair', retry e mensagens de erro claras.
# ==============================================================================
async def main():
    apelido = dsa_provedor_padrao()
    agent = dsa_cria_agente(apelido)
    print(f"\nIniciando o Sistema com PydanticAI + MCP (LLM: {NOMES[apelido]} / {dsa_modelo(apelido)})")
    print("Digite 'sair' para encerrar.\n")
    historico = []   # memoria da conversa: a cada resposta guardamos todas as mensagens
    async with agent:
        while True:
            pergunta = input("DSA_User: ").strip()
            if not pergunta:
                continue
            if pergunta.lower() in ("sair", "exit", "quit"):
                break
            try:
                resultado = await dsa_pergunta(agent, pergunta, historico)
            except Exception as erro:
                print("DSA_IA:   ", dsa_explica_erro(erro))
                continue
            historico = resultado.all_messages()
            print("DSA_IA:   ", resultado.output)

# Execução
if __name__ == "__main__":
    asyncio.run(main())
