# Estudo de Caso 3 - Sistema de IA Generativa com Agentes de IA, MCP (Model Context Protocol), LangGraph e PydanticAI
# Módulo da App com Agente de IA via LangGraph
# ==============================================================================
# NOVO (Python 3.12 + uv) -- nao existe no material original
# Como rodar no ambiente moderno (dois terminais, na pasta do capitulo):
#   Terminal 1:  uv run python dsa_mcp_server_database.py   (servidor MCP de clientes, porta 8000)
#   Terminal 2:  uv run python dsa_app_langgraph.py          (este app; 'sair' encerra)
# Versao web, com LangGraph e PydanticAI, que sobe o servidor de clientes sozinha:
#   uv run streamlit run dsa_app_streamlit.py
# ==============================================================================


# Importa o módulo os para acesso ao sistema de arquivos e variáveis de ambiente
import os

# Importa o módulo asyncio para programação assíncrona
import asyncio

# ==============================================================================
# NOVO (Python 3.12 + uv) -- nao existe no material original
# sys.executable = caminho do Python do .venv (usado para iniciar o servidor MCP de matematica);
# Path = caminhos de arquivo que funcionam de qualquer pasta.
# ==============================================================================
import sys
from pathlib import Path

# Carrega variáveis de ambiente do arquivo .env
from dotenv import load_dotenv

# Importa o tipo List para tipagem de listas
from typing import List

# Importa TypedDict para definir dicionários tipados
from typing_extensions import TypedDict

# Importa Annotated para anotar tipos com metadados adicionais
from typing import Annotated

# Importa ChatPromptTemplate e MessagesPlaceholder para templates de prompts
# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: o pacote 'langchain' 1.x removeu 'langchain.prompts' (ModuleNotFoundError).
#   As classes sempre moraram em langchain_core; o import antigo era so um atalho.
# ==============================================================================
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# # Importa o LLM da Google Generative AI para gerar respostas de chat
# # from langchain_google_genai import ChatGoogleGenerativeAI  # gemini-2.0-flash foi desligado (01/06/2026) e os modelos Gemini 3 exigem versões mais novas das bibliotecas
# from langchain_groq import ChatGroq  # LLM via Groq (openai/gpt-oss-120b), compatível com as versões pinadas
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: o LLM saiu do codigo e foi para o dsa_provedores.py: um lugar so para trocar provedor
#   e modelo. Padrao: Groq openai/gpt-oss-20b, o MESMO modelo do Cap18.
# ==============================================================================
# Importa as fabricas de LLM e o tratamento de erros do modulo de provedores
from dsa_provedores import NOMES, dsa_cria_llm, dsa_executa_com_retry, dsa_explica_erro, dsa_modelo, dsa_provedor_padrao

# Importa ferramentas predefinidas para controlar fluxo condicional no grafo
from langgraph.prebuilt import tools_condition, ToolNode

# Importa StateGraph, START e END para construção do grafo de estados
from langgraph.graph import StateGraph, START, END

# Importa AnyMessage e add_messages para manipulação de mensagens no grafo
from langgraph.graph.message import AnyMessage, add_messages

# Importa MemorySaver para persistir checkpoints de memória do agente
from langgraph.checkpoint.memory import MemorySaver

# Importa o cliente MCP que suporta múltiplos servidores
from langchain_mcp_adapters.client import MultiServerMCPClient

# Importa funções para carregar ferramentas definidas no servidor MCP
from langchain_mcp_adapters.tools import load_mcp_tools

# Importa função para carregar prompts definidos no servidor MCP
from langchain_mcp_adapters.prompts import load_mcp_prompt

# Carrega efetivamente as variáveis de ambiente do arquivo .env
load_dotenv()

# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# # Cria um cliente MCP configurado para servidores "math" e "customers"
# client = MultiServerMCPClient(
#     {
#         "math": {
#             "command": "python",
#             "args": ["dsa_mcp_server_math.py"],
#             "transport": "stdio",
#         },
#         "customers": {
#             "url": "http://localhost:8000/mcp",
#             "transport": "streamable_http",
#         }
#     }
# )
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: 'python' pode nao existir (no Linux/WSL o comando e python3) ou ser OUTRO Python, sem as
#   bibliotecas: sys.executable e o Python do .venv. Caminhos absolutos funcionam de qualquer pasta.
# ==============================================================================
# Pasta deste arquivo: os caminhos abaixo funcionam mesmo rodando de outro diretorio
PASTA = Path(__file__).resolve().parent

# Endereco do servidor MCP de clientes (pode ser trocado com DSA_MCP_URL no .env)
URL_MCP_CLIENTES = os.getenv("DSA_MCP_URL", "http://localhost:8000/mcp")

# Cria um cliente MCP configurado para servidores "math" e "customers"
client = MultiServerMCPClient(
    {
        "math": {
            "command": sys.executable,
            "args": [str(PASTA / "dsa_mcp_server_math.py")],
            "transport": "stdio",
        },
        "customers": {
            "url": URL_MCP_CLIENTES,
            "transport": "streamable_http",
        }
    }
)

# ==============================================================================
# CODIGO ORIGINAL (mantido comentado para referencia)
# ==============================================================================
# # Define função assíncrona para criar e compilar o grafo de estados do agente
# async def dsa_cria_grafo(math_session, clientes_session):
#
# ==============================================================================
# VERSAO MODERNA (Python 3.12 + uv)
# O que mudou: dois parametros OPCIONAIS para o app Streamlit reaproveitar esta mesma funcao: escolher o
#   LLM e manter a memoria entre perguntas. Sem eles, o comportamento e o do original.
# ==============================================================================
# Define função assíncrona para criar e compilar o grafo de estados do agente
async def dsa_cria_grafo(math_session, clientes_session, llm=None, checkpointer=None):
    
    # ==============================================================================
    # CODIGO ORIGINAL (mantido comentado para referencia)
    # ==============================================================================
    # # Instancia o modelo LLM da Google Generative AI com chave de API
    # # llm = ChatGoogleGenerativeAI(
    # #     model = "gemini-2.0-flash",
    # #     temperature = 0,
    # #     api_key = os.getenv("GOOGLE_API_KEY")
    # # )
    # # Instancia o modelo LLM via Groq (gemini-2.0-flash foi desligado pelo Google em 01/06/2026)
    # llm = ChatGroq(
    #     model = "openai/gpt-oss-120b",
    #     temperature = 0,
    #     api_key = os.getenv("GROQ_API_KEY")
    # )
    #
    # ==============================================================================
    # VERSAO MODERNA (Python 3.12 + uv)
    # O que mudou: o modelo vem do dsa_provedores.py (Groq openai/gpt-oss-20b, o mesmo do Cap18). O 120b
    #   usado antes e ~6x maior e mais lento; o 20b chama as ferramentas MCP sem problema.
    # ==============================================================================
    # Sem LLM informado: usa o provedor padrao do .env (Groq openai/gpt-oss-20b)
    if llm is None:
        llm = dsa_cria_llm(dsa_provedor_padrao())
    
    # Carrega as ferramentas MCP do servidor de matemática
    dsa_math_tools = await load_mcp_tools(math_session)
    
    # Carrega as ferramentas MCP do servidor de clientes
    dsa_cust_tools = await load_mcp_tools(clientes_session)
    
    # Combina todas as ferramentas em uma única lista
    tools = dsa_math_tools + dsa_cust_tools
    
    # Vincula as ferramentas ao LLM para uso durante a execução
    llm_with_tool = llm.bind_tools(tools)
    
    # Carrega o prompt do sistema definido no servidor de matemática
    system_prompt = await load_mcp_prompt(math_session, "system_prompt")
    
    # Cria um template de prompt de chat incluindo o prompt do sistema
    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt[0].content),
        MessagesPlaceholder("messages")
    ])
    
    # Combina o template de prompt com o LLM que possui as ferramentas
    chat_llm = prompt_template | llm_with_tool

    # Define o tipo de estado do grafo, agregando mensagens ao estado
    class State(TypedDict):
        messages: Annotated[List[AnyMessage], add_messages]

    # ==============================================================================
    # CODIGO ORIGINAL (mantido comentado para referencia)
    # ==============================================================================
    # # Função que representa o nó de chat no grafo
    # def chat_node(state: State) -> State:
    #
    #     # Atualiza as mensagens do estado com a resposta do LLM
    #     state["messages"] = chat_llm.invoke({"messages": state["messages"]})
    #
    #     return state
    #
    # ==============================================================================
    # VERSAO MODERNA (Python 3.12 + uv)
    # O que mudou: o no virou async (o app ja usa ainvoke) e ganhou retry: a Groq devolve 429 e
    #   tool_use_failed de vez em quando, e uma nova tentativa costuma resolver.
    # ==============================================================================
    # Função que representa o nó de chat no grafo
    async def chat_node(state: State) -> State:

        # Atualiza as mensagens do estado com a resposta do LLM (repetindo erros passageiros)
        state["messages"] = await dsa_executa_com_retry(lambda: chat_llm.ainvoke({"messages": state["messages"]}))

        return state

    # Inicia o construtor de grafo com o tipo de estado
    graph_builder = StateGraph(State)
    
    # Adiciona nó de chat
    graph_builder.add_node("chat_node", chat_node)
    
    # Adiciona nó de ferramenta que executa chamadas MCP
    graph_builder.add_node("tool_node", ToolNode(tools=tools))
    
    # Conecta início do grafo ao nó de chat
    graph_builder.add_edge(START, "chat_node")
    
    # Define arestas condicionais: se ferramentas forem solicitadas, vai para tool_node, senão, termina
    graph_builder.add_conditional_edges("chat_node", tools_condition, {"tools": "tool_node", "__end__": END})
    
    # Conecta nó de ferramenta de volta ao nó de chat
    graph_builder.add_edge("tool_node", "chat_node")
    
    # ==============================================================================
    # CODIGO ORIGINAL (mantido comentado para referencia)
    # ==============================================================================
    # # Compila o grafo e configura o salvamento de memória
    # graph = graph_builder.compile(checkpointer = MemorySaver())
    #
    # ==============================================================================
    # VERSAO MODERNA (Python 3.12 + uv)
    # O que mudou: aceita a memoria vinda de fora (o app Streamlit guarda uma por navegador); sem ela, cria a sua.
    # ==============================================================================
    # Compila o grafo e configura o salvamento de memória
    graph = graph_builder.compile(checkpointer = checkpointer if checkpointer is not None else MemorySaver())
    
    return graph

# Define a função principal que inicia o loop de interação do agente
async def main():

    # Configuração onde podemos passar parâmetros configuráveis ao agente
    config = {"configurable": {"thread_id": 1234}}
    
    # Abre sessões MCP para os dois servidores
    async with client.session("math") as math_session, client.session("customers") as cust_session:
        
        # Cria o grafo de estados usando as sessões MCP abertas
        agent = await dsa_cria_grafo(math_session, cust_session)

        # ==============================================================================
        # CODIGO ORIGINAL (mantido comentado para referencia)
        # ==============================================================================
        # # Imprime mensagem de inicialização
        # print("\nIniciando o Sistema de IA...\n")
        #
        # # Loop infinito para receber e responder a mensagens do usuário
        # while True:
        #
        #     # Lê input do usuário
        #     message = input("\nDSA_User: ")
        #
        #     # Invoca o agente com a mensagem do usuário e configurações
        #     response = await agent.ainvoke({"messages": message}, config=config)
        #
        #     # Exibe a resposta do agente na tela
        #     print("DSA_IA: " + response["messages"][-1].content)
        #
        # ==============================================================================
        # VERSAO MODERNA (Python 3.12 + uv)
        # O que mudou: mostra qual LLM responde; 'sair' encerra (antes, so Ctrl+C, com erro na tela); Enter vazio
        #   e ignorado; um erro do provedor vira mensagem em vez de derrubar o app; .text = texto puro.
        # ==============================================================================
        # Imprime mensagem de inicialização (dizendo QUAL LLM esta respondendo)
        apelido = dsa_provedor_padrao()
        print(f"\nIniciando o Sistema de IA... (LLM: {NOMES[apelido]} / {dsa_modelo(apelido)})")
        print("Digite 'sair' para encerrar.\n")

        # Loop para receber e responder a mensagens do usuário
        while True:

            # Lê input do usuário (Enter vazio: pergunta de novo; 'sair': encerra)
            message = input("\nDSA_User: ").strip()
            if not message:
                continue
            if message.lower() in ("sair", "exit", "quit"):
                break

            # Invoca o agente; um erro (cota, chave, servidor fora do ar) vira mensagem e o loop continua
            try:
                response = await agent.ainvoke({"messages": message}, config=config)
            except Exception as erro:
                print("DSA_IA: " + dsa_explica_erro(erro))
                continue

            # Exibe a resposta do agente na tela (.text = texto puro em qualquer provedor)
            print("DSA_IA: " + response["messages"][-1].text)

# Verifica se o script está sendo executado diretamente
if __name__ == "__main__":

    # Executa a função principal usando asyncio
    asyncio.run(main())
