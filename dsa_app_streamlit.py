# Estudo de Caso 3 - Sistema de IA Generativa com Agentes de IA, MCP (Model Context Protocol), LangGraph e PydanticAI
# App web com Streamlit (NOVO no ambiente moderno -- nao existe no material original)
#
# ==============================================================================
# O QUE ESTE APP FAZ (leia antes do codigo)
# ==============================================================================
# O material do curso tem dois apps de TERMINAL que fazem a mesma coisa com
# frameworks diferentes:
#     dsa_app_langgraph.py   -> agente montado como grafo (LangGraph)
#     dsa_app_pydantic_ai.py -> agente montado com PydanticAI
# Os dois usam os MESMOS servidores MCP:
#     dsa_mcp_server_math.py     -> ferramentas add/multiply   (transporte stdio)
#     dsa_mcp_server_database.py -> cadastro de clientes       (transporte HTTP, porta 8000)
#
# Este app coloca tudo numa pagina web: um seletor troca o MOTOR (LangGraph ou
# PydanticAI) e outro troca o PROVEDOR de LLM. Ele NAO reescreve os agentes: importa
# as funcoes dos dois apps de terminal (dsa_cria_grafo e dsa_cria_agente). Se voce
# entendeu os scripts, entendeu este app -- aqui so ha a "moldura" web em volta.
#
# Pense no MCP como uma tomada padrao: o servidor de clientes e um eletrodomestico,
# LangGraph e PydanticAI sao dois aparelhos diferentes ligados na mesma tomada.
#
# O SERVIDOR DE CLIENTES: no terminal, o aluno abre um segundo terminal para rodar o
# dsa_mcp_server_database.py. No Streamlit Community Cloud nao existe "segundo
# terminal". Por isso o app inicia esse servidor sozinho (um subprocesso), uma unica
# vez. Se ele ja estiver no ar (porque voce o iniciou a mao), e reaproveitado.
#
# Como rodar:   uv run streamlit run dsa_app_streamlit.py
# ==============================================================================
import asyncio
import atexit
import hmac
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from urllib.parse import urlparse

import streamlit as st

# A PydanticAI 2.x imprime um "banner" de propaganda no terminal a cada agente novo.
# No app web isso so polui o log.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")

st.set_page_config(page_title="Agentes com MCP", page_icon="🔌", layout="wide")

# ------------------------------------------------------------------------------
# Secrets do Streamlit Cloud -> variaveis de ambiente
# No app publicado, as chaves ficam em 'Secrets' (nunca no codigo). O dsa_provedores.py
# le as chaves de os.environ; copiamos para la. setdefault: o que ja existe (.env) vale.
# Sem nenhum secrets.toml, ler st.secrets levanta erro: tratamos como "sem secrets".
# ------------------------------------------------------------------------------
try:
    for _chave, _valor in st.secrets.items():
        if isinstance(_valor, str):
            os.environ.setdefault(_chave, _valor)
except Exception:
    pass

# ------------------------------------------------------------------------------
# Senha de acesso do app publicado (mesma ideia do Cap18)
# O app fica num endereco publico. Sem senha, qualquer pessoa com o link gastaria a SUA
# cota nos provedores de LLM. Sem APP_PASSWORD (Secrets ou .env), o app abre direto.
# hmac.compare_digest compara em tempo constante: nao vaza, pelo tempo de resposta,
# quantos caracteres iniciais estavam certos.
# ------------------------------------------------------------------------------
def dsa_verifica_senha() -> bool:
    senha_certa = str(os.getenv("APP_PASSWORD") or "")
    if not senha_certa or st.session_state.get("dsa_senha_ok"):
        return True

    def confere():
        digitada = st.session_state.pop("dsa_senha", "")
        st.session_state["dsa_senha_ok"] = hmac.compare_digest(digitada.encode(), senha_certa.encode())

    st.title("🔌 Agentes de IA com MCP")
    st.text_input("Senha de acesso", type="password", on_change=confere, key="dsa_senha")
    if st.session_state.get("dsa_senha_ok") is False:
        st.error("Senha incorreta.")
    return False


# st.stop() encerra a execucao aqui: nada abaixo aparece sem a senha
if not dsa_verifica_senha():
    st.stop()

# Imports do capitulo DEPOIS da senha: quem nao tem a senha nao dispara nada
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from langgraph.checkpoint.memory import MemorySaver

from dsa_app_langgraph import PASTA, URL_MCP_CLIENTES, client, dsa_cria_grafo
from dsa_app_pydantic_ai import dsa_cria_agente, dsa_pergunta
from dsa_provedores import (NOMES, dsa_cria_llm,
                            dsa_explica_erro, dsa_modelo, dsa_provedor_padrao, dsa_provedores_disponiveis)

MOTORES = ["LangGraph", "PydanticAI"]


# ==============================================================================
# 1) Servidor MCP de clientes (HTTP): o app o inicia se ninguem iniciou
# ==============================================================================
def dsa_servidor_clientes_no_ar() -> bool:
    """True se o endereco do servidor de clientes responder.

    Um GET simples em /mcp recebe '406 Not Acceptable' (o protocolo MCP exige outros
    cabecalhos). Para nos, qualquer resposta HTTP -- mesmo de erro -- prova que ha um
    servidor escutando. So 'conexao recusada' / timeout significam fora do ar.
    """
    try:
        urllib.request.urlopen(URL_MCP_CLIENTES, timeout=1)
        return True
    except urllib.error.HTTPError:
        return True
    except OSError:
        return False


@st.cache_resource(show_spinner="Iniciando o servidor MCP de clientes...")
def dsa_inicia_servidor_clientes():
    """Inicia o dsa_mcp_server_database.py como subprocesso (uma vez por app, nao por usuario).

    st.cache_resource guarda o resultado para TODAS as sessoes: o servidor sobe uma vez
    e fica no ar enquanto o app estiver rodando. A saida dele vai para dsa_mcp_server.log.
    """
    if dsa_servidor_clientes_no_ar():
        return "reaproveitado (já estava no ar)"
    if urlparse(URL_MCP_CLIENTES).hostname not in ("localhost", "127.0.0.1"):
        raise RuntimeError(f"O servidor MCP de clientes em {URL_MCP_CLIENTES} não responde.")
    log = open(PASTA / "dsa_mcp_server.log", "ab")
    processo = subprocess.Popen([sys.executable, str(PASTA / "dsa_mcp_server_database.py")],
                                cwd=PASTA, stdout=log, stderr=subprocess.STDOUT)
    atexit.register(processo.terminate)  # ao fechar o app, o servidor vai junto
    for _ in range(80):                   # ate ~20 segundos
        if dsa_servidor_clientes_no_ar():
            return f"iniciado pelo app (PID {processo.pid})"
        if processo.poll() is not None:
            raise RuntimeError("O servidor MCP de clientes encerrou ao iniciar. Veja dsa_mcp_server.log.")
        time.sleep(0.25)
    raise RuntimeError("O servidor MCP de clientes não respondeu em 20 s. Veja dsa_mcp_server.log.")


def dsa_garante_servidor_clientes() -> str:
    """Confere a cada interacao; se o servidor caiu, esquece o cache e inicia de novo."""
    status = dsa_inicia_servidor_clientes()
    if not dsa_servidor_clientes_no_ar():
        dsa_inicia_servidor_clientes.clear()
        status = dsa_inicia_servidor_clientes()
    return status


@st.cache_data(ttl=600, show_spinner=False)
def dsa_lista_ferramentas() -> dict:
    """Pergunta a cada servidor MCP quais ferramentas ele oferece (descoberta automatica)."""
    async def _lista():
        async with client.session("math") as ms, client.session("customers") as cs:
            return {"math · stdio": [t.name for t in await load_mcp_tools(ms)],
                    "customers · HTTP": [t.name for t in await load_mcp_tools(cs)]}
    return asyncio.run(_lista())


# ==============================================================================
# 2) Memoria
# LangGraph: a memoria e o checkpointer (MemorySaver), e cada navegador tem o seu
#   thread_id -- como no original ({"thread_id": 1234}), mas um por pessoa.
# PydanticAI: a memoria e a lista de mensagens que passamos em message_history.
# ==============================================================================
@st.cache_resource
def dsa_memoria_langgraph():
    return MemorySaver()


def dsa_nova_conversa():
    st.session_state.dsa_chat = []
    st.session_state.dsa_thread = str(uuid.uuid4())
    st.session_state.dsa_historico_pai = []


if "dsa_chat" not in st.session_state:
    dsa_nova_conversa()


# ==============================================================================
# 3) Um turno de conversa em cada motor
# As funcoes devolvem (resposta, ferramentas usadas) para a tela mostrar o "caminho".
# ==============================================================================
async def dsa_turno_langgraph(pergunta: str, apelido: str):
    # As sessoes MCP abrem e fecham a cada pergunta; a MEMORIA nao se perde porque mora
    # no checkpointer, que e o mesmo entre perguntas (por isso o grafo pode ser recriado).
    async with client.session("math") as ms, client.session("customers") as cs:
        agente = await dsa_cria_grafo(ms, cs, llm=dsa_cria_llm(apelido), checkpointer=dsa_memoria_langgraph())
        resposta = await agente.ainvoke({"messages": pergunta},
                                        config={"configurable": {"thread_id": st.session_state.dsa_thread}})
    mensagens = resposta["messages"]
    # So as mensagens DESTE turno: tudo depois da ultima pergunta do usuario
    inicio = max(i for i, m in enumerate(mensagens) if isinstance(m, HumanMessage))
    ferramentas, resultados = [], {}
    for m in mensagens[inicio + 1:]:
        if isinstance(m, AIMessage):
            ferramentas += [(c["id"], c["name"], c["args"]) for c in m.tool_calls]
        elif isinstance(m, ToolMessage):
            resultados[m.tool_call_id] = m.text
    usadas = [(nome, args, resultados.get(id_, "")) for id_, nome, args in ferramentas]
    return mensagens[-1].text, usadas


async def dsa_turno_pydantic_ai(pergunta: str, apelido: str):
    from pydantic_ai.messages import ToolCallPart, ToolReturnPart
    agente = dsa_cria_agente(apelido)
    async with agente:  # abre as conexoes com os dois servidores MCP
        resultado = await dsa_pergunta(agente, pergunta, st.session_state.dsa_historico_pai)
    st.session_state.dsa_historico_pai = resultado.all_messages()
    chamadas, resultados = [], {}
    for msg in resultado.new_messages():
        for parte in msg.parts:
            if isinstance(parte, ToolCallPart):
                chamadas.append((parte.tool_call_id, parte.tool_name, parte.args_as_dict()))
            elif isinstance(parte, ToolReturnPart):
                resultados[parte.tool_call_id] = parte.model_response_str()
    usadas = [(nome, args, resultados.get(id_, "")) for id_, nome, args in chamadas]
    return resultado.output, usadas


def dsa_mostra_ferramentas(usadas):
    if usadas:
        with st.expander(f"🔧 Ferramentas MCP usadas ({len(usadas)})"):
            for nome, args, resultado in usadas:
                argumentos = ", ".join(f"{k}={v!r}" for k, v in args.items())
                st.code(f"{nome}({argumentos})\n→ {resultado[:500]}", language="text")


# ==============================================================================
# 4) Barra lateral: motor, provedor e estado dos servidores MCP
# ==============================================================================
disponiveis = dsa_provedores_disponiveis()

with st.sidebar:
    st.header("⚙️ Configuração")
    motor = st.radio("Motor do agente", MOTORES, horizontal=True,
                     help="Os dois motores usam os MESMOS servidores MCP. Trocar o motor começa uma conversa nova.")
    if not disponiveis:
        st.error("Nenhum provedor de LLM configurado. Coloque GROQ_API_KEY no .env "
                 "(grátis em https://console.groq.com/keys) ou nos Secrets do app publicado.")
        st.stop()
    apelido = st.selectbox("Provedor de LLM", disponiveis, index=disponiveis.index(dsa_provedor_padrao(disponiveis)),
                           format_func=lambda a: f"{NOMES[a]} — {dsa_modelo(a)}")
    st.info(f"**Em uso:** {motor} · {NOMES[apelido]} · `{dsa_modelo(apelido)}`")
    if st.button("🗑️ Nova conversa", width="stretch"):
        dsa_nova_conversa()
        st.rerun()

    st.subheader("🔌 Servidores MCP")
    try:
        st.caption(f"customers (HTTP): {dsa_garante_servidor_clientes()}")
        for servidor, nomes in dsa_lista_ferramentas().items():
            st.markdown(f"**{servidor}**: " + ", ".join(f"`{n}`" for n in nomes))
    except Exception as erro:
        st.error(dsa_explica_erro(erro))

# Trocar de motor = memoria diferente (cada framework guarda a sua): conversa nova
if st.session_state.get("dsa_motor") not in (None, motor):
    dsa_nova_conversa()
st.session_state.dsa_motor = motor


# ==============================================================================
# 5) Area principal: o chat
# ==============================================================================
st.title("🔌 Agentes de IA com MCP")
st.caption("Sistema de IA Generativa com Agentes de IA, MCP (Model Context Protocol), LangGraph e PydanticAI")

if not st.session_state.dsa_chat:
    st.markdown("**Experimente:** “Quanto é 12 multiplicado por 7?” · “Cadastre a cliente Ana Souza, "
                "email ana@exemplo.com” · “Liste todos os clientes” · “Qual foi o primeiro cálculo que pedi?”")

for item in st.session_state.dsa_chat:
    with st.chat_message(item["papel"]):
        st.markdown(item["texto"])
        if item["papel"] == "assistant":
            dsa_mostra_ferramentas(item["ferramentas"])
            st.caption(item["rotulo"])

if pergunta := st.chat_input("Pergunte algo (cálculos ou cadastro de clientes)..."):
    st.session_state.dsa_chat.append({"papel": "user", "texto": pergunta})
    with st.chat_message("user"):
        st.markdown(pergunta)

    with st.chat_message("assistant"):
        rotulo = f"{motor} · {NOMES[apelido]} · {dsa_modelo(apelido)}"
        try:
            dsa_garante_servidor_clientes()
            with st.spinner("O agente está pensando e usando as ferramentas MCP..."):
                turno = dsa_turno_langgraph if motor == "LangGraph" else dsa_turno_pydantic_ai
                texto, usadas = asyncio.run(turno(pergunta, apelido))
            texto = texto.strip() or "_(o modelo devolveu uma resposta vazia — tente reformular)_"
        except Exception as erro:
            # No PydanticAI o historico so e atualizado quando da certo: a pergunta que falhou nao fica nele
            texto, usadas = f"⚠️ {dsa_explica_erro(erro)}", []
        st.markdown(texto)
        dsa_mostra_ferramentas(usadas)
        st.caption(rotulo)
    st.session_state.dsa_chat.append({"papel": "assistant", "texto": texto, "ferramentas": usadas, "rotulo": rotulo})
