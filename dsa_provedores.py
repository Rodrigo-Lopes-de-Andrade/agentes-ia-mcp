# Estudo de Caso 3 - Sistema de IA Generativa com Agentes de IA, MCP (Model Context Protocol), LangGraph e PydanticAI
# Modulo de Provedores de LLM (NOVO no ambiente moderno -- nao existe no material original)
#
# ==============================================================================
# POR QUE ESTE ARQUIVO EXISTE? (leia antes do codigo)
# ==============================================================================
# No material original, o LLM estava escrito "na pedra" em cada app:
#
#     dsa_app_langgraph.py  : ChatGoogleGenerativeAI(model="gemini-2.0-flash", ...)
#     dsa_app_pydantic_ai.py: Agent("google-gla:gemini-2.0-flash", ...)
#
# O Google desligou o gemini-2.0-flash em 01/06/2026 e os dois apps pararam de uma vez.
# A licao: o modelo e a peca que MAIS envelhece num sistema de IA. Por isso ele mora
# aqui, num lugar so, e os apps pedem "me de o LLM" sem saber qual e.
#
# Padrao: Groq com o modelo openai/gpt-oss-20b -- o MESMO do Capitulo 18 (Projeto 7).
# Provedor sem chave no .env nao aparece na lista. O Ollama (local, sem chave e sem
# custo) aparece sempre que estiver no ar: e a rede de seguranca para rodar sem conta
# nenhuma. No app publicado na nuvem ele nao existe.
#
# O capitulo tem DOIS motores de agente, e cada um fala com o LLM de um jeito:
#   - LangGraph  -> objetos LangChain   (ChatGroq, ChatOpenAI...)  : dsa_cria_llm()
#   - PydanticAI -> objetos PydanticAI  (GroqModel, OpenAIChatModel...): dsa_cria_modelo_pydantic_ai()
# Mesmo provedor, mesmo modelo, duas "tomadas" diferentes. Pense num carregador de
# celular com adaptador: a energia (o modelo) e a mesma, so muda o formato do plugue.
#
# Teste rapido (mostra os provedores disponiveis e faz uma chamada curta em cada):
#   uv run python dsa_provedores.py
# ==============================================================================
import asyncio
import os
import re
import urllib.request
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# O .env mora ao lado DESTE arquivo. load_dotenv() sem caminho procura o .env a
# partir do arquivo que chamou -- rodando de outra pasta (um teste, o Streamlit),
# ele pode nao achar as chaves. Com o caminho explicito nao ha surpresa.
# Detalhe: load_dotenv NAO sobrescreve variavel que ja existe no ambiente.
PASTA = Path(__file__).resolve().parent
load_dotenv(PASTA / ".env")

# Cada provedor: (apelido, variavel da chave, modelo padrao).
# Todos precisam saber chamar FERRAMENTAS (tool calling): e assim que o agente usa
# os servidores MCP. Os nomes podem ser trocados no .env (ex.: GROQ_MODEL=openai/gpt-oss-120b).
# Nomes validos na SUA conta: uv run python dsa_lista_modelos.py
PROVEDORES = [
    ("groq",      "GROQ_API_KEY",      "openai/gpt-oss-20b"),   # o mesmo do Cap18 (padrao)
    ("openai",    "OPENAI_API_KEY",    "gpt-4o-mini"),          # o mesmo do Cap18 (agente B)
    ("anthropic", "ANTHROPIC_API_KEY", "claude-haiku-5-5"),     # o Claude mais barato e rapido
    ("xai",       "XAI_API_KEY",       "grok-4.3"),             # confira com dsa_lista_modelos.py
    ("ollama",    None,                "llama3.2"),             # local; 3B parametros, sabe usar ferramentas
]

# Rotulos amigaveis para mostrar na tela
NOMES = {"groq": "Groq", "openai": "OpenAI", "anthropic": "Anthropic (Claude)",
         "xai": "Grok (xAI)", "ollama": "Ollama (local)"}

# Temperatura do app original (0 = respostas o mais repetiveis possivel)
TEMPERATURA = 0


def dsa_chave_configurada(nome_variavel: str) -> bool:
    """Diz se a chave existe DE VERDADE (nao vazia e nao o texto de exemplo do .env)."""
    valor = (os.getenv(nome_variavel) or "").strip().strip('"')
    exemplo = ("cole", "coloque", "sua-chave", "sua_chave", "xxx", "...")
    return len(valor) > 15 and not any(m in valor.lower() for m in exemplo)


@lru_cache(maxsize=1)
def dsa_endereco_ollama() -> str:
    """Descobre onde o Ollama esta respondendo (o resultado fica guardado: so testa 1 vez).

    Ordem: OLLAMA_HOST do .env -> localhost -> IP do Windows. No WSL2 o Ollama pode
    estar instalado no WINDOWS; visto de dentro do Linux, o Windows e o 'nameserver'
    que aparece no /etc/resolv.conf.
    """
    candidatos = [os.getenv("OLLAMA_HOST"), "http://localhost:11434"]
    try:
        for linha in Path("/etc/resolv.conf").read_text().splitlines():
            if linha.startswith("nameserver"):
                candidatos.append(f"http://{linha.split()[1]}:11434")
    except OSError:
        pass
    for url in filter(None, candidatos):
        url = url if url.startswith("http") else f"http://{url}"
        try:
            urllib.request.urlopen(f"{url}/api/tags", timeout=2)
            return url
        except OSError:
            continue
    return "http://localhost:11434"


@lru_cache(maxsize=1)
def dsa_ollama_no_ar() -> bool:
    """True se algum endereco do Ollama responder (o resultado fica guardado: testa 1 vez)."""
    try:
        urllib.request.urlopen(f"{dsa_endereco_ollama()}/api/tags", timeout=2)
        return True
    except OSError:
        return False


def dsa_provedores_disponiveis() -> list[str]:
    """Provedores que podem ser escolhidos: os que tem chave + Ollama, SE estiver no ar.

    No Streamlit Community Cloud (app publicado) nao existe Ollama: oferecer a opcao so
    levaria a um erro de conexao. Por isso ele so aparece quando responde de verdade.
    """
    return [ap for ap, var, _ in PROVEDORES
            if (var is None and dsa_ollama_no_ar()) or (var is not None and dsa_chave_configurada(var))]


def dsa_provedor_padrao(disponiveis: list[str] | None = None) -> str:
    """Provedor usado quando ninguem escolheu: DSA_PROVEDOR no .env -> Groq -> primeiro disponivel."""
    disponiveis = disponiveis if disponiveis is not None else dsa_provedores_disponiveis()
    if not disponiveis:
        raise RuntimeError("Nenhum provedor de LLM configurado: coloque GROQ_API_KEY no .env "
                           "(gratis em https://console.groq.com/keys) ou instale o Ollama.")
    for candidato in (os.getenv("DSA_PROVEDOR"), "groq"):
        if (candidato or "").strip().lower() in disponiveis:
            return candidato.strip().lower()
    return disponiveis[0]


def dsa_modelo(apelido: str) -> str:
    """Nome do modelo do provedor, respeitando <PROVEDOR>_MODEL no .env."""
    padrao = next(m for ap, _, m in PROVEDORES if ap == apelido)
    return os.getenv(f"{apelido.upper()}_MODEL") or padrao


# ------------------------------------------------------------------------------
# Tomada 1: LangChain (usada pelo motor LangGraph)
# ------------------------------------------------------------------------------
def dsa_cria_llm(apelido: str):
    """Cria o LLM LangChain do provedor ('groq', 'openai', 'anthropic', 'xai' ou 'ollama')."""
    nome = dsa_modelo(apelido)
    if apelido == "groq":
        from langchain_groq import ChatGroq
        return ChatGroq(model=nome, temperature=TEMPERATURA)
    if apelido == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=nome, temperature=TEMPERATURA)
    if apelido == "anthropic":
        from langchain_anthropic import ChatAnthropic
        # ATENCAO: os modelos Claude atuais RECUSAM o parametro temperature com erro
        # 400. Por isso NAO passamos temperature aqui (diferente dos outros provedores).
        return ChatAnthropic(model=nome, max_tokens=2048)
    if apelido == "xai":
        # A xAI fala a MESMA lingua da OpenAI: mesma classe, so muda o endereco.
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=nome, temperature=TEMPERATURA,
                          base_url="https://api.x.ai/v1", api_key=os.getenv("XAI_API_KEY"))
    if apelido == "ollama":
        from langchain_ollama import ChatOllama
        # num_ctx: o padrao do Ollama (4096 tokens) CORTA o inicio do prompt em silencio
        # quando a conversa cresce (medido no Cap18). Pedimos 16384.
        return ChatOllama(model=nome, temperature=TEMPERATURA, base_url=dsa_endereco_ollama(),
                          num_ctx=int(os.getenv("OLLAMA_NUM_CTX", "16384")))
    raise ValueError(f"Provedor desconhecido: {apelido!r}. Use: groq, openai, anthropic, xai ou ollama.")


# ------------------------------------------------------------------------------
# Tomada 2: PydanticAI (usada pelo motor PydanticAI)
# ------------------------------------------------------------------------------
def dsa_cria_modelo_pydantic_ai(apelido: str):
    """Cria o modelo PydanticAI do provedor. Devolve texto ('groq:...') ou um objeto Model.

    A PydanticAI aceita o atalho "provedor:modelo" (como o original fazia com
    'google-gla:gemini-2.0-flash'). Para xAI e Ollama usamos a classe da OpenAI com
    outro endereco -- a mesma ideia do LangChain acima.
    """
    nome = dsa_modelo(apelido)
    if apelido in ("groq", "anthropic"):
        return f"{apelido}:{nome}"
    if apelido == "openai":
        # 'openai-chat:' = API classica de chat (a mesma que o LangChain usa). O atalho
        # 'openai:' da PydanticAI 2.x ja aponta para a API nova (Responses).
        return f"openai-chat:{nome}"
    from pydantic_ai.models.openai import OpenAIChatModel
    if apelido == "xai":
        from pydantic_ai.providers.openai import OpenAIProvider
        return OpenAIChatModel(nome, provider=OpenAIProvider(base_url="https://api.x.ai/v1",
                                                             api_key=os.getenv("XAI_API_KEY")))
    if apelido == "ollama":
        from pydantic_ai.providers.ollama import OllamaProvider
        return OpenAIChatModel(nome, provider=OllamaProvider(base_url=f"{dsa_endereco_ollama()}/v1"))
    raise ValueError(f"Provedor desconhecido: {apelido!r}. Use: groq, openai, anthropic, xai ou ollama.")


def dsa_configuracao_pydantic_ai(apelido: str) -> dict:
    """model_settings para a PydanticAI: mesma temperatura do LangGraph (Claude recusa temperature)."""
    return {} if apelido == "anthropic" else {"temperature": TEMPERATURA}


# ------------------------------------------------------------------------------
# Erros: repetir os passageiros, explicar os outros
# ------------------------------------------------------------------------------
def dsa_codigo_http(erro) -> int | None:
    """Extrai o codigo HTTP do erro, qualquer que seja a biblioteca que o lancou."""
    return (getattr(erro, "status_code", None)
            or getattr(getattr(erro, "response", None), "status_code", None))


def dsa_espera_sugerida(texto: str) -> float | None:
    """Le o tempo de espera que o provedor sugere na mensagem de erro, em segundos.

    A Groq escreve de varios jeitos: 'try again in 6.31s', 'in 1m30s', 'in 450ms'
    e ate 'in 4h30m36.288s' (cota diaria). Ler so '([0-9.]+)s' pegaria '36.288s'
    no ultimo caso e esperaria 36 segundos quando o certo sao 4 horas e meia.
    """
    m = re.search(r"try again in ((?:\d+h)?(?:\d+m(?!s))?(?:[\d.]+(?:ms|s))?)", texto)
    if not m or not m.group(1):
        return None
    total = 0.0
    for valor, unidade in re.findall(r"([\d.]+)(h|ms|m|s)", m.group(1)):
        total += float(valor) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unidade]
    return total


def dsa_vale_tentar_de_novo(erro) -> bool:
    """Decide se um erro e passageiro (tentar de novo resolve) ou nao.

    Passageiros: 429 por MINUTO, servidor instavel (5xx) e o 'tool_use_failed' da
    Groq (o modelo, as vezes, escreve a chamada da ferramenta num formato quebrado;
    na tentativa seguinte costuma acertar -- e variacao de sorteio, nao bug).
    NAO passageiros: chave errada (401), modelo inexistente (404), cota DIARIA.
    """
    texto = str(erro)
    if "per day" in texto or "(TPD)" in texto:
        return False
    espera = dsa_espera_sugerida(texto)
    if espera is not None and espera > 60:
        return False
    return (dsa_codigo_http(erro) in (429, 500, 502, 503, 504) or "tool_use_failed" in texto
            or "overloaded" in texto.lower())


async def dsa_executa_com_retry(funcao, tentativas: int = 3):
    """Executa 'await funcao()' repetindo em erros passageiros.

    'funcao' e uma funcao SEM argumentos que devolve uma corrotina nova a cada
    chamada (ex.: lambda: llm.ainvoke(x)). Uma corrotina so pode ser aguardada uma
    vez -- por isso pedimos a funcao, e nao a corrotina pronta.
    Espera o tempo que o provedor sugerir; sem sugestao, 2s e depois 4s ("recuo
    exponencial": cada espera e o dobro da anterior, para dar folga ao servidor).
    """
    for tentativa in range(1, tentativas + 1):
        try:
            resposta = await funcao()
        except Exception as erro:
            if tentativa == tentativas or not dsa_vale_tentar_de_novo(erro):
                raise
            espera = dsa_espera_sugerida(str(erro)) or 2 ** tentativa
            print(f"DSA Log - erro passageiro ({type(erro).__name__}); tentando de novo em {espera:.1f}s")
            await asyncio.sleep(espera)
            continue
        # Claude pode RECUSAR um pedido por seguranca: a resposta chega "com sucesso"
        # (HTTP 200), mas com stop_reason='refusal' e sem texto util.
        if (getattr(resposta, "response_metadata", None) or {}).get("stop_reason") == "refusal":
            raise RuntimeError("O modelo recusou responder (stop_reason=refusal).")
        return resposta


def dsa_explica_erro(erro) -> str:
    """Traduz o erro do provedor para uma instrucao que o aluno consegue seguir.

    Classificar ANTES de explicar: 401, 404 e 429 tem causas e solucoes diferentes.
    Uma mensagem generica que culpa sempre a mesma coisa ensina errado.
    """
    # Erros de grupos de tarefas assincronas (ExceptionGroup) escondem o erro real la dentro
    while isinstance(erro, BaseExceptionGroup) and erro.exceptions:
        erro = erro.exceptions[0]
    texto = str(erro)
    codigo = dsa_codigo_http(erro)
    if codigo == 401 or "invalid_api_key" in texto or "authentication" in texto.lower():
        return "ERRO 401: a chave de API foi recusada. Confira a chave no .env (sem espacos nem aspas sobrando)."
    if codigo == 404 or "model_not_found" in texto or "decommissioned" in texto or ("model" in texto and "not found" in texto):
        return "ERRO de modelo: esse nome de modelo nao existe (ou foi aposentado). Veja os validos com: uv run python dsa_lista_modelos.py"
    espera = dsa_espera_sugerida(texto)
    if codigo == 429 and ("per day" in texto or "(TPD)" in texto or (espera or 0) > 60):
        return "ERRO 429 (cota DIARIA): esperar nao adianta. Escolha outro provedor."
    if codigo == 429 or "insufficient_quota" in texto:
        return "ERRO 429: limite por minuto (espere e tente de novo) ou conta sem credito (insufficient_quota)."
    if "tool_use_failed" in texto:
        return "ERRO tool_use_failed: o modelo escreveu a chamada da ferramenta num formato invalido (3 vezes seguidas). Tente de novo ou troque o modelo."
    if "refusal" in texto:
        return "O modelo recusou responder esta pergunta. Reformule ou use outro provedor."
    if type(erro).__name__ == "GraphRecursionError":
        return "O agente entrou em CICLO (ferramenta -> erro -> ferramenta...) e o LangGraph parou no limite de passos. Reformule a pergunta."
    if isinstance(erro, (ConnectionError, OSError)) or "Connect" in type(erro).__name__:
        return ("ERRO de conexao: um servidor nao respondeu. Se for o MCP de clientes, confira se o "
                "dsa_mcp_server_database.py esta no ar (porta 8000); se for o Ollama: ollama list")
    return f"ERRO inesperado ({type(erro).__name__}): {texto[:300]}"


# Executado diretamente: lista os provedores disponiveis e faz uma chamada curta em cada
if __name__ == "__main__":
    disponiveis = dsa_provedores_disponiveis()
    print("Provedores disponiveis:", ", ".join(NOMES[a] for a in disponiveis) or "NENHUM")
    if disponiveis:
        print("Padrao:", NOMES[dsa_provedor_padrao(disponiveis)])
    for apelido in disponiveis:
        try:
            r = asyncio.run(dsa_executa_com_retry(lambda: dsa_cria_llm(apelido).ainvoke("Responda apenas com a palavra OK.")))
            print(f"  {NOMES[apelido]:20} {dsa_modelo(apelido):22} -> {r.text.strip()!r}")
        except Exception as e:
            print(f"  {NOMES[apelido]:20} {dsa_modelo(apelido):22} -> {dsa_explica_erro(e)}")
