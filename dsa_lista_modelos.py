# Estudo de Caso 3 - Utilitario (NOVO no ambiente moderno -- nao existe no material original)
#
# Lista os modelos que a SUA conta pode usar em cada provedor configurado no .env.
# Para que serve: o erro "404 model not found" (ou "decommissioned") quase sempre
# e nome de modelo errado ou aposentado. Os provedores aposentam modelos o tempo
# todo -- o modelo do video (gemini-2.0-flash, do Google) foi desligado em 01/06/2026 e o
# gpt-3.5-turbo da OpenAI sai do ar em 23/10/2026. Rode este script, escolha um nome
# da lista e coloque no .env:
#   GROQ_MODEL=...   OPENAI_MODEL=...   ANTHROPIC_MODEL=...   XAI_MODEL=...   OLLAMA_MODEL=...
#
# Uso:   uv run python dsa_lista_modelos.py
import json
import os
import urllib.request

from dsa_provedores import PROVEDORES, dsa_chave_configurada, dsa_endereco_ollama, dsa_explica_erro, dsa_modelo


def dsa_lista(apelido):
    if apelido == "groq":
        from groq import Groq
        return sorted(m.id for m in Groq().models.list().data)
    if apelido == "openai":
        from openai import OpenAI
        return sorted(m.id for m in OpenAI().models.list().data)
    if apelido == "xai":
        from openai import OpenAI  # a xAI usa a mesma biblioteca da OpenAI
        return sorted(m.id for m in OpenAI(base_url="https://api.x.ai/v1", api_key=os.getenv("XAI_API_KEY")).models.list().data)
    if apelido == "anthropic":
        from anthropic import Anthropic
        return sorted(m.id for m in Anthropic().models.list())
    with urllib.request.urlopen(f"{dsa_endereco_ollama()}/api/tags", timeout=5) as r:  # ollama
        return sorted(m["name"] for m in json.load(r)["models"])


if __name__ == "__main__":
    for apelido, var_chave, _ in PROVEDORES:
        if var_chave and not dsa_chave_configurada(var_chave):
            print(f"\n[{apelido}] sem chave no .env -- pulado")
            continue
        usado = dsa_modelo(apelido)
        print(f"\n[{apelido}] modelo usado pelo app: {usado}")
        try:
            modelos = dsa_lista(apelido)
            for m in modelos:
                print(f"   {m}{'  <- usado pelo app' if usado in (m, m.split(':')[0]) else ''}")
            if not any(usado in (m, m.split(':')[0]) for m in modelos):
                print(f"   ATENCAO: '{usado}' NAO esta na lista -- o app vai dar erro 404 com este provedor.")
        except Exception as e:
            print("  ", dsa_explica_erro(e))
