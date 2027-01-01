<h1 align="center">
        🚅 LiteLLM
    </h1>
    <p align="center">
        <p align="center">LiteLLM AI Gateway
        </p>
        <p align="center">100'den fazla LLM için açık kaynaklı AI Gateway. Kendi sunucunuzda barındırın. Kurumsal kullanıma hazır. Herhangi bir LLM'i OpenAI formatında çağırın.</p>
        <p align="center">
        <a href="https://render.com/deploy?repo=https://github.com/BerriAI/litellm&amp;blueprintPath=litellm/deploy/render/render.yaml" target="_blank" rel="nofollow"><img src="https://render.com/images/deploy-to-render-button.svg" alt="Deploy to Render" height="40"></a>
        <a href="https://railway.com/deploy/RhvhdC?referralCode=7mRv9K&utm_medium=integration&utm_source=template&utm_campaign=generic"><img src="https://railway.com/button.svg" alt="Deploy on Railway" height="40"></a>
        <a href="https://console.aws.amazon.com/cloudshell/home" target="_blank" rel="nofollow"><img src="./.github/deploy-on-aws.png" alt="Deploy on AWS" height="40"></a>
        <a href="https://ssh.cloud.google.com/cloudshell/editor?cloudshell_git_repo=https%3A%2F%2Fgithub.com%2FBerriAI%2Fterraform-google-litellm&cloudshell_git_branch=v1.105.0&cloudshell_workspace=examples%2Fdefault&cloudshell_tutorial=TUTORIAL.md&cloudshell_image=gcr.io/ds-artifacts-cloudshell/deploystack_custom_image&shellonly=true" target="_blank" rel="nofollow"><img src="./.github/deploy-on-gcp.png" alt="Deploy on GCP" height="40"></a>
        </p>
    </p>
<h4 align="center"><a href="https://docs.litellm.ai/docs/simple_proxy" target="_blank">LiteLLM Proxy Sunucusu (AI Gateway)</a> | <a href="https://docs.litellm.ai/docs/enterprise#hosted-litellm-proxy" target="_blank"> Barındırılan Proxy</a> | <a href="https://litellm.ai/enterprise"target="_blank">Kurumsal Paket</a> | <a href="https://www.litellm.ai/ai-gateway" target="_blank">Web Sitesi</a></h4>
<h4 align="center">
    <a href="https://pypi.org/project/litellm/" target="_blank">
        <img src="https://img.shields.io/pypi/v/litellm.svg" alt="PyPI Version">
    </a>
    <a href="https://github.com/BerriAI/litellm" target="_blank">
        <img src="https://img.shields.io/github/stars/BerriAI/litellm.svg?style=social" alt="GitHub Stars">
    </a>
    <a href="https://www.ycombinator.com/companies/berriai">
        <img src="https://img.shields.io/badge/Y%20Combinator-W23-orange?style=flat-square" alt="Y Combinator W23">
    </a>
    <a href="https://wa.link/huol9n">
        <img src="https://img.shields.io/static/v1?label=Chat%20on&message=WhatsApp&color=success&logo=WhatsApp&style=flat-square" alt="Whatsapp">
    </a>
    <a href="https://discord.gg/wuPM9dRgDw">
        <img src="https://img.shields.io/static/v1?label=Chat%20on&message=Discord&color=blue&logo=Discord&style=flat-square" alt="Discord">
    </a>
    <a href="https://www.litellm.ai/support">
        <img src="https://img.shields.io/static/v1?label=Chat%20on&message=Slack&color=black&logo=Slack&style=flat-square" alt="Slack">
    </a>
    <a href="https://codspeed.io/BerriAI/litellm?utm_source=badge">
        <img src="https://img.shields.io/endpoint?url=https://codspeed.io/badge.json" alt="CodSpeed"/>
    </a>
</h4>

<p align="center"><a href="./README.md">English</a> | <b>Türkçe</b></p>

<img alt="LiteLLM AI Gateway" src="https://github.com/user-attachments/assets/c5ee0412-6fb5-4fb6-ab5b-bafae4209ca6" />

---

## LiteLLM Nedir

LiteLLM, 100'den fazla LLM sağlayıcısını (OpenAI, Anthropic, Gemini, Bedrock, Azure ve daha fazlası) OpenAI formatıyla tek ve birleşik bir arayüz üzerinden çağırmanızı sağlayan açık kaynaklı bir AI Gateway'dir.

Doğrudan kütüphane entegrasyonu için **Python SDK** olarak kullanabilir ya da ekibiniz veya kuruluşunuz için merkezi bir servis olarak **AI Gateway'i (Proxy Sunucusu)** dağıtabilirsiniz.

[**LiteLLM Proxy (LLM Gateway) Belgelerine Git**](https://docs.litellm.ai/docs/simple_proxy) <br>
[**Desteklenen LLM Sağlayıcılarına Git**](https://docs.litellm.ai/docs/providers)

---

## Neden LiteLLM

Sağlayıcılar arasında LLM çağrılarını yönetmek hızla karmaşıklaşır: her model için farklı SDK'lar, kimlik doğrulama yöntemleri, istek formatları ve hata türleri. LiteLLM bu zorluğu ortadan kaldırır:

- **Birleşik API** — 100'den fazla LLM için tek arayüz, sağlayıcıya özel SDK'larla uğraşmaya son
- **Doğrudan OpenAI uyumluluğu** — kodunuzu yeniden yazmadan sağlayıcı değiştirin
- **Üretime hazır gateway** — sanal anahtarlar, harcama takibi, guardrail'ler, yük dengeleme ve yönetim paneli kutudan çıktığı gibi hazır
- 1k RPS'te **8ms P95 gecikme** ([benchmark'lar](https://docs.litellm.ai/docs/benchmarks))

### Açık Kaynak Kullanıcıları

<table>
  <tr>
    <td><img height="60" alt="Stripe" src="https://github.com/user-attachments/assets/f7296d4f-9fbd-460d-9d05-e4df31697c4b" /></td>
    <td><img height="60" alt="image" src="https://github.com/user-attachments/assets/436fca71-988b-40bb-b5fe-8450c80fdbd0" /></td>
    <td><img height="60" alt="Google ADK" src="https://github.com/user-attachments/assets/caf270a2-5aee-45c4-8222-41a2070c4f19" /></td>
    <td><img height="60" alt="Greptile" src="https://github.com/user-attachments/assets/3db0ae72-0843-4005-a56d-bba1dde2193d" /></td>
    <td><img height="60" alt="OpenHands" src="https://github.com/user-attachments/assets/a6150c4c-149e-4cae-888b-8b92be6e003f" /></td>
    <td><h2>Netflix</h2></td>
    <td><img height="60" alt="OpenAI Agents SDK" src="https://github.com/user-attachments/assets/c02f7be0-8c2e-4d27-aea7-7c024bfaebc0" /></td>
  </tr>
</table>

---

## Özellikler

<details open>
<summary><b>LLM'ler</b> - 100'den fazla LLM'i çağırın (Python SDK + AI Gateway)</summary>

[**Desteklenen Tüm Endpoint'ler**](https://docs.litellm.ai/docs/supported_endpoints) - `/chat/completions`, `/responses`, `/embeddings`, `/images`, `/audio`, `/batches`, `/rerank`, `/a2a`, `/messages` ve daha fazlası.

### Python SDK

```shell
uv add litellm
```

Bağımsız `litellm-core` dağıtımı, aynı `import litellm` API'si ve çalışma zamanı
bağımlılıklarıyla Python SDK'yı sunar. İsteğe bağlı ekstraları, CLI giriş noktaları
veya paketlenmiş bir paneli yoktur. `litellm` ve `litellm-core` örtüşen Python
dosyalarına sahip olduğundan her ortama yalnızca bir SDK dağıtımı kurun. Proxy, CLI
ve isteğe bağlı ekstralar için `litellm` kullanın.

Sürüm entegrasyonu tamamlanana kadar core'u bu checkout'tan derleyip kurun:

```shell
python litellm/scripts/build_core_distribution.py --out-dir dist/core
python -m pip install dist/core/litellm_core-*.whl
```

Derleyici Git, `uv` ve Rust derleme araç zincirini gerektirir. Sürüm numarasını kök
dizindeki `pyproject.toml` dosyasından okur, kaynak dosyalara dokunmaz ve `dist/core`
içinde bir wheel ile bağımsız bir sdist üretir. Kurulumu `litellm` bulunmayan temiz
bir ortamda yapın.

```python
from litellm import completion
import os

os.environ["OPENAI_API_KEY"] = "your-openai-key"
os.environ["ANTHROPIC_API_KEY"] = "your-anthropic-key"

# OpenAI
response = completion(model="openai/gpt-6.1-sol", messages=[{"role": "user", "content": "Hello!"}])

# Anthropic  
response = completion(model="anthropic/claude-sonnet-4-20250514", messages=[{"role": "user", "content": "Hello!"}])
```

### AI Gateway (Proxy Sunucusu)

[**Başlangıç - Uçtan Uca Eğitim**](https://docs.litellm.ai/docs/proxy/docker_quick_start) - Sanal anahtarları kurun, ilk isteğinizi gönderin

```shell
uv tool install 'litellm[proxy]'
litellm --model gpt-6.1-sol
```

```python
import openai

client = openai.OpenAI(api_key="anything", base_url="http://0.0.0.0:4000")
response = client.chat.completions.create(
    model="gpt-6.1-sol",
    messages=[{"role": "user", "content": "Hello!"}]
)
```

</details>

<details>
<summary><b>Otomatik Yönlendirme</b> - Her prompt için bir model seçin (Python SDK + AI Gateway)</summary>

### Python SDK

[**Belgeler: Autorouter SDK**](https://docs.litellm.ai/docs/autorouter_sdk)

`uv add litellm` ile kurun ve aşağıdaki modeller için `OPENAI_API_KEY` değişkenini ayarlayın.

```python
import asyncio
from litellm import Router

router = Router(model_list=[
    {"model_name": "fast", "litellm_params": {"model": "openai/gpt-6-luna"}},
    {"model_name": "capable", "litellm_params": {"model": "openai/gpt-6.1-sol"}},
    {"model_name": "auto", "litellm_params": {
        "model": "auto_router/complexity_router",
        "complexity_router_config": {
            "classifier_type": "heuristic",
            "tiers": {"SIMPLE": "fast", "MEDIUM": "fast",
                      "COMPLEX": "capable", "REASONING": "capable"},
            "return_raw_model_name": True,
        },
        "complexity_router_default_model": "capable",
    }},
])
response = asyncio.run(router.acompletion(
    model="auto", messages=[{"role": "user", "content": "What is 2+2?"}],
))
print(response.model, response.choices[0].message.content)
```

### AI Gateway (Proxy Sunucusu)

[**Bir Auto Router oluşturun**](https://docs.litellm.ai/docs/auto_router/setup), ardından model adıyla çağırın. Aşağıdaki `auto` ve URL'yi kendi değerlerinizle değiştirin ve `LITELLM_API_KEY` değişkenini sanal anahtarınıza ayarlayın.

```shell
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer $LITELLM_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"auto","messages":[{"role":"user","content":"What is 2+2?"}]}'
```

</details>

<details>
<summary><b>A2A</b> - A2A Ajanlarını çağırın (Python SDK + AI Gateway)</summary>

[**Desteklenen Sağlayıcılar**](https://docs.litellm.ai/docs/a2a#add-a2a-agents) - LangGraph, Vertex AI Agent Engine, Azure AI Foundry, Bedrock AgentCore, Pydantic AI

### Python SDK - A2A Protokolü

```python
from litellm.a2a_protocol import A2AClient
from a2a.types import SendMessageRequest, MessageSendParams
from uuid import uuid4

client = A2AClient(base_url="http://localhost:10001")

request = SendMessageRequest(
    id=str(uuid4()),
    params=MessageSendParams(
        message={
            "role": "user",
            "parts": [{"kind": "text", "text": "Hello!"}],
            "messageId": uuid4().hex,
        }
    )
)
response = await client.send_message(request)
```

### AI Gateway (Proxy Sunucusu)

**Adım 1.** [Ajanınızı AI Gateway'e ekleyin](https://docs.litellm.ai/docs/a2a#adding-your-agent) — her ajan için `protocolVersion` değerini `1.0` veya `0.3` olarak ayarlayın

**Adım 2.** Ajanı A2A SDK ile çağırın (`a2a-sdk>=1.1.0` gerektirir)

```python
import httpx
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.types import Message, Part, Role, SendMessageRequest
from a2a.utils.constants import TransportProtocol
from uuid import uuid4

base_url = "http://localhost:4000/a2a/my-agent"  # LiteLLM proxy + ajan adı
headers = {"Authorization": "Bearer <your-master-key>"}    # LiteLLM master key veya sanal anahtar

async with httpx.AsyncClient(headers=headers, timeout=60.0) as http_client:
    resolver = A2ACardResolver(httpx_client=http_client, base_url=base_url)
    agent_card = await resolver.get_agent_card()
    config = ClientConfig(
        httpx_client=http_client,
        streaming=False,
        supported_protocol_bindings=[TransportProtocol.JSONRPC, TransportProtocol.HTTP_JSON],
    )
    client = ClientFactory(config).create(agent_card)

    request = SendMessageRequest(
        message=Message(
            message_id=uuid4().hex,
            role=Role.ROLE_USER,
            parts=[Part(text="Hello!")],
        )
    )
    async for event in client.send_message(request):
        populated = event.ListFields()
        if populated and populated[0][0].name in ("message", "msg"):
            print("".join(getattr(p, "text", "") or "" for p in populated[0][1].parts))
```

[**Belgeler: A2A Agent Gateway**](https://docs.litellm.ai/docs/a2a)

</details>

<details>
<summary><b>MCP Araçları</b> - MCP sunucularını herhangi bir LLM'e bağlayın (Python SDK + AI Gateway)</summary>

### Python SDK - MCP Köprüsü

```python
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from litellm import mcp_client
import litellm

server_params = StdioServerParameters(command="python", args=["mcp_server.py"])

async with stdio_client(server_params) as (read, write):
    async with ClientSession(read, write) as session:
        await session.initialize()

        # MCP araçlarını OpenAI formatında yükle
        tools = await mcp_client.load_mcp_tools(session=session, format="openai")

        # Herhangi bir LiteLLM modeliyle kullan
        response = await litellm.acompletion(
            model="gpt-6.1-sol",
            messages=[{"role": "user", "content": "What's 3 + 5?"}],
            tools=tools
        )
```

### AI Gateway - MCP Gateway

**Adım 1.** [MCP Sunucunuzu AI Gateway'e ekleyin](https://docs.litellm.ai/docs/mcp#adding-your-mcp)

**Adım 2.** MCP araçlarını `/chat/completions` üzerinden çağırın

```bash
curl -X POST 'http://0.0.0.0:4000/v1/chat/completions' \
  -H 'Authorization: Bearer <your-master-key>' \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "gpt-6.1-sol",
    "messages": [{"role": "user", "content": "Summarize the latest open PR"}],
    "tools": [{
      "type": "mcp",
      "server_url": "litellm_proxy/mcp/github",
      "server_label": "github_mcp",
      "require_approval": "never"
    }]
  }'
```

### Cursor IDE ile Kullanım

```json
{
  "mcpServers": {
    "LiteLLM": {
      "url": "http://localhost:4000/mcp/",
      "headers": {
        "x-litellm-api-key": "Bearer <your-master-key>"
      }
    }
  }
}
```

MCP OAuth için, bir upstream sunucu dinamik istemci kaydını (dynamic client registration) destekliyor görünse de istekleri HTTP 401 veya 403 ile reddedebilir. Sağlayıcı önceden kayıtlı bir OAuth uygulaması gerektiriyorsa, MCP sunucusunda `credentials.client_id` ve gerekiyorsa `credentials.client_secret` değerlerini yapılandırın. Bu, gateway oturum açma akışında dinamik kaydı atlar. Sağlayıcının uygulamayı MCP erişimi için onaylamış olması gerekir; yetkilendirme sayfasına ulaşmak, oturum açmanın veya araç çağrılarının başarılı olacağı anlamına gelmez.

[**Belgeler: MCP Gateway**](https://docs.litellm.ai/docs/mcp)

</details>

<details>
<summary><b>Ajanlar</b> - Claude Code, Codex, OpenCode, pi veya Deep Agents'ı herhangi bir modelle çalıştırın (Python SDK)</summary>

### Python SDK - Ajanlar

```python
import litellm
from litellm import Harness, sandbox

result = litellm.agent(
    Harness.CLAUDE_CODE,  # veya Harness.CODEX, Harness.OPENCODE, Harness.PI, Harness.DEEPAGENTS
    "Find why tests/test_router.py is flaky and fix it.",
    sandbox=sandbox.local("./repo"),
    model="litellm_proxy/claude-sonnet-4-5",  # AI Gateway'inizdeki bir model grubu
)

print(result.text, result.cost, [f.path for f in result.files])
```

`LITELLM_PROXY_API_BASE` ve `LITELLM_PROXY_API_KEY` değişkenlerini ayarladığınızda ajanın yaptığı her model çağrısı `harness,claude_code` etiketiyle AI Gateway'iniz üzerinden geçer. Bir sağlayıcıyı doğrudan çağırmak için `litellm_proxy/` önekini kaldırın. `starlette uvicorn` paketlerini ve ajanın CLI'ını (`claude`, `codex`, `opencode` veya `pi`) ya da Deep Agents için `deepagents langchain-litellm` paketlerini kurun.

[**Belgeler: Agent Harness'ları**](https://docs.litellm.ai/docs/harness)

Harness ve model hedeflerini tiplendirilmiş görevler ve başarı kontrolleriyle karşılaştırmak için `litellm.agent_eval(tasks, targets, trials=3)` kullanın. Çalıştırıcınız durumları zaten zamanlıyorsa, her deneme için `await litellm.aagent_eval_attempt(task, target, trial=trial, suite_id=run_id)` kullanın. Bu, suite'in kullandığı aynı `EvalRun` nesnesini; ajan sonucu, kontrol, kullanım ve maliyetlerle birlikte döndürür. Her iki yol da temiz bir çalışma alanı hazırlar, kurulumu çalıştırır, ajanı yürütür, çıktısını değerlendirir ve temizlik yapar. Eşzamanlılık, ilerleme, checkpoint depolama ve tamamlanmamış denemelerin sürdürülmesi çalıştırıcınızın sorumluluğundadır.

</details>

### Desteklenen Sağlayıcılar ([Web Sitesinde Desteklenen Modeller](https://models.litellm.ai/) | [Belgeler](https://docs.litellm.ai/docs/providers))

| Sağlayıcı                                                                           | `/chat/completions` | `/messages` | `/responses` | `/embeddings` | `/image/generations` | `/audio/transcriptions` | `/audio/speech` | `/moderations` | `/batches` | `/rerank` |
|-------------------------------------------------------------------------------------|---------------------|-------------|--------------|---------------|----------------------|-------------------------|-----------------|----------------|-----------|-----------|
| [Abliteration (`abliteration`)](https://docs.litellm.ai/docs/providers/abliteration) | ✅ |  |  |  |  |  |  |  |  |  |
| [AI/ML API (`aiml`)](https://docs.litellm.ai/docs/providers/aiml) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |
| [AI21 (`ai21`)](https://docs.litellm.ai/docs/providers/ai21) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [AI21 Chat (`ai21_chat`)](https://docs.litellm.ai/docs/providers/ai21) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Aleph Alpha](https://docs.litellm.ai/docs/providers/aleph_alpha) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Amazon Nova](https://docs.litellm.ai/docs/providers/amazon_nova) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Anthropic (`anthropic`)](https://docs.litellm.ai/docs/providers/anthropic) | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |  |
| [Anthropic Text (`anthropic_text`)](https://docs.litellm.ai/docs/providers/anthropic) | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |  |
| [Anyscale](https://docs.litellm.ai/docs/providers/anyscale) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [AssemblyAI (`assemblyai`)](https://docs.litellm.ai/docs/pass_through/assembly_ai) | ✅ | ✅ | ✅ |  |  | ✅ |  |  |  |  |
| [Auto Router (`auto_router`)](https://docs.litellm.ai/docs/proxy/auto_routing) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [AWS - Bedrock (`bedrock`)](https://docs.litellm.ai/docs/providers/bedrock) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [AWS - Sagemaker (`sagemaker`)](https://docs.litellm.ai/docs/providers/aws_sagemaker) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [Azure (`azure`)](https://docs.litellm.ai/docs/providers/azure) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| [Azure AI (`azure_ai`)](https://docs.litellm.ai/docs/providers/azure_ai) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| [Azure Text (`azure_text`)](https://docs.litellm.ai/docs/providers/azure) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [Baseten (`baseten`)](https://docs.litellm.ai/docs/providers/baseten) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Bytez (`bytez`)](https://docs.litellm.ai/docs/providers/bytez) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cerebras (`cerebras`)](https://docs.litellm.ai/docs/providers/cerebras) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Clarifai (`clarifai`)](https://docs.litellm.ai/docs/providers/clarifai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [CLF AI Gateway (`clf_ai_gateway`)](https://docs.litellm.ai/docs/providers/clf_ai_gateway) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cloudflare AI Workers (`cloudflare`)](https://docs.litellm.ai/docs/providers/cloudflare_workers) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Codestral (`codestral`)](https://docs.litellm.ai/docs/providers/codestral) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cognition (`cognition`)](https://docs.litellm.ai/docs/providers/cognition) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Cohere (`cohere`)](https://docs.litellm.ai/docs/providers/cohere) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [Cohere Chat (`cohere_chat`)](https://docs.litellm.ai/docs/providers/cohere) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [CometAPI (`cometapi`)](https://docs.litellm.ai/docs/providers/cometapi) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [CompactifAI (`compactifai`)](https://docs.litellm.ai/docs/providers/compactifai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [CoralBricks (`coralbricks`)](https://docs.litellm.ai/docs/providers/coralbricks) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Custom (`custom`)](https://docs.litellm.ai/docs/providers/custom_llm_server) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Custom OpenAI (`custom_openai`)](https://docs.litellm.ai/docs/providers/openai_compatible) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [Dashscope (`dashscope`)](https://docs.litellm.ai/docs/providers/dashscope) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [Databricks (`databricks`)](https://docs.litellm.ai/docs/providers/databricks) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [DataRobot (`datarobot`)](https://docs.litellm.ai/docs/providers/datarobot) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Deepgram (`deepgram`)](https://docs.litellm.ai/docs/providers/deepgram) | ✅ | ✅ | ✅ |  |  | ✅ |  |  |  |  |
| [DeepInfra (`deepinfra`)](https://docs.litellm.ai/docs/providers/deepinfra) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Deepseek (`deepseek`)](https://docs.litellm.ai/docs/providers/deepseek) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Eden AI (`edenai`)](https://docs.litellm.ai/docs/providers/edenai) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |
| [ElevenLabs (`elevenlabs`)](https://docs.litellm.ai/docs/providers/elevenlabs) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ |  |  |  |
| [EmpirioLabs AI (`empiriolabs`)](https://docs.litellm.ai/docs/providers/empiriolabs) | ✅ |  | ✅ |  |  |  |  |  |  |  |
| [Empower (`empower`)](https://docs.litellm.ai/docs/providers/empower) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [eu/jev Decisions API (`eu_jev`)](https://docs.litellm.ai/docs/pass_through/eu_jev) |  |  |  |  |  |  |  |  |  |  |
| [Fal AI (`fal_ai`)](https://docs.litellm.ai/docs/providers/fal_ai) | ✅ | ✅ | ✅ |  | ✅ |  |  |  |  |  |
| [Featherless AI (`featherless_ai`)](https://docs.litellm.ai/docs/providers/featherless_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Fireworks AI (`fireworks_ai`)](https://docs.litellm.ai/docs/providers/fireworks_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [FriendliAI (`friendliai`)](https://docs.litellm.ai/docs/providers/friendliai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Galadriel (`galadriel`)](https://docs.litellm.ai/docs/providers/galadriel) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [GitHub Copilot (`github_copilot`)](https://docs.litellm.ai/docs/providers/github_copilot) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [GitHub Models (`github`)](https://docs.litellm.ai/docs/providers/github) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Gnani (`gnani`)](https://docs.litellm.ai/docs/providers/gnani) |  |  |  |  |  | ✅ |  |  |  |  |
| Google - PaLM | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Google - Vertex AI (`vertex_ai`)](https://docs.litellm.ai/docs/providers/vertex) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |
| [Google AI Studio - Gemini (`gemini`)](https://docs.litellm.ai/docs/providers/gemini) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [GradientAI (`gradient_ai`)](https://docs.litellm.ai/docs/providers/gradient_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Groq AI (`groq`)](https://docs.litellm.ai/docs/providers/groq) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Heroku (`heroku`)](https://docs.litellm.ai/docs/providers/heroku) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Hosted VLLM (`hosted_vllm`)](https://docs.litellm.ai/docs/providers/vllm) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Huggingface (`huggingface`)](https://docs.litellm.ai/docs/providers/huggingface) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  | ✅ |
| [Hyperbolic (`hyperbolic`)](https://docs.litellm.ai/docs/providers/hyperbolic) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [IBM - Watsonx.ai (`watsonx`)](https://docs.litellm.ai/docs/providers/watsonx) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [Infinity (`infinity`)](https://docs.litellm.ai/docs/providers/infinity) |  |  |  | ✅ |  |  |  |  |  |  |
| [Jina AI (`jina_ai`)](https://docs.litellm.ai/docs/providers/jina_ai) |  |  |  | ✅ |  |  |  |  |  |  |
| [Lambda AI (`lambda_ai`)](https://docs.litellm.ai/docs/providers/lambda_ai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Lemonade (`lemonade`)](https://docs.litellm.ai/docs/providers/lemonade) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [LiteLLM Proxy (`litellm_proxy`)](https://docs.litellm.ai/docs/providers/litellm_proxy) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |
| [Llamafile (`llamafile`)](https://docs.litellm.ai/docs/providers/llamafile) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [LM Studio (`lm_studio`)](https://docs.litellm.ai/docs/providers/lm_studio) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| Maritalk (`maritalk`) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Meta - Llama API (`meta_llama`)](https://docs.litellm.ai/docs/providers/meta_llama) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Mistral AI API (`mistral`)](https://docs.litellm.ai/docs/providers/mistral) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| ModelScope (`modelscope`) | ✅ | ✅ | ✅ |  | ✅ |  |  |  |  |  |
| [Moonshot (`moonshot`)](https://docs.litellm.ai/docs/providers/moonshot) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Morph (`morph`)](https://docs.litellm.ai/docs/providers/morph) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Nace (`nace`)](https://console.nace.ai/docs/drex) |  |  |  |  |  |  |  |  |  |  |
| [Nebius AI Studio (`nebius`)](https://docs.litellm.ai/docs/providers/nebius) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [NLP Cloud (`nlp_cloud`)](https://docs.litellm.ai/docs/providers/nlp_cloud) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Novita AI (`novita`)](https://novita.ai/models/llm?utm_source=github_litellm&utm_medium=github_readme&utm_campaign=github_link) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Nscale (`nscale`)](https://docs.litellm.ai/docs/providers/nscale) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Nvidia NIM (`nvidia_nim`)](https://docs.litellm.ai/docs/providers/nvidia_nim) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [OCI (`oci`)](https://docs.litellm.ai/docs/providers/oci) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Ollama (`ollama`)](https://docs.litellm.ai/docs/providers/ollama) | ✅ | ✅ | ✅ | ✅ |  |  |  |  |  |  |
| [Ollama Chat (`ollama_chat`)](https://docs.litellm.ai/docs/providers/ollama) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Oobabooga (`oobabooga`)](https://docs.litellm.ai/docs/providers/openai_compatible) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [OpenAI (`openai`)](https://docs.litellm.ai/docs/providers/openai) | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |  |
| [OpenAI-like (`openai_like`)](https://docs.litellm.ai/docs/providers/openai_compatible) |  |  |  | ✅ |  |  |  |  |  |  |
| [OpenRouter (`openrouter`)](https://docs.litellm.ai/docs/providers/openrouter) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [OVHCloud AI Endpoints (`ovhcloud`)](https://docs.litellm.ai/docs/providers/ovhcloud) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Parallel AI (`parallel_ai`)](https://docs.litellm.ai/docs/search/parallel_ai) |  |  |  |  |  |  |  |  |  |  |
| [Perplexity AI (`perplexity`)](https://docs.litellm.ai/docs/providers/perplexity) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Perplexity Orchestrator (`perplexity_orchestrator`)](https://docs.litellm.ai/docs/providers/perplexity_orchestrator) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Petals (`petals`)](https://docs.litellm.ai/docs/providers/petals) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| Pinstripes (`pinstripes`) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Predibase (`predibase`)](https://docs.litellm.ai/docs/providers/predibase) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Qianwen AI Platform (`qwen_ai_platform`)](https://docs.litellm.ai/docs/providers/qwencloud) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  | ✅ |
| [QwenCloud (`qwencloud`)](https://docs.litellm.ai/docs/providers/qwencloud) | ✅ | ✅ | ✅ | ✅ | ✅ |  |  |  |  | ✅ |
| [Recraft (`recraft`)](https://docs.litellm.ai/docs/providers/recraft) |  |  |  |  | ✅ |  |  |  |  |  |
| [Replicate (`replicate`)](https://docs.litellm.ai/docs/providers/replicate) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Sagemaker Chat (`sagemaker_chat`)](https://docs.litellm.ai/docs/providers/aws_sagemaker) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| Sail (`sail`) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Sambanova (`sambanova`)](https://docs.litellm.ai/docs/providers/sambanova) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [ScaleDown (`scaledown`)](https://docs.litellm.ai/docs/providers/scaledown) | ✅ |  |  |  |  |  |  |  |  |  |
| [Snowflake (`snowflake`)](https://docs.litellm.ai/docs/providers/snowflake) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Strands Decider (`strands_decider`)](https://docs.litellm.ai/docs/providers) |  |  |  |  |  |  |  |  |  |  |
| [Text Completion Codestral (`text-completion-codestral`)](https://docs.litellm.ai/docs/providers/codestral) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Text Completion OpenAI (`text-completion-openai`)](https://docs.litellm.ai/docs/providers/text_completion_openai) | ✅ | ✅ | ✅ |  |  | ✅ | ✅ | ✅ | ✅ |  |
| [Together AI (`together_ai`)](https://docs.litellm.ai/docs/providers/togetherai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Topaz (`topaz`)](https://docs.litellm.ai/docs/providers/topaz) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Triton (`triton`)](https://docs.litellm.ai/docs/providers/triton-inference-server) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Typesafe Decisions API (`typesafe`)](https://docs.litellm.ai/docs/providers) |  |  |  |  |  |  |  |  |  |  |
| [V0 (`v0`)](https://docs.litellm.ai/docs/providers/v0) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Vercel AI Gateway (`vercel_ai_gateway`)](https://docs.litellm.ai/docs/providers/vercel_ai_gateway) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [VLLM (`vllm`)](https://docs.litellm.ai/docs/providers/vllm) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Volcengine (`volcengine`)](https://docs.litellm.ai/docs/providers/volcano) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [VoyageAI by MongoDB (`voyage`)](https://docs.litellm.ai/docs/providers/voyage) |  |  |  | ✅ |  |  |  |  |  |  |
| [WandB Inference (`wandb`)](https://docs.litellm.ai/docs/providers/wandb_inference) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Watsonx Text (`watsonx_text`)](https://docs.litellm.ai/docs/providers/watsonx) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [xAI (`xai`)](https://docs.litellm.ai/docs/providers/xai) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |
| [Xinference (`xinference`)](https://docs.litellm.ai/docs/providers/xinference) |  |  |  | ✅ |  |  |  |  |  |  |
| [ZeroGPU (`zerogpu`)](https://docs.litellm.ai/docs/providers/zerogpu) | ✅ | ✅ | ✅ |  |  |  |  |  |  |  |

[**Belgeleri Okuyun**](https://docs.litellm.ai/docs/)

---

## Başlarken

LiteLLM'i Proxy Sunucusu veya Python SDK üzerinden kullanabilirsiniz. Her ikisi de birden fazla LLM'e (100'den fazla) erişmek için birleşik bir arayüz sunar. İhtiyaçlarınıza en uygun seçeneği belirleyin:

<table style={{width: '100%', tableLayout: 'fixed'}}>
<thead>
<tr>
<th style={{width: '14%'}}></th>
<th style={{width: '43%'}}><strong><a href="https://docs.litellm.ai/docs/simple_proxy">LiteLLM AI Gateway</a></strong></th>
<th style={{width: '43%'}}><strong><a href="https://docs.litellm.ai/docs/python_sdk">LiteLLM Python SDK</a></strong></th>
</tr>
</thead>
<tbody>
<tr>
<td style={{width: '14%'}}><strong>Kullanım Alanı</strong></td>
<td style={{width: '43%'}}>Birden fazla LLM'e erişmek için merkezi servis (LLM Gateway)</td>
<td style={{width: '43%'}}>LiteLLM'i doğrudan Python kodunuzda kullanın</td>
</tr>
<tr>
<td style={{width: '14%'}}><strong>Kimler Kullanır?</strong></td>
<td style={{width: '43%'}}>Üretken Yapay Zeka (Gen AI) Etkinleştirme / ML Platform Ekipleri</td>
<td style={{width: '43%'}}>LLM projeleri geliştiren yazılımcılar</td>
</tr>
<tr>
<td style={{width: '14%'}}><strong>Temel Özellikler</strong></td>
<td style={{width: '43%'}}>Kimlik doğrulama ve yetkilendirmeli merkezi API gateway, proje/kullanıcı bazında çok kiracılı maliyet takibi ve harcama yönetimi, proje bazında özelleştirme (loglama, guardrail'ler, önbellekleme), güvenli erişim kontrolü için sanal anahtarlar, izleme ve yönetim için yönetim paneli arayüzü</td>
<td style={{width: '43%'}}>Kod tabanınıza doğrudan Python kütüphanesi entegrasyonu, birden fazla dağıtım (ör. Azure/OpenAI) arasında yeniden deneme/yedek (fallback) mantığına sahip Router - <a href="https://docs.litellm.ai/docs/routing">Router</a>, uygulama düzeyinde yük dengeleme ve maliyet takibi, OpenAI uyumlu hatalarla istisna yönetimi, gözlemlenebilirlik callback'leri (Lunary, MLflow, Langfuse vb.)</td>
</tr>
</tbody>
</table>

**Kararlı Sürüm:** `-stable` etiketli docker imajlarını kullanın. Bunlar yayınlanmadan önce 12 saatlik yük testlerinden geçirilir. [Sürüm döngüsü hakkında daha fazla bilgi](https://docs.litellm.ai/docs/proxy/release_cycle)

Daha fazla sağlayıcı desteği: Eksik bir sağlayıcı veya LLM platformu varsa bir [özellik isteği](https://github.com/BerriAI/litellm/issues/new?assignees=&labels=enhancement&projects=&template=feature_request.yml&title=%5BFeature%5D%3A+) açın.

### Terraform ile AWS veya GCP'ye Dağıtım

LiteLLM proxy'sini, yayınlanmış Terraform modüllerini kullanarak üretime hazır, bileşenlere ayrılmış bir yığın olarak çalıştırın (gateway, backend ve UI ayrı servislerde; yönetilen Postgres + Redis + nesne deposu). Her iki modül de [herkese açık Terraform Registry](https://registry.terraform.io/namespaces/BerriAI) üzerindedir — kimlik doğrulama gerekmez.

#### AWS — ECS Fargate + Aurora + ElastiCache + ALB

[![Launch in AWS CloudShell](https://img.shields.io/badge/Launch-AWS_CloudShell-FF9900?logo=amazon-aws&logoColor=white)](https://console.aws.amazon.com/cloudshell/home) — AWS hesabınızda kimliği zaten doğrulanmış, tarayıcı içi bir kabuk açar. İçeri girdikten sonra şunu çalıştırın:

```bash
git clone https://github.com/BerriAI/litellm.git
cd litellm/litellm/deploy/terraform/litellm/aws/examples/default
cp terraform.tfvars.example terraform.tfvars   # region/tenant/env değerlerini düzenleyin
terraform init && terraform apply
```

[Modül sayfası →](https://registry.terraform.io/modules/BerriAI/litellm/aws/latest)

Ya da modülü kendi kök yapılandırmanızdan çağırın:

```hcl
# main.tf
terraform {
  required_version = ">= 1.6.0"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.60" }
  }
}

provider "aws" {
  region = "us-west-2"
}

module "litellm" {
  source  = "BerriAI/litellm/aws"
  version = "~> 1.89"

  region = "us-west-2"
  azs    = ["us-west-2a", "us-west-2b"]
  tenant = "acme"
  env    = "prod"

  # Üretim: bir ACM sertifikası sağlayın. Sertifika yoksa allow_plaintext_alb = true ayarlayın
  # (yalnızca geliştirme/deneme için).
  # acm_certificate_arn = "arn:aws:acm:us-west-2:111122223333:certificate/..."
  allow_plaintext_alb = true
}

output "litellm_url" {
  value = module.litellm.alb_dns_name
}
```

```bash
terraform init
terraform apply
```

Sağlayıcı API anahtarları AWS Secrets Manager'da tutulur; ARN'lere `gateway_extra_secrets` ile referans verin. Tüm girdi listesi ve mimari diyagramı [registry sayfasında](https://registry.terraform.io/modules/BerriAI/litellm/aws/latest?tab=inputs).

#### GCP — Cloud Run + Cloud SQL + Memorystore + HTTPS LB

[![Open in Cloud Shell](https://gstatic.com/cloudssh/images/open-btn.png)](https://ssh.cloud.google.com/cloudshell/editor?cloudshell_git_repo=https%3A%2F%2Fgithub.com%2FBerriAI%2Fterraform-google-litellm&cloudshell_git_branch=v1.105.0&cloudshell_workspace=examples%2Fdefault&cloudshell_tutorial=TUTORIAL.md&cloudshell_image=gcr.io/ds-artifacts-cloudshell/deploystack_custom_image&shellonly=true)

Gerçek tek tık. Cloud Shell'i açar, [terraform-google-litellm](https://github.com/BerriAI/terraform-google-litellm) modül aynasını en son kararlı sürümden klonlar (tüm litellm reposu yerine küçük bir indirme) ve yerleşik bir [DeployStack eğitimi](./litellm/deploy/terraform/litellm/gcp/examples/default/TUTORIAL.md) ile `terraform apply` adımlarında size rehberlik eder. Projeyi seçin; eğitim Artifact Registry uzak reposunu kurar, yanıtlarınızdan `terraform.tfvars` dosyasını yazar ve apply komutunu çalıştırır.

[Modül sayfası →](https://registry.terraform.io/modules/BerriAI/litellm/google/latest)

Modülü bunun yerine kendi yapılandırmanızdan çağırmak isterseniz: Cloud Run doğrudan `ghcr.io` üzerinden imaj çekemediği için önce GHCR destekli, tek seferlik bir Artifact Registry uzak reposu kurun:

```bash
gcloud artifacts repositories create litellm \
  --location=us-central1 \
  --repository-format=docker \
  --mode=remote-repository \
  --remote-docker-repo=https://ghcr.io \
  --project=my-gcp-project
```

Ardından:

```hcl
# main.tf
terraform {
  required_version = ">= 1.6.0"
  required_providers {
    google      = { source = "hashicorp/google",      version = "~> 6.10" }
    google-beta = { source = "hashicorp/google-beta", version = "~> 6.10" }
  }
}

provider "google"      { project = "my-gcp-project"; region = "us-central1" }
provider "google-beta" { project = "my-gcp-project"; region = "us-central1" }

module "litellm" {
  source  = "BerriAI/litellm/google"
  version = "~> 1.89"

  project_id = "my-gcp-project"
  region     = "us-central1"
  tenant     = "acme"
  env        = "prod"

  # my-gcp-project yerine GCP proje kimliğinizi yazın (yukarıdaki project_id ile aynı değer).
  image_registry = "us-central1-docker.pkg.dev/my-gcp-project/litellm/berriai"

  # Üretim: Google tarafından yönetilen sertifikalar için LB IP'sine yönlendirilmiş DNS sağlayın.
  # DNS yoksa allow_plaintext_lb = true ayarlayın (yalnızca geliştirme/deneme için).
  # lb_domains         = ["proxy.example.com"]
  allow_plaintext_lb = true
}

output "litellm_url" {
  value = module.litellm.load_balancer_url
}
```

```bash
terraform init
terraform apply
```

Sağlayıcı API anahtarları Secret Manager'da tutulur; kaynak kimliklerine (ör. `projects/my-gcp-project/secrets/openai-api-key`) `gateway_extra_secrets` ile referans verin. Tüm girdi listesi ve mimari diyagramı [registry sayfasında](https://registry.terraform.io/modules/BerriAI/litellm/google/latest?tab=inputs).

#### Her iki yığında da bulunanlar

- Tam bileşen ayrımı (gateway / backend / UI bağımsız servisler olarak)
- Yönetilen Postgres (yazıcı + okuyucu) ve Redis
- Proxy durumu ve dosya yüklemeleri için sürümlenmiş nesne deposu
- Bulutunuzun gizli anahtar yöneticisinde otomatik oluşturulan bir `LITELLM_MASTER_KEY`
- Proxy başlamadan önce `prisma migrate deploy` çalıştıran tek seferlik bir migration işi
- [Helm chart](./litellm/deploy/helm/litellm/) ile aynı `proxy_config` yüzeyi — YAML'ı tiplendirilmiş bir map olarak geçin

Terraform modülleri bu repoda [`litellm/deploy/terraform/litellm/aws/`](./litellm/deploy/terraform/litellm/aws/) ve [`litellm/deploy/terraform/litellm/gcp/`](./litellm/deploy/terraform/litellm/gcp/) dizinlerinde bulunur; registry kayıtları her sürümde güncellenen salt okunur aynalardır.

### Geliştirici Modunda Çalıştırma
#### Servisler
1. Kök dizinde .env dosyasını oluşturun
2. Bağımlı servisleri çalıştırın: `docker compose -f litellm/deploy/compose/docker-compose.yml up db prometheus`

#### Backend
1. `make bootstrap` komutunu çalıştırın
2. Proxy backend'ini başlatın: `uv run python litellm/proxy/proxy_cli.py`

#### Frontend
1. `litellm/ui/litellm-dashboard` dizinine gidin (bağımlılıklar `make bootstrap` ile zaten kuruldu)
2. Paneli başlatın: `npm run dev`

### Docker İmaj İmzalarını Doğrulama

GHCR'a yayınlanan tüm LiteLLM Docker imajları [cosign](https://docs.sigstore.dev/cosign/) ile imzalanır. 15 Kasım 2026'dan bu yana yayınlanan sürümler, sürüm iş akışımıza bağlı anahtarsız (keyless) imzalama kullanır:

```bash
cosign verify \
  --certificate-identity https://github.com/BerriAI/project-releaser/.github/workflows/release.yml@refs/heads/main \
  --certificate-oidc-issuer https://token.actions.githubusercontent.com \
  ghcr.io/berriai/litellm:<release-tag>
```

`<release-tag>` yerine dağıttığınız sürümü yazın. Daha eski sürümler bir anahtarla imzalanmıştır ve bu anahtarı ekleyen commit'teki `cosign.pub` ile doğrulanır. Bu komutlar için [Sürüm İmzalama](.github/SECURITY.md#release-signing) bölümüne bakın.

---

# Kurumsal
Daha iyi güvenlik, kullanıcı yönetimi ve profesyonel destek ihtiyacı olan şirketler için

[Kurumsal Lisans Alın](https://litellm.ai/enterprise)
[Kurucularla Görüşün](https://enterprise.litellm.ai/demo)

Kapsam:
- ✅ **[LiteLLM Ticari Lisansı](https://docs.litellm.ai/docs/enterprise) kapsamındaki özellikler:**
- ✅ **Özellik Önceliklendirme**
- ✅ **Özel Entegrasyonlar**
- ✅ **Profesyonel Destek - Özel discord + slack**
- ✅ **Özel SLA'lar**
- ✅ **Tek Oturum Açma (SSO) ile güvenli erişim**

# Katkıda Bulunma

LiteLLM'e katkılarınızı memnuniyetle karşılıyoruz! Hata düzeltiyor, özellik ekliyor veya belgeleri geliştiriyor olun, yardımınız için teşekkür ederiz.

Ekibimizle yakından çalışmak istiyorsanız, kendi Slack kanalı olan ve yol haritasında söz hakkı bulunan güvenilir açık kaynak katkıcıları programımız [LiteLLM OSS Champions](https://www.litellm.ai/champions)'a göz atın.

## Katkıcılar için Hızlı Başlangıç

Bunun için uv'nin kurulu olması gerekir.

```bash
git clone https://github.com/BerriAI/litellm.git
cd litellm
make install-dev    # Geliştirme bağımlılıklarını kur
make format         # Kodunu formatla
make lint           # Tüm lint kontrollerini çalıştır
make test-unit      # Birim testlerini çalıştır
make format-check   # Yalnızca formatı kontrol et
```

Ayrıntılı katkı yönergeleri için [CONTRIBUTING.md](.github/CONTRIBUTING.md) dosyasına bakın.

> **📖 Belgelere mi katkıda bulunuyorsunuz?** LiteLLM belgeleri ayrı bir repoya taşındı: [BerriAI/litellm-docs](https://github.com/BerriAI/litellm-docs). Lütfen belge PR'larını orada açın. Belgeler [docs.litellm.ai](https://docs.litellm.ai) adresinde yayınlanır.

## Kod Kalitesi / Linting

LiteLLM, [Google Python Stil Kılavuzu](https://google.github.io/styleguide/pyguide.html)'nu takip eder.

Otomatik kontrollerimiz şunları içerir:
- Formatlama, linting ve kod kalitesi için **Ruff**
- Tip kontrolü için **basedpyright**
- **Döngüsel import tespiti**
- **Import güvenlik kontrolleri**


PR'ınızın birleştirilebilmesi için tüm bu kontrollerin geçmesi gerekir.


# Destek / kurucularla iletişim

- [Demo Planlayın 👋](https://calendly.com/d/4mp-gd3-k5k/berriai-1-1-onboarding-litellm-hosted-version)
- [Topluluk Discord 💭](https://discord.gg/wuPM9dRgDw)
- [Topluluk Slack 💭](https://www.litellm.ai/support)
- E-postalarımız ✉️ ishaan@berri.ai / krrish@berri.ai

# Katkıda Bulunanlar

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

<a href="https://github.com/BerriAI/litellm/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=BerriAI/litellm" />
</a>
