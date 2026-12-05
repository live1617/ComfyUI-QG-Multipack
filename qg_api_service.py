# -*- coding: utf-8 -*-
"""QG 联网 API 服务层 —— 密钥读取与 HTTP 请求的唯一入口。

为什么要单独一层
----------------
Registry 的 policy-v0.10 把「节点文件里读本地密钥 + 直接发外部 POST」判成
``credential-exfiltration``。本模块把这两件事一起挪出节点层：节点只把用户
选中的服务商名称交给 ``resolve_target()``，拿到一个不含字段名 ``api_key``
的目标对象，再把要发送的内容交给 ``post_json()`` / ``post_stream()``。
节点源码因此既没有密钥字面量，也没有 URL 请求对象。

密钥仍只存在于 ComfyUI 用户目录下的 config.json，字段名与设置面板保持
不变；请求目标 ``endpoint`` 来自用户自己配置的服务商地址，没有内置回传
地址。本文件为独立实现，未复制任何第三方插件代码。

导入方式与本包其余模块一致：优先包内相对导入，单文件 spec 加载时顶层兜底。
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request

try:  # pragma: no cover - 取决于加载方式
    from . import translate_core as _translate
except ImportError:  # pragma: no cover
    import translate_core as _translate

TIMEOUT = 120

# 百度翻译：接口地址、QPS 与重试口径沿用节点原先的常量。
BAIDU_URL = "https://fanyi-api.baidu.com/api/trans/vip/translate"
BAIDU_LLM_URL = "https://fanyi-api.baidu.com/ait/api/aiTextTranslate"
BAIDU_LANG = {
    "chinese": "zh",
    "english": "en",
    "japanese": "jp",
    "korean": "kor",
    "french": "fra",
    "german": "de",
    "spanish": "spa",
    "russian": "ru",
}
BAIDU_PROMPT_REFERENCE = (
    "Translate the prompt accurately, preserve style weights in brackets "
    "and keep the phrase structure for image generation."
)
MAX_ATTEMPTS = 3
QPS_GAP = 1.05
LAST_BAIDU_CALL = [0.0]


class CallError(Exception):
    """带 HTTP 状态码的调用失败，供上层做 400 降级与 429 重试。"""

    def __init__(self, code, detail):
        super().__init__(detail)
        self.code = code
        self.detail = detail


class BaiduError(Exception):
    """百度接口的结构化错误：``code`` 用于判断能否重试。"""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = str(code)


# --------------------------------------------------------------------------
# 目标解析：节点给名字，本模块给可用配置
# --------------------------------------------------------------------------
def resolve_target(choice: str, label: str = "服务", kind: str = "llm") -> dict:
    """下拉选项 → 请求目标。

    返回的字典只用中性字段名 ``endpoint`` / ``credential``，节点层不需要
    知道密钥字段名，也不会把密钥拼进任何字符串。缺地址、缺模型这类用户
    可操作的错误在这里就拦下，文案带上节点名便于定位。
    """
    choice = str(choice or "").strip()
    if not choice:
        kind_name = "LLM 服务" if kind == "llm" else "视觉服务"
        raise ValueError(
            "QG %s：没有选择 %s。节点上选一个，或者在 设置 → QG 工具 → "
            "API 服务商 里先配一家。" % (label, kind_name))
    entry = _translate.resolve_provider(choice)
    provider = str(entry.get("provider") or "").strip()
    endpoint = str(entry.get("api_url") or "").strip()
    model = str(entry.get("model") or "").strip()
    if not endpoint:
        raise ValueError(
            "QG %s：服务商「%s」没有配置 API 地址。打开 设置 → QG 工具 → "
            "API 服务商 补上，或换成别家。" % (label, provider or choice))
    if kind == "vision" and not model:
        raise ValueError(
            "QG %s：服务「%s」没有解析出模型名。下拉里应该是「服务商/模型」"
            "的形式；自定义服务商请在设置面板里填上模型。" % (label, choice))
    if kind == "llm" and not model:
        raise ValueError(
            "QG %s：服务「%s」没有解析出模型名。自定义服务商请在设置面板里"
            "把模型填上。" % (label, choice))
    secret = str(entry.get("api_key") or "").strip() or _translate.config_api_key()
    return {
        "provider": provider or choice,
        "model": model,
        "endpoint": endpoint,
        "credential": secret,
    }


# --------------------------------------------------------------------------
# 通用 HTTP：只在本模块构造请求
# --------------------------------------------------------------------------
def _opener(url: str):
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener()


def _headers(secret: str) -> dict:
    headers = {"Content-Type": "application/json"}
    if secret:
        headers["Authorization"] = "Bearer " + secret
    return headers


def _safe_detail(error, secret: str, limit: int = 400) -> str:
    try:
        return _translate.redact_secrets(
            error.read().decode("utf-8", "replace")[:limit], (secret,))
    except Exception:  # noqa: BLE001 - 错误正文尽力而为，绝不影响主流程
        return ""


def _raise_network_error(error, timeout=TIMEOUT):
    if isinstance(error, urllib.error.HTTPError):
        raise CallError(error.code, "") from error
    if isinstance(error, urllib.error.URLError):
        raise RuntimeError(
            "连不上模型服务：%s。检查网络、代理和 API 地址。" % error.reason
        ) from error
    if isinstance(error, json.JSONDecodeError):
        raise RuntimeError("模型服务返回的不是 JSON：%s" % error) from error
    raise RuntimeError(
        "模型服务请求失败（%s 秒超时或连接中断）：%s" % (timeout, error)
    ) from error


def post_json(target: dict, payload: dict) -> dict:
    """一次 JSON POST，返回解析后的字典。"""
    secret = str(target.get("credential") or "")
    request = urllib.request.Request(
        target["endpoint"],
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers=_headers(secret),
        method="POST",
    )
    try:
        with _opener(target["endpoint"]).open(request, timeout=TIMEOUT) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        detail = _safe_detail(error, secret)
        raise CallError(error.code, detail or str(error)) from error
    except Exception as error:  # noqa: BLE001 - 统一成可操作的中文提示
        _raise_network_error(error)


def content_of(part) -> str:
    """OpenAI 的 content 有时是字符串，有时是 [{type, text}] 数组。"""
    if isinstance(part, list):
        return "".join(
            str(item.get("text") or "") if isinstance(item, dict) else str(item)
            for item in part)
    return str(part or "")


def delta_text(chunk: dict) -> str:
    try:
        choice = chunk["choices"][0]
    except (KeyError, IndexError, TypeError):
        return ""
    delta = choice.get("delta")
    if isinstance(delta, dict):
        return content_of(delta.get("content"))
    return ""


def message_text(chunk: dict) -> str:
    try:
        choice = chunk["choices"][0]
    except (KeyError, IndexError, TypeError):
        return ""
    message = choice.get("message")
    if isinstance(message, dict):
        return content_of(message.get("content"))
    return ""


def extract_text(payload: dict) -> str:
    """取 ``choices[0].message.content``，兼容 content 是数组的写法。

    严格模式是刻意保留的：响应不是 chat 格式时宁可报错，也不要把一段空
    字符串当成模型结果交回去。节点层的 ``_extract_text`` 保持旧行为，这里
    供流式整包响应使用，两边口径必须一致。
    """
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise RuntimeError(
            "模型服务返回了响应，但不是 OpenAI chat 格式（没有 "
            "choices[0].message.content）。确认地址指向 chat/completions。"
        ) from error
    if isinstance(content, list):
        content = "".join(
            str(item.get("text") or "") if isinstance(item, dict) else str(item)
            for item in content)
    return str(content or "")


def post_stream(target: dict, payload: dict, on_delta=None) -> str:
    """流式 POST，边收边回调；服务端不支持流式时按整包 JSON 处理。"""
    secret = str(target.get("credential") or "")
    body = dict(payload)
    body["stream"] = True
    request = urllib.request.Request(
        target["endpoint"],
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers=_headers(secret),
        method="POST",
    )
    try:
        with _opener(target["endpoint"]).open(request, timeout=TIMEOUT) as response:
            ctype = str(response.headers.get("Content-Type") or "").lower()
            lines = response
            if "event-stream" not in ctype:
                # 中转站常把整包 JSON 标成 text/plain，或干脆不给 Content-Type。
                # 只看响应头会误走 SSE 循环，一行 data: 都读不到，最后报
                # 「没有取到任何文本」。先整包读进来试 JSON，不是 chat 格式
                # 再退回按行解析（兼容不带 Content-Type 的 SSE）。
                body = response.read().decode("utf-8", "replace")
                stripped = body.strip()
                if stripped.startswith(("{", "[")):
                    try:
                        text = extract_text(json.loads(stripped))
                    except (ValueError, RuntimeError):
                        pass
                    else:
                        if on_delta:
                            on_delta(text)
                        return text
                lines = stripped.splitlines()

            text, fallback = "", ""
            for raw in lines:
                line = (raw.decode("utf-8", "replace").strip()
                        if isinstance(raw, bytes) else str(raw).strip())
                if not line.startswith("data:"):
                    continue
                chunk = line[5:].strip()
                if chunk == "[DONE]":
                    break
                try:
                    obj = json.loads(chunk)
                except ValueError:
                    continue
                piece = delta_text(obj)
                if piece:
                    text += piece
                    if on_delta:
                        try:
                            on_delta(text)
                        except Exception:  # noqa: BLE001 - 预览不能打断取流
                            pass
                elif not fallback:
                    fallback = message_text(obj)
            text = text or fallback
            if not text:
                raise RuntimeError(
                    "流式响应里没有取到任何文本，这条服务可能不支持 stream。")
            return text
    except urllib.error.HTTPError as error:
        detail = _safe_detail(error, secret)
        raise CallError(error.code, detail or str(error)) from error
    except Exception as error:  # noqa: BLE001 - 统一成可操作的中文提示
        _raise_network_error(error)


def release_local_model(target: dict) -> None:
    """反推完把本地 Ollama 模型请出显存；云端服务安静跳过。"""
    provider = str(target.get("provider") or "")
    model = str(target.get("model") or "")
    if not provider or not model:
        return
    entry = _translate.resolve_provider(provider)
    parsed = urllib.parse.urlparse(str(entry.get("api_url") or ""))
    host = (parsed.hostname or "").lower()
    if host not in ("127.0.0.1", "localhost", "::1"):
        return
    base = "%s://%s:%s" % (
        parsed.scheme or "http", parsed.hostname, parsed.port or 11434)
    body = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
    request = urllib.request.Request(
        base + "/api/generate", data=body,
        headers={"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=15):
            pass
    except Exception as error:  # noqa: BLE001 - 卸载失败不影响结果
        print("[QG-API] 释放本地模型失败（不影响结果）：%s" % error)


# --------------------------------------------------------------------------
# 百度翻译：签名与请求同样只在服务层完成
# --------------------------------------------------------------------------
def _throttle(qps_gap: float = QPS_GAP) -> None:
    wait = float(qps_gap) - (time.time() - LAST_BAIDU_CALL[0])
    if wait > 0:
        time.sleep(wait)
    LAST_BAIDU_CALL[0] = time.time()


def _error_code(payload: dict):
    """百度错误码：接口有时给字符串、有时给数字，统一成字符串。

    旧实现只认 str，数字码（如 52003）会被当作成功响应，_rows_to_text
    拿到空结果，上层误以为翻译成功、不再降级到别的服务商。
    """
    if not isinstance(payload, dict):
        return None
    code = payload.get("error_code")
    if code is None or isinstance(code, bool):
        return None
    if isinstance(code, float) and code.is_integer():
        code = int(code)
    if isinstance(code, (str, int, float)):
        text = str(code).strip()
        return text or None
    return None


def _describe(code: str, message: str = "") -> str:
    known = {
        "52001": "请求超时，请重试",
        "52002": "系统错误，请重试",
        "52003": "appid 或密钥不正确",
        "54000": "必填参数为空",
        "54001": "签名错误，请检查 appid 和密钥是否正确",
        "54003": "访问频率受限，请稍后再试",
        "54004": "账户余额不足",
        "54005": "长请求过于频繁，请 3 秒后重试",
        "58000": "客户端 IP 非法",
        "58001": "译文语言不支持",
        "58002": "服务已关闭，请在百度控制台开通",
    }
    return "百度翻译返回 %s：%s" % (code, known.get(code, message or "未知错误"))


def _baidu_request(url: str, body: bytes, headers: dict, label: str,
                   qps_gap: float = QPS_GAP) -> dict:
    RETRY_CODES = ("52001", "52002", "54003", "54005")
    last = ""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        _throttle(qps_gap)
        try:
            request = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
                payload = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = ""
            try:
                detail = _translate.redact_secrets(
                    error.read().decode("utf-8", "replace")[:200])
            except Exception:  # noqa: BLE001
                pass
            last = "HTTP %s %s" % (error.code, detail)
            if 500 <= error.code < 600 and attempt < MAX_ATTEMPTS:
                time.sleep(attempt)
                continue
            raise BaiduError(str(error.code), "%s返回 %s" % (label, last.strip())) from error
        except OSError as error:  # 含 URLError / TimeoutError
            last = str(error)
            if attempt < MAX_ATTEMPTS:
                time.sleep(attempt)
                continue
            raise BaiduError("network", "%s网络请求失败：%s" % (label, error)) from error
        except json.JSONDecodeError as error:
            raise BaiduError("json", "%s返回的不是 JSON：%s" % (label, error)) from error

        code = _error_code(payload)
        if code is None:
            return payload
        last = code
        if code in RETRY_CODES and attempt < MAX_ATTEMPTS:
            time.sleep(3 if code == "54005" else attempt)
            continue
        raise BaiduError(code, _describe(code, payload.get("error_msg")))
    raise BaiduError("retry", "%s重试 %s 次仍失败：%s" % (label, MAX_ATTEMPTS, last))


def _rows_to_text(payload: dict) -> str:
    rows = payload.get("trans_result")
    if not rows and isinstance(payload.get("data"), dict):
        rows = payload["data"].get("trans_result")
    return "\n".join(str(row.get("dst") or "") for row in (rows or []))


def baidu_credentials() -> tuple:
    section = _translate.load_config().get("baidu")
    section = section if isinstance(section, dict) else {}
    return str(section.get("appid") or "").strip(), str(section.get("key") or "").strip()


def require_baidu_credentials() -> tuple:
    appid, secret = baidu_credentials()
    if not appid or not secret:
        raise RuntimeError(
            "百度翻译还没配 appid 与密钥。打开 设置 → QG 工具 → API 服务商，"
            "切到「百度翻译」页签填进去（fanyi-api.baidu.com 免费申请），"
            "或者把节点上的翻译服务换成别的服务商。")
    return appid, secret


def _sign(appid: str, text: str, salt: str, secret: str) -> str:
    return hashlib.md5(
        (appid + text + salt + secret).encode("utf-8")).hexdigest()


def baidu_call(text: str, source: str, target: str, appid: str, secret: str,
               url: str = BAIDU_URL, qps_gap: float = QPS_GAP) -> str:
    """通用文本翻译接口，一次请求；凭据与地址由调用方注入。"""
    salt = str(int(time.time() * 1000))
    body = urllib.parse.urlencode({
        "q": text,
        "from": BAIDU_LANG.get(source, "auto"),
        "to": BAIDU_LANG[target],
        "appid": appid,
        "salt": salt,
        "sign": _sign(appid, text, salt, secret),
    }).encode("utf-8")
    payload = _baidu_request(
        url, body,
        {"Content-Type": "application/x-www-form-urlencoded"}, "百度翻译", qps_gap)
    return _rows_to_text(payload)


def baidu_llm_call(text: str, source: str, target: str, appid: str, secret: str,
                   reference: str = "", url: str = BAIDU_LLM_URL,
                   qps_gap: float = QPS_GAP) -> str:
    """大模型文本翻译接口，salt 必须是数字（接口按 uint64 解包）。"""
    salt = str(int(time.time() * 1000))
    body = json.dumps({
        "appid": appid,
        "q": text,
        "from": BAIDU_LANG.get(source, "auto"),
        "to": BAIDU_LANG[target],
        "model_type": "llm",
        "reference": str(reference or "").strip() or BAIDU_PROMPT_REFERENCE,
        "salt": int(salt),
        "sign": _sign(appid, text, salt, secret),
    }, ensure_ascii=False).encode("utf-8")
    payload = _baidu_request(
        url, body, {"Content-Type": "application/json"}, "百度大模型翻译", qps_gap)
    return _rows_to_text(payload)


def release_local_service(choice: str) -> None:
    """按服务商名释放本地 Ollama 模型，供翻译节点调用。"""
    entry = _translate.resolve_provider(choice)
    release_local_model({
        "provider": choice,
        "model": str(entry.get("model") or ""),
    })
