import argparse
import time
import asyncio
import json
from typing import List, Optional
from pathlib import Path

import torch
import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

# 引入 Qwen3-ASR 核心
from qwen_asr import Qwen3ASRModel
# 引入拼音纠错模块
from phonetic_aec import PhoneticAEC

from contextlib import asynccontextmanager

class TranscribeRequest(BaseModel):
    audio_base64: str  # Base64 编码的音频数据 (包含 data URI scheme)
    hotwords: str      # 以逗号分隔的热词
    language: Optional[str] = None # 强制自动检测
    client_id: Optional[str] = "default"

# 全局配置和模型
config = {
    "model_path": "./Qwen3-ASR-1.7B",
    "backend": "vllm" # 流式默认强制 vllm
}
asr_model = None
asr_lock = asyncio.Lock() # 用于 transformers 模式的并发控制

# 语言映射表：将模型返回的原始名称转换为 ISO 代码 (完整支持 30 种语言)
LANGUAGE_MAP = {
    "Chinese": "zh-CN",
    "English": "en-US",
    "Cantonese": "zh-HK",
    "Arabic": "ar-SA",
    "German": "de-DE",
    "French": "fr-FR",
    "Spanish": "es-ES",
    "Portuguese": "pt-PT",
    "Indonesian": "id-ID",
    "Italian": "it-IT",
    "Korean": "ko-KR",
    "Russian": "ru-RU",
    "Thai": "th-TH",
    "Vietnamese": "vi-VN",
    "Japanese": "ja-JP",
    "Turkish": "tr-TR",
    "Hindi": "hi-IN",
    "Malay": "ms-MY",
    "Dutch": "nl-NL",
    "Swedish": "sv-SE",
    "Danish": "da-DK",
    "Finnish": "fi-FI",
    "Polish": "pl-PL",
    "Czech": "cs-CZ",
    "Filipino": "fil-PH",
    "Persian": "fa-IR",
    "Greek": "el-GR",
    "Romanian": "ro-RO",
    "Hungarian": "hu-HU",
    "Macedonian": "mk-MK"
}

def format_language(lang_str: str) -> str:
    """将 ASR 返回的语言字符串格式化为 zh-CN 等格式，支持逗号分隔"""
    if not lang_str:
        return "unknown"
    
    parts = [p.strip() for p in lang_str.split(",")]
    formatted_parts = [LANGUAGE_MAP.get(p, p) for p in parts]
    return ",".join(formatted_parts)

@asynccontextmanager
async def lifespan(app: FastAPI):
    global asr_model
    path = config["model_path"]
    backend = config["backend"]

    if not Path(path).exists():
        print(f"警告: 模型路径 {path} 不存在，请确保模型已下载。")

    print(f"正在加载 ASR 模型 ({backend} backend): {path} ...")
    if backend == "vllm":
        # 核心修复：通过降低 max_model_len 来减少显存占用
        asr_model = Qwen3ASRModel.LLM(
            model=path,
            gpu_memory_utilization=0.55, 
            max_model_len=2048,         
            max_inference_batch_size=8,
            max_new_tokens=1024,
        )
    else:
        # 如果非要用 transformers，由于不支持官方流式接口，建议使用 vLLM。
        print("注意: Transformers 后端不支持原生流式接口，建议使用 vLLM。")
        asr_model = Qwen3ASRModel.from_pretrained(
            path,
            dtype=torch.bfloat16,
            device_map="cuda:0",
            max_inference_batch_size=8,
            max_new_tokens=1024,
        )
    print("ASR 模型加载完成！")
    yield

app = FastAPI(title="Qwen3-ASR 工业级 AEC 流式测试服务", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def ensure_data_uri(b64_str: str) -> str:
    """确保 base64 字符串带有 data URI 前缀，Qwen3-ASR 接口需要这个"""
    if not b64_str.startswith("data:"):
        return f"data:audio/wav;base64,{b64_str}"
    return b64_str

@app.post("/api/transcribe")
async def api_transcribe(request: TranscribeRequest):
    if asr_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet")
        
    start_time = time.perf_counter()
    hw_list = [hw.strip() for hw in request.hotwords.split(",") if hw.strip()]
    context_str = ", ".join(hw_list) if hw_list else ""
    audio_input = ensure_data_uri(request.audio_base64)
    client_id = request.client_id
    
    print(f"[{client_id}] 开始 ASR 识别 (非流式)，注入 Context: {context_str}, 模式: Auto-Detect")
    try:
        if config["backend"] == "transformers":
            async with asr_lock:
                results = asr_model.transcribe(
                    audio=audio_input,
                    context=context_str,
                    language=None
                )
        else:
            results = asr_model.transcribe(
                audio=audio_input,
                context=context_str,
                language=None
            )
        raw_text = results[0].text
    except Exception as e:
        import traceback
        traceback.print_exc()
        return JSONResponse(status_code=500, content={"status": "error", "message": f"ASR推理失败: {str(e)}"})
        
    asr_time = time.perf_counter() - start_time
    aec = PhoneticAEC(hotwords=hw_list, threshold=0.70)
    aec_start = time.perf_counter()
    corrected_text = aec.correct(raw_text)
    aec_time = time.perf_counter() - aec_start
    total_time = time.perf_counter() - start_time
    
    return {
        "status": "success",
        "client_id": client_id,
        "raw_text": raw_text,
        "corrected_text": corrected_text,
        "language": format_language(results[0].language),
        "metrics": {
            "asr_time": f"{asr_time:.3f}s",
            "aec_time": f"{aec_time:.4f}s",
            "total_time": f"{total_time:.3f}s"
        }
    }

@app.websocket("/api/stream")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    print(f"WebSocket 连接已建立: {websocket.client}")
    
    if asr_model is None:
        await websocket.send_json({"error": "Model not loaded"})
        await websocket.close()
        return

    # 会话状态变量
    client_id = "unknown"
    hotwords_str = ""
    language = "Chinese"
    hw_list = []
    aec = None
    start_time = time.perf_counter()
    chunk_count = 0
    
    # 后端特定状态
    state = None # For vLLM
    audio_buffer = np.array([], dtype=np.float32) # For Transformers
    last_proc_len = 0 # For Transformers (to avoid too frequent intermediate)

    async def run_transformers_inference(samples, current_hw_list, current_lang, current_aec):
        """运行 transformers 推理并返回结果 (强制 Auto-Detect)"""
        # 使用 to_thread 避免阻塞事件循环
        results = await asyncio.to_thread(
            asr_model.transcribe,
            audio=(samples, 16000),
            context=", ".join(current_hw_list) if current_hw_list else "",
            language=None
        )
        raw = results[0].text
        corr = current_aec.correct(raw) if current_aec else raw
        # 格式化语言
        formatted_lang = format_language(results[0].language)
        return raw, corr, formatted_lang

    async def intermediate_task(samples, current_hw_list, current_lang, current_aec):
        """中间结果识别任务（带锁）"""
        if asr_lock.locked():
            return # 如果模型忙，跳过本次中间结果，保证实时性
            
        async with asr_lock:
            try:
                raw, corr, lang = await run_transformers_inference(samples, current_hw_list, current_lang, current_aec)
                await websocket.send_json({
                    "type": "intermediate",
                    "client_id": client_id,
                    "text": corr,
                    "model_text": raw,
                    "language": lang
                })
            except Exception as e:
                print(f"[{client_id}] 中间识别失败: {e}")

    try:
        while True:
            message = await websocket.receive()
            
            if message["type"] == "websocket.disconnect":
                print(f"[{client_id}] 客户端断开连接")
                break
            
            if "text" in message:
                data = json.loads(message["text"])
                
                # 配置更新
                if "client_id" in data:
                    client_id = data["client_id"]
                if "hotwords" in data:
                    hw_list = [hw.strip() for hw in data["hotwords"].split(",") if hw.strip()]
                    hotwords_str = ", ".join(hw_list)
                    aec = PhoneticAEC(hotwords=hw_list, threshold=0.70)
                    print(f"[{client_id}] 配置更新: hotwords={hotwords_str}")
                
                # 初始化 vLLM 状态 (如果需要，强制 Auto-Detect)
                if config["backend"] == "vllm" and state is None:
                    state = asr_model.init_streaming_state(
                        context=hotwords_str,
                        language=None,
                        unfixed_chunk_num=2,
                        unfixed_token_num=5,
                        chunk_size_sec=0.8,
                    )
                    print(f"[{client_id}] vLLM 状态已初始化 (Auto-Detect)")

                # 处理结束信号
                if data.get("type") == "end" or data.get("signal") == "end":
                    print(f"[{client_id}] 收到结束信号")
                    if config["backend"] == "vllm":
                        if state:
                            asr_model.finish_streaming_transcribe(state)
                            final_raw = state.text
                            final_corr = aec.correct(final_raw) if aec else final_raw
                            final_lang = format_language(state.language)
                        else:
                            final_raw, final_corr, final_lang = "", "", "unknown"
                    else:
                        # Transformers: 最终结果不共享锁，确保高优先级
                        final_raw, final_corr, final_lang = await run_transformers_inference(
                            audio_buffer, hw_list, language, aec
                        )
                    
                    await websocket.send_json({
                        "type": "final",
                        "client_id": client_id,
                        "text": final_corr,
                        "model_text": final_raw,
                        "language": final_lang
                    })
                    continue

            if "bytes" in message:
                audio_bytes = message["bytes"]
                samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                chunk_count += 1
                
                if chunk_count % 50 == 0:
                    print(f"[{client_id}] 已接收 {chunk_count} 个音频块")
                
                if config["backend"] == "vllm":
                    if state is None: # 兜底初始化
                        print(f"[{client_id}] 正在执行 vLLM 兜底初始化")
                        state = asr_model.init_streaming_state(chunk_size_sec=0.8)
                    
                    asr_model.streaming_transcribe(samples, state)
                    raw_text = state.text
                    corrected = aec.correct(raw_text) if aec else raw_text
                    
                    # 降低发送频率限制或增加调试输出
                    is_changed = corrected != getattr(websocket, "last_text", "")
                    if is_changed or chunk_count % 20 == 0:
                        if is_changed:
                            print(f"[{client_id}] 识别结果更新: {corrected}")
                        websocket.last_text = corrected
                        await websocket.send_json({
                            "type": "intermediate",
                            "client_id": client_id,
                            "text": corrected,
                            "model_text": raw_text,
                            "language": format_language(state.language),
                            "chunk_id": chunk_count
                        })
                else:
                    # Transformers: 模拟流式
                    audio_buffer = np.concatenate([audio_buffer, samples])
                    # 达到一定长度 (0.8s) 且模型空闲时尝试预览
                    if len(audio_buffer) - last_proc_len > 16000 * 0.8:
                        last_proc_len = len(audio_buffer)
                        # 创建背景任务处理中间识别，不阻塞接收循环
                        asyncio.create_task(intermediate_task(audio_buffer.copy(), hw_list, language, aec))

    except WebSocketDisconnect:
        print(f"[{client_id}] WebSocketDisconnect")
    except Exception as e:
        print(f"[{client_id}] 发生异常: {e}")
        import traceback
        traceback.print_exc()
    finally:
        print(f"[{client_id}] 会话结束")

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path("qwen_aec_tester.html")
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h1>qwen_aec_tester.html not found</h1>"

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Qwen3-ASR Streaming AEC Server")
    parser.add_argument("--model-path", type=str, default="./Qwen3-ASR-1.7B")
    parser.add_argument("--backend", type=str, choices=["transformers", "vllm"], default="vllm")
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    
    args = parser.parse_args()
    config["model_path"] = args.model_path
    config["backend"] = args.backend
    
    uvicorn.run(app, host=args.host, port=args.port)
