import argparse
import time
import asyncio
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
    language: Optional[str] = "Chinese" # 默认中文，设为 None 则自动检测

# 全局配置和模型
config = {
    "model_path": "./Qwen3-ASR-1.7B",
    "backend": "vllm" # 流式默认强制 vllm
}
asr_model = None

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
    
    print(f"开始 ASR 识别 (非流式)，注入 Context: {context_str}, 语言: {request.language or 'Auto-Detect'}")
    try:
        results = asr_model.transcribe(
            audio=audio_input,
            context=context_str,
            language=request.language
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
        "raw_text": raw_text,
        "corrected_text": corrected_text,
        "language": results[0].language,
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
    
    if asr_model is None or config["backend"] != "vllm":
        await websocket.send_json({"error": "Model not loaded or vLLM backend required for streaming"})
        await websocket.close()
        return

    # 初始化流式状态
    state = asr_model.init_streaming_state(
        unfixed_chunk_num=2,
        unfixed_token_num=5,
        chunk_size_sec=0.8, # 减小 chunk 大小以提高实时响应
    )
    
    hotwords_str = ""
    hw_list = []
    aec = None # 为每个会话维护一个纠错实例
    chunk_count = 0
    start_time = time.perf_counter()

    try:
        while True:
            # 接收原始消息
            message = await websocket.receive()
            
            # 显式检查断开连接
            if message["type"] == "websocket.disconnect":
                print("收到客户端断开信号")
                break
            
            if "text" in message:
                import json
                data = json.loads(message["text"])
                
                # 处理热词配置
                if "hotwords" in data:
                    hw_list = [hw.strip() for hw in data["hotwords"].split(",") if hw.strip()]
                    hotwords_str = ", ".join(hw_list)
                    aec = PhoneticAEC(hotwords=hw_list, threshold=0.70)
                    print(f"流式热词已设置并初始化 AEC: {hotwords_str}")
                
                # 处理结束信号
                if data.get("type") == "end":
                    print("收到结束信号，正在结算最终结果...")
                    asr_model.finish_streaming_transcribe(state)
                    final_text = state.text
                    
                    # 应用 AEC 最终纠错 (可能比中间态识别更准)
                    if aec:
                        corrected_text = aec.correct(final_text)
                    else:
                        aec_final = PhoneticAEC(hotwords=hw_list, threshold=0.70)
                        corrected_text = aec_final.correct(final_text)
                    
                    print(f"最终输出: {final_text} -> 修正: {corrected_text}")
                    
                    await websocket.send_json({
                        "type": "final",
                        "text": corrected_text,
                        "model_text": final_text,
                        "language": state.language
                    })
                    continue

            if "bytes" in message:
                audio_bytes = message["bytes"]
                chunk_count += 1
                recv_time = time.perf_counter() - start_time
                
                # 将 PCM16 转为 float32
                samples = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
                
                # 执行流式推理
                process_start = time.perf_counter()
                asr_model.streaming_transcribe(samples, state)
                process_time = time.perf_counter() - process_start
                
                raw_text = state.text

                # 核心改进：中间结果也实时进行 AEC 纠错
                corrected_intermediate = aec.correct(raw_text) if aec else raw_text

                # 基于纠错后的文本进行去重
                is_changed = corrected_intermediate != getattr(websocket, "last_text", "")
                if is_changed or process_time > 0.05 or chunk_count % 20 == 0:
                    print(f"[{recv_time:7.3f}s] Chunk #{chunk_count:04d} | 耗时: {process_time:6.4f}s | 输出: {corrected_intermediate}")

                # 只有修正后的文本变化时才发送给前端
                if is_changed:
                    websocket.last_text = corrected_intermediate
                    await websocket.send_json({
                        "type": "intermediate",
                        "text": corrected_intermediate,
                        "model_text": raw_text,
                        "language": state.language,
                        "chunk_id": chunk_count,
                        "recv_time": recv_time
                    })

    except WebSocketDisconnect:
        print("WebSocket 连接断开，正在结束识别...")
        asr_model.finish_streaming_transcribe(state)
        final_text = state.text
        
        # 最终状态应用 AEC
        aec = PhoneticAEC(hotwords=hw_list, threshold=0.70)
        corrected_text = aec.correct(final_text)
        
        print(f"最终识别结果: {final_text}")
        print(f"AEC 修正结果: {corrected_text}")
        
        # 尝试发送最后一条消息（可能因为断开无法发送，捕获异常）
        try:
            # 实际上 disconnect 后无法再 send，这里只是示意
            pass
        except:
            pass
    except Exception as e:
        print(f"流式处理发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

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
