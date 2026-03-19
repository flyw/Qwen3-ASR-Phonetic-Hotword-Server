# Qwen3-ASR-Phonetic-Hotword-Server

A professional, real-time streaming ASR solution powered by **Qwen3-ASR-1.7B**. This project enhances standard speech recognition with **Zero-Shot Phonetic Hotword Correction**, ensuring critical technical terms, names, and custom entities are recognized with industrial-grade precision.

---

## 🧐 Why This Project?

### The Power of Qwen3-ASR
**Qwen3-ASR-1.7B** is a next-generation LLM-based speech model that excels in:
- **Speech-to-Text & Instruction**: High-accuracy transcription combined with the ability to follow complex voice commands.
- **Native Streaming**: Designed for low-latency interactions via its specialized streaming inference state.
- **Compact Efficiency**: At only 1.7B parameters, it offers a perfect balance between high-end performance and edge-device deployability.

### The "Last Mile" Challenges
Despite its power, deploying vanilla Qwen3-ASR in production environments often faces major hurdles:
1. **Phonetic Ambiguity (Homophone Errors)**: Like all ASR models, it can confuse words with similar pronunciations (e.g., confusing "科技园" with "科基圆"). This is critical for brand names and professional terminology.
2. **Context Biasing Limits**: While the model supports context-based biasing, it may still fail on "Out-of-Vocabulary" (OOV) terms or rare entities that weren't dominant in its training set.
3. **Resource Management**: The default configuration (e.g., 64k sequence length) can lead to Out-of-Memory (OOM) errors on consumer-grade GPUs.

### Our Solution
This project bridges these gaps by providing:
- **Phonetic AEC Layer**: A post-processing "safety net" that uses Pinyin similarity to force-correct homophone errors based on your custom hotword list.
- **Production-Ready Server**: A pre-configured FastAPI server that handles WebSocket handshakes, audio chunking, and VRAM optimization (limiting sequence length to ensure stability on 8GB/12GB GPUs).
- **End-of-Stream Finalization**: Correctly handles the "Look-ahead" buffer to ensure the last words of a sentence are never lost during streaming.

---

## 🌟 Key Features

- **Real-time Streaming**: Built on FastAPI and WebSocket, supporting high-frequency 64ms audio chunk processing.
- **Zero-Shot Hotword Bias**: Dynamically inject hotwords into the model context to steer recognition toward relevant terms.
- **Phonetic AEC (Automatic Error Correction)**: A specialized post-processing module that uses pinyin-based fuzzy matching to correct phonetically similar misidentifications in real-time.
- **vLLM Accelerated**: Leverages vLLM for high-throughput, low-latency inference with optimized memory footprints.
- **Interactive Web Interface**: Includes a built-in streaming tester that simulates real-world 16kHz PCM data packets and visualizes the correction process.

## 🛠 Project Structure

```text
Qwen3-ASR-Phonetic-Hotword/
├── server.py              # Main WebSocket ASR server (FastAPI)
├── phonetic_aec.py        # Phonetic Hotword Correction core logic
├── qwen_aec_tester.html   # Real-time streaming web dashboard
└── Qwen3-ASR-1.7B/        # Model weights and configuration
```

## 🚀 Quick Start Guide

### 1. Environment Setup

Ensure you have a GPU environment with CUDA 12.1+ support. Create a conda environment and install dependencies:

```bash
# Create a new conda environment with Python 3.12
conda create -n qwen3-asr python=3.12 -y

# Activate the environment
conda activate qwen3-asr

# Install dependencies (vllm will install torch as a dependency)
pip install vllm fastapi uvicorn pydantic numpy pypinyin modelscope huggingface_hub qwen-asr
```

### 2. Download Model Weights

You can download the **Qwen3-ASR-1.7B** weights from either **ModelScope** (Recommended for users in China) or **Hugging Face**.

#### Option A: ModelScope (Fastest in China)
```bash
modelscope download --model Qwen/Qwen3-ASR-1.7B --local_dir ./Qwen3-ASR-1.7B
```

#### Option B: Hugging Face
```bash
huggingface-cli download Qwen/Qwen3-ASR-1.7B --local-dir ./Qwen3-ASR-1.7B
```

*Ensure the model directory is named `Qwen3-ASR-1.7B` and located in the project root.*

### 3. Launch the Server

Run the server using the vLLM backend (optimized for streaming):

```bash
python server.py --backend vllm --port 8000
```

*The server will initialize the model with optimized VRAM usage (`gpu_memory_utilization=0.6`) and sequence length limits.*

### 4. Interactive Testing

1. Open your browser and navigate to `http://localhost:8000`.
2. Configure your custom hotwords (e.g., `华为, OpenAI, 科技园i站`).
3. Upload an audio file. The browser will resample it to 16kHz and stream 64ms chunks to the server via WebSocket.
4. Watch the **Real-time Result** and **Phonetic Correction** logs update live.

## 📱 Client Development Guide

To build your own client (Mobile, Desktop, or Web), follow these specifications to interact with the **Qwen3-ASR-Phonetic-Hotword-Server**.

### 1. API Endpoint Overview
- **HTTP POST**: `/api/transcribe` (Full audio transcription)
- **WebSocket**: `/api/stream` (Real-time/Simulated streaming)

### 2. Audio Specifications
The server expects raw PCM audio data with the following configuration:
- **Sample Rate**: 16,000 Hz (16kHz)
- **Bit Depth**: 16-bit (Signed Integer, Little Endian)
- **Channels**: Mono (1 channel)
- **Recommended Chunk Size**: 1024 samples (~64ms) per packet.

### 3. HTTP API Transcription
For non-streaming tasks, use the POST method:
- **Payload**:
  ```json
  {
    "audio_base64": "data:audio/wav;base64,...",
    "hotwords": "Huawei, OpenAI, Qwen3",
    "client_id": "unique_client_123"
  }
  ```
  *(Note: `language` is automatically detected by the server.)*
- **Response**:
  ```json
  {
    "status": "success",
    "client_id": "unique_client_123",
    "raw_text": "你好世界",
    "corrected_text": "你好世界",
    "language": "zh-CN",
    "metrics": { "asr_time": "0.45s", "aec_time": "0.01s", "total_time": "0.50s" }
  }
  ```

### 4. WebSocket Communication Flow

#### Step 1: Initialization & Configuration
Send a JSON message to configure the session:
```json
{
  "client_id": "unique_client_123",
  "hotwords": "Huawei, OpenAI, Qwen3"
}
```
*(Note: Manual language specification is deprecated; the server enforces Auto-Detection for accuracy.)*

#### Step 2: Streaming Audio (Binary)
Stream raw PCM bytes continuously. Each 1024-sample chunk should be sent as a binary WebSocket frame.

#### Step 3: Receiving Intermediate Results
The server sends real-time recognized text. For **vLLM** backend, this is true streaming; for **Transformers** backend, this is simulated (accumulated) streaming:
```json
{
  "type": "intermediate",
  "client_id": "unique_client_123",
  "text": "Hello, this is a test", 
  "model_text": "Hello this is a test",
  "language": "en-US",
  "chunk_id": 42
}
```
*`text` is the AEC-corrected version; `model_text` is the raw ASR output.*

#### Step 4: Finalization
When the stream ends, send an explicit end signal:
```json
{ "signal": "end" } 
```

#### Step 5: Receiving Final Result
```json
{
  "type": "final",
  "client_id": "unique_client_123",
  "text": "Hello, this is a test using Qwen3-ASR",
  "model_text": "Hello this is a test using Qwen3",
  "language": "en-US"
}
```

### 5. Supported Languages
The ASR model automatically detects the following 30 languages and returns their corresponding ISO codes:

| Language | ISO Code | Language | ISO Code | Language | ISO Code |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Chinese | `zh-CN` | English | `en-US` | Cantonese | `zh-HK` |
| Japanese | `ja-JP` | Korean | `ko-KR` | French | `fr-FR` |
| German | `de-DE` | Spanish | `es-ES` | Russian | `ru-RU` |
| Thai | `th-TH` | Vietnamese | `vi-VN` | Arabic | `ar-SA` |
| Portuguese | `pt-PT` | Indonesian| `id-ID` | Italian | `it-IT` |
| Turkish | `tr-TR` | Hindi | `hi-IN` | Malay | `ms-MY` |
| Dutch | `nl-NL` | Swedish | `sv-SE` | Danish | `da-DK` |
| Finnish | `fi-FI` | Polish | `pl-PL` | Czech | `cs-CZ` |
| Filipino | `fil-PH` | Persian | `fa-IR` | Greek | `el-GR` |
| Romanian | `ro-RO` | Hungarian | `hu-HU` | Macedonian| `mk-MK` |

## 💡 How Phonetic AEC Works

Traditional ASR models often struggle with "Out-of-Vocabulary" (OOV) terms or phonetically similar words. 

This project solves this by:
1. **Pinyin Conversion**: Converting both the ASR output and the target hotword list into Pinyin sequences.
2. **Fuzzy Matching**: Calculating the phonetic similarity between recognized segments and hotword candidates.
3. **Contextual Replacement**: Replacing high-probability errors with the correct hotword before the text is displayed to the user.

## ❤️ Acknowledgements

We would like to express our gratitude to the following projects and teams for their foundational work:

- **[Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR)**: For developing the state-of-the-art **Qwen3-ASR-1.7B** model and providing the community with high-performance speech recognition capabilities.
- **[vLLM](https://github.com/vllm-project/vllm)**: For the exceptional inference engine that makes real-time, high-throughput streaming possible.
- **[FastAPI](https://fastapi.tiangolo.com/)**: For the robust and high-performance web framework.
- **[pypinyin](https://github.com/mozillazg/python-pinyin)**: For the efficient Pinyin conversion library essential to our AEC logic.

## 📄 License

This project is licensed under the Apache 2.0 License.

---
*Powered by Qwen3-ASR-1.7B.*
