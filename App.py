
import os
import io
import base64
import json
import tempfile
import time
import hashlib
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple
from enum import Enum

import streamlit as st
import requests
import pandas as pd
from PIL import Image

# ─── Optional Imports with Graceful Fallbacks ───
try:
    from openai import OpenAI
    HAS_OPENAI = True
except ImportError:
    OpenAI = None
    HAS_OPENAI = False

try:
    import anthropic
    HAS_ANTHROPIC = True
except ImportError:
    anthropic = None
    HAS_ANTHROPIC = False

try:
    import PyPDF2
    HAS_PDF = True
except ImportError:
    PyPDF2 = None
    HAS_PDF = False

try:
    from docx import Document
    HAS_DOCX = True
except ImportError:
    Document = None
    HAS_DOCX = False

try:
    from gtts import gTTS
    HAS_GTTS = True
except ImportError:
    gTTS = None
    HAS_GTTS = False

try:
    import speech_recognition as sr
    HAS_SR = True
except ImportError:
    sr = None
    HAS_SR = False


# ═══════════════════════════════════════════════════════════════════════════════
# CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

class Provider(Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"


MAX_HISTORY = 100
DEFAULT_TEMP = 0.7
MAX_TOKENS = 4096

OLLAMA_URL = "http://localhost:11434"

OPENAI_MODELS = ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo"]
ANTHROPIC_MODELS = ["claude-3-5-sonnet-20240620", "claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"]
OLLAMA_MODELS = ["llama3", "llama3:70b", "mistral", "codellama", "phi3", "gemma:7b", "llava"]

VOICES = {"Alloy": "alloy", "Echo": "echo", "Fable": "fable", "Onyx": "onyx", "Nova": "nova", "Shimmer": "shimmer"}
IMAGE_SIZES = ["1024x1024", "1792x1024", "1024x1792"]
IMAGE_QUALITIES = ["standard", "hd"]

ERROR_LEVELS = {
    "L (~7%)": 1, "M (~15%)": 0, "Q (~25%)": 3, "H (~30%)": 2
}

STYLE_PRESETS = {
    "Classic": {"fill": "#000000", "back": "#FFFFFF", "border": 4},
    "Dark Mode": {"fill": "#FFFFFF", "back": "#1a1a2e", "border": 4},
    "Modern Blue": {"fill": "#2563eb", "back": "#f0f9ff", "border": 2},
    "Soft Purple": {"fill": "#7c3aed", "back": "#faf5ff", "border": 3},
    "Brand Teal": {"fill": "#0d9488", "back": "#f0fdfa", "border": 2},
    "High Contrast": {"fill": "#dc2626", "back": "#ffffff", "border": 4},
}


# ═══════════════════════════════════════════════════════════════════════════════
# DATA MODELS
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Message:
    role: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M"))
    attachments: List[Dict] = field(default_factory=list)
    audio_b64: Optional[str] = None
    image_b64: Optional[str] = None
    is_generating: bool = False

    def to_dict(self):
        return asdict(self)


@dataclass
class AppState:
    messages: List[Message] = field(default_factory=list)
    provider: Provider = Provider.OPENAI
    model: str = "gpt-4o"
    temp: float = DEFAULT_TEMP
    voice: str = "alloy"
    tts: bool = True
    stt: bool = True
    auto_speak: bool = False
    img_provider: str = "dalle"
    theme: str = "light"


# ═══════════════════════════════════════════════════════════════════════════════
# LLM PROVIDERS
# ═══════════════════════════════════════════════════════════════════════════════

class BaseProvider(ABC):
    def __init__(self, api_key=None, base_url=None):
        self.api_key = api_key
        self.base_url = base_url
        self.client = None

    @abstractmethod
    def chat(self, messages, temp=0.7, max_tokens=4096):
        pass

    @abstractmethod
    def vision(self, img_b64, prompt, max_tokens=4096):
        pass

    @abstractmethod
    def available(self):
        pass

    def _to_openai_msgs(self, messages):
        return [{"role": m.role, "content": m.content} for m in messages if m.role in ("user", "assistant", "system")]


class OpenAIProvider(BaseProvider):
    def __init__(self, api_key):
        super().__init__(api_key=api_key)
        if HAS_OPENAI and api_key:
            self.client = OpenAI(api_key=api_key)

    def available(self):
        return HAS_OPENAI and self.client is not None

    def chat(self, messages, temp=0.7, max_tokens=4096):
        if not self.client:
            return "❌ OpenAI client not initialized. Add your API key in the sidebar."
        try:
            r = self.client.chat.completions.create(
                model=st.session_state.state.model,
                messages=self._to_openai_msgs(messages),
                temperature=temp,
                max_tokens=max_tokens,
            )
            return r.choices[0].message.content
        except Exception as e:
            return f"❌ Error: {str(e)}"

    def vision(self, img_b64, prompt, max_tokens=4096):
        if not self.client:
            return "❌ Client not ready"
        try:
            r = self.client.chat.completions.create(
                model=st.session_state.state.model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                    ]
                }],
                max_tokens=max_tokens,
            )
            return r.choices[0].message.content
        except Exception as e:
            return f"❌ Vision error: {str(e)}"

    def generate_image(self, prompt, size="1024x1024", quality="standard"):
        if not self.client:
            return None
        try:
            r = self.client.images.generate(model="dall-e-3", prompt=prompt, size=size, quality=quality, n=1)
            return r.data[0].url
        except Exception as e:
            st.error(f"Image generation failed: {e}")
            return None

    def text_to_speech(self, text, voice="alloy"):
        if not self.client:
            raise RuntimeError("No client")
        r = self.client.audio.speech.create(model="tts-1", voice=voice, input=text)
        return r.content

    def speech_to_text(self, audio_bytes):
        if not self.client:
            raise RuntimeError("No client")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name
        with open(tmp_path, "rb") as f:
            t = self.client.audio.transcriptions.create(model="whisper-1", file=f)
        os.unlink(tmp_path)
        return t.text


class AnthropicProvider(BaseProvider):
    def __init__(self, api_key):
        super().__init__(api_key=api_key)
        if HAS_ANTHROPIC and api_key:
            self.client = anthropic.Anthropic(api_key=api_key)

    def available(self):
        return HAS_ANTHROPIC and self.client is not None

    def chat(self, messages, temp=0.7, max_tokens=4096):
        if not self.client:
            return "❌ Anthropic client not initialized."
        try:
            system = ""
            claude_msgs = []
            for m in messages:
                if m.role == "system":
                    system = m.content
                else:
                    claude_msgs.append({"role": m.role, "content": m.content})
            r = self.client.messages.create(
                model=st.session_state.state.model,
                max_tokens=max_tokens,
                temperature=temp,
                system=system,
                messages=claude_msgs,
            )
            return r.content[0].text
        except Exception as e:
            return f"❌ Error: {str(e)}"

    def vision(self, img_b64, prompt, max_tokens=4096):
        if not self.client:
            return "❌ Client not ready"
        try:
            r = self.client.messages.create(
                model=st.session_state.state.model,
                max_tokens=max_tokens,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}},
                    ]
                }],
            )
            return r.content[0].text
        except Exception as e:
            return f"❌ Vision error: {str(e)}"


class OllamaProvider(BaseProvider):
    def __init__(self, base_url=OLLAMA_URL):
        super().__init__(base_url=base_url)
        self.base_url = base_url.rstrip("/")

    def available(self):
        try:
            return requests.get(f"{self.base_url}/api/tags", timeout=3).status_code == 200
        except:
            return False

    def chat(self, messages, temp=0.7, max_tokens=4096):
        try:
            payload = {
                "model": st.session_state.state.model,
                "messages": self._to_openai_msgs(messages),
                "stream": False,
                "options": {"temperature": temp, "num_predict": max_tokens},
            }
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "No response")
        except Exception as e:
            return f"❌ Ollama error: {str(e)}"

    def vision(self, img_b64, prompt, max_tokens=4096):
        try:
            payload = {
                "model": st.session_state.state.model,
                "messages": [{"role": "user", "content": prompt, "images": [img_b64]}],
                "stream": False,
            }
            r = requests.post(f"{self.base_url}/api/chat", json=payload, timeout=120)
            r.raise_for_status()
            return r.json().get("message", {}).get("content", "No response")
        except Exception as e:
            return f"❌ Vision error: {str(e)}"


# ═══════════════════════════════════════════════════════════════════════════════
# FILE PROCESSOR
# ═══════════════════════════════════════════════════════════════════════════════

class FileProcessor:
    SUPPORTED = {
        "text/plain": "txt",
        "application/pdf": "pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document": "docx",
        "text/csv": "csv",
        "image/png": "png",
        "image/jpeg": "jpg",
        "image/jpg": "jpg",
        "image/webp": "webp",
    }

    @staticmethod
    def process(file_obj):
        ftype = FileProcessor.SUPPORTED.get(file_obj.type, "unknown")
        result = {"name": file_obj.name, "type": ftype, "size": len(file_obj.getvalue()), "content": "", "preview": None, "is_image": False}
        try:
            if ftype == "txt":
                result["content"] = file_obj.getvalue().decode("utf-8")
            elif ftype == "pdf" and HAS_PDF:
                reader = PyPDF2.PdfReader(file_obj)
                result["content"] = "\n".join([p.extract_text() or "" for p in reader.pages])
            elif ftype == "docx" and HAS_DOCX:
                doc = Document(file_obj)
                result["content"] = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            elif ftype == "csv":
                df = pd.read_csv(file_obj)
                result["content"] = f"Shape: {df.shape}\n\n{df.describe().to_string()}\n\nHead:\n{df.head().to_string()}"
                result["preview"] = df.head(20)
            elif ftype in ("png", "jpg", "webp"):
                result["is_image"] = True
                result["preview"] = Image.open(file_obj)
                result["content"] = f"[Image: {file_obj.name}]"
            else:
                result["content"] = f"⚠️ Unsupported: {file_obj.type}"
        except Exception as e:
            result["content"] = f"❌ Error: {str(e)}"
        return result


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE & SPEECH SERVICES
# ═══════════════════════════════════════════════════════════════════════════════

class ImageService:
    @staticmethod
    def pollinations(prompt, width=1024, height=1024, seed=None):
        try:
            url = f"https://image.pollinations.ai/prompt/{requests.utils.quote(prompt)}?width={width}&height={height}&nologo=true"
            if seed: url += f"&seed={seed}"
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            return r.content
        except Exception as e:
            st.error(f"Pollinations error: {e}")
            return None

    @staticmethod
    def pil_to_b64(img):
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()


class SpeechService:
    @staticmethod
    def gtts(text):
        if not HAS_GTTS: return None
        try:
            tts = gTTS(text=text, lang="en", slow=False)
            fp = io.BytesIO()
            tts.write_to_fp(fp)
            fp.seek(0)
            return fp.read()
        except Exception as e:
            st.warning(f"gTTS failed: {e}")
            return None

    @staticmethod
    def local_stt(audio_bytes):
        if not HAS_SR: return None
        try:
            r = sr.Recognizer()
            with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as tmp:
                tmp.write(audio_bytes)
                tmp_path = tmp.name
            with sr.AudioFile(tmp_path) as source:
                audio = r.record(source)
            text = r.recognize_google(audio)
            os.unlink(tmp_path)
            return text
        except Exception as e:
            st.warning(f"STT failed: {e}")
            return None


# ═══════════════════════════════════════════════════════════════════════════════
# UI HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def get_provider():
    state = st.session_state.state
    if state.provider == Provider.OPENAI:
        return OpenAIProvider(api_key=st.session_state.get("openai_key", os.getenv("OPENAI_API_KEY", "")))
    elif state.provider == Provider.ANTHROPIC:
        return AnthropicProvider(api_key=st.session_state.get("anthropic_key", os.getenv("ANTHROPIC_API_KEY", "")))
    else:
        return OllamaProvider(base_url=st.session_state.get("ollama_url", OLLAMA_URL))


def add_msg(role, content, attachments=None, audio_b64=None, image_b64=None):
    msg = Message(role=role, content=content, attachments=attachments or [], audio_b64=audio_b64, image_b64=image_b64)
    st.session_state.state.messages.append(msg)
    if len(st.session_state.state.messages) > MAX_HISTORY:
        st.session_state.state.messages = st.session_state.state.messages[-MAX_HISTORY:]


def generate_speech(text):
    state = st.session_state.state
    if state.provider == Provider.OPENAI:
        p = get_provider()
        if isinstance(p, OpenAIProvider) and p.available():
            try:
                return p.text_to_speech(text, voice=state.voice)
            except:
                pass
    return SpeechService.gtts(text)


def transcribe(audio_bytes):
    state = st.session_state.state
    if state.provider == Provider.OPENAI:
        p = get_provider()
        if isinstance(p, OpenAIProvider) and p.available():
            try:
                return p.speech_to_text(audio_bytes)
            except:
                pass
    return SpeechService.local_stt(audio_bytes)


# ═══════════════════════════════════════════════════════════════════════════════
# CSS INJECTION
# ═══════════════════════════════════════════════════════════════════════════════

def inject_css():
    st.markdown("""
    <style>
        /* Global */
        .stApp { background: linear-gradient(135deg, #f5f7fa 0%, #e4e8f0 100%); }
        .main .block-container { padding-top: 1rem; padding-bottom: 1rem; max-width: 900px; }

        /* Header */
        .app-header {
            font-size: 2.8rem;
            font-weight: 800;
            background: linear-gradient(90deg, #667eea 0%, #764ba2 50%, #f093fb 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            text-align: center;
            margin-bottom: 0.2rem;
            letter-spacing: -1px;
        }
        .app-subtitle {
            text-align: center;
            color: #6b7280;
            font-size: 1.05rem;
            margin-bottom: 1.5rem;
        }

        /* Sidebar Glass */
        [data-testid="stSidebar"] {
            background: rgba(255, 255, 255, 0.85) !important;
            backdrop-filter: blur(20px) !important;
            border-right: 1px solid rgba(255,255,255,0.3) !important;
        }
        [data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

        /* Cards */
        .glass-card {
            background: rgba(255, 255, 255, 0.7);
            backdrop-filter: blur(10px);
            border-radius: 16px;
            padding: 1.2rem;
            border: 1px solid rgba(255,255,255,0.5);
            box-shadow: 0 8px 32px rgba(0,0,0,0.05);
            margin-bottom: 1rem;
        }
        .glass-card h3 { margin-top: 0; font-size: 1rem; color: #374151; }

        /* Chat */
        .chat-wrapper {
            background: rgba(255,255,255,0.6);
            border-radius: 20px;
            padding: 1rem;
            border: 1px solid rgba(255,255,255,0.6);
            box-shadow: 0 4px 24px rgba(0,0,0,0.04);
        }

        /* Input area */
        .input-glass {
            background: rgba(255,255,255,0.8);
            backdrop-filter: blur(12px);
            border-radius: 16px;
            padding: 1rem;
            border: 1px solid rgba(255,255,255,0.6);
            box-shadow: 0 4px 16px rgba(0,0,0,0.06);
            position: sticky;
            bottom: 0;
            z-index: 100;
        }

        /* Status badges */
        .badge {
            display: inline-flex;
            align-items: center;
            gap: 4px;
            padding: 3px 10px;
            border-radius: 20px;
            font-size: 0.7rem;
            font-weight: 600;
        }
        .badge-online { background: #dcfce7; color: #166534; }
        .badge-offline { background: #fee2e2; color: #991b1b; }
        .badge-free { background: #dbeafe; color: #1e40af; }

        /* Typing animation */
        @keyframes typing {
            0%, 100% { opacity: 0.3; }
            50% { opacity: 1; }
        }
        .typing-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            background: #667eea;
            border-radius: 50%;
            animation: typing 1.4s infinite;
            margin: 0 2px;
        }
        .typing-dot:nth-child(2) { animation-delay: 0.2s; }
        .typing-dot:nth-child(3) { animation-delay: 0.4s; }

        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: rgba(255,255,255,0.5);
            border-radius: 12px;
            padding: 4px;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 10px;
            padding: 8px 16px;
            font-weight: 600;
            font-size: 0.85rem;
        }
        .stTabs [aria-selected="true"] {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
            color: white !important;
        }

        /* Buttons */
        .stButton>button {
            border-radius: 10px;
            font-weight: 600;
            transition: all 0.2s;
        }
        .stButton>button:hover {
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(102, 126, 234, 0.3);
        }

        /* File uploader */
        [data-testid="stFileUploader"] {
            background: rgba(255,255,255,0.5);
            border-radius: 12px;
            padding: 0.5rem;
        }

        /* Audio player */
        audio { border-radius: 10px; width: 100%; }

        /* Scrollbar */
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #c7c7c7; border-radius: 3px; }
        ::-webkit-scrollbar-thumb:hover { background: #a0a0a0; }

        /* Image gallery */
        .img-gallery {
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
            gap: 1rem;
        }
        .img-card {
            border-radius: 12px;
            overflow: hidden;
            box-shadow: 0 4px 12px rgba(0,0,0,0.08);
            transition: transform 0.2s;
        }
        .img-card:hover { transform: scale(1.02); }

        /* Footer */
        .app-footer {
            text-align: center;
            color: #9ca3af;
            font-size: 0.8rem;
            margin-top: 2rem;
            padding: 1rem;
        }
    </style>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═══════════════════════════════════════════════════════════════════════════════

def render_sidebar():
    with st.sidebar:
        st.markdown("<div style='text-align:center; margin-bottom:1rem;'>", unsafe_allow_html=True)
        st.markdown("<h2 style='margin:0; font-size:1.5rem;'>🧠 Nexus AI</h2>", unsafe_allow_html=True)
        st.markdown("<p style='color:#6b7280; font-size:0.8rem; margin:0;'>Pro Multimodal Assistant</p>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        state = st.session_state.state

        # Provider Card
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>🎛️ AI Provider</h3>", unsafe_allow_html=True)

        provider_names = ["OpenAI", "Anthropic", "Ollama (Local)"]
        current_idx = 0 if state.provider == Provider.OPENAI else (1 if state.provider == Provider.ANTHROPIC else 2)
        selected = st.selectbox("Select Provider", provider_names, index=current_idx, label_visibility="collapsed")
        state.provider = Provider.OPENAI if selected == "OpenAI" else (Provider.ANTHROPIC if selected == "Anthropic" else Provider.OLLAMA)

        # API Key inputs
        if state.provider == Provider.OPENAI:
            st.session_state.openai_key = st.text_input(
                "OpenAI Key", type="password",
                value=st.session_state.get("openai_key", os.getenv("OPENAI_API_KEY", "")),
                placeholder="sk-..."
            )
            state.model = st.selectbox("Model", OPENAI_MODELS, index=0)
        elif state.provider == Provider.ANTHROPIC:
            st.session_state.anthropic_key = st.text_input(
                "Anthropic Key", type="password",
                value=st.session_state.get("anthropic_key", os.getenv("ANTHROPIC_API_KEY", "")),
                placeholder="sk-ant-..."
            )
            state.model = st.selectbox("Model", ANTHROPIC_MODELS, index=0)
        else:
            st.session_state.ollama_url = st.text_input("Ollama URL", value=OLLAMA_URL)
            state.model = st.selectbox("Model", OLLAMA_MODELS, index=0)

        # Connection status
        p = get_provider()
        if p.available():
            st.markdown("<span class='badge badge-online'>● Connected</span>", unsafe_allow_html=True)
        else:
            st.markdown("<span class='badge badge-offline'>● Offline</span>", unsafe_allow_html=True)

        st.markdown("</div>", unsafe_allow_html=True)

        # Voice Card
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>🎙️ Voice</h3>", unsafe_allow_html=True)
        state.tts = st.toggle("Text-to-Speech", value=state.tts)
        if state.tts and state.provider == Provider.OPENAI:
            voice_name = st.selectbox("Voice", list(VOICES.keys()), index=0)
            state.voice = VOICES[voice_name]
        state.stt = st.toggle("Speech-to-Text", value=state.stt)
        state.auto_speak = st.toggle("Auto-speak replies", value=state.auto_speak)
        st.markdown("</div>", unsafe_allow_html=True)

        # Image Gen Card
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>🎨 Image Generation</h3>", unsafe_allow_html=True)
        img_opt = st.radio("Provider", ["DALL-E 3 (OpenAI)", "Pollinations (Free)"], index=0)
        state.img_provider = "dalle" if "DALL-E" in img_opt else "pollinations"
        if state.img_provider == "pollinations":
            st.markdown("<span class='badge badge-free'>✓ No API key</span>", unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)

        # Temperature
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>🌡️ Temperature</h3>", unsafe_allow_html=True)
        state.temp = st.slider("Creativity", 0.0, 1.0, state.temp, 0.1, label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        # Actions
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>⚡ Actions</h3>", unsafe_allow_html=True)
        if st.button("🗑️ Clear Chat", use_container_width=True):
            state.messages = []
            st.toast("Chat cleared!", icon="🗑️")
            st.rerun()
        if st.button("💾 Export Chat", use_container_width=True):
            chat_json = json.dumps([m.to_dict() for m in state.messages], indent=2)
            st.download_button(
                "⬇️ Download JSON", chat_json,
                f"nexus_chat_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                "application/json",
                use_container_width=True
            )
        st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# CHAT TAB
# ═══════════════════════════════════════════════════════════════════════════════

def render_chat_tab():
    state = st.session_state.state

    # Chat history using native st.chat_message
    chat_container = st.container()
    with chat_container:
        if not state.messages:
            st.markdown("""
                <div style="text-align:center; padding:3rem 1rem; color:#9ca3af;">
                    <h3>👋 Welcome to Nexus AI</h3>
                    <p>Start chatting, upload files, or record voice messages.<br>
                    I can analyze documents, generate images, and understand photos.</p>
                </div>
            """, unsafe_allow_html=True)
        else:
            for msg in state.messages:
                if msg.role == "user":
                    with st.chat_message("user", avatar="👤"):
                        st.markdown(msg.content)
                        if msg.attachments:
                            for att in msg.attachments:
                                if att.get("is_image") and att.get("preview"):
                                    st.image(att["preview"], width=180, caption=att["name"])
                                elif att.get("preview") is not None and isinstance(att["preview"], pd.DataFrame):
                                    st.dataframe(att["preview"], use_container_width=True, height=200)
                        st.caption(f"{msg.timestamp}")
                elif msg.role == "assistant":
                    with st.chat_message("assistant", avatar="🧠"):
                        st.markdown(msg.content)
                        if msg.audio_b64:
                            st.audio(msg.audio_b64, format="audio/mp3")
                        if msg.image_b64:
                            st.image(msg.image_b64, use_container_width=True)
                        st.caption(f"Nexus AI • {msg.timestamp}")

    # Input area
    st.markdown("<div class='input-glass'>", unsafe_allow_html=True)

    # File attachment preview
    uploaded_files = st.file_uploader(
        "📎 Attach files",
        type=["pdf", "docx", "csv", "txt", "png", "jpg", "jpeg"],
        accept_multiple_files=True,
        key="chat_files",
        label_visibility="collapsed"
    )

    # Process attachments
    file_context = ""
    attachments = []
    if uploaded_files:
        cols = st.columns(min(len(uploaded_files), 4))
        for idx, file in enumerate(uploaded_files):
            proc = FileProcessor.process(file)
            attachments.append(proc)
            with cols[idx % 4]:
                if proc["is_image"]:
                    st.image(proc["preview"], width=100, caption=proc["name"])
                else:
                    st.success(f"📄 {proc['name']}")
            if not proc["is_image"]:
                file_context += f"\n\n--- File: {proc['name']} ---\n{proc['content'][:3000]}"

    # Chat input + audio
    input_cols = st.columns([1, 6, 1])

    with input_cols[0]:
        audio_input = None
        if state.stt:
            audio_input = st.audio_input("🎤", key="voice_input")

    with input_cols[1]:
        prompt = st.chat_input("Message Nexus AI...", key="chat_input")

    with input_cols[2]:
        if st.button("🎨", help="Generate Image Mode", key="img_mode_btn"):
            st.session_state.active_tab = "Image Gen"
            st.rerun()

    st.markdown("</div>", unsafe_allow_html=True)

    # Handle voice input
    if audio_input is not None:
        with st.status("🎙️ Transcribing audio...", expanded=False) as status:
            audio_bytes = audio_input.getvalue()
            transcript = transcribe(audio_bytes)
            if transcript:
                status.update(label=f"✅ Heard: {transcript}", state="complete")
                prompt = transcript
                st.toast(f"🎤 Transcribed: {transcript}", icon="🎙️")
            else:
                status.update(label="❌ Could not transcribe", state="error")
                st.toast("Transcription failed", icon="❌")

    # Handle text input
    if prompt:
        full_prompt = prompt
        if file_context:
            full_prompt += f"\n\n[Attached file context]{file_context}"

        add_msg("user", prompt, attachments=attachments)

        # Generate response
        with st.chat_message("assistant", avatar="🧠"):
            with st.status("🧠 Thinking...", expanded=False) as status:
                p = get_provider()
                if not p.available():
                    response = "❌ AI provider not connected. Please add your API key in the sidebar or start Ollama."
                    status.update(label="❌ Provider offline", state="error")
                else:
                    msgs = p._to_openai_msgs(state.messages)
                    response = p.chat(msgs, temp=state.temp, max_tokens=MAX_TOKENS)
                    status.update(label="✅ Response ready", state="complete")

            st.markdown(response)

            # TTS
            audio_b64 = None
            if state.tts and (state.auto_speak or len(response) < 600):
                with st.spinner("🔊 Generating speech..."):
                    audio_bytes = generate_speech(response)
                    if audio_bytes:
                        audio_b64 = f"data:audio/mp3;base64,{base64.b64encode(audio_bytes).decode()}"
                        st.audio(audio_b64, format="audio/mp3")

            st.caption(f"Nexus AI • {datetime.now().strftime('%H:%M')}")

        add_msg("assistant", response, audio_b64=audio_b64)
        st.rerun()


# ═══════════════════════════════════════════════════════════════════════════════
# IMAGE GENERATION TAB
# ═══════════════════════════════════════════════════════════════════════════════

def render_image_tab():
    state = st.session_state.state

    st.markdown("### 🎨 AI Image Studio")
    st.caption("Create stunning images from text descriptions")

    left, right = st.columns([3, 2])

    with left:
        with st.container():
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            prompt = st.text_area(
                "Prompt",
                placeholder="A futuristic cyberpunk city at sunset with neon lights reflecting on wet streets, highly detailed, 8k, cinematic lighting...",
                height=120,
                label_visibility="collapsed"
            )

            neg_prompt = st.text_input("Negative prompt (optional)", placeholder="blurry, low quality, distorted, ugly")

            c1, c2, c3 = st.columns(3)
            with c1:
                size = st.selectbox("Size", IMAGE_SIZES, index=0)
            with c2:
                if state.img_provider == "dalle":
                    quality = st.selectbox("Quality", IMAGE_QUALITIES, index=0)
                else:
                    quality = "standard"
                    st.selectbox("Quality", ["standard"], disabled=True)
            with c3:
                seed = st.number_input("Seed", 0, 999999, 42)

            if st.button("🎨 Generate", type="primary", use_container_width=True):
                if not prompt.strip():
                    st.error("Please enter a prompt")
                else:
                    with st.status("🎨 Generating your masterpiece...", expanded=True) as status:
                        if state.img_provider == "dalle":
                            p = get_provider()
                            if isinstance(p, OpenAIProvider) and p.available():
                                img_url = p.generate_image(prompt, size=size, quality=quality)
                                if img_url:
                                    status.update(label="✅ Image generated!", state="complete")
                                    st.session_state.last_generated_image = img_url
                                    st.session_state.last_prompt = prompt
                                    st.toast("Image generated!", icon="🎨")
                                else:
                                    status.update(label="❌ Generation failed", state="error")
                            else:
                                status.update(label="❌ OpenAI not available", state="error")
                                st.info("Switch to Pollinations in the sidebar for free generation.")
                        else:
                            w, h = map(int, size.split("x"))
                            img_data = ImageService.pollinations(prompt, width=w, height=h, seed=seed)
                            if img_data:
                                status.update(label="✅ Image generated!", state="complete")
                                st.session_state.last_generated_image = img_data
                                st.session_state.last_prompt = prompt
                                st.session_state.last_is_bytes = True
                                st.toast("Image generated!", icon="🎨")
                            else:
                                status.update(label="❌ Generation failed", state="error")

            st.markdown("</div>", unsafe_allow_html=True)

        # Display generated image
        if "last_generated_image" in st.session_state:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<h3>✨ Result</h3>", unsafe_allow_html=True)
            if st.session_state.get("last_is_bytes"):
                st.image(st.session_state.last_generated_image, use_container_width=True, caption=st.session_state.get("last_prompt", ""))
                st.download_button(
                    "⬇️ Download PNG",
                    st.session_state.last_generated_image,
                    f"nexus_{st.session_state.get('last_prompt', 'image')[:20].replace(' ', '_')}.png",
                    "image/png",
                    use_container_width=True
                )
            else:
                st.image(st.session_state.last_generated_image, use_container_width=True, caption=st.session_state.get("last_prompt", ""))
                st.markdown(f"[Open Image]({st.session_state.last_generated_image})")
            st.markdown("</div>", unsafe_allow_html=True)

    with right:
        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>💡 Prompt Tips</h3>", unsafe_allow_html=True)
        tips = [
            ("🎨 Style", "digital art, oil painting, photorealistic, anime, 3D render, watercolor"),
            ("💡 Lighting", "golden hour, studio lighting, neon, volumetric, cinematic"),
            ("📐 Composition", "wide angle, macro, aerial, portrait, bokeh, rule of thirds"),
            ("✨ Quality", "highly detailed, 8k, masterpiece, trending on artstation, sharp focus"),
            ("🎭 Mood", "serene, dramatic, mysterious, joyful, melancholic, epic"),
        ]
        for icon_title, examples in tips:
            with st.expander(icon_title):
                st.caption(examples)
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>🎯 Examples</h3>", unsafe_allow_html=True)
        examples = [
            "A serene Japanese garden with cherry blossoms, Studio Ghibli style, soft morning light",
            "Cyberpunk street market at night, rain reflections, neon signs, photorealistic",
            "Astronaut riding a horse on Mars, cinematic, highly detailed, 8k",
        ]
        for ex in examples:
            if st.button(ex[:50] + "...", key=f"ex_{hash(ex)}", use_container_width=True):
                st.session_state.image_prompt_preset = ex
                st.rerun()
        st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# VISION TAB
# ═══════════════════════════════════════════════════════════════════════════════

def render_vision_tab():
    state = st.session_state.state

    st.markdown("### 👁️ Vision Analysis")
    st.caption("Upload any image and ask questions about it")

    vision_file = st.file_uploader("Drop an image here", type=["png", "jpg", "jpeg", "webp"], key="vision_uploader")

    if vision_file:
        img = Image.open(vision_file)
        c1, c2 = st.columns([1, 1])

        with c1:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.image(img, use_container_width=True, caption=vision_file.name)
            st.markdown("</div>", unsafe_allow_html=True)

        with c2:
            st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
            st.markdown("<h3>🔍 Ask about this image</h3>", unsafe_allow_html=True)

            quick_questions = [
                "Describe this image in detail",
                "Extract all text from this image",
                "What are the main objects and their colors?",
                "Summarize what this chart/graph shows",
                "Is there anything unusual or noteworthy?",
            ]
            selected_q = st.selectbox("Quick questions", ["Custom..."] + quick_questions)

            if selected_q == "Custom...":
                vision_prompt = st.text_area("Your question", "Describe this image in detail.", height=80)
            else:
                vision_prompt = selected_q

            if st.button("🔍 Analyze", type="primary", use_container_width=True):
                p = get_provider()
                if not p.available():
                    st.error("Provider not available")
                elif state.provider not in (Provider.OPENAI, Provider.OLLAMA):
                    st.warning("Vision requires OpenAI or Ollama (llava). Switch in the sidebar.")
                else:
                    with st.status("👁️ Analyzing image...", expanded=True) as status:
                        img_b64 = ImageService.pil_to_b64(img)
                        result = p.vision(img_b64, vision_prompt, max_tokens=MAX_TOKENS)
                        status.update(label="✅ Analysis complete", state="complete")

                    st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
                    st.markdown("<h3>📋 Result</h3>", unsafe_allow_html=True)
                    st.markdown(result)
                    st.markdown("</div>", unsafe_allow_html=True)

                    # Add to chat history
                    add_msg("user", f"[Vision] {vision_prompt} (Image: {vision_file.name})")
                    add_msg("assistant", result)
            st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("📤 Upload an image to begin analysis")

        # Supported types showcase
        cols = st.columns(4)
        with cols[0]:
            st.markdown("<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("📊 Charts")
            st.caption("Extract data from graphs")
            st.markdown("</div>", unsafe_allow_html=True)
        with cols[1]:
            st.markdown("<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("📝 Documents")
            st.caption("OCR + comprehension")
            st.markdown("</div>", unsafe_allow_html=True)
        with cols[2]:
            st.markdown("<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("🖼️ Photos")
            st.caption("Scene description")
            st.markdown("</div>", unsafe_allow_html=True)
        with cols[3]:
            st.markdown("<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
            st.markdown("🔬 Screenshots")
            st.caption("UI analysis, debugging")
            st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# FILE ANALYSIS TAB
# ═══════════════════════════════════════════════════════════════════════════════

def render_file_tab():
    state = st.session_state.state

    st.markdown("### 📁 Document Intelligence")
    st.caption("Deep analysis of PDFs, Word docs, CSVs, and text files")

    analysis_file = st.file_uploader("Upload document", type=["pdf", "docx", "csv", "txt"], key="analysis_uploader")

    if analysis_file:
        proc = FileProcessor.process(analysis_file)

        st.markdown(f"<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown(f"<h3>📄 {proc['name']}</h3>", unsafe_allow_html=True)
        st.markdown(f"<p>Type: <code>{proc['type'].upper()}</code> | Size: <code>{proc['size']:,} bytes</code></p>", unsafe_allow_html=True)

        if proc.get("preview") is not None and isinstance(proc["preview"], pd.DataFrame):
            st.dataframe(proc["preview"], use_container_width=True, height=250)

        with st.expander("View extracted text"):
            st.text_area("Content", proc["content"][:5000], height=250, label_visibility="collapsed")
        st.markdown("</div>", unsafe_allow_html=True)

        st.markdown("<div class='glass-card'>", unsafe_allow_html=True)
        st.markdown("<h3>🧠 Analysis</h3>", unsafe_allow_html=True)

        analysis_types = {
            "Summarize": "Provide a concise summary of the key points in this document.",
            "Extract Key Points": "Extract the 5-10 most important points from this document as bullet points.",
            "Answer Question": "Answer the following question based on the document:",
            "Find Insights": "Analyze this document for insights, patterns, and actionable recommendations.",
            "Translate": "Translate the key content of this document to English (if not already) or summarize in simple terms.",
        }

        analysis_type = st.selectbox("Analysis type", list(analysis_types.keys()))

        question = ""
        if analysis_type == "Answer Question":
            question = st.text_input("Your question", placeholder="What is the main conclusion?")

        if st.button("🧠 Analyze", type="primary", use_container_width=True):
            with st.status("📖 Reading and analyzing document...", expanded=True) as status:
                p = get_provider()
                if not p.available():
                    status.update(label="❌ Provider offline", state="error")
                    st.error("AI provider not available")
                else:
                    task = analysis_types[analysis_type]
                    if question:
                        task += f" {question}"

                    prompt = f"""You are an expert document analyst. {task}

Document:
{proc['content'][:8000]}

Provide a structured, detailed response."""

                    result = p.chat([{"role": "user", "content": prompt}], temp=0.3, max_tokens=MAX_TOKENS)
                    status.update(label="✅ Analysis complete", state="complete")

            st.markdown("<div class='glass-card' style='background:rgba(102,126,234,0.05);'>", unsafe_allow_html=True)
            st.markdown(result)
            st.markdown("</div>", unsafe_allow_html=True)

            add_msg("user", f"[File Analysis] {proc['name']}: {analysis_type}")
            add_msg("assistant", result)
        st.markdown("</div>", unsafe_allow_html=True)
    else:
        st.info("📤 Upload a PDF, Word document, CSV, or text file to analyze")

        cols = st.columns(4)
        for idx, (icon, title, desc) in enumerate([
            ("📄", "PDF Reports", "Extract insights from research papers"),
            ("📊", "CSV Data", "Statistical analysis + summaries"),
            ("📝", "Word Docs", "Contract review, notes extraction"),
            ("📜", "Text Files", "Code, logs, transcripts"),
        ]):
            with cols[idx]:
                st.markdown(f"<div class='glass-card' style='text-align:center;'>", unsafe_allow_html=True)
                st.markdown(f"<h4>{icon} {title}</h4>", unsafe_allow_html=True)
                st.caption(desc)
                st.markdown("</div>", unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    st.set_page_config(
        page_title="Nexus AI Pro",
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_css()

    if "state" not in st.session_state:
        st.session_state.state = AppState()

    render_sidebar()

    # Header
    st.markdown("<div class='app-header'>🧠 Nexus AI</div>", unsafe_allow_html=True)
    st.markdown("<div class='app-subtitle'>Chat • Vision • Voice • Files • Images</div>", unsafe_allow_html=True)

    # Tabs
    tabs = st.tabs(["💬 Chat", "🎨 Image Gen", "👁️ Vision", "📁 Files"])

    with tabs[0]:
        render_chat_tab()
    with tabs[1]:
        render_image_tab()
    with tabs[2]:
        render_vision_tab()
    with tabs[3]:
        render_file_tab()

    # Footer
    st.markdown("<div class='app-footer'>Built with Streamlit • OpenAI • Anthropic • Ollama • Pollinations</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()
