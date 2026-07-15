import logging
import os
import re
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import bcrypt
import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from supabase import Client, create_client

# ──────────────────────────────────────────────
# 경로 및 환경 변수
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_PATH = PROJECT_ROOT / ".env"
LOGO_PATH = PROJECT_ROOT / "logo.png"

load_dotenv(dotenv_path=ENV_PATH)

MODEL_NAME = "gpt-4o-mini"
CHATBOT_NAME = "ENA RAG 챗봇"
EMBEDDING_MODEL = "text-embedding-3-small"
VECTOR_BATCH_SIZE = 10
USER_TABLE = "user"

ANSWER_FORMAT_INSTRUCTION = """
답변은 반드시 헤딩(# ## ###)을 사용하여 구조화하세요.
주요 주제는 # (H1)로, 세부 내용은 ## (H2)로, 구체적 설명은 ### (H3)로 구분하세요.
답변은 서술형으로 작성하되 존대말을 사용하세요.
완전한 문장으로 서술하세요.
구분선(---, ===, ___) 사용 금지.
취소선(~~텍스트~~) 사용 금지.
참조 표시나 출처 문구 사용 금지.
"""

WEB_SEARCH_INSTRUCTION = (
    "당신은 친절한 AI 어시스턴트입니다. "
    + ANSWER_FORMAT_INSTRUCTION
    + " 최신 웹 정보를 바탕으로 정확하게 답변하세요."
)

RAG_SYSTEM_PROMPT = (
    "너는 매우 친절한 선생님이야. 답변은 매우 쉽게 중학생 레벨에서 이해할 수 있도록 해줘. "
    "그러나 내용은 생략하는 것 없이 모두 답을 해줘. 모르면 모른다고 답해줘. 말투는 존대말 한글로 해줘. "
    + ANSWER_FORMAT_INSTRUCTION
)

DIRECT_LLM_SYSTEM_PROMPT = (
    "당신은 친절하고 유능한 AI 어시스턴트입니다. "
    + ANSWER_FORMAT_INSTRUCTION
)

FOLLOW_UP_SYSTEM_PROMPT = (
    "사용자와 AI의 대화를 바탕으로, 사용자가 이어서 물어볼 만한 질문 3개를 생성하세요. "
    "각 질문은 한 줄로 작성하고, 번호 없이 질문만 줄바꿈으로 구분하세요. "
    "질문만 출력하고 다른 설명은 하지 마세요."
)

TITLE_SYSTEM_PROMPT = (
    "다음 질문과 답변을 바탕으로 대화 세션 제목을 한글로 짧게 만들어 주세요. "
    "제목만 출력하고, 따옴표나 설명은 붙이지 마세요. 최대 30자."
)


# ──────────────────────────────────────────────
# 로깅 설정
# ──────────────────────────────────────────────
def setup_logging() -> logging.Logger:
    logger = logging.getLogger("multiusers_chatbot")
    logger.setLevel(logging.WARNING)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.WARNING)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Streamlit Cloud 등 읽기 전용 환경에서는 파일 로그를 건너뛴다.
    log_candidates = [
        PROJECT_ROOT / "logs",
        Path(tempfile.gettempdir()) / "ktena_logs",
    ]
    for log_dir in log_candidates:
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
            log_file = log_dir / f"multiusers_{datetime.now().strftime('%Y%m%d')}.log"
            file_handler = logging.FileHandler(log_file, encoding="utf-8")
            file_handler.setLevel(logging.WARNING)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            break
        except (OSError, PermissionError):
            continue

    logger.propagate = False

    for noisy_logger in (
        "httpx",
        "httpcore",
        "urllib3",
        "openai",
        "langchain",
        "langchain_openai",
        "supabase",
    ):
        logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    return logger


LOGGER = setup_logging()


# ──────────────────────────────────────────────
# 시크릿 / 환경변수 로딩
# ──────────────────────────────────────────────
def get_secret(key: str) -> str:
    """우선순위: st.secrets → .env / os.getenv"""
    try:
        if hasattr(st, "secrets") and key in st.secrets:
            value = st.secrets.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
    except Exception:
        pass
    return (os.getenv(key) or "").strip()


def load_api_keys() -> dict[str, str]:
    return {
        "OPENAI_API_KEY": get_secret("OPENAI_API_KEY"),
        "SUPABASE_URL": get_secret("SUPABASE_URL"),
        "SUPABASE_ANON_KEY": get_secret("SUPABASE_ANON_KEY"),
    }


def missing_keys_message(keys: dict[str, str]) -> list[str]:
    missing: list[str] = []
    for name, value in keys.items():
        if not value:
            missing.append(name)
    return missing


# ──────────────────────────────────────────────
# 유틸리티
# ──────────────────────────────────────────────
def remove_separators(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"~~(.+?)~~", r"\1", text, flags=re.DOTALL)
    cleaned = re.sub(r"^[\-\=_]{3,}\s*$", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def format_memory_context(memory: list[dict[str, str]], limit: int = 50) -> str:
    recent = memory[-limit:]
    lines: list[str] = []
    for item in recent:
        role = "사용자" if item["role"] == "user" else "어시스턴트"
        lines.append(f"{role}: {item['content']}")
    return "\n".join(lines)


def extract_response_text(response: Any) -> str:
    texts: list[str] = []
    output = getattr(response, "output", None) or []
    for item in output:
        if getattr(item, "type", None) != "message":
            continue
        content = getattr(item, "content", None) or []
        for block in content:
            block_type = getattr(block, "type", None)
            if block_type == "output_text":
                text = getattr(block, "text", "")
                if text:
                    texts.append(text)
            elif block_type == "refusal":
                refusal = getattr(block, "refusal", "")
                if refusal:
                    texts.append(refusal)

    if texts:
        return remove_separators("\n\n".join(texts))

    fallback = getattr(response, "output_text", None)
    if fallback:
        return remove_separators(str(fallback))
    return "응답을 생성하지 못했습니다."


def append_follow_up_section(answer: str, follow_up_questions: list[str]) -> str:
    section_lines = ["### 💡 다음에 물어볼 수 있는 질문들"]
    for idx, question in enumerate(follow_up_questions[:3], start=1):
        section_lines.append(f"{idx}. {question.strip()}")
    return f"{answer.rstrip()}\n\n" + "\n".join(section_lines)


def parse_follow_up_questions(raw_text: str) -> list[str]:
    questions: list[str] = []
    for line in raw_text.splitlines():
        cleaned = re.sub(r"^\d+[\.\)]\s*", "", line.strip())
        if cleaned:
            questions.append(cleaned)
    return questions[:3]


def hash_password(password: str) -> str:
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(password: str, password_hash: str) -> bool:
    try:
        return bcrypt.checkpw(
            password.encode("utf-8"),
            password_hash.encode("utf-8"),
        )
    except Exception:
        return False


def get_supabase_client(keys: dict[str, str]) -> Client | None:
    url = keys.get("SUPABASE_URL") or ""
    anon = keys.get("SUPABASE_ANON_KEY") or ""
    if not url or not anon:
        return None
    try:
        return create_client(url, anon)
    except Exception as exc:
        LOGGER.error("Supabase 클라이언트 생성 실패: %s", exc)
        return None


def get_embeddings(openai_api_key: str) -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        openai_api_key=openai_api_key,
    )


def get_llm(openai_api_key: str, temperature: float = 0.7) -> ChatOpenAI:
    return ChatOpenAI(
        model=MODEL_NAME,
        temperature=temperature,
        openai_api_key=openai_api_key,
    )


def require_user_id() -> str | None:
    return st.session_state.get("user_id")


# ──────────────────────────────────────────────
# 사용자 인증 (user 테이블)
# ──────────────────────────────────────────────
def signup_user(
    client: Client,
    login_id: str,
    password: str,
    display_name: str = "",
) -> tuple[bool, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요."
    if len(password) < 4:
        return False, "비밀번호는 4자 이상이어야 합니다."

    existing = (
        client.table(USER_TABLE)
        .select("id")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if existing.data:
        return False, "이미 사용 중인 아이디입니다."

    payload = {
        "login_id": login_id,
        "password_hash": hash_password(password),
        "display_name": display_name.strip() or login_id,
    }
    result = client.table(USER_TABLE).insert(payload).execute()
    if not result.data:
        return False, "회원가입에 실패했습니다."
    return True, "회원가입이 완료되었습니다. 로그인해 주세요."


def login_user(client: Client, login_id: str, password: str) -> tuple[bool, str]:
    login_id = login_id.strip()
    if not login_id or not password:
        return False, "아이디와 비밀번호를 입력해 주세요."

    result = (
        client.table(USER_TABLE)
        .select("id, login_id, password_hash, display_name")
        .eq("login_id", login_id)
        .limit(1)
        .execute()
    )
    if not result.data:
        return False, "아이디 또는 비밀번호가 올바르지 않습니다."

    row = result.data[0]
    if not verify_password(password, row["password_hash"]):
        return False, "아이디 또는 비밀번호가 올바르지 않습니다."

    st.session_state.user_id = row["id"]
    st.session_state.login_id = row["login_id"]
    st.session_state.display_name = row.get("display_name") or row["login_id"]
    st.session_state.authenticated = True
    st.session_state.sessions_loaded = False
    return True, f"{st.session_state.display_name}님, 환영합니다."


def logout_user() -> None:
    reset_screen()
    st.session_state.authenticated = False
    st.session_state.user_id = None
    st.session_state.login_id = None
    st.session_state.display_name = None
    st.session_state.sessions_loaded = False
    st.session_state.session_options = []


# ──────────────────────────────────────────────
# Supabase 세션 / 메시지 / 벡터 (항상 user_id 필터)
# ──────────────────────────────────────────────
def fetch_sessions(client: Client, user_id: str) -> list[dict[str, Any]]:
    result = (
        client.table("chat_sessions")
        .select("id, title, created_at, updated_at")
        .eq("user_id", user_id)
        .order("updated_at", desc=True)
        .execute()
    )
    return result.data or []


def create_session(client: Client, user_id: str, title: str = "새 대화") -> str | None:
    result = (
        client.table("chat_sessions")
        .insert({"title": title, "user_id": user_id})
        .execute()
    )
    if result.data:
        return result.data[0]["id"]
    return None


def update_session_title(client: Client, user_id: str, session_id: str, title: str) -> None:
    (
        client.table("chat_sessions")
        .update({"title": title})
        .eq("id", session_id)
        .eq("user_id", user_id)
        .execute()
    )


def delete_session(client: Client, user_id: str, session_id: str) -> None:
    (
        client.table("chat_sessions")
        .delete()
        .eq("id", session_id)
        .eq("user_id", user_id)
        .execute()
    )


def save_messages(
    client: Client,
    user_id: str,
    session_id: str,
    messages: list[dict[str, str]],
) -> None:
    (
        client.table("chat_messages")
        .delete()
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .execute()
    )
    if not messages:
        return
    rows = [
        {
            "session_id": session_id,
            "user_id": user_id,
            "role": msg["role"],
            "content": msg["content"],
        }
        for msg in messages
    ]
    client.table("chat_messages").insert(rows).execute()


def load_messages(client: Client, user_id: str, session_id: str) -> list[dict[str, str]]:
    result = (
        client.table("chat_messages")
        .select("role, content")
        .eq("session_id", session_id)
        .eq("user_id", user_id)
        .order("created_at")
        .execute()
    )
    return [
        {"role": row["role"], "content": row["content"]}
        for row in (result.data or [])
    ]


def list_vector_file_names(
    client: Client,
    user_id: str,
    session_id: str | None = None,
) -> list[str]:
    query = (
        client.table("vector_documents")
        .select("file_name")
        .eq("user_id", user_id)
    )
    if session_id:
        query = query.eq("session_id", session_id)
    result = query.execute()
    names = sorted({row["file_name"] for row in (result.data or []) if row.get("file_name")})
    return names


def init_vector_store_for_search(
    client: Client,
    openai_api_key: str,
) -> SupabaseVectorStore | None:
    if not openai_api_key:
        return None
    try:
        return SupabaseVectorStore(
            client=client,
            embedding=get_embeddings(openai_api_key),
            table_name="vector_documents",
            query_name="match_vector_documents",
        )
    except Exception as exc:
        LOGGER.warning("SupabaseVectorStore 초기화 실패: %s", exc)
        return None


def insert_documents_direct(
    client: Client,
    openai_api_key: str,
    docs: list[Document],
    user_id: str,
    session_id: str,
    file_name: str,
) -> None:
    embeddings = get_embeddings(openai_api_key)
    texts = [doc.page_content for doc in docs]
    vectors = embeddings.embed_documents(texts)

    rows: list[dict[str, Any]] = []
    for doc, vector in zip(docs, vectors):
        metadata = dict(doc.metadata or {})
        metadata["file_name"] = file_name
        metadata["session_id"] = session_id
        metadata["user_id"] = user_id
        rows.append(
            {
                "content": doc.page_content,
                "metadata": metadata,
                "embedding": vector,
                "file_name": file_name,
                "session_id": session_id,
                "user_id": user_id,
            }
        )

    for start in range(0, len(rows), VECTOR_BATCH_SIZE):
        batch = rows[start : start + VECTOR_BATCH_SIZE]
        client.table("vector_documents").insert(batch).execute()


def copy_vectors_to_session(
    client: Client,
    user_id: str,
    source_session_id: str,
    target_session_id: str,
) -> None:
    result = (
        client.table("vector_documents")
        .select("content, metadata, embedding, file_name")
        .eq("session_id", source_session_id)
        .eq("user_id", user_id)
        .execute()
    )
    rows = result.data or []
    if not rows:
        return

    payload = []
    for row in rows:
        metadata = dict(row.get("metadata") or {})
        metadata["session_id"] = target_session_id
        metadata["user_id"] = user_id
        payload.append(
            {
                "content": row["content"],
                "metadata": metadata,
                "embedding": row["embedding"],
                "file_name": row["file_name"],
                "session_id": target_session_id,
                "user_id": user_id,
            }
        )

    for start in range(0, len(payload), VECTOR_BATCH_SIZE):
        client.table("vector_documents").insert(
            payload[start : start + VECTOR_BATCH_SIZE]
        ).execute()


def retrieve_documents(
    client: Client,
    openai_api_key: str,
    query: str,
    user_id: str,
    session_id: str | None,
    k: int = 10,
) -> list[Document]:
    if not openai_api_key:
        return []

    embeddings = get_embeddings(openai_api_key)
    query_embedding = embeddings.embed_query(query)

    try:
        result = client.rpc(
            "match_vector_documents",
            {
                "query_embedding": query_embedding,
                "match_count": k,
                "filter_session_id": session_id,
                "filter_user_id": user_id,
            },
        ).execute()
        docs: list[Document] = []
        for row in result.data or []:
            metadata = dict(row.get("metadata") or {})
            if row.get("file_name"):
                metadata["file_name"] = row["file_name"]
            if row.get("session_id"):
                metadata["session_id"] = row["session_id"]
            if row.get("user_id"):
                metadata["user_id"] = row["user_id"]
            docs.append(
                Document(
                    page_content=row.get("content") or "",
                    metadata=metadata,
                )
            )
        return docs
    except Exception as exc:
        LOGGER.warning("RPC 검색 실패, 폴백 사용: %s", exc)

    try:
        store = init_vector_store_for_search(client, openai_api_key)
        if store is None:
            return []
        docs = store.similarity_search(query, k=max(k * 3, 10))
        filtered = []
        for doc in docs:
            meta = doc.metadata or {}
            if str(meta.get("user_id", "")) != str(user_id):
                continue
            if session_id and str(meta.get("session_id", "")) != str(session_id):
                continue
            filtered.append(doc)
        return filtered[:k]
    except Exception as fallback_exc:
        LOGGER.error("폴백 검색도 실패: %s", fallback_exc)
        return []


def ensure_session_id(
    client: Client,
    user_id: str,
    title: str = "새 대화",
) -> str | None:
    if st.session_state.current_session_id:
        return st.session_state.current_session_id
    session_id = create_session(client, user_id, title=title)
    if session_id:
        st.session_state.current_session_id = session_id
        st.session_state.session_title = title
        refresh_session_options(client, user_id)
    return session_id


def generate_session_title(openai_api_key: str, user_query: str, answer: str) -> str:
    try:
        llm = get_llm(openai_api_key, temperature=0.3)
        messages = [
            SystemMessage(content=TITLE_SYSTEM_PROMPT),
            HumanMessage(
                content=f"질문: {user_query[:500]}\n\n답변: {answer[:800]}"
            ),
        ]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        title = remove_separators(str(content)).splitlines()[0].strip().strip("\"'")
        return title[:30] if title else "새 대화"
    except Exception as exc:
        LOGGER.warning("세션 제목 생성 실패: %s", exc)
        return (user_query[:20] + "...") if len(user_query) > 20 else (user_query or "새 대화")


def auto_save_session(client: Client | None, openai_api_key: str) -> None:
    if client is None:
        return
    user_id = require_user_id()
    if not user_id:
        return
    try:
        session_id = ensure_session_id(client, user_id)
        if not session_id:
            return

        if (
            st.session_state.chat_history
            and st.session_state.session_title in ("새 대화", "임시 세션", "")
        ):
            first_user = next(
                (m["content"] for m in st.session_state.chat_history if m["role"] == "user"),
                "",
            )
            first_assistant = next(
                (
                    m["content"]
                    for m in st.session_state.chat_history
                    if m["role"] == "assistant"
                ),
                "",
            )
            if first_user and first_assistant:
                title = generate_session_title(openai_api_key, first_user, first_assistant)
                update_session_title(client, user_id, session_id, title)
                st.session_state.session_title = title

        save_messages(client, user_id, session_id, st.session_state.chat_history)
        (
            client.table("chat_sessions")
            .update({"updated_at": datetime.utcnow().isoformat()})
            .eq("id", session_id)
            .eq("user_id", user_id)
            .execute()
        )
        refresh_session_options(client, user_id)
    except Exception as exc:
        LOGGER.error("자동 저장 실패: %s", exc)


def insert_session_snapshot(
    client: Client,
    openai_api_key: str,
) -> tuple[bool, str]:
    user_id = require_user_id()
    if not user_id:
        return False, "로그인이 필요합니다."

    if not st.session_state.chat_history and not st.session_state.processed_files:
        return False, "저장할 대화 또는 문서가 없습니다."

    first_user = next(
        (m["content"] for m in st.session_state.chat_history if m["role"] == "user"),
        "",
    )
    first_assistant = next(
        (m["content"] for m in st.session_state.chat_history if m["role"] == "assistant"),
        "",
    )
    if first_user and first_assistant:
        title = generate_session_title(openai_api_key, first_user, first_assistant)
    elif first_user:
        title = first_user[:30]
    else:
        title = "문서 세션"

    new_id = create_session(client, user_id, title=title)
    if not new_id:
        return False, "세션 생성에 실패했습니다."

    save_messages(client, user_id, new_id, st.session_state.chat_history)

    source_id = st.session_state.current_session_id
    if source_id:
        copy_vectors_to_session(client, user_id, source_id, new_id)
    elif st.session_state.pending_docs:
        for file_name, docs in st.session_state.pending_docs.items():
            insert_documents_direct(
                client, openai_api_key, docs, user_id, new_id, file_name
            )
        st.session_state.pending_docs = {}

    st.session_state.current_session_id = new_id
    st.session_state.session_title = title
    st.session_state.has_vector_store = True
    refresh_session_options(client, user_id)
    return True, f"세션 '{title}'이(가) 저장되었습니다."


def load_session(client: Client, user_id: str, session_id: str) -> tuple[bool, str]:
    try:
        session_rows = (
            client.table("chat_sessions")
            .select("id, title")
            .eq("id", session_id)
            .eq("user_id", user_id)
            .limit(1)
            .execute()
        )
        if not session_rows.data:
            return False, "선택한 세션을 찾을 수 없습니다."

        title = session_rows.data[0]["title"]
        messages = load_messages(client, user_id, session_id)
        file_names = list_vector_file_names(client, user_id, session_id)

        st.session_state.current_session_id = session_id
        st.session_state.session_title = title
        st.session_state.chat_history = messages
        st.session_state.conversation_memory = list(messages[-50:])
        st.session_state.processed_files = file_names
        st.session_state.has_vector_store = bool(file_names)
        st.session_state.pending_docs = {}
        st.session_state.previous_response_id = None
        st.session_state.selected_session_id = session_id
        return True, f"세션 '{title}'을(를) 불러왔습니다."
    except Exception as exc:
        LOGGER.error("세션 로드 실패: %s", exc)
        return False, "세션 로드 중 오류가 발생했습니다."


def refresh_session_options(client: Client | None, user_id: str | None) -> None:
    if client is None or not user_id:
        st.session_state.session_options = []
        return
    try:
        st.session_state.session_options = fetch_sessions(client, user_id)
    except Exception as exc:
        LOGGER.error("세션 목록 조회 실패: %s", exc)
        st.session_state.session_options = []


# ──────────────────────────────────────────────
# PDF / RAG / LLM
# ──────────────────────────────────────────────
def process_pdf_files(
    client: Client,
    openai_api_key: str,
    uploaded_files: list[Any],
) -> tuple[list[str], str | None]:
    if not openai_api_key:
        return [], "OPENAI_API_KEY가 설정되지 않았습니다."

    user_id = require_user_id()
    if not user_id:
        return [], "로그인이 필요합니다."

    session_id = ensure_session_id(client, user_id, title="임시 세션")
    if not session_id:
        return [], "세션을 생성하지 못해 문서를 저장할 수 없습니다."

    processed_names: list[str] = []
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)

    for uploaded_file in uploaded_files:
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                tmp.write(uploaded_file.getvalue())
                tmp_path = tmp.name

            loader = PyPDFLoader(tmp_path)
            docs = loader.load()
            if not docs:
                return [], f"'{uploaded_file.name}'에서 텍스트를 추출하지 못했습니다."

            file_name = uploaded_file.name or f"document_{uuid.uuid4().hex[:8]}.pdf"
            for doc in docs:
                doc.metadata = dict(doc.metadata or {})
                doc.metadata["file_name"] = file_name
                doc.metadata["session_id"] = session_id
                doc.metadata["user_id"] = user_id

            chunks = splitter.split_documents(docs)
            for chunk in chunks:
                chunk.metadata = dict(chunk.metadata or {})
                chunk.metadata["file_name"] = file_name
                chunk.metadata["session_id"] = session_id
                chunk.metadata["user_id"] = user_id

            insert_documents_direct(
                client, openai_api_key, chunks, user_id, session_id, file_name
            )
            processed_names.append(file_name)
        except Exception as exc:
            LOGGER.error("PDF 처리 실패 (%s): %s", uploaded_file.name, exc)
            return [], f"'{uploaded_file.name}' 파일 처리 중 오류가 발생했습니다: {exc}"
        finally:
            if tmp_path and os.path.exists(tmp_path):
                os.unlink(tmp_path)

    st.session_state.vector_store = init_vector_store_for_search(client, openai_api_key)
    st.session_state.has_vector_store = True
    return processed_names, None


def generate_follow_up_questions(llm: Any, user_query: str, answer: str) -> list[str]:
    try:
        messages = [
            SystemMessage(content=FOLLOW_UP_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"사용자 질문:\n{user_query}\n\n"
                    f"AI 답변:\n{answer}\n\n"
                    "위 대화를 바탕으로 후속 질문 3개를 생성하세요."
                )
            ),
        ]
        response = llm.invoke(messages)
        content = response.content if hasattr(response, "content") else str(response)
        questions = parse_follow_up_questions(str(content))
        while len(questions) < 3:
            questions.append("이 주제에 대해 더 자세히 설명해 주실 수 있나요?")
        return questions[:3]
    except Exception as exc:
        LOGGER.warning("후속 질문 생성 실패: %s", exc)
        return [
            "이 내용을 더 쉽게 설명해 주실 수 있나요?",
            "관련된 다른 주제도 알려 주실 수 있나요?",
            "실생활에서 어떻게 활용할 수 있나요?",
        ]


def stream_llm_response(llm: Any, messages: list[Any], placeholder: Any) -> str:
    full_response = ""
    for chunk in llm.stream(messages):
        piece = chunk.content if hasattr(chunk, "content") else str(chunk)
        if piece:
            full_response += piece
            placeholder.markdown(remove_separators(full_response))
    return remove_separators(full_response)


def generate_direct_llm_answer(
    llm: Any,
    user_query: str,
    conversation_memory: list[dict[str, str]],
    placeholder: Any,
) -> str:
    memory_context = format_memory_context(conversation_memory)
    messages = [
        SystemMessage(content=DIRECT_LLM_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"현재 질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def generate_rag_answer(
    client: Client,
    openai_api_key: str,
    llm: Any,
    user_query: str,
    conversation_memory: list[dict[str, str]],
    placeholder: Any,
) -> str:
    user_id = require_user_id()
    docs = retrieve_documents(
        client=client,
        openai_api_key=openai_api_key,
        query=user_query,
        user_id=user_id or "",
        session_id=st.session_state.current_session_id,
        k=10,
    )
    context = "\n\n".join(doc.page_content for doc in docs) if docs else "참고 문서가 없습니다."
    memory_context = format_memory_context(conversation_memory)

    messages = [
        SystemMessage(content=RAG_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"이전 대화:\n{memory_context}\n\n"
                f"참고 문서:\n{context}\n\n"
                f"질문:\n{user_query}"
            )
        ),
    ]
    answer = stream_llm_response(llm, messages, placeholder)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer


def generate_web_search_answer(
    openai_api_key: str,
    user_query: str,
    previous_response_id: str | None,
    placeholder: Any,
) -> tuple[str, str | None]:
    client = OpenAI(api_key=openai_api_key)
    prompt = f"{WEB_SEARCH_INSTRUCTION}\n\n사용자 질문: {user_query}"
    kwargs: dict[str, Any] = {
        "model": "gpt-5-nano",
        "input": prompt,
        "tools": [{"type": "web_search"}],
    }
    if previous_response_id:
        kwargs["previous_response_id"] = previous_response_id

    response = client.responses.create(**kwargs)
    answer = extract_response_text(response)
    llm = get_llm(openai_api_key)
    follow_up = generate_follow_up_questions(llm, user_query, answer)
    final_answer = append_follow_up_section(answer, follow_up)
    placeholder.markdown(final_answer)
    return final_answer, response.id


def update_conversation_memory(
    user_query: str,
    assistant_answer: str,
    conversation_memory: list[dict[str, str]],
) -> None:
    conversation_memory.append({"role": "user", "content": user_query})
    conversation_memory.append({"role": "assistant", "content": assistant_answer})
    if len(conversation_memory) > 50:
        del conversation_memory[:-50]


# ──────────────────────────────────────────────
# UI
# ──────────────────────────────────────────────
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        h1 { color: #ff69b4 !important; font-size: 1.9rem !important; }
        h2 { color: #ffd700 !important; font-size: 1.6rem !important; }
        h3 { color: #1f77b4 !important; font-size: 1.35rem !important; }

        div[data-testid="stChatMessage"] {
            border-radius: 12px;
            padding: 0.5rem 0.75rem;
            margin-bottom: 0.75rem;
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatMessage"] p,
        div[data-testid="stChatMessage"] li,
        div[data-testid="stChatMessage"] span,
        div[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] {
            font-size: 1.25rem !important;
            line-height: 1.7 !important;
        }

        div[data-testid="stChatInput"] textarea {
            font-size: 1.2rem !important;
        }

        div[data-testid="stChatMessage"][data-testid*="user"] {
            background-color: rgba(31, 119, 180, 0.08);
        }

        div[data-testid="stChatMessage"][data-testid*="assistant"] {
            background-color: rgba(255, 215, 0, 0.08);
        }

        div.stButton > button {
            background-color: #ff69b4 !important;
            color: white !important;
            border: none !important;
            border-radius: 8px !important;
        }

        div.stButton > button:hover {
            background-color: #ff85c1 !important;
            color: white !important;
        }

        .ena-header-title {
            text-align: center !important;
            font-size: 2.4rem !important;
            line-height: 1.15 !important;
            font-weight: 700 !important;
            margin: 0.5rem 0 1rem 0 !important;
        }

        .ena-header-title .ena-blue {
            color: #1f77b4 !important;
        }

        .ena-header-title .ena-gold {
            color: #ffd700 !important;
        }

        .ena-auth-box {
            max-width: 420px;
            margin: 1.5rem auto;
            padding: 1.25rem 1.5rem;
            border: 1px solid rgba(31, 119, 180, 0.25);
            border-radius: 12px;
            background: rgba(31, 119, 180, 0.04);
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    left_col, center_col, right_col = st.columns([1, 2, 1])

    with left_col:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=180)
        else:
            st.markdown("## 📚")

    with center_col:
        st.markdown(
            """
            <div class="ena-header-title">
                <span class="ena-blue">ENA</span>
                <span class="ena-gold">RAG 챗봇</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.empty()


def init_session_state() -> None:
    defaults: dict[str, Any] = {
        "authenticated": False,
        "user_id": None,
        "login_id": None,
        "display_name": None,
        "chat_history": [],
        "conversation_memory": [],
        "vector_store": None,
        "has_vector_store": False,
        "processed_files": [],
        "pending_docs": {},
        "previous_response_id": None,
        "current_session_id": None,
        "session_title": "새 대화",
        "session_options": [],
        "selected_session_id": None,
        "sessions_loaded": False,
        "vectordb_files": [],
        "show_vectordb": False,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_screen() -> None:
    st.session_state.chat_history = []
    st.session_state.conversation_memory = []
    st.session_state.vector_store = None
    st.session_state.has_vector_store = False
    st.session_state.processed_files = []
    st.session_state.pending_docs = {}
    st.session_state.previous_response_id = None
    st.session_state.current_session_id = None
    st.session_state.session_title = "새 대화"
    st.session_state.selected_session_id = None
    st.session_state.vectordb_files = []
    st.session_state.show_vectordb = False


def render_auth_page(client: Client | None) -> None:
    st.markdown('<div class="ena-auth-box">', unsafe_allow_html=True)
    st.subheader("로그인 / 회원가입")
    st.caption("Supabase Auth가 아닌 `user` 테이블 기반 인증입니다.")

    if client is None:
        st.error("Supabase 연결이 필요합니다. SUPABASE_URL / SUPABASE_ANON_KEY를 확인해 주세요.")
        st.markdown("</div>", unsafe_allow_html=True)
        return

    tab_login, tab_signup = st.tabs(["로그인", "회원가입"])

    with tab_login:
        login_id = st.text_input("아이디", key="login_login_id")
        password = st.text_input("비밀번호", type="password", key="login_password")
        if st.button("로그인", use_container_width=True, key="btn_login"):
            ok, message = login_user(client, login_id, password)
            if ok:
                st.success(message)
                st.rerun()
            else:
                st.error(message)

    with tab_signup:
        signup_id = st.text_input("아이디", key="signup_login_id")
        signup_name = st.text_input("표시 이름 (선택)", key="signup_display_name")
        signup_pw = st.text_input("비밀번호", type="password", key="signup_password")
        signup_pw2 = st.text_input("비밀번호 확인", type="password", key="signup_password2")
        if st.button("회원가입", use_container_width=True, key="btn_signup"):
            if signup_pw != signup_pw2:
                st.error("비밀번호 확인이 일치하지 않습니다.")
            else:
                ok, message = signup_user(
                    client, signup_id, signup_pw, display_name=signup_name
                )
                if ok:
                    st.success(message)
                else:
                    st.error(message)

    st.markdown("</div>", unsafe_allow_html=True)


def render_chat_history() -> None:
    for message in st.session_state.chat_history:
        role = "user" if message["role"] == "user" else "assistant"
        with st.chat_message(role):
            st.markdown(message["content"])


def render_sidebar(
    client: Client | None,
    openai_api_key: str,
) -> tuple[str, str]:
    st.sidebar.header("⚙️ 설정")
    st.sidebar.text(f"LLM 모델: {MODEL_NAME}")

    display = st.session_state.display_name or st.session_state.login_id or "-"
    st.sidebar.markdown(f"**로그인:** {display}")
    if st.sidebar.button("로그아웃", use_container_width=True):
        logout_user()
        st.rerun()

    internet_search = st.sidebar.radio(
        "인터넷 검색 선택",
        ["사용 안 함", "OpenAI 웹 검색 (GPT-5 nano)"],
        index=0,
    )

    rag_option = st.sidebar.radio(
        "RAG (PDF 검색) 선택",
        ["사용 안 함", "RAG 사용"],
        index=0,
    )

    uploaded_files = st.sidebar.file_uploader(
        "PDF 파일 업로드",
        type=["pdf"],
        accept_multiple_files=True,
    )

    user_id = require_user_id()

    if st.sidebar.button("파일 처리하기"):
        if client is None:
            st.sidebar.error("Supabase 연결이 필요합니다.")
        elif not user_id:
            st.sidebar.error("로그인이 필요합니다.")
        elif not uploaded_files:
            st.sidebar.warning("업로드할 PDF 파일을 선택해 주세요.")
        else:
            with st.sidebar.spinner("PDF 파일을 처리하는 중..."):
                processed_names, error_message = process_pdf_files(
                    client, openai_api_key, uploaded_files
                )
            if error_message:
                st.sidebar.error(error_message)
            else:
                st.session_state.processed_files = sorted(
                    set(st.session_state.processed_files + processed_names)
                )
                auto_save_session(client, openai_api_key)
                st.sidebar.success(
                    f"{len(processed_names)}개 PDF 파일 처리 및 세션 자동 저장이 완료되었습니다."
                )

    if st.session_state.processed_files:
        st.sidebar.write("처리된 파일:")
        for file_name in st.session_state.processed_files:
            st.sidebar.write(f"- {file_name}")

    st.sidebar.markdown("---")
    st.sidebar.subheader("💾 세션 관리")

    sessions = st.session_state.session_options or []
    session_labels = ["(선택 안 함)"] + [
        f"{s['title']} ({str(s['id'])[:8]})" for s in sessions
    ]
    id_by_label = {
        f"{s['title']} ({str(s['id'])[:8]})": s["id"] for s in sessions
    }

    current_label = "(선택 안 함)"
    if st.session_state.selected_session_id:
        for label, sid in id_by_label.items():
            if sid == st.session_state.selected_session_id:
                current_label = label
                break

    chosen_label = st.sidebar.selectbox(
        "세션 선택",
        options=session_labels,
        index=session_labels.index(current_label) if current_label in session_labels else 0,
    )
    chosen_id = id_by_label.get(chosen_label)

    if chosen_id and chosen_id != st.session_state.selected_session_id:
        if client is not None and user_id:
            ok, message = load_session(client, user_id, chosen_id)
            if ok:
                st.sidebar.success(message)
                st.rerun()
            else:
                st.sidebar.error(message)

    col1, col2 = st.sidebar.columns(2)
    with col1:
        if st.button("세션저장", use_container_width=True):
            if client is None:
                st.sidebar.error("Supabase 연결이 필요합니다.")
            else:
                ok, message = insert_session_snapshot(client, openai_api_key)
                if ok:
                    st.sidebar.success(message)
                    st.rerun()
                else:
                    st.sidebar.warning(message)

        if st.button("세션삭제", use_container_width=True):
            if client is None or not user_id:
                st.sidebar.error("Supabase 연결 또는 로그인이 필요합니다.")
            elif not st.session_state.selected_session_id and not st.session_state.current_session_id:
                st.sidebar.warning("삭제할 세션을 선택해 주세요.")
            else:
                target_id = (
                    st.session_state.selected_session_id
                    or st.session_state.current_session_id
                )
                try:
                    delete_session(client, user_id, target_id)
                    reset_screen()
                    refresh_session_options(client, user_id)
                    st.sidebar.success("세션이 삭제되었습니다.")
                    st.rerun()
                except Exception as exc:
                    LOGGER.error("세션 삭제 실패: %s", exc)
                    st.sidebar.error("세션 삭제 중 오류가 발생했습니다.")

    with col2:
        if st.button("세션로드", use_container_width=True):
            if client is None or not user_id:
                st.sidebar.error("Supabase 연결 또는 로그인이 필요합니다.")
            elif not chosen_id:
                st.sidebar.warning("로드할 세션을 선택해 주세요.")
            else:
                ok, message = load_session(client, user_id, chosen_id)
                if ok:
                    st.sidebar.success(message)
                    st.rerun()
                else:
                    st.sidebar.error(message)

        if st.button("화면초기화", use_container_width=True):
            reset_screen()
            st.rerun()

    if st.sidebar.button("vectordb", use_container_width=True):
        if client is None or not user_id:
            st.sidebar.error("Supabase 연결 또는 로그인이 필요합니다.")
        else:
            files = list_vector_file_names(
                client, user_id, st.session_state.current_session_id
            )
            if not files and st.session_state.current_session_id is None:
                files = list_vector_file_names(client, user_id, None)
            st.session_state.vectordb_files = files
            st.session_state.show_vectordb = True

    if st.session_state.show_vectordb:
        st.sidebar.markdown("**Vector DB 파일 목록**")
        if st.session_state.vectordb_files:
            for name in st.session_state.vectordb_files:
                st.sidebar.write(f"- {name}")
        else:
            st.sidebar.info("저장된 벡터 파일이 없습니다.")

    st.sidebar.markdown("---")
    st.sidebar.subheader("현재 설정")
    st.sidebar.text(f"모델: {MODEL_NAME}")
    st.sidebar.text(f"인터넷 검색: {internet_search}")
    st.sidebar.text(f"RAG: {rag_option}")
    st.sidebar.text(f"세션: {st.session_state.session_title}")
    st.sidebar.text(f"처리된 파일 수: {len(st.session_state.processed_files)}")
    st.sidebar.text(f"대화 기록 수: {len(st.session_state.chat_history)}")

    return internet_search, rag_option


def handle_user_input(
    user_query: str,
    internet_search: str,
    rag_option: str,
    client: Client | None,
    openai_api_key: str,
) -> None:
    st.session_state.chat_history.append({"role": "user", "content": user_query})

    with st.chat_message("user"):
        st.markdown(user_query)

    if not openai_api_key:
        error_message = (
            "⚠️ OPENAI_API_KEY가 설정되지 않았습니다.\n\n"
            "`.env` 또는 Streamlit secrets에 필요한 API 키를 설정한 뒤 다시 시도해 주세요."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
        update_conversation_memory(
            user_query, error_message, st.session_state.conversation_memory
        )
        with st.chat_message("assistant"):
            st.error(error_message)
        return

    if rag_option == "RAG 사용" and client is None:
        error_message = (
            "⚠️ SUPABASE_URL / SUPABASE_ANON_KEY가 설정되지 않아 RAG를 사용할 수 없습니다."
        )
        st.session_state.chat_history.append({"role": "assistant", "content": error_message})
        update_conversation_memory(
            user_query, error_message, st.session_state.conversation_memory
        )
        with st.chat_message("assistant"):
            st.error(error_message)
        return

    with st.chat_message("assistant"):
        placeholder = st.empty()
        try:
            if internet_search == "OpenAI 웹 검색 (GPT-5 nano)":
                final_answer, response_id = generate_web_search_answer(
                    openai_api_key=openai_api_key,
                    user_query=user_query,
                    previous_response_id=st.session_state.previous_response_id,
                    placeholder=placeholder,
                )
                st.session_state.previous_response_id = response_id
            elif rag_option == "RAG 사용":
                if client is None:
                    warning_message = "⚠️ Supabase 연결이 없어 RAG를 사용할 수 없습니다."
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": warning_message}
                    )
                    update_conversation_memory(
                        user_query, warning_message, st.session_state.conversation_memory
                    )
                    placeholder.warning(warning_message)
                    return

                if not st.session_state.has_vector_store and not st.session_state.processed_files:
                    warning_message = (
                        "⚠️ RAG를 사용하려면 먼저 PDF 파일을 업로드하고 "
                        "'파일 처리하기' 버튼을 눌러 주세요."
                    )
                    st.session_state.chat_history.append(
                        {"role": "assistant", "content": warning_message}
                    )
                    update_conversation_memory(
                        user_query, warning_message, st.session_state.conversation_memory
                    )
                    placeholder.warning(warning_message)
                    return

                llm = get_llm(openai_api_key)
                final_answer = generate_rag_answer(
                    client=client,
                    openai_api_key=openai_api_key,
                    llm=llm,
                    user_query=user_query,
                    conversation_memory=st.session_state.conversation_memory,
                    placeholder=placeholder,
                )
            else:
                llm = get_llm(openai_api_key)
                final_answer = generate_direct_llm_answer(
                    llm=llm,
                    user_query=user_query,
                    conversation_memory=st.session_state.conversation_memory,
                    placeholder=placeholder,
                )

            st.session_state.chat_history.append(
                {"role": "assistant", "content": final_answer}
            )
            update_conversation_memory(
                user_query, final_answer, st.session_state.conversation_memory
            )
            auto_save_session(client, openai_api_key)

        except Exception as exc:
            LOGGER.error("답변 생성 중 오류: %s", exc)
            friendly_message = (
                "답변 생성 중 오류가 발생했습니다. "
                "잠시 후 다시 시도해 주세요."
            )
            st.session_state.chat_history.append(
                {"role": "assistant", "content": friendly_message}
            )
            update_conversation_memory(
                user_query, friendly_message, st.session_state.conversation_memory
            )
            placeholder.error(friendly_message)


def main() -> None:
    st.set_page_config(
        page_title=CHATBOT_NAME,
        page_icon="📚",
        layout="wide",
    )

    inject_custom_css()
    init_session_state()
    render_header()

    keys = load_api_keys()
    openai_api_key = keys["OPENAI_API_KEY"]
    client = get_supabase_client(keys)

    missing = missing_keys_message(keys)
    if missing:
        st.warning(
            "다음 환경변수가 설정되지 않았습니다: "
            + ", ".join(missing)
            + f"\n\n`{ENV_PATH}` 또는 Streamlit Cloud secrets를 확인해 주세요."
        )

    if not st.session_state.authenticated:
        render_auth_page(client)
        return

    user_id = require_user_id()
    if client is not None and user_id and not st.session_state.sessions_loaded:
        refresh_session_options(client, user_id)
        st.session_state.sessions_loaded = True
        if st.session_state.vector_store is None:
            st.session_state.vector_store = init_vector_store_for_search(
                client, openai_api_key
            )

    internet_search, rag_option = render_sidebar(client, openai_api_key)
    render_chat_history()

    user_query = st.chat_input("메시지를 입력하세요...")
    if user_query:
        handle_user_input(
            user_query, internet_search, rag_option, client, openai_api_key
        )


if __name__ == "__main__":
    main()
