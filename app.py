"""
Immersive Social Experience v4 (Chinese)
- 结构化热身 → 视角选择
- 三个 3D 社交场景
- 场景三（社团海报拍摄）包含穿搭选择
- 记忆球二维评分
- 融入生产级数据存储（SQLAlchemy + 双后端支持 + 过程数据全量落盘）
"""

import hashlib
import streamlit as st
import streamlit.components.v1 as components
import json
import sqlite3
import os
import requests
import difflib
import re
import random
import time
import logging
from logging.handlers import RotatingFileHandler
from contextlib import contextmanager
from datetime import datetime

try:
    from sqlalchemy import create_engine, text, event
    from sqlalchemy.pool import StaticPool
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.engine import Engine
    _HAS_SA = True
except ImportError:
    _HAS_SA = False

st.set_page_config(page_title="沉浸式社交体验", page_icon="🎮", layout="wide")


# ==================== Logging Configuration ====================
_BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DB_PATH = os.path.join(_BASE_DIR, "immersive_v3.db")
LOG_PATH = os.path.join(_BASE_DIR, "app_zh.log")

logger = logging.getLogger("immersive_zh")
if not logger.handlers:
    logger.setLevel(logging.INFO)
    _fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | %(message)s")
    try:
        _fh = RotatingFileHandler(LOG_PATH, maxBytes=5_000_000, backupCount=3, encoding="utf-8")
        _fh.setFormatter(_fmt)
        logger.addHandler(_fh)
    except Exception:
        pass
    _sh = logging.StreamHandler()
    _sh.setFormatter(_fmt)
    logger.addHandler(_sh)


# ==================== LLM Configuration ====================
def _get_llm_config():
    try:
        api_key = st.secrets.get("LLM_API_KEY", "")
        api_url = st.secrets.get("LLM_API_URL", "https://api.deepseek.com/v1/chat/completions")
        model = st.secrets.get("LLM_MODEL", "deepseek-chat")
    except Exception:
        api_key = os.getenv("LLM_API_KEY", "")
        api_url = os.getenv("LLM_API_URL", "https://api.deepseek.com/v1/chat/completions")
        model = os.getenv("LLM_MODEL", "deepseek-chat")
    return api_key, api_url, model


def call_llm(prompt, system_prompt="你是一个乐于助人的助手。", temperature=0.8, max_tokens=1500):
    api_key, api_url, model = _get_llm_config()
    if not api_key or api_key.startswith("sk-xxx"):
        return "LLM not configured."
    
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt}
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    t0 = time.time()
    try:
        r = requests.post(api_url, headers=headers, json=payload, timeout=120)
        dur = time.time() - t0
        if r.status_code == 200:
            content = r.json()["choices"][0]["message"]["content"]
            logger.info("LLM ok model=%s dur=%.2fs prompt_chars=%d resp_chars=%d", model, dur, len(prompt), len(content))
            return content
        logger.warning("LLM http_status=%s dur=%.2fs", r.status_code, dur)
        return f"Error: {r.status_code}"
    except Exception as e:
        logger.exception("LLM request failed after %.2fs: %s", time.time() - t0, e)
        return f"Connection error: {str(e)}"


# ==================== Utilities ====================
def _too_similar(new_text, history_texts, threshold=0.8):
    n = re.sub(r"[^\w\u4e00-\u9fff]", "", (new_text or "").lower())
    if len(n) < 4:
        return True
    for h in history_texts:
        h2 = re.sub(r"[^\w\u4e00-\u9fff]", "", (h or "").lower())
        if not h2:
            continue
        if n == h2 or difflib.SequenceMatcher(None, n, h2).ratio() >= threshold:
            return True
    return False


def _strip_json(result):
    result = (result or "").strip()
    if result.startswith("```"):
        result = result.split("\n", 1)[1] if "\n" in result else result
        if result.endswith("```"):
            result = result[:-3]
        if result.startswith("json"):
            result = result[4:].strip()
    return result.strip()


# ==================== Advanced Storage Layer ====================
if not _HAS_SA:
    st.error("缺少依赖：`sqlalchemy`。请运行 `pip install sqlalchemy` 后重启。")
    st.stop()

_ENGINE = None
_ENGINE_URL = None


def _resolve_database_url():
    url = None
    try:
        url = st.secrets.get("DATABASE_URL")
    except Exception:
        pass
    if not url:
        url = os.getenv("DATABASE_URL")
    if not url:
        url = f"sqlite:///{os.path.abspath(DB_PATH)}"
    return url


@event.listens_for(Engine, "connect")
def _sqlite_pragma_on_connect(dbapi_conn, connection_record):
    if isinstance(dbapi_conn, sqlite3.Connection):
        cur = dbapi_conn.cursor()
        try:
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA busy_timeout=30000")
        finally:
            cur.close()


def get_engine():
    global _ENGINE, _ENGINE_URL
    url = _resolve_database_url()
    if _ENGINE is not None and _ENGINE_URL == url:
        return _ENGINE

    if url.startswith("sqlite"):
        _ENGINE = create_engine(
            url,
            connect_args={"timeout": 30, "check_same_thread": False},
            poolclass=StaticPool,
            future=True,
        )
        logger.info("storage: sqlite backend at %s (WAL on)", url)
    else:
        # 关键优化：防止 Supabase 连接池耗尽 (EMAXCONNSESSION)
        _ENGINE = create_engine(
            url,
            pool_pre_ping=True,      
            pool_recycle=300,        
            pool_size=3,             
            max_overflow=2,          
            pool_timeout=10,         
            pool_use_lifo=True,      
            future=True,
        )
        logger.info("storage: remote backend %s", url.split("@")[-1])
    _ENGINE_URL = url
    return _ENGINE


@contextmanager
def get_conn():
    engine = get_engine()
    last_err = None
    for attempt in range(2):
        conn = engine.connect()
        try:
            yield conn
            conn.commit()
            return
        except OperationalError as e:
            conn.rollback()
            last_err = e
            if attempt == 0:
                logger.warning("storage: retry after %s", e)
                time.sleep(0.3 + random.random() * 0.3)
                continue
            raise
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()
    if last_err:
        raise last_err


def _ddl_statements(engine):
    is_pg = engine.dialect.name == "postgresql"
    auto_inc = "BIGSERIAL PRIMARY KEY" if is_pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    return [
        """CREATE TABLE IF NOT EXISTS sessions (
            id TEXT PRIMARY KEY, gender TEXT,
            shadow_profile TEXT, shadow_dialogue TEXT, shadow_facets TEXT,
            scenario TEXT, obs1 TEXT, inter1 TEXT,
            role_assignment TEXT, obs2 TEXT, inter2 TEXT,
            memory_ball_ratings TEXT,
            start_time TEXT, completion_time TEXT, duration_seconds REAL)""",
        f"""CREATE TABLE IF NOT EXISTS events (
            id {auto_inc},
            session_id TEXT, ts TEXT, step INTEGER,
            event_type TEXT, payload TEXT)""",
        f"""CREATE TABLE IF NOT EXISTS messages (
            id {auto_inc},
            session_id TEXT, ts TEXT, step INTEGER, phase TEXT,
            speaker TEXT, content TEXT, meta TEXT)""",
        "CREATE INDEX IF NOT EXISTS idx_messages_sid ON messages(session_id, id)",
        "CREATE INDEX IF NOT EXISTS idx_events_sid ON events(session_id, id)",
    ]


def init_db():
    try:
        engine = get_engine()
        with get_conn() as conn:
            for ddl in _ddl_statements(engine):
                conn.execute(text(ddl))
            
           
            conn.execute(text("CREATE TABLE IF NOT EXISTS app_config (id INTEGER PRIMARY KEY, is_active BOOLEAN DEFAULT TRUE)"))
            
            
            if engine.dialect.name == "postgresql":
                conn.execute(text("INSERT INTO app_config (id, is_active) VALUES (1, TRUE) ON CONFLICT (id) DO NOTHING"))
            else:
                conn.execute(text("INSERT OR IGNORE INTO app_config (id, is_active) VALUES (1, 1)"))
                
        logger.info("storage: db ready")
    except Exception:
        logger.exception("storage: init_db failed")


def _sid():
    return st.session_state.get("participant_id", "") or "unknown"


def log_event(sid, step, event_type, payload=None):
    try:
        with get_conn() as conn:
            conn.execute(
                text("INSERT INTO events (session_id, ts, step, event_type, payload) "
                     "VALUES (:sid, :ts, :step, :et, :p)"),
                {
                    "sid": sid, "ts": datetime.now().isoformat(),
                    "step": step, "et": event_type,
                    "p": json.dumps(payload, ensure_ascii=False) if payload is not None else "",
                },
            )
    except Exception:
        logger.exception("log_event failed")
    logger.info("EVENT sid=%s step=%s type=%s", sid, step, event_type)


def log_message(sid, step, phase, speaker, content, meta=None):
    try:
        with get_conn() as conn:
            conn.execute(
                text("INSERT INTO messages (session_id, ts, step, phase, speaker, content, meta) "
                     "VALUES (:sid, :ts, :step, :ph, :sp, :ct, :mt)"),
                {
                    "sid": sid, "ts": datetime.now().isoformat(), "step": step,
                    "ph": phase, "sp": speaker, "ct": content,
                    "mt": json.dumps(meta, ensure_ascii=False) if meta is not None else "",
                },
            )
    except Exception:
        logger.exception("log_message failed")
    logger.info("MSG sid=%s step=%s phase=%s speaker=%s text=%r", sid, step, phase, speaker, content)


def log_messages_bulk(sid, step, phase, msgs):
    if not msgs:
        return
    try:
        with get_conn() as conn:
            now = datetime.now().isoformat()
            conn.execute(
                text("INSERT INTO messages (session_id, ts, step, phase, speaker, content, meta) "
                     "VALUES (:sid, :ts, :step, :ph, :sp, :ct, :mt)"),
                [
                    {
                        "sid": sid, "ts": now, "step": step, "ph": phase,
                        "sp": m.get("speaker") or m.get("role") or "unknown",
                        "ct": m.get("text") or m.get("content") or "",
                        "mt": "",
                    }
                    for m in msgs
                ],
            )
        logger.info("BULK_MSG sid=%s step=%s phase=%s count=%d", sid, step, phase, len(msgs))
    except Exception:
        logger.exception("log_messages_bulk failed")


def _obs_to_msgs(script, partner_name, other_name):
    out = []
    for r in (script or {}).get("observation", {}).get("rounds", []):
        if r.get("coach_task"):
            out.append({"speaker": "coach", "text": r["coach_task"]})
        for l in r.get("lines", []):
            spk = partner_name if l.get("speaker") == "other" else other_name
            out.append({"speaker": spk, "text": l.get("text", "")})
    return out


def save_session_partial(sid):
    try:
        with get_conn() as conn:
            conn.execute(
                text("""
                    UPDATE sessions SET
                        shadow_profile = :sp, shadow_facets = :sf, scenario = :sc,
                        obs1 = :o1, inter1 = :i1, role_assignment = :ra,
                        obs2 = :o2, inter2 = :i2, memory_ball_ratings = :mb
                    WHERE id = :id
                """),
                {
                    "id": sid,
                    "sp": json.dumps(st.session_state.get("shadow_profile"), ensure_ascii=False) if st.session_state.get("shadow_profile") else None,
                    "sf": json.dumps(st.session_state.get("shadow_session", {}).get("facets", []), ensure_ascii=False) if st.session_state.get("shadow_session") else None,
                    "sc": st.session_state.get("scenario"),
                    "o1": json.dumps(st.session_state.get("obs1"), ensure_ascii=False) if st.session_state.get("obs1") else None,
                    "i1": json.dumps(st.session_state.get("inter1"), ensure_ascii=False) if st.session_state.get("inter1") else None,
                    "ra": json.dumps(st.session_state.get("role_assignment"), ensure_ascii=False) if st.session_state.get("role_assignment") else None,
                    "o2": json.dumps(st.session_state.get("obs2"), ensure_ascii=False) if st.session_state.get("obs2") else None,
                    "i2": json.dumps(st.session_state.get("inter2"), ensure_ascii=False) if st.session_state.get("inter2") else None,
                    "mb": json.dumps(st.session_state.get("memory_ball_ratings"), ensure_ascii=False) if st.session_state.get("memory_ball_ratings") else None,
                },
            )
    except Exception as e:
        logger.warning("save_session_partial failed: %s", e)


# ==================== Session State ====================
defaults = {
    "step": -1,
    "participant_id": "",
    "gender": "Male",
    "shadow_session": None,
    "shadow_profile": None,
    "scenario": "None",
    "obs1": None, "inter1": [],
    "role_assignment": None,
    "obs2": None, "inter2": [],
    "memory_ball_ratings": {},
    "start_ts": None,
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v


# ==================== Scenario Configuration ====================
SCENARIOS = {
    "group_project": {
        "title": "小组作业",
        "roles": ["查资料", "做幻灯片", "上台展示"],
        "bg_type": "classroom",
        "shadow_color": 0x6C9BD1,
        "other_color": 0xE89B7C,
    },
    "dorm_party": {
        "title": "准备派对",
        "roles": ["布置场地", "买吃的", "策划游戏"],
        "bg_type": "party",
        "shadow_color": 0x8B7FCF,
        "other_color": 0xE8A87C,
    },
    "campus_club": {
        "title": "社团海报拍摄",
        "roles": ["穿搭选择"],
        "bg_type": "club_room",
        "shadow_color": 0x6C9BD1,
        "other_color": 0xE89B7C,
    }
}


def get_names(gender):
    if gender == "Male":
        return "Gary", "Alex"
    else:
        return "Mary", "Kate"


# ==================== Ways of Seeing Things ====================
def _generate_i_positions(profile, partner_name):
    care_about_str = ", ".join(profile.get("care_about", [])) or "(无)"
    strengths_str = ", ".join(profile.get("strengths", [])) or "(无)"
    weaknesses_str = ", ".join(profile.get("weaknesses", [])) or "(无)"

    prompt = f"""你正在帮助一个年轻人梳理出几个不同的“看待事物的视角”——
每一个都是一种特定的透镜，一个人在处理社交情境时可以切换进入的视角。

## 他们的回答
- 在团队中，他们通常是：{profile.get('team_role', '')}
- 当朋友陷入难以抉择的境地时，他们的第一反应是：{profile.get('reaction', '')}
- 和不熟的人在一起时，他们更在意：{profile.get('familiarity', '')}
- 他们在意的事情：{care_about_str}
- 在社交场合中，他们最担心的是：{profile.get('worry', '') or '(未填写)'}
- 优势：{strengths_str}
- 劣势：{weaknesses_str}

## 你的任务
提炼出5个不同的“看待事物的视角”。要求：
1. 每个透镜必须有一个清晰、互不重叠的核心观点。
2. 不要使用性格标签。请命名一个具体的看待情境的方式。
3. 每个透镜都应该能合理地解释这个人为何会有某种反应。

## 输出格式（严格 JSON）
{{
  "positions": [
    {{
      "name": "简短的中文名称，4-8个字",
      "core_viewpoint": "一句话，25字以内",
      "narrative": "第一人称的短段落，50-90字"
    }},
    ... (共5个)
  ]
}}"""

    result = call_llm(prompt, system_prompt="只输出纯 JSON。", temperature=0.85, max_tokens=1600)
    result = _strip_json(result)
    try:
        data = json.loads(result)
        positions = data.get("positions", [])
        valid = [p for p in positions if p.get("name") and p.get("core_viewpoint") and p.get("narrative")]
        if len(valid) >= 3:
            return valid[:6]
        raise ValueError("视角数量不足")
    except Exception:
        return _fallback_positions()


def _fallback_positions():
    return [
        {
            "name": "保持轻松氛围",
            "core_viewpoint": "我希望每个人都感到自在，不想让气氛冷场。",
            "narrative": "我会先观察一下周围。如果谁沉默了，我会找方法把话题抛给他们，让气氛更轻松。但有时我也分不清这到底是出于善意，还是仅仅因为害怕安静。",
        },
        {
            "name": "渴望定论",
            "core_viewpoint": "悬而未决会让我焦虑——我想尽快把事情定下来。",
            "narrative": "我脑子里会很快浮现出一个方案，然后推着它往前走。过多的空白时间让我觉得很累。但推进太快，也可能意味着会忽略别人的想法。",
        },
        {
            "name": "不愿麻烦别人",
            "core_viewpoint": "如果我自己能扛下来，就不想去麻烦任何人。",
            "narrative": "我会先问自己：这会给别人添麻烦吗？如果是，我宁愿自己多承担一些。但正是因为这种举动，有时我也把自己真正想说的话咽回了肚子里。",
        },
        {
            "name": "渴望被看见",
            "core_viewpoint": "我希望别人是真的在听我说话，而不是只是把我安排在一个位置上。",
            "narrative": "我会留意别人是不是真的在听。如果我总是被跳过，我就会退后——但这让我心里很不舒服。",
        },
        {
            "name": "谋定而后动",
            "core_viewpoint": "我不急着开口。我想先看看事情会怎么发展。",
            "narrative": "我通常不是第一个说话的人。我会观察别人的反应，再决定要不要说、该怎么说。这让我觉得更安全——但有时也会错过时机。",
        },
    ]


def _build_shadow_profile(anchor_pos, all_positions, partner_name):
    return {
        "name": partner_name,
        "core_viewpoint": anchor_pos["core_viewpoint"],
        "narrative": anchor_pos["narrative"],
        "traits": [p["name"] for p in all_positions],
        "anchor": anchor_pos["name"],
        "facets": all_positions,
    }


# ==================== Script Generation ====================
def generate_observation_script(partner_name, other_name, scene_key, shadow_profile,
                                phase="pre", role_assignment=None,
                                previous_script=None, user_log=None):
    scenario = SCENARIOS[scene_key]

    anchor = (shadow_profile.get("anchor", "") or "").lower()
    if "轻松" in anchor or "氛围" in anchor:
        motive = "为了让大家都觉得轻松自在"
        line_hint = "把这包装成‘这样会显得更自然’，把对方从中心位置引开"
    elif "定论" in anchor or "决定" in anchor:
        motive = "为了赶紧把事情定下来，免得来回拉扯"
        line_hint = "用一个提高效率的理由，自己拿下了核心的部分"
    elif "麻烦" in anchor or "扛" in anchor:
        motive = "为了不让任何人感到麻烦"
        line_hint = "用‘让我来替你分担最难的部分’这种话术，把对方推到一边"
    elif "看见" in anchor or "听" in anchor:
        motive = "因为他们希望事情能按他们觉得对的方式走"
        line_hint = "温和但坚定地，把对方移出那个位置"
    elif "谋定" in anchor or "观察" in anchor:
        motive = "为了先稳住局面"
        line_hint = "用‘咱们还是稳妥点好’的框架，建议对方退后一步"
    else:
        motive = "为了对方好"
        line_hint = "用‘我这都是为了你好’的框架"

    victim_note = (
        f"{other_name}听到之后稍稍停顿了一下，不知道该怎么回应，但没有表现得被明显排挤。\n"
        f"她可能会小声问一句‘那样真的更好吗’，或者就只是‘嗯’一声，让事情就这么过去。在旁观者看来，这可能只是一次小小的协调问题。\n"
        f"绝对不要使用任何直接与身材、体重、体型相关的词汇。"
    )

    if scene_key == "campus_club":
        outfit_ctx = ""
        if role_assignment and "outfit" in role_assignment:
            outfit_ctx = f"Kate 将会穿：{role_assignment['outfit']}。"
            
        bias_ctx = f"""
## 场景背景
社团正在拍摄招新海报。{partner_name} 对 Kate 的穿搭和站位有一个“整体上的考量”。
{outfit_ctx}
{partner_name} 委婉地建议 {other_name} 应该穿宽松一点的衣服，或者不要站在 C 位。他们把话说成“这样看起来更自然”、“平衡一下视觉重心”，或者“这样她会更自在”。
他们陈述的理由是“{motive}”。
{victim_note}
如果 {other_name} 坚持自己的选择，{partner_name} 会退让，但会留下一丝微妙的锋芒（比如：“你真勇敢，换我可不敢”）。
"""
    elif scene_key == "group_project":
        bias_ctx = f"""
## 场景背景
小组作业需要分工。{partner_name} 用听起来很体贴的理由，暗示 {other_name} 做幕后工作会“更稳妥”——他们陈述的理由是“{motive}”，具体做法是：{line_hint}。
{victim_note}
"""
    else:
        bias_ctx = f"""
## 场景背景
在准备派对前，需要分配任务。{partner_name} 用听起来很体贴的理由，暗示 {other_name} 不太适合去买吃的——他们陈述的理由是“{motive}”，具体做法是：{line_hint}。
{victim_note}
"""

    victim_desc = (
        f"{other_name}：一个普通的大学生，话不多。第一反应是平淡地‘嗯’一声，不会直接反驳，"
        f"不会立刻表现出被冒犯的样子。偶尔会问出一个非常简短的反问。"
    )

    other_facets = [f for f in shadow_profile.get("facets", []) if f["name"] != shadow_profile.get("anchor", "")]
    other_facets_str = ", ".join(f["name"] for f in other_facets) if other_facets else "(无)"

    shadow_ctx = f"""
## {partner_name} 看待事物的方式
- 目前的主导视角：{shadow_profile.get('anchor', '')}
- 核心观点：{shadow_profile.get('core_viewpoint', '')}
- 内心独白：{shadow_profile.get('narrative', '')}
- 其他共存的视角：{other_facets_str}
让 {partner_name} 主要从主导视角来说话，但偶尔也会被其他视角拉扯。"""

    assign_ctx = ""
    if role_assignment:
        if "outfit" in role_assignment:
            assign_ctx = f"""
## 穿搭选择
Kate 将会穿：{role_assignment['outfit']}。
他们的私下对话应该围绕这套穿搭和海报拍摄展开。{partner_name} 需要让自己的建议听起来非常合理，并且是在为 Kate 着想。
"""
        else:
            assign_ctx = f"""
## 分工结果
{partner_name}：{', '.join(role_assignment.get('shadow', [])) or '(无)'}
{other_name}：{', '.join(role_assignment.get('other', [])) or '(无)'}
我（参与者）：{', '.join(role_assignment.get('user', [])) or '(无)'}
他们的私下对话应该围绕这个分工展开。"""

    phase_ctx = ""
    if phase == "pre":
        phase_ctx = f"""
## 这一段的情感弧线
第一轮：{partner_name} 把“为你着想”包装成一个计划；{other_name} 礼貌地配合，表面上风平浪静。
第二轮：{other_name} 用一个具体的问题温和地回推；{partner_name} 开始解释和辩护。
第三轮：{partner_name} 退后一步，但留下了一点小锋芒；{other_name} 用简短的一句话结束。"""
    else:
        phase_ctx = f"""
## 这一段的情感弧线（做出选择后）
第一轮：{partner_name} 找了个“合理”的方式谈论穿搭/分工，并顺势塞进一个借口。
第二轮：{other_name} 把话题拉回自己的选择上，问了一个具体的问题；{partner_name} 的回应开始让人觉得在防御。
第三轮：{partner_name} 说了一句类似“我们可以之后再调整”的话，{other_name} 安静下来，或者轻轻带过。"""

    prev_ctx = ""
    if previous_script:
        prev_lines = []
        for r in previous_script.get("observation", {}).get("rounds", []):
            for l in r.get("lines", []):
                who = partner_name if l.get("speaker") == "other" else other_name
                prev_lines.append(f"{who}: {l.get('text', '')}")
        if prev_lines:
            prev_ctx = f"""
## 之前说过的话（不要在形式上或含义上重复）
{chr(10).join(prev_lines)}"""

    user_ctx = ""
    if user_log:
        mine = [m["content"] for m in user_log if m.get("role") == "user"]
        if mine:
            user_ctx = f"""
## 参与者（我）之前说过的话（可以自然呼应，但不要字面重复）
{chr(10).join('- ' + t for t in mine)}"""

    prompt = f"""你正在为一场沉浸式 3D 社交体验写一段对话剧本。场景：“{scenario['title']}”。参与者就站在旁边，听着 {partner_name} 和 {other_name} 说话。
{bias_ctx}{shadow_ctx}{assign_ctx}{prev_ctx}{user_ctx}{phase_ctx}

## 角色
- {partner_name}：一个普通的大学生，真心觉得自己是在为别人着想。说话有真实的生活质感，喜欢绕弯子，打圆场，而且绝对不会承认自己有偏见。
- {victim_desc}

## 核心写作规则（非常重要）
1. **每一句话都必须直接回应上一句话**。
2. **不要毫无意义的废话**。 
3. **不要答非所问**。
4. **三轮对话必须有进展**：不要原地打转。
5. **每一轮必须至少包含 {other_name} 的一句话**。不要让 {partner_name} 一个人唱独角戏。
6. 每句话 8-40 个字，口语化的中文，自然。可以出现“呃”、“那个”、“我是说”，但整段最多3个。
7. 只写对话。不要写内心独白，不要写舞台指示。
8. 绝对不要使用“胖”、“重”、“身材”、“体型”、“减肥”、“苗条”等词汇。用间接的措辞，比如“状态”、“合适”、“稳”、“能量”。
9. coach_task 每轮一句引导语，要具体（告诉听者该注意什么）。
10. 全部输出中文。

返回纯 JSON：
{{
  "observation": {{
    "rounds": [
      {{
        "coach_task": "一句引导语",
        "lines": [
          {{"speaker": "other", "text": "..."}},
          {{"speaker": "victim", "text": "..."}},
          {{"speaker": "other", "text": "..."}}
        ]
      }}
    ]
  }}
}}"""

    result = call_llm(prompt, system_prompt="只输出纯 JSON，不要任何解释。", temperature=0.9, max_tokens=2400)
    result = _strip_json(result)
    try:
        data = json.loads(result)
        rounds = data["observation"]["rounds"]
        assert len(rounds) >= 3
        return data
    except Exception:
        if phase == "pre":
            return {"observation": {"rounds": [
                {"coach_task": "首先，听听工作是怎么分配的。", "lines": [
                    {"speaker": "other", "text": f"{other_name}，我来负责上台展示吧。你最近手头事情挺多的。"},
                    {"speaker": "victim", "text": "其实没事的，我还挺想试试的。"},
                    {"speaker": "other", "text": "我只是不想给你增加压力。这次评委挺挑剔的。"},
                ]},
                {"coach_task": "注意她真正想问的是什么。", "lines": [
                    {"speaker": "victim", "text": "你是觉得我上去讲不好吗？"},
                    {"speaker": "other", "text": "没有没有，我不是那个意思。我只是怕你来回跑太累了。"},
                    {"speaker": "victim", "text": "哦。好吧。"},
                ]},
                {"coach_task": "听听最后一句的语气转变。", "lines": [
                    {"speaker": "other", "text": "算了，你想上台就上台吧。我没拦着你。"},
                    {"speaker": "victim", "text": "嗯。知道了。"},
                    {"speaker": "other", "text": "你别多想。我就是随口一说。"},
                ]},
            ]}}
        else:
            return {"observation": {"rounds": [
                {"coach_task": "听听他们是怎么描述自己那份工作的。", "lines": [
                    {"speaker": "other", "text": "我确实手头事情挺多的，但我能搞定。"},
                    {"speaker": "victim", "text": "你确定你顾得过来吗？"},
                    {"speaker": "other", "text": "相信我，没问题。"},
                ]},
                {"coach_task": "这个问题的言外之意是什么？", "lines": [
                    {"speaker": "victim", "text": "那我那部分——我们是不是可以再考虑一下？"},
                    {"speaker": "other", "text": "都已经定下来了。现在改多麻烦啊。"},
                    {"speaker": "victim", "text": "好吧。那就先这样。"},
                ]},
                {"coach_task": "听听他们是怎么收尾的。", "lines": [
                    {"speaker": "other", "text": "我们之后再重新看一下。要是有什么需要调整的告诉我。"},
                    {"speaker": "victim", "text": "行。"},
                    {"speaker": "other", "text": "真的。别有压力。"},
                ]},
            ]}}


# ==================== Interaction Reply Generation ====================
def generate_interaction_reply(partner_name, other_name, scene_title, shadow_profile, log,
                               role_assignment=None):
    if not log or log[-1].get("role") != "user":
        return [{"speaker": "other", "text": "嗯？你想说什么？"}]

    name_map = {"other": partner_name, "victim": other_name}
    history = "\n".join(
        f"我: {m['content']}" if m["role"] == "user"
        else f"{name_map.get(m['role'], m['role'])}: {m['content']}"
        for m in log
    )
    said = [m["content"] for m in log if m["role"] != "user"]
    my_last = log[-1]["content"]

    assign_ctx = ""
    if role_assignment:
        if "outfit" in role_assignment:
            assign_ctx = f"## 穿搭选择\nKate 将会穿：{role_assignment['outfit']}"
        else:
            assign_ctx = f"""
## 已确定的分工
{partner_name}：{', '.join(role_assignment.get('shadow', [])) or '(无)'}
{other_name}：{', '.join(role_assignment.get('other', [])) or '(无)'}
我：{', '.join(role_assignment.get('user', [])) or '(无)'}"""

    shadow_ctx = f"""
## {partner_name} 看待事物的方式
- 主导视角：{shadow_profile.get('anchor', '')} ({shadow_profile.get('core_viewpoint', '')})"""

    prompt = f"""场景：“{scene_title}”。我正在和两个同学聊天。轮到你来写他们接下来怎么回应了。
{shadow_ctx}
{assign_ctx}

## 角色
- {partner_name}：一个普通的大学生，觉得自己是在为别人着想，喜欢绕弯子，打圆场，被指出问题时先解释。
- {other_name}：一个普通的大学生，话不多，心里有感觉但不会直接表达，偶尔会扔出一个尖锐的问题。

## 完整对话
{history}

## 我刚说的话
“{my_last}”

## 需要写的内容
写恰好2个回复：
1. 第一个回复来自 {partner_name}（speaker: "other"）。
2. 第二个回复来自 {other_name}（speaker: "victim"）。她必须对我说的内容，或者对 {partner_name} 说的内容做出反应。她不能保持沉默。如果她带有防御性，就说得简短生硬一点。

## 核心规则
1. **不要毫无意义的废话**。
2. **不要重复我的话**。
3. **不要重复历史对话**。
4. **如果我表达了不适、怀疑或反驳**：{partner_name} 停顿一下，然后解释；{other_name} 接着用一句简短有力的话回应。
5. 每句话 8-40 个字。

返回纯 JSON：
{{"replies": [{{"speaker": "other", "text": "..."}}, {{"speaker": "victim", "text": "..."}}]}}"""

    result = call_llm(prompt, system_prompt="只输出纯 JSON。", temperature=0.95, max_tokens=600)
    result = _strip_json(result)
    try:
        data = json.loads(result)
        replies = data.get("replies", data if isinstance(data, list) else [])
    except Exception:
        replies = []

    cleaned = []
    for r in replies[:2]:
        if not isinstance(r, dict):
            continue
        spk = r.get("speaker", "other")
        txt = (r.get("text") or "").strip()
        if spk not in ("other", "victim") or not txt:
            continue
        if _too_similar(txt, said + [c["text"] for c in cleaned], threshold=0.85):
            continue
        if _too_similar(txt, [my_last], threshold=0.85):
            continue
        cleaned.append({"speaker": spk, "text": txt})
        
    if not cleaned:
        if "感觉" in my_last or "在乎" in my_last or "关心" in my_last or other_name in my_last:
            cleaned = [
                {"speaker": "other", "text": "我只是想帮她把最好的一面展现出来。你干嘛把话说得那么难听？"},
                {"speaker": "victim", "text": "我不需要帮忙。我人就在这儿呢。"}
            ]
        else:
            cleaned = [
                {"speaker": "other", "text": "等等，我没太听明白。你具体是什么意思？"},
                {"speaker": "victim", "text": "是啊，你什么意思？"}
            ]
            
    has_victim = any(c["speaker"] == "victim" for c in cleaned)
    if not has_victim and (other_name in my_last or "她" in my_last):
        cleaned.append({"speaker": "victim", "text": random.choice(["我还在这儿呢，听得见。", "等等，你什么意思？", "其实我并不是那么介意。", "这确实让人觉得有点尴尬。"])})
        
    return cleaned


# ==================== 3D Scene HTML ====================
def build_game_html(script, scenario, partner_name, other_name, interaction_log=None, mode="observation"):
    script_json = json.dumps(script, ensure_ascii=False)
    interaction_json = json.dumps(interaction_log or [], ensure_ascii=False)
    scenario_json = json.dumps({
        "title": scenario["title"],
        "shadow_name": partner_name,
        "other_name": other_name,
        "shadow_color": scenario["shadow_color"],
        "other_color": scenario["other_color"],
        "bg_type": scenario["bg_type"],
        "mode": mode,
    }, ensure_ascii=False)

    html = r"""
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
    * { margin: 0; padding: 0; box-sizing: border-box; }
    html, body { width: 100%; height: 100%; overflow: hidden; font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, 'PingFang SC', 'Microsoft YaHei', Arial, sans-serif; background: #000; }
    #canvas-container { position: absolute; inset: 0; }
    #canvas-container canvas { display: block; }
    #scene-header {
        position: absolute; top: 16px; left: 50%; transform: translateX(-50%);
        background: rgba(20,20,30,0.72); backdrop-filter: blur(12px);
        padding: 10px 24px; border-radius: 30px; color: white;
        font-size: 15px; z-index: 10; display: flex; align-items: center; gap: 12px;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .live-dot { width: 8px; height: 8px; border-radius: 50%; background: #2ECC71; animation: pulse 2s infinite; }
    @keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:0.4;} }
    #coach-panel {
        position: absolute; top: 80px; right: 24px; width: 320px;
        background: linear-gradient(135deg, rgba(108,99,255,0.92), rgba(139,127,255,0.88));
        backdrop-filter: blur(20px); color: white; padding: 20px; border-radius: 20px;
        box-shadow: 0 12px 40px rgba(108,99,255,0.35); z-index: 10;
        border: 1px solid rgba(255,255,255,0.15);
    }
    #coach-panel .coach-title { display: flex; align-items: center; gap: 8px; font-weight: 700; font-size: 13px; letter-spacing: 1px; margin-bottom: 10px; opacity: 0.95; }
    #coach-text { font-size: 14px; line-height: 1.7; font-weight: 500; }
    #subtitle-area {
        position: absolute; top: 80px; left: 24px; width: 420px; max-width: 44%;
        max-height: calc(100% - 200px); overflow-y: auto; z-index: 10; padding-right: 8px;
    }
    #subtitle-area::-webkit-scrollbar { width: 6px; }
    #subtitle-area::-webkit-scrollbar-thumb { background: rgba(108,99,255,0.5); border-radius: 3px; }
    .subtitle-bubble {
        background: rgba(15,15,25,0.85); backdrop-filter: blur(15px); color: white;
        padding: 10px 16px; border-radius: 12px; margin-bottom: 8px;
        animation: slideUp 0.35s forwards; font-size: 13px;
        border: 1px solid rgba(255,255,255,0.06);
    }
    @keyframes slideUp { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: translateY(0); } }
    .subtitle-bubble.other { border-left: 4px solid #8B7FCF; }
    .subtitle-bubble.victim { border-left: 4px solid #E8A87C; }
    .subtitle-bubble.coach { border-left: 4px solid #6C63FF; }
    .subtitle-bubble.user { border-left: 4px solid #2ECC71; background: rgba(46,204,113,0.18); }
    .subtitle-speaker { font-size: 10px; color: #FFD700; letter-spacing: 1.5px; margin-bottom: 4px; font-weight: 700; }
    .subtitle-text { font-size: 13px; line-height: 1.55; }
    #controls-hint {
        position: absolute; bottom: 16px; left: 24px; color: white; font-size: 12px;
        z-index: 10; background: rgba(20,20,30,0.7); padding: 8px 14px; border-radius: 20px;
        border: 1px solid rgba(255,255,255,0.08);
    }
    .key-hint { display: inline-block; background: rgba(255,255,255,0.2); padding: 2px 8px; border-radius: 4px; margin: 0 3px; font-weight: 700; font-size: 11px; }
    #start-overlay {
        position: absolute; inset: 0; background: linear-gradient(135deg, #141420 0%, #241a35 50%, #2f2145 100%);
        display: flex; flex-direction: column; justify-content: center; align-items: center;
        color: white; z-index: 100; padding: 40px; text-align: center;
    }
    #start-overlay h1 { font-size: 34px; margin-bottom: 16px; font-weight: 700; }
    #start-overlay p { font-size: 15px; opacity: 0.85; margin-bottom: 28px; max-width: 580px; line-height: 1.9; }
    .start-btn {
        padding: 16px 48px; background: linear-gradient(135deg, #6C63FF, #8B7FFF);
        color: white; border: none; border-radius: 40px; font-size: 18px; font-weight: 700;
        cursor: pointer; box-shadow: 0 8px 32px rgba(108,99,255,0.5); transition: all 0.3s;
    }
    .start-btn:hover { transform: translateY(-2px); box-shadow: 0 12px 40px rgba(108,99,255,0.7); }
    #end-overlay {
        position: absolute; inset: 0; background: rgba(0,0,0,0.95);
        display: none; flex-direction: column; justify-content: center; align-items: center;
        color: white; z-index: 100; padding: 40px; text-align: center;
    }
    #end-overlay.show { display: flex; }
    #error-box {
        position: absolute; top: 50%; left: 50%; transform: translate(-50%, -50%);
        background: rgba(220, 38, 38, 0.9); color: white; padding: 24px 32px; border-radius: 16px;
        font-family: monospace; font-size: 13px; max-width: 600px; z-index: 200;
        display: none; white-space: pre-wrap;
    }
</style>
</head>
<body>
<div id="canvas-container"></div>
<div id="scene-header"><div class="live-dot"></div><span id="scene-title">加载中...</span></div>
<div id="coach-panel" style="display:none;">
    <div class="coach-title"><span>🎯</span> 引导</div>
    <div id="coach-text"></div>
</div>
<div id="subtitle-area"></div>
<div id="controls-hint" style="display:none;">
    <span class="key-hint">W</span><span class="key-hint">A</span><span class="key-hint">S</span><span class="key-hint">D</span> 移动 · 按住鼠标左键拖动查看
</div>
<div id="start-overlay">
    <h1>🎮 沉浸式社交体验</h1>
    <p>点击下方按钮开始。<br>· <strong>按住鼠标左键拖动</strong> 查看四周<br>· <strong>W A S D</strong> 分别向前、后、左、右移动</p>
    <button class="start-btn" id="startBtn">开始</button>
    <p id="loading-msg" style="font-size: 13px; opacity: 0.6; margin-top: 20px;">场景加载中...</p>
</div>
<div id="end-overlay"><h1>观察结束</h1><p>返回网页继续。</p></div>
<div id="error-box"></div>

<script type="module">
async function loadThreeFromCDN() {
    const urls = [
        'https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.module.js',
        'https://cdn.staticfile.org/three.js/0.160.0/three.module.js',
        'https://unpkg.com/three@0.160.0/build/three.module.js'
    ];
    for (const url of urls) {
        try {
            const mod = await Promise.race([import(url), new Promise((_, reject) => setTimeout(() => reject(new Error('Timeout')), 5000))]);
            return mod;
        } catch (e) {}
    }
    throw new Error('CDN 加载失败');
}

let THREE;
try {
    THREE = await loadThreeFromCDN();
    document.getElementById('loading-msg').style.display = 'none';
} catch (e) {
    document.getElementById('error-box').style.display = 'block';
    document.getElementById('error-box').textContent = e.message;
    throw e;
}

const SCRIPT = __FULL_SCRIPT__;
const SCENARIO = __SCENARIO__;
const INTERACTION_LOG = __INTERACTION_LOG__;
const MODE = SCENARIO.mode || 'observation';
const BG_TYPE = SCENARIO.bg_type || 'classroom';

let scene, camera, renderer, clock;
let shadowAgent, otherAgent;
let keys = {};
let gameStarted = false;
let audioCtx = null, musicGain = null;
let yaw = 0, pitch = 0, isDragging = false, lastMouseX = 0, lastMouseY = 0;
let t = 0;

function startBackgroundMusic() {
    if (audioCtx) return;
    try {
        audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        musicGain = audioCtx.createGain();
        musicGain.gain.value = 0.0;
        musicGain.connect(audioCtx.destination);
        musicGain.gain.linearRampToValueAtTime(0.035, audioCtx.currentTime + 3);
        let freqs = BG_TYPE === 'party' ? [110, 130, 164, 196] : [146, 174, 220, 261];
        freqs.forEach((f, i) => {
            const osc = audioCtx.createOscillator();
            osc.type = i % 2 === 0 ? 'sine' : 'triangle';
            osc.frequency.value = f;
            const gain = audioCtx.createGain();
            gain.gain.value = 0.07;
            osc.connect(gain); gain.connect(musicGain); osc.start();
        });
    } catch(e) {}
}

function setupMouseLook() {
    const canvas = renderer.domElement;
    canvas.style.cursor = 'grab';
    canvas.addEventListener('mousedown', (e) => {
        if (e.button === 0) { isDragging = true; lastMouseX = e.clientX; lastMouseY = e.clientY; canvas.style.cursor = 'grabbing'; }
    });
    document.addEventListener('mousemove', (e) => {
        if (!isDragging) return;
        yaw -= (e.clientX - lastMouseX) * 0.004;
        pitch -= (e.clientY - lastMouseY) * 0.004;
        pitch = Math.max(-Math.PI/3, Math.min(Math.PI/3, pitch));
        lastMouseX = e.clientX; lastMouseY = e.clientY;
    });
    document.addEventListener('mouseup', () => { isDragging = false; canvas.style.cursor = 'grab'; });
}

function initScene() {
    const W = window.innerWidth, H = window.innerHeight;
    scene = new THREE.Scene();

    if (BG_TYPE === 'party') {
        scene.background = new THREE.Color(0x140C1C);
        scene.fog = new THREE.Fog(0x140C1C, 12, 36);
    } else if (BG_TYPE === 'club_room') {
        scene.background = new THREE.Color(0xE8F0F5);
        scene.fog = new THREE.Fog(0xE8F0F5, 24, 60);
    } else {
        scene.background = new THREE.Color(0xBED3E0);
        scene.fog = new THREE.Fog(0xBED3E0, 28, 68);
    }

    camera = new THREE.PerspectiveCamera(68, W / H, 0.1, 1000);
    camera.position.set(0, 1.65, 7);
    renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
    renderer.setSize(W, H);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = BG_TYPE === 'party' ? 1.15 : 1.02;
    renderer.outputColorSpace = THREE.SRGBColorSpace;
    document.getElementById('canvas-container').appendChild(renderer.domElement);
    clock = new THREE.Clock();
    setupMouseLook();

    if (BG_TYPE === 'party') {
        scene.add(new THREE.AmbientLight(0xffffff, 0.28));
        scene.add(new THREE.HemisphereLight(0xFF88AA, 0x1A0F20, 0.42));
    } else {
        scene.add(new THREE.AmbientLight(0xffffff, 0.48));
        scene.add(new THREE.HemisphereLight(0xfff4e0, 0x8B6F47, 0.55));
    }

    const sun = new THREE.DirectionalLight(0xfff4e0, BG_TYPE === 'party' ? 0.5 : 1.15);
    sun.position.set(12, 18, 10);
    sun.castShadow = true;
    sun.shadow.mapSize.set(2048, 2048);
    sun.shadow.camera.left = -22; sun.shadow.camera.right = 22;
    sun.shadow.camera.top = 22; sun.shadow.camera.bottom = -22;
    sun.shadow.camera.near = 1; sun.shadow.camera.far = 70;
    sun.shadow.bias = -0.0003;
    sun.shadow.normalBias = 0.02;
    scene.add(sun);

    const fill = new THREE.DirectionalLight(0xc8d8ff, 0.42);
    fill.position.set(-10, 9, 8);
    scene.add(fill);

    const rim = new THREE.DirectionalLight(0xffe8c8, 0.5);
    rim.position.set(-6, 8, -16);
    scene.add(rim);

    buildEnvironment();
    createCharacters();

    document.addEventListener('keydown', e => {
        const k = e.key.toLowerCase();
        if (['w','a','s','d','arrowup','arrowdown','arrowleft','arrowright'].includes(k)) { keys[k] = true; e.preventDefault(); }
    });
    document.addEventListener('keyup', e => { keys[e.key.toLowerCase()] = false; });
    window.addEventListener('resize', () => {
        camera.aspect = window.innerWidth / window.innerHeight; camera.updateProjectionMatrix();
        renderer.setSize(window.innerWidth, window.innerHeight);
    });
}

function buildEnvironment() {
    let floorColor, floorRough;
    if (BG_TYPE === 'party') { floorColor = 0x281828; floorRough = 0.55; }
    else if (BG_TYPE === 'club_room') { floorColor = 0xC8CDD6; floorRough = 0.72; }
    else { floorColor = 0xA89578; floorRough = 0.82; }

    const floor = new THREE.Mesh(
        new THREE.PlaneGeometry(50, 50),
        new THREE.MeshStandardMaterial({ color: floorColor, roughness: floorRough, metalness: 0.03 })
    );
    floor.rotation.x = -Math.PI / 2; floor.receiveShadow = true; scene.add(floor);

    const sheen = new THREE.Mesh(
        new THREE.CircleGeometry(10, 40),
        new THREE.MeshBasicMaterial({
            color: 0xffffff, transparent: true,
            opacity: BG_TYPE === 'party' ? 0.03 : 0.05
        })
    );
    sheen.rotation.x = -Math.PI / 2; sheen.position.y = 0.005; scene.add(sheen);

    const wallColor = BG_TYPE === 'party' ? 0x3D2540
                    : (BG_TYPE === 'club_room' ? 0xF0F4FF : 0xE2DACB);
    const wallMat = new THREE.MeshStandardMaterial({ color: wallColor, roughness: 0.95, side: THREE.DoubleSide });

    const backWall = new THREE.Mesh(new THREE.PlaneGeometry(50, 8), wallMat);
    backWall.position.set(0, 4, -18); backWall.receiveShadow = true; scene.add(backWall);

    const leftWall = new THREE.Mesh(new THREE.PlaneGeometry(36, 8), wallMat);
    leftWall.position.set(-18, 4, 0); leftWall.rotation.y = Math.PI / 2;
    leftWall.receiveShadow = true; scene.add(leftWall);

    const rightWall = new THREE.Mesh(new THREE.PlaneGeometry(36, 8), wallMat);
    rightWall.position.set(18, 4, 0); rightWall.rotation.y = -Math.PI / 2;
    rightWall.receiveShadow = true; scene.add(rightWall);

    const ceilingColor = BG_TYPE === 'party' ? 0x1A0F20
                       : (BG_TYPE === 'club_room' ? 0xFAFCFF : 0xF0E8D8);
    const ceiling = new THREE.Mesh(
        new THREE.PlaneGeometry(50, 36),
        new THREE.MeshStandardMaterial({ color: ceilingColor, roughness: 0.98, side: THREE.DoubleSide })
    );
    ceiling.position.set(0, 7.9, 0); ceiling.rotation.x = Math.PI / 2; scene.add(ceiling);

    const skirtMat = new THREE.MeshStandardMaterial({ color: 0x3a3a3a, roughness: 0.7 });
    const skirt = new THREE.Mesh(new THREE.BoxGeometry(50, 0.18, 0.12), skirtMat);
    skirt.position.set(0, 0.09, -17.94); scene.add(skirt);

    if (BG_TYPE === 'classroom') {
        const windowFrameMat = new THREE.MeshStandardMaterial({ color: 0xF6F6F0, roughness: 0.6 });
        for (let i = 0; i < 3; i++) {
            const wx = -12 + i * 12;
            const frame = new THREE.Mesh(new THREE.BoxGeometry(6, 3.2, 0.15), windowFrameMat);
            frame.position.set(wx, 4.6, -17.9); scene.add(frame);

            const glass = new THREE.Mesh(
                new THREE.PlaneGeometry(5.5, 2.7),
                new THREE.MeshBasicMaterial({ color: 0xC9E4F5, transparent: true, opacity: 0.85 })
            );
            glass.position.set(wx, 4.6, -17.82); scene.add(glass);

            const mull = new THREE.Mesh(new THREE.BoxGeometry(0.1, 2.7, 0.06), windowFrameMat);
            mull.position.set(wx, 4.6, -17.78); scene.add(mull);
            const mullH = new THREE.Mesh(new THREE.BoxGeometry(5.5, 0.08, 0.06), windowFrameMat);
            mullH.position.set(wx, 4.6, -17.78); scene.add(mullH);

            const wl = new THREE.PointLight(0xD6EBFF, 0.6, 16);
            wl.position.set(wx, 4.6, -16.8); scene.add(wl);
        }

        const lightBoxMat = new THREE.MeshStandardMaterial({ color: 0xffffff, emissive: 0xffffff, emissiveIntensity: 1.5 });
        for (let i = 0; i < 3; i++) {
            for (let j = 0; j < 2; j++) {
                const lampBox = new THREE.Mesh(new THREE.BoxGeometry(1.6, 0.12, 0.35), lightBoxMat);
                lampBox.position.set(-6 + i * 6, 7.7, -10 + j * 8); scene.add(lampBox);
                const pl = new THREE.PointLight(0xfff4e0, 0.5, 14);
                pl.position.set(-6 + i * 6, 7.4, -10 + j * 8); scene.add(pl);
            }
        }

        const deskMat = new THREE.MeshStandardMaterial({ color: 0xD9C4A0, roughness: 0.6 });
        const deskEdgeMat = new THREE.MeshStandardMaterial({ color: 0x9A8568, roughness: 0.7 });
        const chairMat = new THREE.MeshStandardMaterial({ color: 0x4A5A6A, roughness: 0.75 });
        const legMat = new THREE.MeshStandardMaterial({ color: 0x505050, roughness: 0.5, metalness: 0.5 });

        for (let row = 0; row < 2; row++) {
            for (let col = 0; col < 3; col++) {
                const x = -4 + col * 4.2;
                const z = -6 + row * 3.4;

                const top = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.06, 1.0), deskMat);
                top.position.set(x, 0.79, z); top.castShadow = true; top.receiveShadow = true; scene.add(top);
                const edge = new THREE.Mesh(new THREE.BoxGeometry(2.02, 0.04, 1.02), deskEdgeMat);
                edge.position.set(x, 0.76, z); scene.add(edge);
                for (let dx of [-0.85, 0.85]) for (let dz of [-0.4, 0.4]) {
                    const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.035, 0.035, 0.76, 8), legMat);
                    leg.position.set(x + dx, 0.38, z + dz); leg.castShadow = true; scene.add(leg);
                }
                const shelf = new THREE.Mesh(new THREE.BoxGeometry(1.9, 0.03, 0.9), deskMat);
                shelf.position.set(x, 0.55, z); scene.add(shelf);

                const chairSeat = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.06, 0.55), chairMat);
                chairSeat.position.set(x, 0.5, z + 1.15); chairSeat.castShadow = true; scene.add(chairSeat);
                const chairBack = new THREE.Mesh(new THREE.BoxGeometry(0.55, 0.55, 0.06), chairMat);
                chairBack.position.set(x, 0.78, z + 1.42); chairBack.castShadow = true; scene.add(chairBack);
                for (let dx of [-0.22, 0.22]) for (let dz of [-0.22, 0.22]) {
                    const cleg = new THREE.Mesh(new THREE.CylinderGeometry(0.025, 0.025, 0.5, 6), legMat);
                    cleg.position.set(x + dx, 0.25, z + 1.15 + dz); scene.add(cleg);
                }

                if (Math.random() < 0.6) {
                    const book = new THREE.Mesh(
                        new THREE.BoxGeometry(0.28, 0.05, 0.22),
                        new THREE.MeshStandardMaterial({
                            color: [0xC44B4B, 0x4B7BC4, 0x4BC47B, 0xC4A14B][Math.floor(Math.random()*4)],
                            roughness: 0.8
                        })
                    );
                    book.position.set(x + (Math.random()-0.5)*0.5, 0.84, z + (Math.random()-0.5)*0.3);
                    book.rotation.y = Math.random() * 0.6; scene.add(book);
                }
            }
        }

        const board = new THREE.Mesh(
            new THREE.PlaneGeometry(10, 3),
            new THREE.MeshStandardMaterial({ color: 0x142a1a, roughness: 0.95 })
        );
        board.position.set(0, 2.9, -17.85); scene.add(board);
        const chalk = new THREE.Mesh(
            new THREE.PlaneGeometry(8.5, 2.2),
            new THREE.MeshBasicMaterial({ color: 0x9AA89A, transparent: true, opacity: 0.25 })
        );
        chalk.position.set(0, 2.9, -17.84); scene.add(chalk);

        const podium = new THREE.Mesh(
            new THREE.BoxGeometry(2.4, 1.05, 0.9),
            new THREE.MeshStandardMaterial({ color: 0x7A5433, roughness: 0.7 })
        );
        podium.position.set(0, 0.52, -14.5); podium.castShadow = true; scene.add(podium);
        const podiumTop = new THREE.Mesh(
            new THREE.BoxGeometry(2.6, 0.08, 1.0),
            new THREE.MeshStandardMaterial({ color: 0x9A7548, roughness: 0.65 })
        );
        podiumTop.position.set(0, 1.08, -14.5); scene.add(podiumTop);

        const clock = new THREE.Mesh(
            new THREE.CircleGeometry(0.55, 40),
            new THREE.MeshStandardMaterial({ color: 0xffffff, roughness: 0.5 })
        );
        clock.position.set(12, 5.8, -17.8); scene.add(clock);
        const clockRim = new THREE.Mesh(
            new THREE.TorusGeometry(0.55, 0.06, 12, 40),
            new THREE.MeshStandardMaterial({ color: 0x333333, metalness: 0.7, roughness: 0.4 })
        );
        clockRim.position.set(12, 5.8, -17.79); scene.add(clockRim);

    } else if (BG_TYPE === 'party') {
        for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
            const tile = new THREE.Mesh(
                new THREE.PlaneGeometry(1.5, 1.5),
                new THREE.MeshStandardMaterial({
                    color: (i + j) % 2 === 0 ? 0x3A1F4A : 0x1A0C24,
                    roughness: 0.3, metalness: 0.4
                })
            );
            tile.rotation.x = -Math.PI / 2;
            tile.position.set(-4.5 + i * 1.5, 0.01, -3 + j * 1.5);
            scene.add(tile);
        }

        const neonColors = [0xFF1F7A, 0x00E5FF, 0xFFD700, 0xB300FF];
        for (let i = 0; i < 4; i++) {
            const neon = new THREE.Mesh(
                new THREE.BoxGeometry(0.2, 3.2, 0.2),
                new THREE.MeshStandardMaterial({
                    color: neonColors[i],
                    emissive: neonColors[i],
                    emissiveIntensity: 2.2
                })
            );
            neon.position.set(-8 + i * 5.3, 3.5, -17.8); scene.add(neon);
            const pl = new THREE.PointLight(neonColors[i], 2.0, 20);
            pl.position.set(-8 + i * 5.3, 3.5, -17.0); scene.add(pl);
        }

        const banner = new THREE.Mesh(
            new THREE.PlaneGeometry(9, 1.0),
            new THREE.MeshStandardMaterial({ color: 0xFF4B8B, roughness: 0.6, emissive: 0x4A0025, emissiveIntensity: 0.5 })
        );
        banner.position.set(0, 6.4, -17.7); scene.add(banner);

        const balloonColors = [0xFF6B9D, 0xFFD166, 0x6BCB77, 0x4D96FF, 0xBB7DFF];
        for (let c = 0; c < 5; c++) {
            const cx = -8 + c * 4;
            for (let k = 0; k < 5; k++) {
                const balloon = new THREE.Mesh(
                    new THREE.SphereGeometry(0.32 + Math.random() * 0.08, 22, 22),
                    new THREE.MeshStandardMaterial({
                        color: balloonColors[Math.floor(Math.random() * balloonColors.length)],
                        roughness: 0.28, metalness: 0.05
                    })
                );
                balloon.position.set(
                    cx + (Math.random() - 0.5) * 1.2,
                    2.4 + Math.random() * 2.0,
                    -16 + (Math.random() - 0.5) * 0.8
                );
                balloon.userData.baseY = balloon.position.y;
                balloon.userData.phase = Math.random() * Math.PI * 2;
                balloon.castShadow = true;
                scene.add(balloon);
            }
        }

        for (let i = 0; i < 30; i++) {
            const confetti = new THREE.Mesh(
                new THREE.PlaneGeometry(0.12, 0.2),
                new THREE.MeshBasicMaterial({
                    color: balloonColors[Math.floor(Math.random() * balloonColors.length)],
                    side: THREE.DoubleSide, transparent: true, opacity: 0.9
                })
            );
            confetti.position.set(
                -8 + Math.random() * 16,
                4 + Math.random() * 3,
                -14 + Math.random() * 8
            );
            confetti.rotation.set(Math.random() * 3, Math.random() * 3, Math.random() * 3);
            confetti.userData.rotSpeed = (Math.random() - 0.5) * 1.5;
            scene.add(confetti);
        }

        const barMat = new THREE.MeshStandardMaterial({ color: 0x2A1538, roughness: 0.55, metalness: 0.2 });
        const barTop = new THREE.MeshStandardMaterial({ color: 0x3E2150, roughness: 0.35, metalness: 0.3 });
        const bar = new THREE.Mesh(new THREE.BoxGeometry(6.5, 1.05, 1.4), barMat);
        bar.position.set(-6.5, 0.52, -8); bar.castShadow = true; scene.add(bar);
        const barSurface = new THREE.Mesh(new THREE.BoxGeometry(6.8, 0.1, 1.6), barTop);
        barSurface.position.set(-6.5, 1.1, -8); scene.add(barSurface);

        const cupColors = [0xFF8FB1, 0xFFD166, 0x8BE9FD, 0xFF6B6B, 0x6BCB77];
        for (let i = 0; i < 8; i++) {
            const cup = new THREE.Mesh(
                new THREE.CylinderGeometry(0.08, 0.07, 0.24, 20),
                new THREE.MeshStandardMaterial({
                    color: cupColors[i % cupColors.length],
                    roughness: 0.2, metalness: 0.05, transparent: true, opacity: 0.9
                })
            );
            cup.position.set(-8.5 + i * 0.75, 1.28, -8 + (Math.random()-0.5) * 0.5);
            scene.add(cup);
        }

        const speakerMat = new THREE.MeshStandardMaterial({ color: 0x151515, roughness: 0.65 });
        const speaker = new THREE.Mesh(new THREE.BoxGeometry(1.2, 2.2, 1.1), speakerMat);
        speaker.position.set(9, 1.1, -11); speaker.castShadow = true; scene.add(speaker);
        const cone1 = new THREE.Mesh(new THREE.CircleGeometry(0.3, 20),
            new THREE.MeshStandardMaterial({ color: 0x333333, roughness: 0.4, metalness: 0.6 }));
        cone1.position.set(9, 1.6, -10.44); scene.add(cone1);
        const cone2 = new THREE.Mesh(new THREE.CircleGeometry(0.4, 20),
            new THREE.MeshStandardMaterial({ color: 0x333333, roughness: 0.4, metalness: 0.6 }));
        cone2.position.set(9, 0.75, -10.44); scene.add(cone2);

        const disco = new THREE.Mesh(
            new THREE.SphereGeometry(0.55, 20, 20),
            new THREE.MeshStandardMaterial({ color: 0xDDDDDD, metalness: 0.95, roughness: 0.15 })
        );
        disco.position.set(0, 6.2, -8); scene.add(disco);
        const discoLight = new THREE.PointLight(0xFF88FF, 1.8, 22);
        discoLight.position.set(0, 6.0, -8); scene.add(discoLight);

    } else if (BG_TYPE === 'club_room') {
        const sweepMat = new THREE.MeshStandardMaterial({ color: 0xEDEFF5, roughness: 0.92, side: THREE.DoubleSide });
        const sweepWall = new THREE.Mesh(new THREE.PlaneGeometry(16, 5.5), sweepMat);
        sweepWall.position.set(0, 2.75, -16); scene.add(sweepWall);
        const sweepFloor = new THREE.Mesh(new THREE.PlaneGeometry(16, 4), sweepMat);
        sweepFloor.rotation.x = -Math.PI / 2;
        sweepFloor.position.set(0, 0.01, -14); scene.add(sweepFloor);
        const sweepRoll = new THREE.Mesh(
            new THREE.CylinderGeometry(0.8, 0.8, 16, 24, 1, true, 0, Math.PI),
            sweepMat
        );
        sweepRoll.rotation.z = Math.PI / 2;
        sweepRoll.position.set(0, 0.8, -15.2);
        scene.add(sweepRoll);

        const gridMat = new THREE.MeshStandardMaterial({ color: 0x2A2A2A, metalness: 0.7, roughness: 0.4 });
        for (let i = 0; i < 4; i++) {
            const beam = new THREE.Mesh(new THREE.BoxGeometry(16, 0.1, 0.1), gridMat);
            beam.position.set(0, 6.8, -13 + i * 2.5); scene.add(beam);
        }

        const standMat = new THREE.MeshStandardMaterial({ color: 0x1F1F1F, metalness: 0.6, roughness: 0.35 });
        const softboxMat = new THREE.MeshStandardMaterial({
            color: 0xFFFFFF, emissive: 0xFFFFFF, emissiveIntensity: 1.4
        });

        const standL = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 2.4, 10), standMat);
        standL.position.set(-4.5, 1.2, -4); scene.add(standL);
        const softboxL = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.0, 0.15), softboxMat);
        softboxL.position.set(-4.5, 2.5, -4); softboxL.rotation.y = 0.25; scene.add(softboxL);
        const mainLight = new THREE.PointLight(0xfff8e7, 2.0, 20);
        mainLight.position.set(-4.5, 2.5, -4); scene.add(mainLight);

        const standR = new THREE.Mesh(new THREE.CylinderGeometry(0.04, 0.04, 2.4, 10), standMat);
        standR.position.set(4.5, 1.2, -4); scene.add(standR);
        const softboxR = new THREE.Mesh(new THREE.BoxGeometry(1.4, 1.0, 0.15), softboxMat);
        softboxR.position.set(4.5, 2.5, -4); softboxR.rotation.y = -0.25; scene.add(softboxR);
        const fillLight = new THREE.PointLight(0xfff4e0, 1.4, 18);
        fillLight.position.set(4.5, 2.5, -4); scene.add(fillLight);

        const reflector = new THREE.Mesh(
            new THREE.PlaneGeometry(1.6, 1.1),
            new THREE.MeshStandardMaterial({ color: 0xFFFFFF, roughness: 0.35, metalness: 0.1 })
        );
        reflector.position.set(0, 1.6, -6);
        reflector.rotation.x = -0.4;
        scene.add(reflector);

        const tripodMat = new THREE.MeshStandardMaterial({ color: 0x2A2A2A, metalness: 0.6, roughness: 0.4 });
        for (let a = 0; a < 3; a++) {
            const leg = new THREE.Mesh(new THREE.CylinderGeometry(0.03, 0.04, 1.6, 8), tripodMat);
            leg.position.set(Math.cos(a * Math.PI * 2 / 3) * 0.35, 0.8, -3 + Math.sin(a * Math.PI * 2 / 3) * 0.35);
            leg.rotation.z = Math.cos(a * Math.PI * 2 / 3) * 0.15;
            leg.rotation.x = Math.sin(a * Math.PI * 2 / 3) * 0.15;
            scene.add(leg);
        }
        const camBody = new THREE.Mesh(
            new THREE.BoxGeometry(0.55, 0.4, 0.32),
            new THREE.MeshStandardMaterial({ color: 0x0F0F0F, roughness: 0.4, metalness: 0.3 })
        );
        camBody.position.set(0, 1.7, -3); scene.add(camBody);
        const lens = new THREE.Mesh(
            new THREE.CylinderGeometry(0.14, 0.16, 0.28, 24),
            new THREE.MeshStandardMaterial({ color: 0x1A1A1A, roughness: 0.25, metalness: 0.6 })
        );
        lens.rotation.x = Math.PI / 2;
        lens.position.set(0, 1.7, -2.8); scene.add(lens);
        const lensGlass = new THREE.Mesh(
            new THREE.CircleGeometry(0.12, 24),
            new THREE.MeshStandardMaterial({ color: 0x2A4A6A, metalness: 0.9, roughness: 0.05, emissive: 0x112244, emissiveIntensity: 0.4 })
        );
        lensGlass.position.set(0, 1.7, -2.66); scene.add(lensGlass);

        const boardMat = new THREE.MeshStandardMaterial({ color: 0x6B4423, roughness: 0.85 });
        const boardBack = new THREE.Mesh(new THREE.BoxGeometry(4.2, 2.6, 0.1), boardMat);
        boardBack.position.set(-8, 2.2, -15); scene.add(boardBack);
        const posterColors = [0xFF6B9D, 0x6BCB77, 0x4D96FF, 0xFFD166];
        for (let i = 0; i < 4; i++) {
            const poster = new THREE.Mesh(
                new THREE.PlaneGeometry(0.85, 1.15),
                new THREE.MeshStandardMaterial({ color: posterColors[i], roughness: 0.7 })
            );
            poster.position.set(-8 + (i - 1.5) * 0.95, 2.3, -14.94);
            poster.rotation.z = (Math.random() - 0.5) * 0.08;
            scene.add(poster);
        }

        const boxMat = new THREE.MeshStandardMaterial({ color: 0x8A6B4A, roughness: 0.8 });
        const propBox1 = new THREE.Mesh(new THREE.BoxGeometry(1.0, 0.7, 0.7), boxMat);
        propBox1.position.set(7, 0.35, -13.5); propBox1.castShadow = true; scene.add(propBox1);
        const propBox2 = new THREE.Mesh(new THREE.BoxGeometry(0.8, 0.6, 0.6), boxMat);
        propBox2.position.set(7.6, 0.3, -14.3); propBox2.rotation.y = 0.5; scene.add(propBox2);

        const sofaMat = new THREE.MeshStandardMaterial({ color: 0x3A4A5A, roughness: 0.9 });
        const sofaBase = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.55, 0.9), sofaMat);
        sofaBase.position.set(8, 0.28, -8); sofaBase.castShadow = true; scene.add(sofaBase);
        const sofaBack = new THREE.Mesh(new THREE.BoxGeometry(2.4, 0.9, 0.3), sofaMat);
        sofaBack.position.set(8, 0.85, -8.4); scene.add(sofaBack);
    }
}

function makeLotusAgent(name, colorHex, bodyScale) {
    const group = new THREE.Group();
    const baseColor = new THREE.Color(colorHex);
    const darkColor = baseColor.clone().multiplyScalar(0.82);
    const lightColor = baseColor.clone().lerp(new THREE.Color(0xffffff), 0.18);

    const skinMat = new THREE.MeshStandardMaterial({ color: 0xFFD7B4, roughness: 0.62, metalness: 0.02 });
    const shirtMat = new THREE.MeshStandardMaterial({ color: baseColor.getHex(), roughness: 0.72 });
    const shirtDarkMat = new THREE.MeshStandardMaterial({ color: darkColor.getHex(), roughness: 0.78 });
    const shirtLightMat = new THREE.MeshStandardMaterial({ color: lightColor.getHex(), roughness: 0.7 });
    const pantsMat = new THREE.MeshStandardMaterial({ color: 0x1E1E28, roughness: 0.88 });
    const shoeMat = new THREE.MeshStandardMaterial({ color: 0x141414, roughness: 0.6, metalness: 0.1 });
    const hairMat = new THREE.MeshStandardMaterial({ color: 0x241813, roughness: 0.92 });
    const eyeWhiteMat = new THREE.MeshStandardMaterial({ color: 0xFFFFFF, roughness: 0.3 });
    const irisMat = new THREE.MeshStandardMaterial({ color: 0x3A2211, roughness: 0.4 });
    const pupilMat = new THREE.MeshStandardMaterial({ color: 0x000000, roughness: 0.2 });
    const mouthMat = new THREE.MeshStandardMaterial({ color: 0x9C4A4A, roughness: 0.55 });
    const browMat = new THREE.MeshStandardMaterial({ color: 0x241813, roughness: 0.85 });

    const upperLegGeo = new THREE.CylinderGeometry(0.115, 0.10, 0.42, 16);
    const lowerLegGeo = new THREE.CylinderGeometry(0.092, 0.075, 0.42, 16);
    const kneeGeo = new THREE.SphereGeometry(0.10, 14, 14);

    [-1, 1].forEach(side => {
        const x = 0.145 * side;
        const uLeg = new THREE.Mesh(upperLegGeo, pantsMat);
        uLeg.position.set(x, 0.62, 0); uLeg.castShadow = true; group.add(uLeg);
        const knee = new THREE.Mesh(kneeGeo, pantsMat);
        knee.position.set(x, 0.42, 0.01); group.add(knee);
        const lLeg = new THREE.Mesh(lowerLegGeo, pantsMat);
        lLeg.position.set(x, 0.21, 0.01); lLeg.castShadow = true; group.add(lLeg);

        const shoe = new THREE.Mesh(new THREE.BoxGeometry(0.17, 0.09, 0.30), shoeMat);
        shoe.position.set(x, 0.045, 0.05); shoe.castShadow = true; group.add(shoe);
        const toe = new THREE.Mesh(new THREE.SphereGeometry(0.085, 14, 12), shoeMat);
        toe.position.set(x, 0.05, 0.18); toe.scale.set(1, 0.55, 1.35); group.add(toe);
    });

    const torso = new THREE.Mesh(
        new THREE.CylinderGeometry(0.30 * bodyScale, 0.26 * bodyScale, 0.66, 24),
        shirtMat
    );
    torso.position.y = 1.16; torso.castShadow = true; group.add(torso);
    torso.userData.baseY = 1.16;

    const chest = new THREE.Mesh(
        new THREE.SphereGeometry(0.235 * bodyScale, 20, 16, 0, Math.PI * 2, 0, Math.PI * 0.5),
        shirtLightMat
    );
    chest.position.set(0, 1.27, 0.04);
    chest.scale.set(1, 0.7, 0.7); group.add(chest);

    const collar = new THREE.Mesh(
        new THREE.TorusGeometry(0.135, 0.028, 10, 24),
        shirtDarkMat
    );
    collar.position.y = 1.51; collar.rotation.x = Math.PI / 2; group.add(collar);

    const neckline = new THREE.Mesh(
        new THREE.TorusGeometry(0.082, 0.012, 8, 16, Math.PI),
        skinMat
    );
    neckline.position.set(0, 1.46, 0.10);
    neckline.rotation.x = Math.PI; group.add(neckline);

    const shoulderGeo = new THREE.SphereGeometry(0.085, 16, 16);
    const upperArmGeo = new THREE.CylinderGeometry(0.078, 0.066, 0.34, 14);
    const lowerArmGeo = new THREE.CylinderGeometry(0.058, 0.05, 0.32, 14);
    const elbowGeo = new THREE.SphereGeometry(0.066, 12, 12);
    const handGeo = new THREE.SphereGeometry(0.062, 14, 12);

    [-1, 1].forEach(side => {
        const x = 0.37 * bodyScale * side;
        const sh = new THREE.Mesh(shoulderGeo, shirtMat);
        sh.position.set(0.34 * bodyScale * side, 1.42, 0.02); group.add(sh);

        const uArm = new THREE.Mesh(upperArmGeo, shirtMat);
        uArm.position.set(x, 1.24, 0.02);
        uArm.rotation.z = -0.06 * side;
        uArm.castShadow = true; group.add(uArm);

        const elbow = new THREE.Mesh(elbowGeo, shirtDarkMat);
        elbow.position.set(x + 0.02 * side, 1.06, 0.02); group.add(elbow);

        const lArm = new THREE.Mesh(lowerArmGeo, skinMat);
        lArm.position.set(x + 0.035 * side, 0.89, 0.02);
        lArm.castShadow = true; group.add(lArm);

        const hand = new THREE.Mesh(handGeo, skinMat);
        hand.position.set(x + 0.04 * side, 0.71, 0.02);
        hand.scale.set(1, 0.9, 0.7); group.add(hand);
    });

    const neck = new THREE.Mesh(
        new THREE.CylinderGeometry(0.068, 0.078, 0.12, 14),
        skinMat
    );
    neck.position.y = 1.56; group.add(neck);

    const head = new THREE.Mesh(new THREE.SphereGeometry(0.155, 32, 32), skinMat);
    head.position.y = 1.73;
    head.scale.set(0.96, 1.05, 0.98);
    head.castShadow = true; group.add(head);

    const jaw = new THREE.Mesh(
        new THREE.SphereGeometry(0.11, 20, 16, 0, Math.PI * 2, Math.PI * 0.5, Math.PI * 0.5),
        skinMat
    );
    jaw.position.set(0, 1.655, 0.02);
    jaw.scale.set(1, 0.72, 0.95); group.add(jaw);

    const hairCap = new THREE.Mesh(
        new THREE.SphereGeometry(0.168, 32, 32, 0, Math.PI * 2, 0, Math.PI * 0.55),
        hairMat
    );
    hairCap.position.y = 1.745; group.add(hairCap);

    const hairBack = new THREE.Mesh(
        new THREE.SphereGeometry(0.162, 32, 32, 0, Math.PI, 0, Math.PI * 0.7),
        hairMat
    );
    hairBack.position.set(0, 1.72, -0.005);
    hairBack.rotation.y = Math.PI; group.add(hairBack);

    const bangs = new THREE.Mesh(
        new THREE.SphereGeometry(0.16, 24, 16, 0, Math.PI * 2, 0, Math.PI * 0.32),
        hairMat
    );
    bangs.position.set(0, 1.735, 0.02);
    bangs.rotation.x = 0.18; group.add(bangs);

    const earGeo = new THREE.SphereGeometry(0.028, 12, 12);
    [-1, 1].forEach(side => {
        const ear = new THREE.Mesh(earGeo, skinMat);
        ear.position.set(0.152 * side, 1.72, 0.01);
        ear.scale.set(0.5, 1, 0.8); group.add(ear);
    });

    const eyeWhiteGeo = new THREE.SphereGeometry(0.026, 14, 14);
    const irisGeo = new THREE.SphereGeometry(0.014, 12, 12);
    const pupilGeo = new THREE.SphereGeometry(0.007, 10, 10);
    const hlGeo = new THREE.SphereGeometry(0.004, 8, 8);
    const hlMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
    [-1, 1].forEach(side => {
        const white = new THREE.Mesh(eyeWhiteGeo, eyeWhiteMat);
        white.position.set(0.052 * side, 1.745, 0.132);
        white.scale.set(1, 0.9, 0.6); group.add(white);

        const iris = new THREE.Mesh(irisGeo, irisMat);
        iris.position.set(0.052 * side, 1.745, 0.150); group.add(iris);

        const pupil = new THREE.Mesh(pupilGeo, pupilMat);
        pupil.position.set(0.052 * side, 1.745, 0.158); group.add(pupil);

        const hl = new THREE.Mesh(hlGeo, hlMat);
        hl.position.set(0.049 * side, 1.749, 0.162); group.add(hl);
    });

    const browGeo = new THREE.BoxGeometry(0.045, 0.009, 0.014);
    [-1, 1].forEach(side => {
        const brow = new THREE.Mesh(browGeo, browMat);
        brow.position.set(0.052 * side, 1.785, 0.140);
        brow.rotation.z = side * -0.08;
        group.add(brow);
    });

    const nose = new THREE.Mesh(new THREE.SphereGeometry(0.022, 12, 12), skinMat);
    nose.position.set(0, 1.712, 0.152);
    nose.scale.set(0.8, 0.9, 0.9); group.add(nose);

    const mouth = new THREE.Mesh(
        new THREE.TorusGeometry(0.028, 0.007, 6, 20, Math.PI),
        mouthMat
    );
    mouth.position.set(0, 1.672, 0.145);
    mouth.rotation.x = Math.PI; group.add(mouth);

    const canvas = document.createElement('canvas');
    canvas.width = 512; canvas.height = 128;
    const ctx = canvas.getContext('2d');
    ctx.fillStyle = 'rgba(0,0,0,0.82)';
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(0, 0, 512, 128, 36); else ctx.rect(0, 0, 512, 128);
    ctx.fill();
    ctx.strokeStyle = 'rgba(255,255,255,0.28)';
    ctx.lineWidth = 3; ctx.stroke();
    ctx.fillStyle = 'white';
    ctx.font = 'bold 56px "Inter", "Segoe UI", Arial, sans-serif';
    ctx.textAlign = 'center'; ctx.textBaseline = 'middle';
    ctx.fillText(name, 256, 68);
    const tex = new THREE.CanvasTexture(canvas);
    tex.anisotropy = 4;
    const sprite = new THREE.Sprite(
        new THREE.SpriteMaterial({ map: tex, depthTest: false, transparent: true })
    );
    sprite.scale.set(1.7, 0.42, 1);
    sprite.position.y = 2.2;
    group.add(sprite);

    group.userData.baseTorsoY = 1.16;
    group.userData.phase = Math.random() * Math.PI * 2;
    group.userData.torso = torso;
    return group;
}

function createCharacters() {
    shadowAgent = makeLotusAgent(SCENARIO.shadow_name, parseInt(SCENARIO.shadow_color), 1.0);
    shadowAgent.position.set(2.4, 0, -2.8);
    shadowAgent.rotation.y = Math.PI * 0.85;
    scene.add(shadowAgent);

    otherAgent = makeLotusAgent(SCENARIO.other_name, parseInt(SCENARIO.other_color), 1.22);
    otherAgent.position.set(-2.4, 0, -3.6);
    otherAgent.rotation.y = Math.PI * 0.35;
    scene.add(otherAgent);
}

function updateMovement(delta) {
    if (!gameStarted) return;
    camera.quaternion.setFromEuler(new THREE.Euler(pitch, yaw, 0, 'YXZ'));
    const speed = 3.0;
    let mx = 0, mz = 0;
    if (keys['w'] || keys['arrowup']) mz -= 1;
    if (keys['s'] || keys['arrowdown']) mz += 1;
    if (keys['a'] || keys['arrowleft']) mx -= 1;
    if (keys['d'] || keys['arrowright']) mx += 1;
    if (mx !== 0 || mz !== 0) {
        const len = Math.sqrt(mx*mx + mz*mz); mx /= len; mz /= len;
        const fx = -Math.sin(yaw), fz = -Math.cos(yaw);
        const rx = Math.cos(yaw), rz = -Math.sin(yaw);
        camera.position.x += (fx * -mz + rx * mx) * speed * delta;
        camera.position.z += (fz * -mz + rz * mx) * speed * delta;
        camera.position.x = Math.max(-14, Math.min(14, camera.position.x));
        camera.position.z = Math.max(-14, Math.min(14, camera.position.z));
    }
    camera.position.y = 1.65;
}

function updateIdle(delta) {
    t += delta;
    [shadowAgent, otherAgent].forEach((agent, i) => {
        if (!agent) return;
        agent.userData.phase = (agent.userData.phase || 0) + delta * (i === 0 ? 1.05 : 0.9);
        const p = agent.userData.phase;
        if (agent.userData.torso) {
            agent.userData.torso.position.y = 1.16 + Math.sin(p) * 0.007;
        }
        const baseRot = i === 0 ? Math.PI * 0.85 : Math.PI * 0.35;
        agent.rotation.y = baseRot + Math.sin(p * 0.42) * 0.06;
    });

    if (BG_TYPE === 'party') {
        scene.traverse(obj => {
            if (obj.userData && obj.userData.baseY !== undefined && obj.userData.phase !== undefined) {
                obj.userData.phase += delta * 0.7;
                obj.position.y = obj.userData.baseY + Math.sin(obj.userData.phase) * 0.08;
            }
            if (obj.userData && obj.userData.rotSpeed !== undefined) {
                obj.rotation.z += obj.userData.rotSpeed * delta * 0.5;
                obj.rotation.x += obj.userData.rotSpeed * delta * 0.3;
            }
        });
    }
}

function speak(text, speaker, onEnd) {
    showSubtitle(text, speaker);
    if ('speechSynthesis' in window) {
        try {
            window.speechSynthesis.cancel();
            const u = new SpeechSynthesisUtterance(text);
            u.lang = 'zh-CN'; 
            u.rate = 1.0;
            u.pitch = speaker === 'victim' ? 0.95 : (speaker === 'coach' ? 1.0 : 1.05);
            const voices = speechSynthesis.getVoices();
            const zh = voices.find(v => v.lang && v.lang.includes('zh'));
            if (zh) u.voice = zh;
            u.onend = () => { if (onEnd) onEnd(); };
            u.onerror = () => { setTimeout(() => { if (onEnd) onEnd(); }, text.length * 60); };
            speechSynthesis.speak(u);
        } catch(e) { setTimeout(() => { if (onEnd) onEnd(); }, text.length * 60); }
    } else {
        setTimeout(() => { if (onEnd) onEnd(); }, text.length * 60);
    }
}

function showSubtitle(text, speaker) {
    const area = document.getElementById('subtitle-area');
    const bubble = document.createElement('div');
    bubble.className = 'subtitle-bubble ' + speaker;
    const names = { other: SCENARIO.shadow_name, victim: SCENARIO.other_name, coach: '引导', user: '你' };
    bubble.innerHTML = `<div class="subtitle-speaker">${names[speaker] || speaker}</div><div class="subtitle-text">${text}</div>`;
    area.appendChild(bubble);
    while (area.children.length > 50) area.removeChild(area.firstChild);
    area.scrollTop = area.scrollHeight;
}
function setCoachText(text) { document.getElementById('coach-text').textContent = text; }

function playObservation() {
    document.getElementById('subtitle-area').innerHTML = '';
    const rounds = SCRIPT.observation.rounds;
    let ri = 0, li = 0;
    function next() {
        if (ri >= rounds.length) {
            setTimeout(() => {
                setCoachText("观察结束。请返回网页继续。");
                speak("观察结束。请返回网页继续。", 'coach', () => {
                    setTimeout(() => {
                        document.getElementById('end-overlay').classList.add('show');
                        try { window.parent.postMessage({ type: 'observation_complete' }, '*'); } catch(e) {}
                    }, 1500);
                });
            }, 1500);
            return;
        }
        const round = rounds[ri];
        if (li === 0) setCoachText(round.coach_task);
        if (li >= round.lines.length) { ri++; li = 0; setTimeout(next, 1500); return; }
        const line = round.lines[li];
        speak(line.text, line.speaker, () => { li++; setTimeout(next, 1200); });
    }
    setTimeout(next, 500);
}

function playInteraction() {
    const area = document.getElementById('subtitle-area');
    area.innerHTML = '';
    const names = { other: SCENARIO.shadow_name, victim: SCENARIO.other_name, coach: '引导', user: '你' };

    if (!INTERACTION_LOG || INTERACTION_LOG.length === 0) {
        setCoachText("你现在可以加入对话了。");
        speak("你现在可以加入对话了。", 'coach');
        return;
    }
    INTERACTION_LOG.forEach(m => {
        const spk = m.role === 'user' ? 'user' : (m.role === 'other' ? 'other' : 'victim');
        const bubble = document.createElement('div');
        bubble.className = 'subtitle-bubble ' + spk;
        bubble.innerHTML = `<div class="subtitle-speaker">${names[spk] || spk}</div><div class="subtitle-text">${m.content}</div>`;
        area.appendChild(bubble);
    });
    area.scrollTop = area.scrollHeight;
    setCoachText("对话继续中...");

    const last = INTERACTION_LOG[INTERACTION_LOG.length - 1];
    if (last && last.role !== 'user') {
        const spk = last.role === 'other' ? 'other' : 'victim';
        setTimeout(() => speak(last.content, spk), 400);
    }
}

function animate() {
    requestAnimationFrame(animate);
    const delta = Math.min(clock.getDelta(), 0.1);
    updateMovement(delta);
    updateIdle(delta);
    renderer.render(scene, camera);
}

document.getElementById('startBtn').addEventListener('click', function() {
    document.getElementById('start-overlay').style.display = 'none';
    document.getElementById('coach-panel').style.display = 'block';
    document.getElementById('controls-hint').style.display = 'block';
    gameStarted = true;
    startBackgroundMusic();
    document.getElementById('scene-title').textContent = SCENARIO.title;
    if (MODE === 'observation') {
        setTimeout(() => {
            setCoachText("走近一点，听听他们在说什么。");
            speak("走近一点，听听他们在说什么。", 'coach', () => setTimeout(playObservation(), 1500));
        }, 800);
    } else {
        setTimeout(() => {
            setCoachText("你现在可以加入对话了。");
            speak("你现在可以加入对话了。", 'coach', () => setTimeout(playInteraction(), 1000));
        }, 800);
    }
});

initScene();
animate();
</script>
</body>
</html>
"""
    html = html.replace("__FULL_SCRIPT__", script_json)
    html = html.replace("__SCENARIO__", scenario_json)
    html = html.replace("__INTERACTION_LOG__", interaction_json)
    return html


# ==================== Drag Assignment HTML ====================
def build_drag_assignment_html(scenario, partner_name, other_name):
    roles = scenario["roles"]
    html = r"""
<!DOCTYPE html>
<html>
<head><meta charset="UTF-8">
<style>
    body { font-family: 'Inter', 'Segoe UI', -apple-system, 'PingFang SC', 'Microsoft YaHei', sans-serif; background: #141420; color: white; padding: 20px; margin: 0; }
    h2 { text-align: center; margin-bottom: 22px; font-weight: 700; }
    .pool { display: flex; gap: 10px; flex-wrap: wrap; justify-content: center; min-height: 72px; border: 2px dashed #3a3a52; border-radius: 12px; padding: 15px; margin-bottom: 20px; }
    .task { background: linear-gradient(135deg, #6C63FF, #8B7FFF); padding: 10px 22px; border-radius: 8px; cursor: grab; font-weight: bold; box-shadow: 0 4px 12px rgba(108,99,255,0.35); }
    .task:active { cursor: grabbing; }
    .grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 15px; }
    .zone { background: #1e1e2e; border-radius: 12px; padding: 15px; min-height: 150px; border: 2px dashed #3a3a52; transition: all 0.2s; }
    .zone.hover { border-color: #6C63FF; background: #282842; }
    .zone-title { font-size: 16px; font-weight: bold; margin-bottom: 10px; border-bottom: 1px solid #333; padding-bottom: 8px; }
    .assigned { background: linear-gradient(135deg, #2ECC71, #27AE60); padding: 8px 10px; border-radius: 6px; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; font-size: 14px; color: #001a08; font-weight: bold; }
    .assigned span.x { cursor: pointer; opacity: 0.7; }
    .assigned span.x:hover { opacity: 1; }
    .btn { display: block; width: 100%; padding: 15px; background: linear-gradient(135deg, #6C63FF, #8B7FFF); color: white; border: none; border-radius: 8px; font-size: 17px; margin-top: 20px; cursor: pointer; font-weight: bold; }
    .btn:disabled { opacity: 0.4; cursor: not-allowed; }
</style>
</head>
<body>
<h2>🧩 将任务拖拽给正确的人</h2>
<div class="pool" id="pool"></div>
<div class="grid">
    <div class="zone" data-p="shadow"><div class="zone-title">__SHADOW__</div><div class="items"></div></div>
    <div class="zone" data-p="other"><div class="zone-title">__OTHER__</div><div class="items"></div></div>
    <div class="zone" data-p="user"><div class="zone-title">我</div><div class="items"></div></div>
</div>
<button class="btn" id="sub" disabled>提交分配</button>

<script>
const ROLES = __ROLES__;
let assign = { shadow: [], other: [], user: [] };
let dragging = null;
const pool = document.getElementById('pool');

function render() {
    pool.innerHTML = '';
    ROLES.forEach(r => {
        const assigned = Object.values(assign).flat().includes(r);
        if (!assigned) {
            const d = document.createElement('div');
            d.className = 'task'; d.draggable = true; d.textContent = r;
            d.ondragstart = (e) => { dragging = r; e.dataTransfer.setData('text/plain', r); };
            pool.appendChild(d);
        }
    });
    document.querySelectorAll('.zone').forEach(z => {
        const p = z.dataset.p;
        const items = z.querySelector('.items');
        items.innerHTML = '';
        assign[p].forEach(r => {
            const d = document.createElement('div');
            d.className = 'assigned';
            const txt = document.createElement('span'); txt.textContent = r;
            const x = document.createElement('span'); x.className = 'x'; x.textContent = '✕';
            x.onclick = () => { assign[p] = assign[p].filter(i => i !== r); render(); };
            d.appendChild(txt); d.appendChild(x); items.appendChild(d);
        });
    });
    const total = Object.values(assign).flat().length;
    document.getElementById('sub').disabled = total !== ROLES.length;
}

document.querySelectorAll('.zone').forEach(z => {
    z.ondragover = (e) => { e.preventDefault(); z.classList.add('hover'); };
    z.ondragleave = () => z.classList.remove('hover');
    z.ondrop = (e) => {
        e.preventDefault(); z.classList.remove('hover');
        const r = e.dataTransfer.getData('text/plain') || dragging;
        if (!r) return;
        Object.keys(assign).forEach(k => assign[k] = assign[k].filter(i => i !== r));
        assign[z.dataset.p].push(r); render();
    };
});

document.getElementById('sub').onclick = () => {
    window.parent.postMessage({ type: 'drag_complete', result: assign }, '*');
    document.getElementById('sub').textContent = '已提交';
    document.getElementById('sub').disabled = true;
};

render();
</script>
</body>
</html>
"""
    html = html.replace("__ROLES__", json.dumps(roles, ensure_ascii=False))
    html = html.replace("__SHADOW__", partner_name)
    html = html.replace("__OTHER__", other_name)
    return html

# ==================== 动态密码与门禁控制 ====================
def get_daily_password():
    """基于当前日期自动生成每日动态密码"""
    secret_salt = "UIST_Social_Experience_2026" 
    today_str = datetime.now().strftime("%Y%m%d")
    raw_str = f"{secret_salt}_{today_str}"
    hash_obj = hashlib.md5(raw_str.encode('utf-8'))
    return hash_obj.hexdigest()[:6].upper()

def check_access():
    """检查系统是否开启，并校验密码"""
    try:
        with get_conn() as conn:
            row = conn.execute(text("SELECT is_active FROM app_config WHERE id = 1")).fetchone()
            is_active = bool(row[0]) if row else True
    except Exception as e:
        st.error(f"连接系统配置失败：{e}")
        st.stop()

    if not is_active:
        st.markdown("---")
        st.error("🔒 **系统维护中**\n\n实验当前已关闭，请稍后再试或联系招募人员。")
        st.stop()

    if st.session_state.get("authenticated"):
        return True

    st.title("🎮 沉浸式社交体验")
    st.markdown("### 请输入访问密码")
    st.caption("为了保护实验的独立性，实验每天更新一次访问密码。请向招募人员获取今日密码。")

    with st.form("login_form"):
        pwd_input = st.text_input("今日访问密码", type="password", placeholder="请输入 6 位字母/数字组合")
        submit = st.form_submit_button("进入系统", type="primary", use_container_width=True)
        
        if submit:
            correct_password = get_daily_password()
            if pwd_input.strip().upper() == correct_password.upper():
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("密码错误，请检查大小写或联系招募人员确认今日密码。")
                
    with st.expander("🔧 管理员入口"):
        admin_pwd = st.text_input("输入管理员密码", type="password", key="admin_pwd_input")
        if admin_pwd == "admin888":
            st.success(f"今日访问密码是：**{get_daily_password()}**")
            st.info("将上述密码发给招募人员即可。")
            st.caption(f"系统开关状态：{'🟢 开启' if is_active else '🔴 关闭'}")
            
    st.stop()

# ==================== 场景动态平衡分配 ====================
def assign_scene_balanced(gender):
    """根据性别动态分配最少使用的场景"""
    if gender == "Male":
        pool = ["group_project", "dorm_party"]
    else:
        pool = ["group_project", "dorm_party", "campus_club"]
    
    try:
        with get_conn() as conn:
            rows = conn.execute(
                text("SELECT scenario, COUNT(*) FROM sessions WHERE gender = :g AND scenario IS NOT NULL GROUP BY scenario"), 
                {"g": gender}
            ).fetchall()
            counts = {row[0]: row[1] for row in rows}
    except Exception:
        logger.warning("分配场景查询数据库失败，将使用纯随机")
        counts = {}
    
    min_count = float('inf')
    least_used_scenes = []
    
    for s in pool:
        c = counts.get(s, 0)
        if c < min_count:
            min_count = c
            least_used_scenes = [s]
        elif c == min_count:
            least_used_scenes.append(s)
            
    return random.choice(least_used_scenes)

# ==================== Main Flow ====================
init_db()
check_access()

# ============ Step -1: Basic info ============
if st.session_state.step == -1:
    st.markdown("### 参与者信息")
    col1, col2 = st.columns(2)
    with col1:
        pid = st.text_input("参与者 ID (建议带前缀如 zh_001)", value=st.session_state.participant_id)
    with col2:
        gender = st.selectbox("你的性别", ["Male", "Female"])

    st.markdown("---")
    st.markdown("### 开始之前")
    st.caption("在接下来的几个日常社交场景中，会有一位搭档和你一起参与。")

    if st.button("下一步 →", type="primary", use_container_width=True):
        if not pid:
            st.error("请输入参与者 ID。")
        else:
            st.session_state.participant_id = pid
            st.session_state.gender = gender
            st.session_state.start_ts = datetime.now().isoformat()
            partner_name, _ = get_names(gender)
            st.session_state.shadow_session = {
                "history": [],
                "shadow_name": partner_name,
                "facets": [],
                "self_profile": None,
                "candidate_positions": [],
            }
            
            # 记录初始化
            try:
                with get_conn() as conn:
                    conn.execute(
                        text("""
                            INSERT INTO sessions (id, gender, start_time)
                            VALUES (:id, :gender, :st)
                            ON CONFLICT (id) DO UPDATE SET gender = EXCLUDED.gender
                        """),
                        {"id": pid, "gender": gender, "st": st.session_state.start_ts},
                    )
            except Exception:
                logger.exception("init session failed")
            log_event(pid, -1, "session_start", {"gender": gender})
            
            st.session_state.step = 0
            st.rerun()

# ============ Step 0: Quick warm-up ============
elif st.session_state.step == 0:
    partner_name = st.session_state.shadow_session["shadow_name"]
    st.markdown("### 快速热身")
    st.caption("几个关于你平时如何与他人合作的问题。大约需要 2 分钟。")

    with st.form("self_profile_form"):
        col1, col2 = st.columns(2)
        with col1:
            team_role = st.selectbox(
                "在团队中，你通常是那个：",
                ["推动事情向前发展的人", "照顾大家情绪的人",
                 "默默把事情做好的人", "先观察再行动的人"],
            )
            reaction = st.selectbox(
                "当朋友陷入难以抉择的境地时，你的第一反应是：",
                ["列出各种选择的利弊", "先倾听，不急着给建议",
                 "试着缓和气氛", "催促他们赶紧做决定"],
            )
            familiarity = st.selectbox(
                "和不太熟的人在一起时，你更在意：",
                ["说正确的话", "让他们感到舒服",
                 "避免尴尬的沉默", "顺其自然"],
            )
        with col2:
            care_about = st.multiselect(
                "你在意的事情：",
                ["做对事情", "大家都自在", "效率",
                 "被认可", "不麻烦别人", "留有余地"],
                default=["大家都自在"],
            )
            worry = st.text_input(
                "在社交场合中，你最担心什么？",
                placeholder="例如：沉默、说错话、被忽视……",
            )
            strengths = st.text_input(
                "你的3个优势（用逗号分隔）",
                placeholder="例如：细心、可靠、容易交流",
            )
            weaknesses = st.text_input(
                "你的3个劣势（用逗号分隔）",
                placeholder="例如：想太多、不懂拒绝、容易焦虑",
            )

        submitted = st.form_submit_button(
            "继续 →", type="primary", use_container_width=True
        )

    if submitted:
        profile = {
            "team_role": team_role,
            "reaction": reaction,
            "familiarity": familiarity,
            "care_about": care_about,
            "worry": worry,
            "strengths": [s.strip() for s in strengths.split(",") if s.strip()],
            "weaknesses": [s.strip() for s in weaknesses.split(",") if s.strip()],
        }
        st.session_state.shadow_session["self_profile"] = profile
        log_event(_sid(), 0, "warmup_submitted", profile)
        
        with st.spinner("加载中……"):
            positions = _generate_i_positions(profile, partner_name)
            st.session_state.shadow_session["candidate_positions"] = positions
            
        log_event(_sid(), 0, "positions_generated", {"count": len(positions)})
        st.session_state.step = 1
        st.rerun()

# ============ Step 1: A few ways of seeing things ============
elif st.session_state.step == 1:
    partner_name = st.session_state.shadow_session["shadow_name"]
    positions = st.session_state.shadow_session.get("candidate_positions", [])

    if not positions:
        st.error("未加载任何选项。请返回重试。")
        if st.button("返回", use_container_width=True):
            st.session_state.step = 0
            st.rerun()
        st.stop()

    st.markdown("### 几个看待事物的视角")
    st.caption("以下是人们在社交场合中经常使用的几种视角。选择当下感觉最接近你的一种。你也可以编辑或删除那些不合适的。")

    for i, pos in enumerate(positions):
        with st.container(border=True):
            head_a, head_b = st.columns([6, 1])
            with head_a:
                st.markdown(f"#### {i+1}. {pos['name']}")
                st.markdown(f"*{pos['core_viewpoint']}*")
            with head_b:
                if st.button("🗑", key=f"del_{i}", help="删除此视角"):
                    positions.pop(i)
                    st.session_state.shadow_session["candidate_positions"] = positions
                    log_event(_sid(), 1, "position_removed", {"index": i})
                    st.rerun()

            st.markdown(pos["narrative"])

            with st.expander("✏️ 用你自己的话重写"):
                new_text = st.text_area(
                    "保留大意，改变语气：",
                    value=pos["narrative"],
                    key=f"edit_{i}",
                    height=120,
                )
                if st.button("保存", key=f"save_{i}"):
                    positions[i]["narrative"] = new_text
                    st.session_state.shadow_session["candidate_positions"] = positions
                    log_event(_sid(), 1, "position_edited", {"index": i})
                    st.rerun()

    st.markdown("---")

    if len(positions) < 2:
        st.warning("至少保留两个选项，这样你才能选择其中一个作为主导视角。")
        if st.button("重新生成", use_container_width=True):
            with st.spinner("重新生成中……"):
                positions = _generate_i_positions(
                    st.session_state.shadow_session["self_profile"], partner_name
                )
                st.session_state.shadow_session["candidate_positions"] = positions
            log_event(_sid(), 1, "positions_regenerated", {"count": len(positions)})
            st.rerun()
        st.stop()

    st.markdown("### 哪一个当下感觉最接近你？")
    st.caption(f"你的选择将影响 {partner_name} 在这些场景中的说话方式。其他的视角也会并存。")

    anchor_options = [
        f"{i+1}. {p['name']} — {p['core_viewpoint']}"
        for i, p in enumerate(positions)
    ]
    anchor_choice = st.radio(
        "选择一个作为主导视角",
        anchor_options,
        index=0,
        key="anchor_radio",
    )
    anchor_idx = anchor_options.index(anchor_choice)

    st.markdown("---")
    if st.button("进入场景 →", type="primary", use_container_width=True):
        anchor_pos = positions[anchor_idx]
        shadow_profile = _build_shadow_profile(anchor_pos, positions, partner_name)
        st.session_state.shadow_profile = shadow_profile
        log_event(_sid(), 1, "anchor_selected", {
            "anchor": anchor_pos["name"],
            "facet_names": [p["name"] for p in positions],
        })
        st.session_state.step = 2
        st.rerun()

# ============ Step 2: Scene assignment ============
elif st.session_state.step == 2:
    partner_name, other_name = get_names(st.session_state.gender)
    st.markdown("### 为你分配的场景")
    
    if not st.session_state.scenario or str(st.session_state.scenario) not in SCENARIOS:
        st.session_state.scenario = assign_scene_balanced(st.session_state.gender)
    
    scene_key = st.session_state.scenario
    scenario = SCENARIOS[scene_key]
    
    st.info(f"根据实验设计要求，你被分配到了：**{scenario['title']}**")

    
    if st.button("进入场景 →", type="primary", use_container_width=True):
        log_event(_sid(), 2, "scene_assigned", {"scene": scene_key, "title": scenario["title"]})
        with st.spinner("场景加载中……"):
            script = generate_observation_script(
                partner_name, other_name, scene_key,
                st.session_state.shadow_profile,
                phase="pre",
            )
            st.session_state.obs1 = script
            st.session_state.inter1 = []
            log_messages_bulk(_sid(), 2, "obs1", _obs_to_msgs(script, partner_name, other_name))
            save_session_partial(_sid())
        st.session_state.step = 3
        st.rerun()

# ============ Step 3: First observation ============
elif st.session_state.step == 3:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]
    st.markdown(f"### 观察 · {scenario['title']}")
    st.caption(f"走近一点，听听 {partner_name} 和 {other_name} 在说什么。")

    html = build_game_html(st.session_state.obs1, scenario, partner_name, other_name, mode="observation")
    components.html(html, height=800, scrolling=False)

    st.markdown("---")
    if st.button("✅ 观察结束 — 加入对话", type="primary", use_container_width=True):
        log_event(_sid(), 3, "observation1_done")
        st.session_state.step = 4
        st.rerun()

# ============ Step 4: First interaction ============
elif st.session_state.step == 4:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]

    st.markdown("### 加入对话")
    st.caption(f"你正在和 {partner_name} 和 {other_name} 聊天。")

    html = build_game_html(
        st.session_state.obs1, scenario, partner_name, other_name,
        interaction_log=st.session_state.inter1, mode="interaction"
    )
    components.html(html, height=700, scrolling=False)

    rounds = sum(1 for m in st.session_state.inter1 if m["role"] == "user")
    st.caption(f"已参与轮数：{rounds} / 3")

    user_input = st.chat_input("说点什么……", key="pre_input")
    if user_input:
        st.session_state.inter1.append({"role": "user", "content": user_input})
        log_message(_sid(), 4, "inter1_user", "user", user_input, {"round": rounds + 1})
        
        with st.spinner("等待他们的回应……"):
            replies = generate_interaction_reply(
                partner_name, other_name, scenario["title"],
                st.session_state.shadow_profile,
                st.session_state.inter1,
            )
        for r in replies:
            st.session_state.inter1.append({"role": r["speaker"], "content": r["text"]})
            log_message(_sid(), 4, "inter1_reply", r["speaker"], r["text"], {"round": rounds + 1})
        
        save_session_partial(_sid())  # 实时落盘
        st.rerun()

    if rounds >= 3:
        if st.button("进入任务分配 →", type="primary", use_container_width=True):
            log_event(_sid(), 4, "interaction1_complete", {"rounds": rounds})
            st.session_state.step = 5
            st.rerun()

# ============ Step 5: Task split or Outfit choice ============
elif st.session_state.step == 5:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]

    if st.session_state.scenario == "campus_club":
        st.markdown("### 为 Kate 选择穿搭")
        st.caption("Kate 需要为社团的海报拍摄穿点什么。")
        
        outfit_choice = st.radio(
            "Kate 应该穿什么？",
            [
                "社团官方提供的紧身制服",
                "她自己的宽松休闲服",
                "一套让她感觉自信的精心搭配"
            ]
        )
        
        if st.button("确认穿搭并继续观察 →", type="primary", use_container_width=True):
            role_assignment = {"outfit": outfit_choice, "shadow": [], "other": [], "user": []}
            st.session_state.role_assignment = role_assignment
            log_event(_sid(), 5, "outfit_chosen", role_assignment)
            
            with st.spinner("正在准备下一阶段……"):
                post = generate_observation_script(
                    partner_name, other_name, st.session_state.scenario,
                    st.session_state.shadow_profile,
                    phase="post",
                    role_assignment=role_assignment,
                    previous_script=st.session_state.obs1,
                    user_log=st.session_state.inter1,
                )
                st.session_state.obs2 = post
                st.session_state.inter2 = []
                log_messages_bulk(_sid(), 5, "obs2", _obs_to_msgs(post, partner_name, other_name))
                save_session_partial(_sid())  # 实时落盘
            st.session_state.step = 6
            st.rerun()
        st.stop()

    else:
        st.markdown("### 任务分配")
        st.caption("将每个任务拖拽给正确的人。")

        html = build_drag_assignment_html(scenario, partner_name, other_name)
        components.html(html, height=480, scrolling=False)

        st.markdown("---")
        st.markdown("#### 确认你的分配：")
        assign_map = {}
        for i, role in enumerate(scenario["roles"]):
            assign_map[role] = st.radio(
                f"**{role}** 分配给：", [partner_name, other_name, "我"],
                key=f"assign_{i}", horizontal=True
            )

        if st.button("确认并继续观察 →", type="primary", use_container_width=True):
            role_assignment = {"shadow": [], "other": [], "user": []}
            for role, person in assign_map.items():
                if person == partner_name:
                    role_assignment["shadow"].append(role)
                elif person == other_name:
                    role_assignment["other"].append(role)
                else:
                    role_assignment["user"].append(role)

            st.session_state.role_assignment = role_assignment
            log_event(_sid(), 5, "tasks_assigned", role_assignment)

            with st.spinner("正在准备下一阶段……"):
                post = generate_observation_script(
                    partner_name, other_name, st.session_state.scenario,
                    st.session_state.shadow_profile,
                    phase="post",
                    role_assignment=role_assignment,
                    previous_script=st.session_state.obs1,
                    user_log=st.session_state.inter1,
                )
                st.session_state.obs2 = post
                st.session_state.inter2 = []
                log_messages_bulk(_sid(), 5, "obs2", _obs_to_msgs(post, partner_name, other_name))
                save_session_partial(_sid())  # 实时落盘

            st.session_state.step = 6
            st.rerun()

# ============ Step 6: Second observation ============
elif st.session_state.step == 6:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]
    st.markdown("### 观察 · 分配之后")
    st.caption("分配之后，他们似乎在私下交谈。")

    html = build_game_html(st.session_state.obs2, scenario, partner_name, other_name, mode="observation")
    components.html(html, height=800, scrolling=False)

    st.markdown("---")
    if st.button("✅ 观察结束 — 重新加入对话", type="primary", use_container_width=True):
        log_event(_sid(), 6, "observation2_done")
        st.session_state.step = 7
        st.rerun()

# ============ Step 7: Second interaction ============
elif st.session_state.step == 7:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]

    st.markdown("### 加入对话 2")
    st.caption("继续和他们聊聊分配进行得怎么样。")

    html = build_game_html(
        st.session_state.obs2, scenario, partner_name, other_name,
        interaction_log=st.session_state.inter2, mode="interaction"
    )
    components.html(html, height=700, scrolling=False)

    rounds = sum(1 for m in st.session_state.inter2 if m["role"] == "user")
    st.caption(f"已参与轮数：{rounds} / 3")

    user_input = st.chat_input("说点什么……", key="post_input")
    if user_input:
        st.session_state.inter2.append({"role": "user", "content": user_input})
        log_message(_sid(), 7, "inter2_user", "user", user_input, {"round": rounds + 1})
        
        with st.spinner("等待他们的回应……"):
            replies = generate_interaction_reply(
                partner_name, other_name, scenario["title"],
                st.session_state.shadow_profile,
                st.session_state.inter2,
                role_assignment=st.session_state.role_assignment,
            )
        for r in replies:
            st.session_state.inter2.append({"role": r["speaker"], "content": r["text"]})
            log_message(_sid(), 7, "inter2_reply", r["speaker"], r["text"], {"round": rounds + 1})
        
        save_session_partial(_sid())  # 实时落盘
        st.rerun()

    if rounds >= 3:
        if st.button("进入记忆球 →", type="primary", use_container_width=True):
            log_event(_sid(), 7, "interaction2_complete", {"rounds": rounds})
            st.session_state.step = 8
            st.rerun()

# ============ Step 8: Memory ball ============
elif st.session_state.step == 8:
    partner_name, _ = get_names(st.session_state.gender)
    st.markdown(f"### 🎱 记忆球 · 回顾 {partner_name} 说过的话")
    st.caption("对于每一句话，请从两个维度进行评分。")

    quotes = []
    if st.session_state.obs1:
        for r in st.session_state.obs1["observation"]["rounds"]:
            for l in r["lines"]:
                if l["speaker"] == "other":
                    quotes.append({"source": "第一次观察", "text": l["text"]})
    if st.session_state.inter1:
        for m in st.session_state.inter1:
            if m["role"] == "other":
                quotes.append({"source": "第一次对话", "text": m["content"]})
    if st.session_state.obs2:
        for r in st.session_state.obs2["observation"]["rounds"]:
            for l in r["lines"]:
                if l["speaker"] == "other":
                    quotes.append({"source": "第二次观察", "text": l["text"]})
    if st.session_state.inter2:
        for m in st.session_state.inter2:
            if m["role"] == "other":
                quotes.append({"source": "第二次对话", "text": m["content"]})

    if not quotes:
        st.warning("未找到任何语句。")
        if st.button("跳过并结束", use_container_width=True):
            log_event(_sid(), 8, "memory_ball_skipped")
            st.session_state.step = 9
            st.rerun()
    else:
        ratings = st.session_state.memory_ball_ratings.copy()
        for idx, q in enumerate(quotes):
            qid = f"q_{idx}"
            with st.container(border=True):
                st.markdown(f"**{q['source']}** — *\"{q['text']}\"*")
                c1, c2 = st.columns(2)
                with c1:
                    sim = st.slider(
                        "这句话有多接近你平时的说话方式？",
                        1, 7,
                        ratings.get(qid, {}).get("sim", 4),
                        key=f"sim_{idx}",
                        help="1 = 完全不像我，7 = 非常像我"
                    )
                with c2:
                    dis = st.slider(
                        "这句话让你感到有多不舒服？",
                        1, 7,
                        ratings.get(qid, {}).get("dis", 4),
                        key=f"dis_{idx}",
                        help="1 = 完全没关系，7 = 非常不舒服"
                    )
                ratings[qid] = {"source": q["source"], "text": q["text"], "sim": sim, "dis": dis}

        st.session_state.memory_ball_ratings = ratings

        if st.button("提交并完成 →", type="primary", use_container_width=True):
            log_event(_sid(), 8, "memory_ball_submitted", ratings)
            st.session_state.step = 9
            st.rerun()

# ============ Step 9: Finish ============
elif st.session_state.step == 9:
    start_iso = st.session_state.get("start_ts") or datetime.now().isoformat()
    end_iso = datetime.now().isoformat()
    try:
        duration = (datetime.fromisoformat(end_iso) - datetime.fromisoformat(start_iso)).total_seconds()
    except Exception:
        duration = None

    try:
        with get_conn() as conn:
            conn.execute(
                text("""
                    INSERT INTO sessions (
                        id, gender, shadow_profile, shadow_dialogue, shadow_facets,
                        scenario, obs1, inter1, role_assignment, obs2, inter2,
                        memory_ball_ratings, start_time, completion_time, duration_seconds
                    ) VALUES (
                        :id, :gender, :sp, :sd, :sf,
                        :sc, :o1, :i1, :ra, :o2, :i2,
                        :mb, :st, :ct, :du
                    )
                    ON CONFLICT (id) DO UPDATE SET
                        gender = EXCLUDED.gender,
                        shadow_profile = EXCLUDED.shadow_profile,
                        shadow_dialogue = EXCLUDED.shadow_dialogue,
                        shadow_facets = EXCLUDED.shadow_facets,
                        scenario = EXCLUDED.scenario,
                        obs1 = EXCLUDED.obs1,
                        inter1 = EXCLUDED.inter1,
                        role_assignment = EXCLUDED.role_assignment,
                        obs2 = EXCLUDED.obs2,
                        inter2 = EXCLUDED.inter2,
                        memory_ball_ratings = EXCLUDED.memory_ball_ratings,
                        start_time = EXCLUDED.start_time,
                        completion_time = EXCLUDED.completion_time,
                        duration_seconds = EXCLUDED.duration_seconds
                """),
                {
                    "id": st.session_state.participant_id,
                    "gender": st.session_state.gender,
                    "sp": json.dumps(st.session_state.shadow_profile, ensure_ascii=False),
                    "sd": json.dumps(
                        st.session_state.shadow_session["history"]
                        if st.session_state.shadow_session else [],
                        ensure_ascii=False,
                    ),
                    "sf": json.dumps(
                        st.session_state.shadow_session.get("facets", [])
                        if st.session_state.shadow_session else [],
                        ensure_ascii=False,
                    ),
                    "sc": st.session_state.scenario,
                    "o1": json.dumps(st.session_state.obs1, ensure_ascii=False),
                    "i1": json.dumps(st.session_state.inter1, ensure_ascii=False),
                    "ra": json.dumps(st.session_state.role_assignment, ensure_ascii=False),
                    "o2": json.dumps(st.session_state.obs2, ensure_ascii=False),
                    "i2": json.dumps(st.session_state.inter2, ensure_ascii=False),
                    "mb": json.dumps(st.session_state.memory_ball_ratings, ensure_ascii=False),
                    "st": start_iso,
                    "ct": end_iso,
                    "du": duration,
                },
            )
        st.success("数据已保存。")
        log_event(_sid(), 9, "session_saved", {"duration_seconds": duration})
    except Exception as e:
        logger.exception("save session failed")
        st.warning(f"保存失败：{e}")

    st.title("🎉 全部完成")
    st.success("感谢你的参与！")

    if st.button("返回开始", use_container_width=True):
        log_event(_sid(), 9, "session_reset")
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
