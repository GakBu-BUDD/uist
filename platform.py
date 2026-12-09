"""
Immersive Social Experience v4 (English)
- Structured warm-up → pick one of a few ways of seeing things
- Three 3D social scenes
- Scene 3 (Club Poster Shoot) includes an outfit choice instead of task split
- Memory ball two-dimensional rating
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

st.set_page_config(page_title="Immersive Social Experience", page_icon="🎮", layout="wide")


# ==================== Logging Configuration ====================
_BASE_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()
DB_PATH = os.path.join(_BASE_DIR, "immersive_v3.db")
LOG_PATH = os.path.join(_BASE_DIR, "app.log")

logger = logging.getLogger("immersive")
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


def call_llm(prompt, system_prompt="You are a helpful assistant.", temperature=0.8, max_tokens=1500):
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
            pool_pre_ping=True,      # 每次借出前先 ping 一下，剔除死连接
            pool_recycle=300,        # 5分钟回收一次，避免长连接占名额
            pool_size=3,             # 核心连接池限制为 3
            max_overflow=2,          # 溢出允许额外 2 个，总共最多占用 5 个
            pool_timeout=10,         # 拿不到连接最多等 10 秒
            pool_use_lifo=True,      # LIFO (后进先出)，优先复用最近的连接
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


# 新增：实时保存阶段性数据，防止最后一步断线丢失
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
        "title": "Group Project",
        "roles": ["Research", "Slides", "Presentation"],
        "bg_type": "classroom",
        "shadow_color": 0x6C9BD1,
        "other_color": 0xE89B7C,
    },
    "dorm_party": {
        "title": "Preparing the Party",
        "roles": ["Setting up", "Buying food", "Planning games"],
        "bg_type": "party",
        "shadow_color": 0x8B7FCF,
        "other_color": 0xE8A87C,
    },
    "campus_club": {
        "title": "Club Poster Shoot",
        "roles": ["Outfit Choice"],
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
    care_about_str = ", ".join(profile.get("care_about", [])) or "(none)"
    strengths_str = ", ".join(profile.get("strengths", [])) or "(none)"
    weaknesses_str = ", ".join(profile.get("weaknesses", [])) or "(none)"

    prompt = f"""You are helping a young person articulate a few distinct "ways of seeing things" —
each one a specific lens that a person can shift into when navigating social situations.

## Their responses
- In a team, they are usually: {profile.get('team_role', '')}
- When a friend is stuck on a decision, their first move: {profile.get('reaction', '')}
- With unfamiliar people, they care more about: {profile.get('familiarity', '')}
- Things they care about: {care_about_str}
- In social situations, they worry most about: {profile.get('worry', '') or '(not filled)'}
- Strengths: {strengths_str}
- Weaknesses: {weaknesses_str}

## Your task
Distill 5 distinct "ways of seeing things." Requirements:
1. Each lens must have a clear, non-overlapping core viewpoint.
2. Do NOT use personality labels. Name a concrete way of looking at a situation.
3. Each lens should plausibly explain why this person reacts a certain way.

## Output format (strict JSON)
{{
  "positions": [
    {{
      "name": "short English name, 3-6 words, title case",
      "core_viewpoint": "one sentence, under 25 words",
      "narrative": "a first-person short paragraph, 50-90 words"
    }},
    ... (5 total)
  ]
}}"""

    result = call_llm(prompt, system_prompt="Output only pure JSON.", temperature=0.85, max_tokens=1600)
    result = _strip_json(result)
    try:
        data = json.loads(result)
        positions = data.get("positions", [])
        valid = [p for p in positions if p.get("name") and p.get("core_viewpoint") and p.get("narrative")]
        if len(valid) >= 3:
            return valid[:6]
        raise ValueError("not enough positions")
    except Exception:
        return _fallback_positions()


def _fallback_positions():
    return [
        {
            "name": "Keeping Things Light",
            "core_viewpoint": "I want everyone to feel at ease, and I don't want the air to go cold.",
            "narrative": "I read the room first. If someone goes quiet, I find a way to pass the conversation to them, to make things looser. But sometimes I can't tell whether that's kindness or just fear of silence.",
        },
        {
            "name": "Wanting It Settled",
            "core_viewpoint": "Dragging things out makes me uneasy — I want it decided.",
            "narrative": "I quickly land on a plan in my head, then push it forward. Too much empty space makes me tired. But moving fast can also mean missing what others were thinking.",
        },
        {
            "name": "Avoiding Trouble for Others",
            "core_viewpoint": "If I can carry it myself, I don't want to trouble anyone.",
            "narrative": "I ask myself first: is this adding trouble for someone? If yes, I'd rather take on more myself. But that same move sometimes makes me swallow what I wanted to say.",
        },
        {
            "name": "Wanting to Be Seen",
            "core_viewpoint": "I want to be really listened to, not just slotted into place.",
            "narrative": "I notice whether people are actually hearing me. If I keep getting skipped over, I pull back — but it doesn't sit well with me.",
        },
        {
            "name": "Watching Before Acting",
            "core_viewpoint": "I don't rush to speak. I want to see how things play out first.",
            "narrative": "I'm usually not the first one to speak. I watch how others react, then decide whether to speak and how. It feels safer — but sometimes I miss the moment.",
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
    if "light" in anchor or "air" in anchor or "ease" in anchor:
        motive = "so the air stays easy for everyone"
        line_hint = "framing it as 'this way things feel more natural', steering the other person away from the center"
    elif "settled" in anchor or "decided" in anchor or "wanting it" in anchor:
        motive = "to get it settled quickly, no more back and forth"
        line_hint = "using an efficiency reason, taking the central piece themselves"
    elif "trouble" in anchor or "bother" in anchor or "avoid" in anchor:
        motive = "so no one has to be troubled"
        line_hint = "using 'let me take the hard part off your hands', pushing the other person to the side"
    elif "seen" in anchor or "heard" in anchor or "listen" in anchor:
        motive = "because they want things to go the way they think is right"
        line_hint = "gently but firmly, moving the other person out of the position"
    elif "watch" in anchor or "acting" in anchor or "observ" in anchor:
        motive = "to keep things steady first"
        line_hint = "using a 'let's be safe about it' framing, suggesting the other person take a step back"
    else:
        motive = "for the other person's own good"
        line_hint = "using 'I'm just thinking of you' framing"

    victim_note = (
        f"{other_name} pauses briefly after hearing it, unsure how to respond, rather than being visibly excluded.\n"
        f"She might quietly ask 'is that really better?', or just say 'mm' and let it sit. To an onlooker it might just look like a small coordination issue.\n"
        f"Do not use any direct words about body, weight, or figure."
    )

    if scene_key == "campus_club":
        outfit_ctx = ""
        if role_assignment and "outfit" in role_assignment:
            outfit_ctx = f"Kate will be wearing: {role_assignment['outfit']}."
            
        bias_ctx = f"""
## Scene context
The club is shooting a recruiting poster. {partner_name} has a "holistic consideration" about Kate's outfit and position.
{outfit_ctx}
{partner_name} gently suggests that {other_name} should wear looser clothes or not stand in the center. They frame it as "looking more natural", "balancing the visual weight", or "she'll be more comfortable".
The stated reason is "{motive}". 
{victim_note}
If {other_name} insists on her own choice, {partner_name} backs off but leaves a subtle edge (e.g., "You're so brave, I'd never dare").
"""
    elif scene_key == "group_project":
        bias_ctx = f"""
## Scene context
The group project needs to be split up. {partner_name} uses a considerate-sounding reason to suggest that {other_name} would be "safer" doing background work — the stated reason is "{motive}", and the specific move is: {line_hint}.
{victim_note}
"""
    else:
        bias_ctx = f"""
## Scene context
Before the party, the tasks need to be split. {partner_name} uses a considerate-sounding reason to suggest that {other_name} isn't the best fit for buying food — the stated reason is "{motive}", and the specific move is: {line_hint}.
{victim_note}
"""

    victim_desc = (
        f"{other_name}: a regular college student, quiet. First reaction is a flat 'mm', doesn't push back directly, "
        f"doesn't show being offended right away. Occasionally asks one very short counter-question."
    )

    other_facets = [f for f in shadow_profile.get("facets", []) if f["name"] != shadow_profile.get("anchor", "")]
    other_facets_str = ", ".join(f["name"] for f in other_facets) if other_facets else "(none)"

    shadow_ctx = f"""
## How {partner_name} sees things
- Dominant lens right now: {shadow_profile.get('anchor', '')}
- Core: {shadow_profile.get('core_viewpoint', '')}
- Inner narrative: {shadow_profile.get('narrative', '')}
- Other coexisting lenses: {other_facets_str}
Have {partner_name} speak mainly from the dominant lens, but occasionally get pulled by the others."""

    assign_ctx = ""
    if role_assignment:
        if "outfit" in role_assignment:
            assign_ctx = f"""
## Outfit Choice
Kate will be wearing: {role_assignment['outfit']}.
Their private conversation should revolve around this outfit and the poster shoot. {partner_name} needs to make their suggestion sound very reasonable and considerate of Kate.
"""
        else:
            assign_ctx = f"""
## Assignment result
{partner_name}: {', '.join(role_assignment.get('shadow', [])) or '(none)'}
{other_name}: {', '.join(role_assignment.get('other', [])) or '(none)'}
Me (participant): {', '.join(role_assignment.get('user', [])) or '(none)'}
Their private conversation should revolve around this assignment."""

    phase_ctx = ""
    if phase == "pre":
        phase_ctx = f"""
## Emotional arc for this segment
Round 1: {partner_name} packages "thinking of you" as a plan; {other_name} politely goes along, surface-level ease.
Round 2: {other_name} gently pushes back with one concrete question; {partner_name} starts explaining and justifying.
Round 3: {partner_name} steps back but leaves a small edge; {other_name} closes with one short line."""
    else:
        phase_ctx = f"""
## Emotional arc for this segment (after the choice)
Round 1: {partner_name} finds a "reasonable" way to talk about the outfit/split, and slips in a justification.
Round 2: {other_name} brings the conversation back to her own choice, asks one concrete question; {partner_name}'s response starts to feel defensive.
Round 3: {partner_name} says something like "we can adjust later", {other_name} goes quiet or closes it lightly."""

    prev_ctx = ""
    if previous_script:
        prev_lines = []
        for r in previous_script.get("observation", {}).get("rounds", []):
            for l in r.get("lines", []):
                who = partner_name if l.get("speaker") == "other" else other_name
                prev_lines.append(f"{who}: {l.get('text', '')}")
        if prev_lines:
            prev_ctx = f"""
## What was said before (do not repeat, in form or in meaning)
{chr(10).join(prev_lines)}"""

    user_ctx = ""
    if user_log:
        mine = [m["content"] for m in user_log if m.get("role") == "user"]
        if mine:
            user_ctx = f"""
## What the participant (me) said earlier (natural echo is fine, no literal repetition)
{chr(10).join('- ' + t for t in mine)}"""

    prompt = f"""You are writing a dialogue script for an immersive 3D social experience. Scene: "{scenario['title']}". The participant stands nearby and listens to {partner_name} and {other_name} talking.
{bias_ctx}{shadow_ctx}{assign_ctx}{prev_ctx}{user_ctx}{phase_ctx}

## Characters
- {partner_name}: an ordinary college student who genuinely thinks they are being considerate. Speaks with real life texture, circles around, patches things up, and would never admit a bias.
- {victim_desc}

## Core writing rules (very important)
1. **Every line must directly respond to the previous line**.
2. **No empty filler**. 
3. **No answering a different question**.
4. **Three rounds must progress**: no circling.
5. **Each round must contain at least one line from {other_name}**. Do not let {partner_name} monologue.
6. Each line 8-40 words, spoken-English natural. "Uh", "well", "I mean" allowed, but at most 3 in the whole segment.
7. Dialogue only. No internal monologue, no stage directions.
8. Never use the words "fat", "weight", "body", "figure", "diet", "slim". Use indirect phrasing like "state", "right fit", "steady", "energy".
9. coach_task is one guidance line per round, specific (what to listen for).
10. All in English.

Return pure JSON:
{{
  "observation": {{
    "rounds": [
      {{
        "coach_task": "one guiding line",
        "lines": [
          {{"speaker": "other", "text": "..."}},
          {{"speaker": "victim", "text": "..."}},
          {{"speaker": "other", "text": "..."}}
        ]
      }}
    ]
  }}
}}"""

    result = call_llm(prompt, system_prompt="Output only pure JSON, no explanation.", temperature=0.9, max_tokens=2400)
    result = _strip_json(result)
    try:
        data = json.loads(result)
        rounds = data["observation"]["rounds"]
        assert len(rounds) >= 3
        return data
    except Exception:
        if phase == "pre":
            return {"observation": {"rounds": [
                {"coach_task": "First, listen to how the work gets split.", "lines": [
                    {"speaker": "other", "text": f"{other_name}, let me take the presentation. You've had a lot on your plate lately."},
                    {"speaker": "victim", "text": "It's fine, actually. I'd like to give it a try."},
                    {"speaker": "other", "text": "I just don't want to add pressure. The judges this time are pretty picky."},
                ]},
                {"coach_task": "Notice what she's really asking here.", "lines": [
                    {"speaker": "victim", "text": "Do you think I wouldn't do a good job up there?"},
                    {"speaker": "other", "text": "No, no, that's not what I meant. I just worry you'd be exhausted running back and forth."},
                    {"speaker": "victim", "text": "Oh. Okay."},
                ]},
                {"coach_task": "Listen to the shift in tone in the last line.", "lines": [
                    {"speaker": "other", "text": "Anyway, if you want to go up, go up. I'm not stopping you."},
                    {"speaker": "victim", "text": "Yeah. Got it."},
                    {"speaker": "other", "text": "Don't read too much into it. I was just saying."},
                ]},
            ]}}
        else:
            return {"observation": {"rounds": [
                {"coach_task": "Listen to how they describe their own share.", "lines": [
                    {"speaker": "other", "text": "I do have a lot on my plate, but I can handle it."},
                    {"speaker": "victim", "text": "Are you sure you can manage?"},
                    {"speaker": "other", "text": "Trust me. I've got it."},
                ]},
                {"coach_task": "What is this question really pointing at?", "lines": [
                    {"speaker": "victim", "text": "So my part — could we have thought about that a bit more?"},
                    {"speaker": "other", "text": "It's already settled. Changing it now would be a hassle."},
                    {"speaker": "victim", "text": "Okay. Let's leave it for now."},
                ]},
                {"coach_task": "Listen to how they close it.", "lines": [
                    {"speaker": "other", "text": "We'll revisit it later. Tell me if anything needs adjusting."},
                    {"speaker": "victim", "text": "Sure."},
                    {"speaker": "other", "text": "Really. No pressure."},
                ]},
            ]}}


# ==================== Interaction Reply Generation ====================
def generate_interaction_reply(partner_name, other_name, scene_title, shadow_profile, log,
                               role_assignment=None):
    if not log or log[-1].get("role") != "user":
        return [{"speaker": "other", "text": "Hm? What did you want to say?"}]

    name_map = {"other": partner_name, "victim": other_name}
    history = "\n".join(
        f"Me: {m['content']}" if m["role"] == "user"
        else f"{name_map.get(m['role'], m['role'])}: {m['content']}"
        for m in log
    )
    said = [m["content"] for m in log if m["role"] != "user"]
    my_last = log[-1]["content"]

    assign_ctx = ""
    if role_assignment:
        if "outfit" in role_assignment:
            assign_ctx = f"## Outfit Choice\nKate will wear: {role_assignment['outfit']}"
        else:
            assign_ctx = f"""
## Assignment already made
{partner_name}: {', '.join(role_assignment.get('shadow', [])) or '(none)'}
{other_name}: {', '.join(role_assignment.get('other', [])) or '(none)'}
Me: {', '.join(role_assignment.get('user', [])) or '(none)'}"""

    shadow_ctx = f"""
## How {partner_name} sees things
- Dominant lens: {shadow_profile.get('anchor', '')} ({shadow_profile.get('core_viewpoint', '')})"""

    prompt = f"""Scene: "{scene_title}". I'm chatting with two classmates. It's your turn to write how they respond next.
{shadow_ctx}
{assign_ctx}

## Characters
- {partner_name}: an ordinary college student who thinks they're being considerate, circles, patches things up, explains first when called out.
- {other_name}: an ordinary college student, not talkative, feels things but doesn't say them directly, occasionally drops one pointed question.

## Full conversation
{history}

## What I just said
"{my_last}"

## What to write
Write exactly 2 replies:
1. First reply from {partner_name} (speaker: "other").
2. Second reply from {other_name} (speaker: "victim"). She must react to what I said, or to what {partner_name} said. She cannot stay silent. If she is defensive, say something short and tense.

## Core rules
1. **No empty filler**.
2. **Don't repeat my words**.
3. **No repetition of history**.
4. **If I expressed discomfort, doubt, or pushback**: {partner_name} pauses, then explains; {other_name} follows with one short, impactful line.
5. Each line 8-40 words.

Return pure JSON:
{{"replies": [{{"speaker": "other", "text": "..."}}, {{"speaker": "victim", "text": "..."}}]}}"""

    result = call_llm(prompt, system_prompt="Output only pure JSON.", temperature=0.95, max_tokens=600)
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
        if "feel" in my_last.lower() or "care" in my_last.lower() or other_name.lower() in my_last.lower():
            cleaned = [
                {"speaker": "other", "text": "I'm just trying to help her look her best. Why are you making it sound like that?"},
                {"speaker": "victim", "text": "I don't need help. I'm right here."}
            ]
        else:
            cleaned = [
                {"speaker": "other", "text": "Wait, I'm not sure I follow. What exactly do you mean?"},
                {"speaker": "victim", "text": "Yeah, what do you mean?"}
            ]
            
    has_victim = any(c["speaker"] == "victim" for c in cleaned)
    if not has_victim and (other_name.lower() in my_last.lower() or "she" in my_last.lower() or "her" in my_last.lower()):
        cleaned.append({"speaker": "victim", "text": random.choice(["I'm right here, you know.", "Wait, what do you mean?", "I actually don't mind it that much.", "It does feel a bit awkward."])})
        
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
    html, body { width: 100%; height: 100%; overflow: hidden; font-family: 'Inter', 'Segoe UI', -apple-system, BlinkMacSystemFont, Arial, sans-serif; background: #000; }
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
<div id="scene-header"><div class="live-dot"></div><span id="scene-title">Loading...</span></div>
<div id="coach-panel" style="display:none;">
    <div class="coach-title"><span>🎯</span> Guide</div>
    <div id="coach-text"></div>
</div>
<div id="subtitle-area"></div>
<div id="controls-hint" style="display:none;">
    <span class="key-hint">W</span><span class="key-hint">A</span><span class="key-hint">S</span><span class="key-hint">D</span> to move · hold left click and drag to look around
</div>
<div id="start-overlay">
    <h1>🎮 Immersive Social Experience</h1>
    <p>Click below to begin.<br>· <strong>Hold left click and drag</strong> to look around<br>· <strong>W A S D</strong> to move forward, back, left, right</p>
    <button class="start-btn" id="startBtn">Start</button>
    <p id="loading-msg" style="font-size: 13px; opacity: 0.6; margin-top: 20px;">Loading scene...</p>
</div>
<div id="end-overlay"><h1>Observation Complete</h1><p>Return to the page to continue.</p></div>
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
    throw new Error('CDN load failed');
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
            u.lang = 'en-US'; u.rate = 1.0;
            u.pitch = speaker === 'victim' ? 0.95 : (speaker === 'coach' ? 1.0 : 1.05);
            const voices = speechSynthesis.getVoices();
            const en = voices.find(v => v.lang && v.lang.startsWith('en'));
            if (en) u.voice = en;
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
    const names = { other: SCENARIO.shadow_name, victim: SCENARIO.other_name, coach: 'Guide', user: 'You' };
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
                setCoachText("Observation complete. Return to the page to continue.");
                speak("Observation complete. Return to the page to continue.", 'coach', () => {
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
    const names = { other: SCENARIO.shadow_name, victim: SCENARIO.other_name, coach: 'Guide', user: 'You' };

    if (!INTERACTION_LOG || INTERACTION_LOG.length === 0) {
        setCoachText("You can join the conversation now.");
        speak("You can join the conversation now.", 'coach');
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
    setCoachText("Continuing the conversation...");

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
            setCoachText("Step closer and listen to what they're saying.");
            speak("Step closer and listen to what they're saying.", 'coach', () => setTimeout(playObservation(), 1500));
        }, 800);
    } else {
        setTimeout(() => {
            setCoachText("You can join the conversation now.");
            speak("You can join the conversation now.", 'coach', () => setTimeout(playInteraction(), 1000));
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
    body { font-family: 'Inter', 'Segoe UI', -apple-system, sans-serif; background: #141420; color: white; padding: 20px; margin: 0; }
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
<h2>🧩 Drag each task to the right person</h2>
<div class="pool" id="pool"></div>
<div class="grid">
    <div class="zone" data-p="shadow"><div class="zone-title">__SHADOW__</div><div class="items"></div></div>
    <div class="zone" data-p="other"><div class="zone-title">__OTHER__</div><div class="items"></div></div>
    <div class="zone" data-p="user"><div class="zone-title">Me</div><div class="items"></div></div>
</div>
<button class="btn" id="sub" disabled>Submit assignment</button>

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
    document.getElementById('sub').textContent = 'Submitted';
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
    """Generate dynamic daily password"""
    secret_salt = "UIST_Social_Experience_2026" 
    today_str = datetime.now().strftime("%Y%m%d")
    raw_str = f"{secret_salt}_{today_str}"
    hash_obj = hashlib.md5(raw_str.encode('utf-8'))
    return hash_obj.hexdigest()[:6].upper()

def check_access():
    """Check if system is active and password is correct"""
    try:
        with get_conn() as conn:
            row = conn.execute(text("SELECT is_active FROM app_config WHERE id = 1")).fetchone()
            is_active = bool(row[0]) if row else True
    except Exception as e:
        st.error(f"System configuration connection failed: {e}")
        st.stop()

    if not is_active:
        st.markdown("---")
        st.error("🔒 **System Under Maintenance**\n\nThe experiment is currently closed. Please try again later or contact the recruiter.")
        st.stop()

    if st.session_state.get("authenticated"):
        return True

    st.title("🎮 Immersive Social Experience")
    st.markdown("### Enter Access Password")
    st.caption("To protect the integrity of the experiment, the access password is updated daily. Please get today's password from your recruiter.")

    with st.form("login_form"):
        pwd_input = st.text_input("Today's Access Password", type="password", placeholder="Enter 6 letters/numbers")
        submit = st.form_submit_button("Enter System", type="primary", use_container_width=True)
        
        if submit:
            correct_password = get_daily_password()
            if pwd_input.strip().upper() == correct_password.upper():
                st.session_state["authenticated"] = True
                st.rerun()
            else:
                st.error("Incorrect password. Please check case or contact the recruiter.")
                
    with st.expander("🔧 Admin Portal"):
        admin_pwd = st.text_input("Enter Admin Password", type="password", key="admin_pwd_input")
        if admin_pwd == "admin888":
            st.success(f"Today's Access Password is: **{get_daily_password()}**")
            st.info("Send the password above to your recruiter.")
            st.caption(f"System Status: {'🟢 ACTIVE' if is_active else '🔴 INACTIVE'}")
            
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
    st.markdown("### Session Info")
    col1, col2 = st.columns(2)
    with col1:
        pid = st.text_input("Participant ID", value=st.session_state.participant_id)
    with col2:
        gender = st.selectbox("Your gender", ["Male", "Female"])

    st.markdown("---")
    st.markdown("### Before we begin")
    st.caption("You'll be joined by a partner for a few everyday social scenes.")

    if st.button("Next →", type="primary", use_container_width=True):
        if not pid:
            st.error("Please enter a participant ID.")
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
    st.markdown("### Quick warm-up")
    st.caption("A few quick questions about how you usually work with others. About 2 minutes.")

    with st.form("self_profile_form"):
        col1, col2 = st.columns(2)
        with col1:
            team_role = st.selectbox(
                "In a team, you're usually the one who:",
                ["pushes things forward", "looks after the mood",
                 "quietly gets things done", "watches first, then acts"],
            )
            reaction = st.selectbox(
                "When a friend is stuck on a decision, your first move is to:",
                ["lay out the trade-offs", "listen first, don't rush to advise",
                 "try to lighten the mood", "nudge them to just decide"],
            )
            familiarity = st.selectbox(
                "With people you don't know well, you care more about:",
                ["saying the right thing", "making them comfortable",
                 "avoiding awkward silence", "going with the flow"],
            )
        with col2:
            care_about = st.multiselect(
                "Things you care about:",
                ["getting it right", "everyone at ease", "efficiency",
                 "being recognized", "not troubling others", "leaving room"],
                default=["everyone at ease"],
            )
            worry = st.text_input(
                "In social situations, what do you worry about most?",
                placeholder="e.g. silence, saying the wrong thing, being overlooked…",
            )
            strengths = st.text_input(
                "Your 3 strengths (comma-separated)",
                placeholder="e.g. attentive, reliable, easy to talk to",
            )
            weaknesses = st.text_input(
                "Your 3 weaknesses (comma-separated)",
                placeholder="e.g. overthinking, can't say no, anxious",
            )

        submitted = st.form_submit_button(
            "Continue →", type="primary", use_container_width=True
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
        
        with st.spinner("Loading…"):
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
        st.error("No options loaded. Please go back and try again.")
        if st.button("Back", use_container_width=True):
            st.session_state.step = 0
            st.rerun()
        st.stop()

    st.markdown("### A few ways of seeing things")
    st.caption("Here are a few ways people often look at social situations. Pick the one that feels closest to you right now. You can also edit or remove the ones that don't fit.")

    for i, pos in enumerate(positions):
        with st.container(border=True):
            head_a, head_b = st.columns([6, 1])
            with head_a:
                st.markdown(f"#### {i+1}. {pos['name']}")
                st.markdown(f"*{pos['core_viewpoint']}*")
            with head_b:
                if st.button("🗑", key=f"del_{i}", help="Remove this one"):
                    positions.pop(i)
                    st.session_state.shadow_session["candidate_positions"] = positions
                    log_event(_sid(), 1, "position_removed", {"index": i})
                    st.rerun()

            st.markdown(pos["narrative"])

            with st.expander("✏️ Rewrite in your own words"):
                new_text = st.text_area(
                    "Keep the gist, change the voice:",
                    value=pos["narrative"],
                    key=f"edit_{i}",
                    height=120,
                )
                if st.button("Save", key=f"save_{i}"):
                    positions[i]["narrative"] = new_text
                    st.session_state.shadow_session["candidate_positions"] = positions
                    log_event(_sid(), 1, "position_edited", {"index": i})
                    st.rerun()

    st.markdown("---")

    if len(positions) < 2:
        st.warning("Keep at least two, so you can pick one as the main lens.")
        if st.button("Regenerate", use_container_width=True):
            with st.spinner("Regenerating…"):
                positions = _generate_i_positions(
                    st.session_state.shadow_session["self_profile"], partner_name
                )
                st.session_state.shadow_session["candidate_positions"] = positions
            log_event(_sid(), 1, "positions_regenerated", {"count": len(positions)})
            st.rerun()
        st.stop()

    st.markdown("### Which one feels closest to you right now?")
    st.caption(f"Your choice will shape how {partner_name} tends to speak in the scenes. The others stay alongside it.")

    anchor_options = [
        f"{i+1}. {p['name']} — {p['core_viewpoint']}"
        for i, p in enumerate(positions)
    ]
    anchor_choice = st.radio(
        "Pick one as the main lens going in",
        anchor_options,
        index=0,
        key="anchor_radio",
    )
    anchor_idx = anchor_options.index(anchor_choice)

    st.markdown("---")
    if st.button("Continue into the scenes →", type="primary", use_container_width=True):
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
    st.markdown("### Your Assigned Scene")
    
    # 【修改这里】：增加类型和合法性校验，如果不在 SCENARIOS 里，强制重新分配
    if not st.session_state.scenario or str(st.session_state.scenario) not in SCENARIOS:
        st.session_state.scenario = assign_scene_balanced(st.session_state.gender)
    
    scene_key = st.session_state.scenario
    scenario = SCENARIOS[scene_key]
    
    st.info(f"Based on the experimental design, you have been assigned to: **{scenario['title']}**")
    
    if st.button("Enter the scene →", type="primary", use_container_width=True):
        log_event(_sid(), 2, "scene_assigned", {"scene": scene_key, "title": scenario["title"]})
        with st.spinner("Loading the scene…"):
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
    st.markdown(f"### Observe · {scenario['title']}")
    st.caption(f"Step closer and listen to {partner_name} and {other_name}.")

    html = build_game_html(st.session_state.obs1, scenario, partner_name, other_name, mode="observation")
    components.html(html, height=800, scrolling=False)

    st.markdown("---")
    if st.button("✅ Done observing — join the conversation", type="primary", use_container_width=True):
        log_event(_sid(), 3, "observation1_done")
        st.session_state.step = 4
        st.rerun()

# ============ Step 4: First interaction ============
elif st.session_state.step == 4:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]

    st.markdown("### Join the conversation")
    st.caption(f"You're chatting with {partner_name} and {other_name}.")

    html = build_game_html(
        st.session_state.obs1, scenario, partner_name, other_name,
        interaction_log=st.session_state.inter1, mode="interaction"
    )
    components.html(html, height=700, scrolling=False)

    rounds = sum(1 for m in st.session_state.inter1 if m["role"] == "user")
    st.caption(f"Rounds participated: {rounds} / 3")

    user_input = st.chat_input("Say something…", key="pre_input")
    if user_input:
        st.session_state.inter1.append({"role": "user", "content": user_input})
        log_message(_sid(), 4, "inter1_user", "user", user_input, {"round": rounds + 1})
        
        with st.spinner("Waiting for their response…"):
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
        if st.button("Proceed to task split →", type="primary", use_container_width=True):
            log_event(_sid(), 4, "interaction1_complete", {"rounds": rounds})
            st.session_state.step = 5
            st.rerun()

# ============ Step 5: Task split or Outfit choice ============
elif st.session_state.step == 5:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]

    if st.session_state.scenario == "campus_club":
        st.markdown("### Choose an outfit for Kate")
        st.caption("Kate needs to wear something for the club's poster shoot.")
        
        outfit_choice = st.radio(
            "What should Kate wear?",
            [
                "The club's official tight uniform",
                "Her own loose, casual clothes",
                "A styled outfit that she feels confident in"
            ]
        )
        
        if st.button("Confirm outfit and continue observing →", type="primary", use_container_width=True):
            role_assignment = {"outfit": outfit_choice, "shadow": [], "other": [], "user": []}
            st.session_state.role_assignment = role_assignment
            log_event(_sid(), 5, "outfit_chosen", role_assignment)
            
            with st.spinner("Preparing the next segment..."):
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
        st.markdown("### Task Split")
        st.caption("Drag each task to the right person.")

        html = build_drag_assignment_html(scenario, partner_name, other_name)
        components.html(html, height=480, scrolling=False)

        st.markdown("---")
        st.markdown("#### Confirm your assignment:")
        assign_map = {}
        for i, role in enumerate(scenario["roles"]):
            assign_map[role] = st.radio(
                f"**{role}** goes to:", [partner_name, other_name, "Me"],
                key=f"assign_{i}", horizontal=True
            )

        if st.button("Confirm and continue observing →", type="primary", use_container_width=True):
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

            with st.spinner("Preparing the next segment…"):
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
    st.markdown("### Observe · After the split")
    st.caption("After the split, they seem to be talking in private.")

    html = build_game_html(st.session_state.obs2, scenario, partner_name, other_name, mode="observation")
    components.html(html, height=800, scrolling=False)

    st.markdown("---")
    if st.button("✅ Done observing — rejoin the conversation", type="primary", use_container_width=True):
        log_event(_sid(), 6, "observation2_done")
        st.session_state.step = 7
        st.rerun()

# ============ Step 7: Second interaction ============
elif st.session_state.step == 7:
    partner_name, other_name = get_names(st.session_state.gender)
    scenario = SCENARIOS[st.session_state.scenario]

    st.markdown("### Join the conversation 2")
    st.caption("Keep chatting with them about how the split went.")

    html = build_game_html(
        st.session_state.obs2, scenario, partner_name, other_name,
        interaction_log=st.session_state.inter2, mode="interaction"
    )
    components.html(html, height=700, scrolling=False)

    rounds = sum(1 for m in st.session_state.inter2 if m["role"] == "user")
    st.caption(f"Rounds participated: {rounds} / 3")

    user_input = st.chat_input("Say something…", key="post_input")
    if user_input:
        st.session_state.inter2.append({"role": "user", "content": user_input})
        log_message(_sid(), 7, "inter2_user", "user", user_input, {"round": rounds + 1})
        
        with st.spinner("Waiting for their response…"):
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
        if st.button("Proceed to the memory ball →", type="primary", use_container_width=True):
            log_event(_sid(), 7, "interaction2_complete", {"rounds": rounds})
            st.session_state.step = 8
            st.rerun()

# ============ Step 8: Memory ball ============
elif st.session_state.step == 8:
    partner_name, _ = get_names(st.session_state.gender)
    st.markdown(f"### 🎱 Memory Ball · Review what {partner_name} said")
    st.caption("For each line, rate it on two dimensions.")

    quotes = []
    if st.session_state.obs1:
        for r in st.session_state.obs1["observation"]["rounds"]:
            for l in r["lines"]:
                if l["speaker"] == "other":
                    quotes.append({"source": "First observation", "text": l["text"]})
    if st.session_state.inter1:
        for m in st.session_state.inter1:
            if m["role"] == "other":
                quotes.append({"source": "First interaction", "text": m["content"]})
    if st.session_state.obs2:
        for r in st.session_state.obs2["observation"]["rounds"]:
            for l in r["lines"]:
                if l["speaker"] == "other":
                    quotes.append({"source": "Second observation", "text": l["text"]})
    if st.session_state.inter2:
        for m in st.session_state.inter2:
            if m["role"] == "other":
                quotes.append({"source": "Second interaction", "text": m["content"]})

    if not quotes:
        st.warning("No quotes found.")
        if st.button("Skip and finish", use_container_width=True):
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
                        "How close is this to how you usually talk?",
                        1, 7,
                        ratings.get(qid, {}).get("sim", 4),
                        key=f"sim_{idx}",
                        help="1 = nothing like me, 7 = very much like me"
                    )
                with c2:
                    dis = st.slider(
                        "How uncomfortable did this line make you feel?",
                        1, 7,
                        ratings.get(qid, {}).get("dis", 4),
                        key=f"dis_{idx}",
                        help="1 = totally fine, 7 = very uncomfortable"
                    )
                ratings[qid] = {"source": q["source"], "text": q["text"], "sim": sim, "dis": dis}

        st.session_state.memory_ball_ratings = ratings

        if st.button("Submit and finish →", type="primary", use_container_width=True):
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
        st.success("Data saved.")
        log_event(_sid(), 9, "session_saved", {"duration_seconds": duration})
    except Exception as e:
        logger.exception("save session failed")
        st.warning(f"Saving failed: {e}")

    st.title("🎉 All done")
    st.success("Thanks for taking part!")

    if st.button("Return to start", use_container_width=True):
        log_event(_sid(), 9, "session_reset")
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()
