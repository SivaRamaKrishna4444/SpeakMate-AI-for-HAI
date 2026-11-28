"""Personal memory governance, NL remember/forget parsing, and local personalized greetings."""

from __future__ import annotations

import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from data.database import (
    LearningRecordNotFoundError,
    PersonalMemoryRecord,
    SQLiteUserStore,
)
from services.auth_service import AuthService, AuthSession, AuthorizationError
from utils.practice_modes import DEFAULT_PRACTICE_MODE, get_practice_mode

PERSONAL_MEMORY_CATEGORIES: tuple[str, ...] = (
    "preferred_name",
    "hobby",
    "interest",
    "education",
    "career_goal",
    "learning_preference",
)

CATEGORY_LABELS: dict[str, str] = {
    "preferred_name": "Preferred Name",
    "hobby": "Hobby",
    "interest": "Interest",
    "education": "Education",
    "career_goal": "Career Goal",
    "learning_preference": "Learning Preference",
}
LABEL_TO_CATEGORY: dict[str, str] = {v: k for k, v in CATEGORY_LABELS.items()}

MEMORY_MODE_SMART_AUTO_SAVE = "smart_auto_save"
MEMORY_MODE_ASK_BEFORE_SAVING = "ask_before_saving"
MEMORY_MODE_OFF = "off"

MEMORY_MODES: tuple[str, ...] = (
    MEMORY_MODE_SMART_AUTO_SAVE,
    MEMORY_MODE_ASK_BEFORE_SAVING,
    MEMORY_MODE_OFF,
)
MEMORY_MODE_LABELS: dict[str, str] = {
    MEMORY_MODE_SMART_AUTO_SAVE: "Smart Auto-Save",
    MEMORY_MODE_ASK_BEFORE_SAVING: "Ask Before Saving (Default)",
    MEMORY_MODE_OFF: "Personal Memory Off",
}
LABEL_TO_MEMORY_MODE: dict[str, str] = {
    "smart auto-save": MEMORY_MODE_SMART_AUTO_SAVE,
    "smart_auto_save": MEMORY_MODE_SMART_AUTO_SAVE,
    "ask before saving (default)": MEMORY_MODE_ASK_BEFORE_SAVING,
    "ask before saving": MEMORY_MODE_ASK_BEFORE_SAVING,
    "ask_before_saving": MEMORY_MODE_ASK_BEFORE_SAVING,
    "personal memory off": MEMORY_MODE_OFF,
    "off": MEMORY_MODE_OFF,
}

_UNCERTAIN_FACT_RE = re.compile(
    r"\b(?:"
    r"maybe|might|perhaps|possibly|probably|not\s+sure|unsure|uncertain|"
    r"thinking\s+(?:of|about)|considering|could\s+be|suppose|hypothetically|"
    r"i\s+guess|sort\s+of|kind\s+of|if\s+i"
    r")\b",
    re.IGNORECASE,
)
_CONTRADICTION_SIGNAL_RE = re.compile(
    r"\b(?:"
    r"actually\s+now|changed\s+(?:my|to)|instead\s+of|no\s+longer|"
    r"stopped|used\s+to|quit|not\s+anymore|switched\s+to"
    r")\b",
    re.IGNORECASE,
)


def normalize_memory_mode(mode_or_label: str | None) -> str:
    """Resolve UI label or internal key to a valid hybrid memory mode."""
    cleaned = " ".join(str(mode_or_label or "").split()).strip().lower()
    return LABEL_TO_MEMORY_MODE.get(cleaned, MEMORY_MODE_ASK_BEFORE_SAVING)


def _is_clear_non_uncertain_fact_for_autosave(
    fact_text: str, user_text: str
) -> bool:
    """Return True only when fact and source statement are clear, certain, and real-life."""
    if not fact_text or _UNCERTAIN_FACT_RE.search(fact_text):
        return False
    if _ROLEPLAY_MARKERS_RE.search(fact_text):
        return False
    cleaned_user = (user_text or "").strip()
    if cleaned_user:
        if is_recall_question(cleaned_user):
            return False
        if _ROLEPLAY_MARKERS_RE.search(cleaned_user) or _UNCERTAIN_FACT_RE.search(cleaned_user):
            return False
    return True

MAX_PERSONAL_FACT_CHARS = 120
MAX_PERSONAL_PROMPT_CHARS = 550

_UNSAFE_MARKUP_RE = re.compile(r"[\r\n\t\x00-\x1f\x7f<>`{}\[\]]+")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_URL_RE = re.compile(r"(?:https?://|www\.)", re.IGNORECASE)
_DIGITS_RUN_RE = re.compile(r"(?:\d[\s-]*){6,}")
_SENSITIVE_KEYWORDS_RE = re.compile(
    r"\b(?:"
    r"password|passcode|pin\s*code|otp|api[\s_-]*key|secret[\s_-]*key|token|"
    r"aadhaar|aadhar|pan\s*card|ssn|social\s*security|passport|credit\s*card|debit\s*card|"
    r"cvv|bank\s*account|ifsc|iban|routing\s*number|salary|income|net\s*worth|"
    r"diagnosis|medication|prescription|illness|disease|therapy|depression|"
    r"street\s*address|home\s*address|apartment|zip\s*code|postal\s*code|phone\s*number|"
    r"whatsapp|mobile\s*number|religion|caste|political|boyfriend|girlfriend|spouse"
    r")\b",
    re.IGNORECASE,
)
_ROLEPLAY_MARKERS_RE = re.compile(
    r"\b(?:"
    r"pretend|role[\s-]*play|imagine\s+i(?:'m|\s+am)|in\s+this\s+scenario|"
    r"hypothetically|suppose\s+i(?:'m|\s+am)|for\s+this\s+roleplay|"
    r"fake\s+name|acting\s+as"
    r")\b",
    re.IGNORECASE,
)
_VAGUE_FACT_EXACT = frozenset(
    {
        "me",
        "about me",
        "my",
        "my name",
        "name",
        "your name",
        "my hobby",
        "my hobbies",
        "hobby",
        "hobbies",
        "my interest",
        "my interests",
        "interest",
        "interests",
        "my education",
        "education",
        "my goal",
        "my goals",
        "goal",
        "goals",
        "career goal",
        "career goals",
        "my career goal",
        "learning preference",
        "my learning preference",
        "learning goal",
        "my learning goal",
        "memory",
        "my memory",
        "memories",
        "my memories",
        "personal memory",
        "personal memories",
        "something",
        "anything",
        "everything",
        "nothing",
        "none",
        "null",
        "n/a",
        "na",
        "unknown",
        "unspecified",
        "not mentioned",
        "student",
        "user",
        "someone",
        "details",
        "information",
        "info",
        "about yourself",
        "remember",
        "forget",
        "it",
        "this",
        "that",
        "these",
        "those",
        "they",
        "them",
        "here",
        "there",
    }
)
_VAGUE_NAME_TOKENS = frozenset(
    {"me", "my", "i", "you", "it", "us", "he", "she", "we", "they", "hi", "hello", "no", "yes", "ok", "name", "none", "null"}
)
_QUESTION_FRAGMENT_RE = re.compile(
    r"^(?:what|what's|whats|who|who's|whos|where|where's|when|why|how|which|"
    r"do\s+you|did\s+you|can\s+you|could\s+you|would\s+you|will\s+you|have\s+you|"
    r"are\s+you|is\s+my|are\s+my|do\s+i|did\s+i|tell\s+me\s+what|remember|forget|"
    r"whether|if\s+i)\b",
    re.IGNORECASE,
)
_ABOUT_PRONOUN_RE = re.compile(
    r"^about\s+(?:me|you|us|him|her|them|it|this|that|everything|anything|nothing|something)$",
    re.IGNORECASE,
)
_TEMPORARY_TIME_ANCHOR_RE = re.compile(
    r"\b(?:"
    r"today|tonight|yesterday|earlier\s+today|earlier\s+this\s+\w+|right\s+now|"
    r"at\s+the\s+moment|just\s+now|this\s+(?:morning|afternoon|evening|week|weekend)|"
    r"last\s+(?:night|week|weekend|month|evening|morning)"
    r")\b",
    re.IGNORECASE,
)
_TEMPORARY_PAST_ACTIVITY_RE = re.compile(
    r"^(?:i\s+)?(?:"
    r"went|ate|drank|bought|missed|caught|finished|watched|cooked|woke|slept|"
    r"visited|saw|met|ordered|walked|ran|took|got|did|made|dropped|commuted|"
    r"studied\s+(?:today|yesterday|last)|"
    r"had\s+(?:a|an|some|lunch|dinner|breakfast|brunch|coffee|tea|snack|walk)"
    r")\b",
    re.IGNORECASE,
)
_LASTING_PREFERENCE_CUE_RE = re.compile(
    r"\b(?:"
    r"enjoy|love|like|favourite|favorite|hobby|hobbies|usually|always|often|"
    r"every\s+day|everyday|regularly|in\s+my\s+free\s+time|passionate\s+about|"
    r"fond\s+of|into|prefer|on\s+weekends|in\s+the\s+evenings"
    r")\b",
    re.IGNORECASE,
)


def is_temporary_activity_fact(category: str, fact_text: str | None) -> bool:
    """Return True when `fact_text` represents a temporary/one-time event rather than lasting info."""
    cleaned = " ".join(str(fact_text or "").split()).strip(" .!?\"'")
    if not cleaned:
        return False
    if _TEMPORARY_TIME_ANCHOR_RE.search(cleaned):
        return True
    if category in ("hobby", "interest", "education", "career_goal", "learning_preference"):
        if _TEMPORARY_PAST_ACTIVITY_RE.search(cleaned):
            return True
    return False


def is_temporary_activity_message(user_text: str | None) -> bool:
    """Return True when user message describes a one-time episode with no lasting preference cue."""
    cleaned = " ".join(str(user_text or "").split()).strip()
    if not cleaned:
        return False
    if _LASTING_PREFERENCE_CUE_RE.search(cleaned):
        return False
    return bool(
        _TEMPORARY_TIME_ANCHOR_RE.search(cleaned)
        or _TEMPORARY_PAST_ACTIVITY_RE.search(cleaned)
    )
_ENGLISH_LEARNING_GOAL_RE = re.compile(
    r"\b(?:"
    r"spoken\s+english|"
    r"english\s+(?:speaking|fluency|grammar|vocabulary|pronunciation|communication|skills?|practice|conversation)|"
    r"(?:improve|practice|learn|master|better|build)\b.{0,30}\b(?:english|pronunciation|grammar|vocabulary|fluency|speaking\s+skills?|communication\s+skills?)|"
    r"(?:english|fluency|pronunciation|grammar|vocabulary)\b.{0,30}\b(?:fluently|confidently|naturally|clearly|better|confidence)|"
    r"(?:speak|speaking)\b.{0,25}\b(?:fluently|confidently|naturally|clearly|better|confidence)|"
    r"reduce\s+filler\s+words|"
    r"(?:ielts|toefl|pte|duolingo)\b"
    r")",
    re.IGNORECASE,
)
_SPECIFIC_CAREER_ROLE_RE = re.compile(
    r"\b(?:"
    r"software|backend|frontend|full[\s-]*stack|machine\s+learning|ml|ai|data|cloud|devops|"
    r"civil|mechanical|electrical|electronics|doctor|physician|nurse|teacher|professor|"
    r"lawyer|accountant|architect|designer|analyst|researcher|manager|consultant|developer"
    r")\b",
    re.IGNORECASE,
)

RecallTarget = Literal[
    "all",
    "preferred_name",
    "hobby",
    "interest",
    "education",
    "goal",
    "learning_preference",
]

_RECALL_STARTER_RE = re.compile(
    r"^(?:"
    r"(?:do|did|would|could|can|will|have)\s+you\s+(?:still\s+)?(?:remember|know|recall)|"
    r"what\s+(?:do|did|have)\s+you\s+(?:remember|know|save|saved|store|stored)|"
    r"(?:tell\s+me|remind\s+me|list|show)\s+(?:what\s+)?you\s+(?:remember|know|saved)|"
    r"what(?:'s|\s+is|\s+are)\s+my\s+(?:name|preferred\s+name|hobbies?|interests?|education|major|degree|college|goals?|career\s+goal|learning\s+goal|learning\s+preference|saved\s+memor(?:y|ies))|"
    r"where\s+do\s+i\s+study|"
    r"what\s+(?:do\s+i|am\s+i)\s+(?:study|studying|like\s+doing|enjoy\s+doing)|"
    r"who\s+am\s+i"
    r")\b",
    re.IGNORECASE,
)


def classify_recall_question(text: str | None) -> RecallTarget | None:
    """Detect whether a message asks SpeakMate what it remembers (never extract facts from it)."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned or len(cleaned) > 350:
        return None
    low = cleaned.lower().rstrip(" .!?")

    # Never treat imperative "Remember that ..." / "Please remember my ..." as a recall question.
    if re.match(r"^(?:please\s+)?remember\b", low):
        return None

    is_explicit_recall = bool(_RECALL_STARTER_RE.search(low))
    if not is_explicit_recall:
        # Also catch short direct recall questions like "My name?" or "Any memories about me?"
        if "?" in cleaned and re.search(
            r"\b(?:remember\s+about\s+me|remember\s+my\b|know\s+about\s+me|saved\s+about\s+me|memor(?:y|ies)\s+about\s+me)\b",
            low,
        ):
            is_explicit_recall = True
    if not is_explicit_recall:
        return None

    if re.search(r"\b(?:about\s+me|anything\s+about\s+me|memor(?:y|ies)|remember\s+me)\b", low):
        return "all"
    if re.search(r"\b(?:my\s+)?(?:preferred\s+)?name\b|\bwho\s+am\s+i\b|\bcall\s+me\b", low):
        return "preferred_name"
    if re.search(r"\bhobb(?:y|ies)\b|\blike\s+doing\b|\benjoy\s+doing\b", low):
        return "hobby"
    if re.search(r"\binterests?\b", low):
        return "interest"
    if re.search(r"\b(?:education|study|studying|major|degree|college|university)\b", low):
        return "education"
    if re.search(r"\b(?:learning\s+(?:preference|style)|prefer\s+feedback)\b", low):
        return "learning_preference"
    if re.search(r"\b(?:goals?|career)\b", low):
        return "goal"
    return "all"


def is_recall_question(text: str | None) -> bool:
    """Return True if user message is asking what SpeakMate remembers/knows."""
    return classify_recall_question(text) is not None


def _looks_like_english_learning_goal(fact_text: str) -> bool:
    """Return True when text expresses an English/communication learning objective."""
    cleaned = " ".join((fact_text or "").split()).strip()
    if not cleaned:
        return False
    if _SPECIFIC_CAREER_ROLE_RE.search(cleaned):
        return False
    return bool(_ENGLISH_LEARNING_GOAL_RE.search(cleaned))


def reclassify_personal_fact_category(category: str, fact_text: str) -> str:
    """Correct misclassified English-learning goals from career_goal/interest to learning_preference."""
    if category in ("career_goal", "interest") and _looks_like_english_learning_goal(fact_text):
        return "learning_preference"
    return category


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_category(category: str | None) -> str:
    """Resolve either raw category key or display label cleanly."""
    cleaned = (category or "").strip()
    if cleaned in PERSONAL_MEMORY_CATEGORIES:
        return cleaned
    if cleaned in LABEL_TO_CATEGORY:
        return LABEL_TO_CATEGORY[cleaned]
    lower = cleaned.lower().replace(" ", "_")
    if lower in PERSONAL_MEMORY_CATEGORIES:
        return lower
    return ""


def sanitize_personal_fact(
    category: str | None,
    raw_fact: str | None,
    *,
    is_passive_extraction: bool = True,
    reclassify_learning_goals: bool = True,
) -> tuple[str, str] | None:
    """Validate and clean a personal memory candidate; reject sensitive, vague, question, or role-play items."""
    resolved_cat = normalize_category(category)
    if not resolved_cat:
        return None
    raw_str = str(raw_fact or "")
    if "?" in raw_str:
        return None
    cleaned = _UNSAFE_MARKUP_RE.sub(" ", raw_str)
    collapsed = " ".join(cleaned.split()).strip(" .,;:\"'")
    if not collapsed:
        return None
    if len(collapsed) > MAX_PERSONAL_FACT_CHARS:
        collapsed = collapsed[:MAX_PERSONAL_FACT_CHARS].rstrip()

    low = collapsed.lower()
    if low in _VAGUE_FACT_EXACT or _ABOUT_PRONOUN_RE.match(low) or _QUESTION_FRAGMENT_RE.match(low):
        return None
    if is_temporary_activity_fact(resolved_cat, collapsed):
        return None
    if not re.search(r"[A-Za-z]", collapsed):
        return None

    if _EMAIL_RE.search(collapsed) or _URL_RE.search(collapsed) or _DIGITS_RUN_RE.search(collapsed):
        return None
    if _SENSITIVE_KEYWORDS_RE.search(collapsed):
        return None
    if is_passive_extraction and _ROLEPLAY_MARKERS_RE.search(collapsed):
        return None

    if resolved_cat == "preferred_name":
        if (
            len(collapsed) < 2
            or len(collapsed) > 40
            or len(collapsed.split()) > 4
            or low in _VAGUE_NAME_TOKENS
        ):
            return None
    elif len(collapsed) < 3:
        return None

    if reclassify_learning_goals:
        resolved_cat = reclassify_personal_fact_category(resolved_cat, collapsed)

    return resolved_cat, collapsed


def _infer_category_from_statement(statement: str) -> str:
    """Infer safe allowed category for an explicit 'remember that ...' sentence."""
    low = statement.lower()
    if re.search(r"\b(call me|my name is|nickname is|go by)\b", low):
        return "preferred_name"
    if _looks_like_english_learning_goal(statement):
        return "learning_preference"
    if re.search(r"\b(prefer|corrections?|feedback|pace|tutor|explain|practice style)\b", low):
        return "learning_preference"
    if re.search(r"\b(goal|career|want to be|want to become|aspire|dream job|job interview)\b", low):
        return "career_goal"
    if re.search(r"\b(study|studying|major|degree|college|university|b\.?tech|m\.?tech|bsc|msc|semester|year student)\b", low):
        return "education"
    if re.search(r"\b(hobby|hobbies|play|playing|painting|singing|cooking|cycling|swimming|gaming|chess|cricket|football)\b", low):
        return "hobby"
    return "interest"


def _clean_extracted_command_fact(statement: str, category: str) -> str:
    """Trim leading boilerplate from a remember phrase for crisp fact storage."""
    s = " ".join((statement or "").split()).strip(" .!")
    if category == "preferred_name":
        m = re.search(r"(?:call me|my name is|nickname is|go by)\s+(.+)$", s, re.IGNORECASE)
        if m:
            s = m.group(1).strip(" .!\"'")
    else:
        s = re.sub(
            r"^(?:that\s+)?(?:my\s+(?:hobby|interest|education|goal|career goal|learning goal|learning preference)\s+is\s+(?:to\s+)?|i\s+(?:really\s+)?(?:like|love|enjoy)\s+)",
            "",
            s,
            flags=re.IGNORECASE,
        ).strip(" .!")
        if not s:
            s = statement.strip(" .!")
    return s


@dataclass(frozen=True)
class NaturalMemoryCommand:
    """Detected explicit remember/forget request requiring user confirmation."""

    action: Literal["remember", "forget"]
    category: str = ""
    fact_text: str = ""
    target_query: str = ""
    clear_all: bool = False


def parse_natural_memory_command(text: str | None) -> NaturalMemoryCommand | None:
    """Deterministically detect explicit NL remember/forget requests without API calls."""
    cleaned = " ".join((text or "").split()).strip()
    if not cleaned or len(cleaned) > 350:
        return None

    # Never parse recall questions ("Do you remember my name?", "What do you remember about me?")
    # as memory mutations.
    if is_recall_question(cleaned):
        return None

    # 1) Explicit Forget patterns
    forget_all_re = re.compile(
        r"\b(?:please\s+)?(?:forget|delete|clear|remove)\s+"
        r"(?:all\s+)?(?:my\s+)?(?:personal\s+)?(?:memor(?:y|ies)|everything(?:\s+about\s+me)?)\b",
        re.IGNORECASE,
    )
    if forget_all_re.search(cleaned):
        return NaturalMemoryCommand(action="forget", clear_all=True)

    forget_cat_re = re.compile(
        r"\b(?:please\s+)?(?:forget|remove|delete)\s+(?:my\s+)?"
        r"(preferred\s+name|name|hobbies|hobby|interests|interest|education|college|career\s+goal|goal|learning\s+preference|preference)\b",
        re.IGNORECASE,
    )
    cat_m = forget_cat_re.search(cleaned)
    if cat_m:
        raw_cat = cat_m.group(1).lower()
        if "name" in raw_cat:
            cat = "preferred_name"
        elif "hob" in raw_cat:
            cat = "hobby"
        elif "interest" in raw_cat:
            cat = "interest"
        elif "educ" in raw_cat or "college" in raw_cat:
            cat = "education"
        elif "goal" in raw_cat:
            cat = "career_goal"
        else:
            cat = "learning_preference"
        return NaturalMemoryCommand(action="forget", category=cat, target_query=cat_m.group(1))

    forget_phrase_re = re.compile(
        r"(?:^|[.!]\s+)(?:please\s+)?forget(?:\s+that)?\s+(.+)$",
        re.IGNORECASE,
    )
    f_m = forget_phrase_re.search(cleaned)
    if f_m:
        target = f_m.group(1).strip(" .!?\"'")
        if target and len(target) <= 120:
            keyword = re.sub(
                r"^(?:i\s+(?:like|love|enjoy|study|want to be|am)\s+|my\s+)",
                "",
                target,
                flags=re.IGNORECASE,
            ).strip(" .!?\"'")
            return NaturalMemoryCommand(
                action="forget",
                target_query=keyword or target,
            )

    # 2) Explicit Remember patterns (never allow questions ending in '?' to create facts)
    if cleaned.endswith("?"):
        return None

    remember_patterns = (
        re.compile(
            r"(?:^|[.!]\s+)(?:please\s+)?remember(?:\s+that|\s+to)?\s+(.+)$",
            re.IGNORECASE,
        ),
        re.compile(r"\b(?:please\s+)?call\s+me\s+([A-Za-z][A-Za-z .'-]{1,35})\b", re.IGNORECASE),
    )
    for idx, pat in enumerate(remember_patterns):
        m = pat.search(cleaned)
        if not m:
            continue
        raw_part = m.group(1).strip(" .!\"'")
        if idx == 1:
            safe = sanitize_personal_fact("preferred_name", raw_part, is_passive_extraction=False)
            if safe:
                return NaturalMemoryCommand(
                    action="remember",
                    category=safe[0],
                    fact_text=safe[1],
                )
        else:
            inferred_cat = _infer_category_from_statement(raw_part)
            fact_candidate = _clean_extracted_command_fact(raw_part, inferred_cat)
            safe = sanitize_personal_fact(
                inferred_cat, fact_candidate, is_passive_extraction=False
            )
            if safe:
                return NaturalMemoryCommand(
                    action="remember",
                    category=safe[0],
                    fact_text=safe[1],
                )

    return None


def _is_greeting_topic_suitable(fact_text: str) -> bool:
    """Return True only when a cleaned fact fits naturally as a short greeting topic."""
    words = fact_text.split()
    if not words or len(words) > 6:
        return False
    low = fact_text.lower()
    if re.search(r"\b(?:about me|my name|remember|forget|improve|want to|need to|prefer)\b", low):
        return False
    return True


def build_personalized_opening_message(
    mode_name: str | None,
    *,
    display_name: str | None = None,
    approved_memories: Sequence[PersonalMemoryRecord] = (),
    personal_memory_enabled: bool = True,
    is_returning: bool = False,
    is_guest: bool = False,
) -> str:
    """Build a natural, concise local (0-API-call) personalized greeting across all five modes."""
    mode = get_practice_mode(mode_name)

    if not personal_memory_enabled:
        approved_memories = ()

    pref_name = ""

    for mem in approved_memories:
        if mem.status != "approved":
            continue
        safe = sanitize_personal_fact(
            mem.category, mem.fact_text, is_passive_extraction=False
        )
        if safe is None:
            continue
        cat, clean_fact = safe
        if cat == "preferred_name" and not pref_name:
            pref_name = clean_fact
            break

    greeting_name = pref_name or ("" if is_guest else (display_name or "").strip())
    safe_name = " ".join(_UNSAFE_MARKUP_RE.sub(" ", greeting_name).split()).strip()
    if safe_name:
        lead = f"Welcome back, {safe_name}!" if is_returning else f"Hi {safe_name}!"
    else:
        lead = ""

    if not safe_name:
        return mode.opening_message

    if mode.name == "Everyday Conversation":
        if is_returning:
            return (
                f"{lead} Ready for Everyday Conversation practice? "
                "How has your day been going so far?"
            )
        return (
            f"{lead} Welcome to Everyday Conversation practice. "
            "How has your day been going, and what do you enjoy doing in your free time?"
        )

    if mode.name == "Job Interview":
        intro = (
            "Let's start your practice Job Interview."
            if is_returning
            else "Welcome to your practice Job Interview."
        )
        return (
            f"{lead} {intro} Could you briefly introduce yourself and share a recent "
            "project or academic highlight?"
        )

    if mode.name == "Travel English":
        intro = (
            "Ready for Travel English practice!"
            if is_returning
            else "Welcome to Travel English practice."
        )
        return (
            f"{lead} {intro} Imagine you have arrived at an airport or hotel check-in "
            "desk—where are you traveling today, and how can I help you?"
        )

    if mode.name == "Presentation Practice":
        intro = (
            "Ready for Presentation Practice!"
            if is_returning
            else "Welcome to Presentation Practice."
        )
        return (
            f"{lead} {intro} I will act as your presentation coach and listener—"
            "what topic would you like to present today?"
        )

    # Group Discussion (explicitly preserves simulated-viewpoints disclaimer)
    intro = (
        "Ready for Group Discussion practice!"
        if is_returning
        else "Welcome to Group Discussion practice."
    )
    return (
        f"{lead} {intro} I will moderate simulated viewpoints (no real participants "
        "are present). Should colleges make group projects a major part of final grades, "
        "or would you like to suggest another topic?"
    )


@dataclass
class PendingMemoryAction:
    """Server-side confirmation action for NL remember/forget or newly extracted candidates."""

    action_id: str
    action_type: Literal["remember", "forget", "approve_candidates"]
    prompt_text: str
    candidates: list[tuple[str, str]] = field(default_factory=list)  # (category, fact_text)
    forget_memory_ids: list[str] = field(default_factory=list)
    forget_all: bool = False


@dataclass
class _GuestPersonalMemoryState:
    enabled: bool = True
    memory_mode: str = MEMORY_MODE_ASK_BEFORE_SAVING
    memories: dict[str, PersonalMemoryRecord] = field(default_factory=dict)
    deleted_keys: set[str] = field(default_factory=set)


NAME_COOLDOWN_ASSISTANT_MESSAGES = 4

_RELEVANCE_STOPWORDS = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "have", "about",
        "like", "enjoy", "want", "wanting", "goal", "learn", "learning", "study",
        "studying", "improve", "better", "speak", "speaking", "english", "practice",
        "practicing", "skills", "very", "really", "more", "most", "some", "into",
    }
)
_CASUAL_SMALLTALK_RE = re.compile(
    r"^(?:"
    r"hi+|hello+|hey+(?:\s+there)?|good\s+(?:morning|afternoon|evening)|"
    r"how\s+(?:are\s+you|is\s+your\s+day|has\s+your\s+day\s+been)(?:\s+going)?|"
    r"(?:i(?:'m|\s+am)\s+)?(?:fine|good|great|okay|ok|well|doing\s+(?:good|well|great))|"
    r"thanks?|thank\s+you|nice\s+to\s+meet\s+you"
    r")[!.,\s]*$",
    re.IGNORECASE,
)
_INTERVIEW_BACKGROUND_CUES_RE = re.compile(
    r"\b(?:"
    r"introduce|introduction|background|resume|cv|experience|worked|project|"
    r"internship|degree|major|college|university|semester|skill|skills|team|"
    r"career|role|job|position|company|interview"
    r")\b",
    re.IGNORECASE,
)
_TOPIC_KEYWORDS_BY_CATEGORY: dict[str, tuple[str, ...]] = {
    "hobby": ("hobby", "hobbies", "free time", "spare time"),
    "interest": ("interest", "interests", "passionate"),
    "education": (
        "education",
        "college",
        "university",
        "degree",
        "major",
        "course",
        "semester",
        "exam",
        "exams",
        "study",
        "studying",
        "academic",
    ),
    "career_goal": (
        "career",
        "job",
        "jobs",
        "interview",
        "internship",
        "resume",
        "hiring",
        "profession",
    ),
    "learning_preference": (
        "feedback",
        "correction",
        "corrections",
        "pronunciation",
        "grammar",
        "vocabulary",
        "fluency",
        "learning preference",
    ),
}


def is_casual_greeting_or_smalltalk(text: str | None) -> bool:
    """Return True when message is a brief greeting or generic pleasantry."""
    cleaned = " ".join(str(text or "").split()).strip()
    if not cleaned:
        return True
    if _CASUAL_SMALLTALK_RE.match(cleaned):
        return True
    # Short multi-part pleasantry like "Hi! How are you?"
    parts = [p.strip() for p in re.split(r"[.!?]+", cleaned) if p.strip()]
    return bool(parts) and len(parts) <= 2 and all(_CASUAL_SMALLTALK_RE.match(p) for p in parts)


def collect_student_names_for_control(
    preferred_name: str | None, display_name: str | None
) -> list[str]:
    """Return ordered unique student name forms (>=2 chars, non-stopword), longest first."""
    candidates: list[str] = []
    seen_low: set[str] = set()

    def _add(raw: str | None) -> None:
        cleaned = " ".join(_UNSAFE_MARKUP_RE.sub(" ", str(raw or "")).split()).strip(" .,;:\"'")
        if not cleaned or len(cleaned) < 2:
            return
        low = cleaned.lower()
        if low in _VAGUE_NAME_TOKENS or low in seen_low:
            return
        seen_low.add(low)
        candidates.append(cleaned)

    _add(preferred_name)
    _add(display_name)
    if display_name:
        first_part = " ".join(_UNSAFE_MARKUP_RE.sub(" ", str(display_name)).split()).split(" ")[0]
        _add(first_part)
    if preferred_name:
        first_pref = " ".join(_UNSAFE_MARKUP_RE.sub(" ", str(preferred_name)).split()).split(" ")[0]
        _add(first_pref)

    candidates.sort(key=len, reverse=True)
    return candidates


def text_contains_student_name(text: str | None, names: Sequence[str]) -> bool:
    """Return True if any tracked student name appears as a word token in `text`."""
    cleaned = str(text or "")
    if not cleaned or not names:
        return False
    for name in names:
        if not name:
            continue
        pat = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", re.IGNORECASE)
        if pat.search(cleaned):
            return True
    return False


def strip_direct_address_name(
    reply: str,
    names: Sequence[str],
    *,
    allow_one: bool = False,
) -> str:
    """Safely remove redundant direct-address student names while preserving grammar & facts."""
    original = str(reply or "")
    cleaned_names = [n for n in names if n and len(n.strip()) >= 2]
    if not original.strip() or not cleaned_names:
        return original

    out = original
    kept_one = not allow_one

    def _apply_pattern(pattern: re.Pattern[str], repl_fn: Any) -> None:
        nonlocal out, kept_one

        def _guarded(match: re.Match[str]) -> str:
            nonlocal kept_one
            if not kept_one:
                kept_one = True
                return match.group(0)
            return repl_fn(match) if callable(repl_fn) else repl_fn

        out = pattern.sub(_guarded, out)

    for name in cleaned_names:
        name_re = rf"{re.escape(name)}(?!['’]s\b)"

        # 1) Greeting + direct name before punctuation ("Hi Tony, how..." -> "Hi, how...")
        p_greet = re.compile(
            rf"\b(Hi|Hello|Hey|Welcome|Good\s+(?:morning|afternoon|evening))(?:\s+there)?(?:,)?\s+{name_re}(?=\s*[,!?.]|$)",
            re.IGNORECASE,
        )
        _apply_pattern(p_greet, r"\1")

        # 2) Interjection/praise + name without comma ("Thanks Tony!" -> "Thanks!")
        p_praise = re.compile(
            rf"\b(Thanks|Thank you|Great|Awesome|Nice|Sure|Of course|Got it|Welcome|Good job|Great job|Well done|Yes|No|Okay|Ok)\s+{name_re}(?=\s*[,!?.]|$)",
            re.IGNORECASE,
        )
        _apply_pattern(p_praise, r"\1")

        # 3) Clause-initial vocative ("Tony, mornings are busy." -> "Mornings are busy.")
        p_lead = re.compile(rf"(^|[.!?]\s+){name_re}\s*,\s*([a-zA-Z])")
        _apply_pattern(p_lead, lambda m: f"{m.group(1)}{m.group(2).upper()}")

        # 4) Clause-final or clause-medial comma vocative ("Sounds fun, Tony!" -> "Sounds fun!")
        p_comma = re.compile(
            rf"(?<!\bis)(?<!\bwas)(?<!\bnamed)(?<!\bcalled)(?<!\bas)\s*,\s*{name_re}(?=\s*[,!?.]|$)",
            re.IGNORECASE,
        )
        _apply_pattern(p_comma, "")

    out = re.sub(r"\s+([,!?.])", r"\1", out)
    out = re.sub(r",([!?.])", r"\1", out)
    out = re.sub(r",{2,}", ",", out)
    out = re.sub(r"[ \t]{2,}", " ", out).strip()
    if out and out[0].islower() and original and original[0].isupper():
        out = out[0].upper() + out[1:]
    if not out or not re.search(r"[A-Za-z]", out):
        return original
    return out


def is_personal_fact_relevant(
    category: str,
    fact_text: str,
    user_text: str,
    *,
    practice_mode: str = "",
    history: Sequence[Mapping[str, Any]] | None = None,
) -> bool:
    """Return True only when a personal fact is explicitly requested or directly relevant."""
    _ = history
    if category == "preferred_name":
        return True
    recall_target = classify_recall_question(user_text)
    if recall_target == "all":
        return True
    if recall_target == category or (
        recall_target == "goal" and category in ("career_goal", "learning_preference")
    ):
        return True
    if is_casual_greeting_or_smalltalk(user_text):
        return False
    if category == "learning_preference":
        return False

    combined = str(user_text or "").lower()

    if (
        practice_mode == "Job Interview"
        and category in ("education", "career_goal")
        and _INTERVIEW_BACKGROUND_CUES_RE.search(combined)
    ):
        return True

    fact_tokens = {
        tok
        for tok in re.findall(r"[a-z]{3,}", fact_text.lower())
        if tok not in _RELEVANCE_STOPWORDS
    }
    if any(re.search(rf"\b{re.escape(tok)}\b", combined) for tok in fact_tokens):
        return True

    for kw in _TOPIC_KEYWORDS_BY_CATEGORY.get(category, ()):
        if re.search(rf"\b{re.escape(kw)}\b", combined):
            return True

    return False


class PersonalMemoryService:
    """Governance layer for personal student memory across modes, chats, and guests."""

    def __init__(
        self,
        *,
        user_store: SQLiteUserStore,
        auth_service: AuthService,
    ) -> None:
        self._store = user_store
        self._auth = auth_service
        self._lock = threading.RLock()
        self._guest_states: dict[str, _GuestPersonalMemoryState] = {}
        self._pending_actions: dict[str, PendingMemoryAction] = {}
        self._auto_save_notices: dict[str, str] = {}

    def _guest_state(self, auth_token: str) -> _GuestPersonalMemoryState:
        with self._lock:
            st = self._guest_states.get(auth_token)
            if st is None:
                st = _GuestPersonalMemoryState()
                self._guest_states[auth_token] = st
            return st

    def clear_guest_state(self, auth_token: str | None) -> None:
        """Erase ephemeral guest personal memory, pending confirmations, and notices immediately."""
        cleaned = (auth_token or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._guest_states.pop(cleaned, None)
            self._pending_actions.pop(cleaned, None)
            self._auto_save_notices.pop(cleaned, None)

    def get_pending_action(self, auth_token: str | None) -> PendingMemoryAction | None:
        cleaned = (auth_token or "").strip()
        if not cleaned:
            return None
        with self._lock:
            return self._pending_actions.get(cleaned)

    def clear_pending_action(self, auth_token: str | None) -> None:
        cleaned = (auth_token or "").strip()
        if not cleaned:
            return
        with self._lock:
            self._pending_actions.pop(cleaned, None)

    def _set_auto_save_notice(self, auth_token: str | None, notice: str) -> None:
        cleaned = (auth_token or "").strip()
        if not cleaned or not notice:
            return
        with self._lock:
            self._auto_save_notices[cleaned] = notice

    def consume_auto_save_notice(self, auth_token: str | None) -> str:
        """Return and clear the latest non-blocking Smart Auto-Save notification."""
        cleaned = (auth_token or "").strip()
        if not cleaned:
            return ""
        with self._lock:
            return self._auto_save_notices.pop(cleaned, "")

    def _require_session(
        self, auth_token: str | None, session_id: str | None
    ) -> AuthSession:
        return self._auth.require_active_session(auth_token, session_id)

    def get_memory_mode(self, auth_token: str | None, session_id: str | None) -> str:
        """Return persistent saving mode ('smart_auto_save', 'ask_before_saving', or 'off')."""
        session = self._auth.get_active_session(auth_token, session_id)
        if session is None:
            return MEMORY_MODE_OFF
        if session.is_guest or not session.user_id:
            st = self._guest_state(auth_token or "")
            if not st.enabled or st.memory_mode == MEMORY_MODE_OFF:
                return MEMORY_MODE_OFF
            return (
                st.memory_mode
                if st.memory_mode in (MEMORY_MODE_SMART_AUTO_SAVE, MEMORY_MODE_ASK_BEFORE_SAVING)
                else MEMORY_MODE_ASK_BEFORE_SAVING
            )
        return self._store.get_personal_memory_mode(session.user_id)

    def set_memory_mode(
        self, auth_token: str | None, session_id: str | None, mode_or_label: str
    ) -> str:
        """Persist saving mode ('smart_auto_save', 'ask_before_saving', or 'off')."""
        session = self._require_session(auth_token, session_id)
        resolved = normalize_memory_mode(mode_or_label)
        if session.is_guest or not session.user_id:
            with self._lock:
                st = self._guest_states.setdefault(auth_token or "", _GuestPersonalMemoryState())
                st.memory_mode = resolved
                st.enabled = resolved != MEMORY_MODE_OFF
                if resolved == MEMORY_MODE_OFF:
                    self._pending_actions.pop(auth_token or "", None)
                    self._auto_save_notices.pop(auth_token or "", None)
            return resolved
        if resolved == MEMORY_MODE_OFF:
            self.clear_pending_action(auth_token)
            self.consume_auto_save_notice(auth_token)
        return self._store.set_personal_memory_mode(session.user_id, resolved, _utc_now_iso())

    def is_enabled(self, auth_token: str | None, session_id: str | None) -> bool:
        """Return personal memory toggle for active registered user or guest."""
        return self.get_memory_mode(auth_token, session_id) != MEMORY_MODE_OFF

    def set_enabled(
        self, auth_token: str | None, session_id: str | None, enabled: bool
    ) -> bool:
        """Toggle personal memory on/off without deleting existing saved records."""
        current = self.get_memory_mode(auth_token, session_id)
        if not enabled:
            self.set_memory_mode(auth_token, session_id, MEMORY_MODE_OFF)
            return False
        next_mode = (
            current
            if current in (MEMORY_MODE_SMART_AUTO_SAVE, MEMORY_MODE_ASK_BEFORE_SAVING)
            else MEMORY_MODE_ASK_BEFORE_SAVING
        )
        self.set_memory_mode(auth_token, session_id, next_mode)
        return True

    def list_memories(
        self,
        auth_token: str | None,
        session_id: str | None,
        *,
        status: str | None = None,
    ) -> list[PersonalMemoryRecord]:
        """List memories strictly owned by the active server session."""
        session = self._auth.get_active_session(auth_token, session_id)
        if session is None:
            return []
        if session.is_guest or not session.user_id:
            with self._lock:
                st = self._guest_states.setdefault(
                    auth_token or "", _GuestPersonalMemoryState()
                )
                items = list(st.memories.values())
            if status in ("pending", "approved"):
                items = [m for m in items if m.status == status]
            return sorted(
                items,
                key=lambda m: (0 if m.status == "pending" else 1, m.updated_at),
                reverse=False,
            )
        return self._store.list_personal_memories(session.user_id, status=status)

    def add_or_update_manual_memory(
        self,
        auth_token: str | None,
        session_id: str | None,
        *,
        category: str,
        fact_text: str,
        approve: bool = True,
        source_mode: str = "manual",
        allow_unblock: bool = True,
    ) -> PersonalMemoryRecord:
        """Manually add an approved (or pending) memory with strict validation."""
        session = self._require_session(auth_token, session_id)
        safe = sanitize_personal_fact(category, fact_text, is_passive_extraction=False)
        if safe is None:
            raise ValueError(
                "Please enter a valid, non-sensitive fact (3-120 chars; no passwords, emails, phones, or addresses)."
            )
        clean_cat, clean_fact = safe
        status_val = "approved" if approve else "pending"
        now_iso = _utc_now_iso()

        if session.is_guest or not session.user_id:
            norm_key = f"{clean_cat}:{clean_fact.lower()}"
            with self._lock:
                st = self._guest_states.setdefault(auth_token or "", _GuestPersonalMemoryState())
                if norm_key in st.deleted_keys:
                    if not allow_unblock:
                        raise ValueError("This memory was previously deleted.")
                    st.deleted_keys.discard(norm_key)
                if clean_cat == "preferred_name" and status_val == "approved":
                    for mid in [
                        k
                        for k, v in st.memories.items()
                        if v.category == "preferred_name" and v.status == "approved"
                    ]:
                        st.memories.pop(mid, None)
                for rec in st.memories.values():
                    if rec.normalized_key == norm_key:
                        updated = PersonalMemoryRecord(
                            memory_id=rec.memory_id,
                            user_id="guest",
                            category=clean_cat,
                            fact_text=clean_fact,
                            normalized_key=norm_key,
                            status="approved" if (rec.status == "approved" or approve) else "pending",
                            source_mode=rec.source_mode or source_mode,
                            source_turn_id="",
                            created_at=rec.created_at,
                            updated_at=now_iso,
                        )
                        st.memories[rec.memory_id] = updated
                        return updated
                mid = uuid.uuid4().hex
                created = PersonalMemoryRecord(
                    memory_id=mid,
                    user_id="guest",
                    category=clean_cat,
                    fact_text=clean_fact,
                    normalized_key=norm_key,
                    status=status_val,
                    source_mode=source_mode,
                    source_turn_id="",
                    created_at=now_iso,
                    updated_at=now_iso,
                )
                st.memories[mid] = created
                return created

        rec = self._store.upsert_personal_memory(
            session.user_id,
            category=clean_cat,
            fact_text=clean_fact,
            status=status_val,
            source_mode=source_mode,
            source_turn_id="",
            now_iso=now_iso,
            allow_unblock=allow_unblock,
        )
        assert rec is not None
        return rec

    def approve_memory(
        self, auth_token: str | None, session_id: str | None, memory_id: str
    ) -> PersonalMemoryRecord:
        session = self._require_session(auth_token, session_id)
        now_iso = _utc_now_iso()
        if session.is_guest or not session.user_id:
            with self._lock:
                st = self._guest_states.get(auth_token or "")
                if st is None or memory_id not in st.memories:
                    raise AuthorizationError("Memory item not found.")
                target = st.memories[memory_id]
                if target.category == "preferred_name":
                    for mid in [
                        k
                        for k, v in st.memories.items()
                        if v.category == "preferred_name" and v.status == "approved" and k != memory_id
                    ]:
                        st.memories.pop(mid, None)
                approved = PersonalMemoryRecord(
                    memory_id=target.memory_id,
                    user_id="guest",
                    category=target.category,
                    fact_text=target.fact_text,
                    normalized_key=target.normalized_key,
                    status="approved",
                    source_mode=target.source_mode,
                    source_turn_id="",
                    created_at=target.created_at,
                    updated_at=now_iso,
                )
                st.memories[memory_id] = approved
                return approved
        try:
            return self._store.approve_personal_memory(session.user_id, memory_id, now_iso)
        except LearningRecordNotFoundError as exc:
            raise AuthorizationError(str(exc)) from exc

    def approve_all_pending(
        self, auth_token: str | None, session_id: str | None
    ) -> int:
        session = self._require_session(auth_token, session_id)
        now_iso = _utc_now_iso()
        if session.is_guest or not session.user_id:
            with self._lock:
                st = self._guest_states.get(auth_token or "")
                if st is None:
                    return 0
                count = 0
                for mid, item in list(st.memories.items()):
                    if item.status == "pending":
                        if item.category == "preferred_name":
                            for other_id in [
                                k
                                for k, v in st.memories.items()
                                if v.category == "preferred_name" and k != mid
                            ]:
                                st.memories.pop(other_id, None)
                        st.memories[mid] = PersonalMemoryRecord(
                            memory_id=item.memory_id,
                            user_id="guest",
                            category=item.category,
                            fact_text=item.fact_text,
                            normalized_key=item.normalized_key,
                            status="approved",
                            source_mode=item.source_mode,
                            source_turn_id="",
                            created_at=item.created_at,
                            updated_at=now_iso,
                        )
                        count += 1
                return count
        return self._store.approve_all_pending_personal_memories(session.user_id, now_iso)

    def edit_memory(
        self,
        auth_token: str | None,
        session_id: str | None,
        memory_id: str,
        *,
        category: str,
        fact_text: str,
        approve: bool = True,
    ) -> PersonalMemoryRecord:
        session = self._require_session(auth_token, session_id)
        safe = sanitize_personal_fact(category, fact_text, is_passive_extraction=False)
        if safe is None:
            raise ValueError(
                "Invalid or sensitive fact. Use 3-120 non-sensitive characters without contact details or credentials."
            )
        clean_cat, clean_fact = safe
        now_iso = _utc_now_iso()
        if session.is_guest or not session.user_id:
            norm_key = f"{clean_cat}:{clean_fact.lower()}"
            with self._lock:
                st = self._guest_states.get(auth_token or "")
                if st is None or memory_id not in st.memories:
                    raise AuthorizationError("Memory item not found.")
                existing = st.memories[memory_id]
                st.deleted_keys.discard(norm_key)
                updated = PersonalMemoryRecord(
                    memory_id=existing.memory_id,
                    user_id="guest",
                    category=clean_cat,
                    fact_text=clean_fact,
                    normalized_key=norm_key,
                    status="approved" if (approve or existing.status == "approved") else "pending",
                    source_mode=existing.source_mode,
                    source_turn_id="",
                    created_at=existing.created_at,
                    updated_at=now_iso,
                )
                st.memories[memory_id] = updated
                return updated
        try:
            return self._store.update_personal_memory(
                session.user_id,
                memory_id,
                category=clean_cat,
                fact_text=clean_fact,
                approve=approve,
                now_iso=now_iso,
            )
        except LearningRecordNotFoundError as exc:
            raise AuthorizationError(str(exc)) from exc

    def delete_memory(
        self, auth_token: str | None, session_id: str | None, memory_id: str
    ) -> PersonalMemoryRecord:
        """Delete a memory owned by caller and prevent automatic restoration."""
        session = self._require_session(auth_token, session_id)
        now_iso = _utc_now_iso()
        if session.is_guest or not session.user_id:
            with self._lock:
                st = self._guest_states.get(auth_token or "")
                if st is None or memory_id not in st.memories:
                    raise AuthorizationError("Memory item not found.")
                removed = st.memories.pop(memory_id)
                st.deleted_keys.add(removed.normalized_key)
                return removed
        try:
            return self._store.delete_personal_memory(session.user_id, memory_id, now_iso)
        except LearningRecordNotFoundError as exc:
            raise AuthorizationError(str(exc)) from exc

    def clear_all_memories(self, auth_token: str | None, session_id: str | None) -> int:
        """Delete all personal memories for caller and prevent automatic restoration."""
        session = self._require_session(auth_token, session_id)
        self.clear_pending_action(auth_token)
        if session.is_guest or not session.user_id:
            with self._lock:
                st = self._guest_states.get(auth_token or "")
                if st is None:
                    return 0
                cnt = len(st.memories)
                for m in st.memories.values():
                    st.deleted_keys.add(m.normalized_key)
                st.memories.clear()
                return cnt
        return self._store.delete_all_personal_memories(session.user_id, _utc_now_iso())

    def find_invalid_memories(
        self, auth_token: str | None, session_id: str | None
    ) -> list[PersonalMemoryRecord]:
        """Identify invalid, vague, or question-derived records without deleting valid ones."""
        memories = self.list_memories(auth_token, session_id)
        return [
            m
            for m in memories
            if sanitize_personal_fact(
                m.category,
                m.fact_text,
                is_passive_extraction=False,
                reclassify_learning_goals=False,
            )
            is None
        ]

    def clean_and_normalize_memories(
        self, auth_token: str | None, session_id: str | None
    ) -> tuple[int, int, int]:
        """Safely remove invalid entries and fix English learning goal categorization."""
        self._require_session(auth_token, session_id)
        memories = self.list_memories(auth_token, session_id)
        removed_count = 0
        recategorized_count = 0

        for item in memories:
            safe = sanitize_personal_fact(
                item.category,
                item.fact_text,
                is_passive_extraction=False,
                reclassify_learning_goals=True,
            )
            if safe is None:
                try:
                    self.delete_memory(auth_token, session_id, item.memory_id)
                    removed_count += 1
                except AuthorizationError:
                    pass
                continue
            clean_cat, clean_fact = safe
            if clean_cat != item.category:
                try:
                    self.edit_memory(
                        auth_token,
                        session_id,
                        item.memory_id,
                        category=clean_cat,
                        fact_text=clean_fact,
                        approve=(item.status == "approved"),
                    )
                    recategorized_count += 1
                except (AuthorizationError, ValueError):
                    pass

        pending = self.get_pending_action(auth_token)
        if pending is not None and pending.candidates:
            has_invalid_cand = any(
                sanitize_personal_fact(cat, fact, is_passive_extraction=False) is None
                for cat, fact in pending.candidates
            )
            if has_invalid_cand:
                self.clear_pending_action(auth_token)

        remaining = len(self.list_memories(auth_token, session_id))
        return removed_count, recategorized_count, remaining

    def _is_tombstoned(
        self,
        session: AuthSession,
        auth_token: str | None,
        category: str,
        fact_text: str,
    ) -> bool:
        norm_key = f"{category}:{fact_text.lower()}"
        if session.is_guest or not session.user_id:
            st = self._guest_state(auth_token or "")
            with self._lock:
                return norm_key in st.deleted_keys
        return self._store.is_personal_memory_deleted(session.user_id, category, fact_text)

    @staticmethod
    def _find_conflict_with_approved(
        category: str,
        fact_text: str,
        user_text: str,
        approved_records: Sequence[PersonalMemoryRecord],
    ) -> str:
        """Return conflict description if saving `(category, fact_text)` replaces/contradicts approved data."""
        fact_low = fact_text.lower()
        same_cat = [m for m in approved_records if m.category == category]
        if not same_cat:
            return ""
        if category in ("preferred_name", "education", "career_goal"):
            for existing in same_cat:
                if existing.fact_text.lower() != fact_low:
                    label = CATEGORY_LABELS.get(category, category)
                    return f"Replace saved {label} (**{existing.fact_text}**) with **{fact_text}**"
        elif _CONTRADICTION_SIGNAL_RE.search(user_text or ""):
            label = CATEGORY_LABELS.get(category, category)
            return f"Update saved {label} (**{same_cat[0].fact_text}**) with **{fact_text}**"
        return ""

    def _upsert_fact_for_session(
        self,
        session: AuthSession,
        auth_token: str | None,
        *,
        category: str,
        fact_text: str,
        status: str,
        practice_mode: str,
        source_turn_id: str,
        now_iso: str,
    ) -> PersonalMemoryRecord | None:
        """Insert/update personal fact respecting tombstones (`allow_unblock=False`)."""
        norm_key = f"{category}:{fact_text.lower()}"
        if session.is_guest or not session.user_id:
            st = self._guest_state(auth_token or "")
            with self._lock:
                if norm_key in st.deleted_keys:
                    return None
                for existing in st.memories.values():
                    if existing.normalized_key == norm_key:
                        if existing.status == "approved" or existing.status == status:
                            return None
                        updated = PersonalMemoryRecord(
                            memory_id=existing.memory_id,
                            user_id="guest",
                            category=category,
                            fact_text=fact_text,
                            normalized_key=norm_key,
                            status=status,
                            source_mode=existing.source_mode or practice_mode,
                            source_turn_id="",
                            created_at=existing.created_at,
                            updated_at=now_iso,
                        )
                        st.memories[existing.memory_id] = updated
                        return updated
                if category == "preferred_name" and status == "approved":
                    for mid in [
                        k
                        for k, v in st.memories.items()
                        if v.category == "preferred_name" and v.status == "approved"
                    ]:
                        st.memories.pop(mid, None)
                mid = uuid.uuid4().hex
                created = PersonalMemoryRecord(
                    memory_id=mid,
                    user_id="guest",
                    category=category,
                    fact_text=fact_text,
                    normalized_key=norm_key,
                    status=status,
                    source_mode=practice_mode,
                    source_turn_id="",
                    created_at=now_iso,
                    updated_at=now_iso,
                )
                st.memories[mid] = created
                return created

        return self._store.upsert_personal_memory(
            session.user_id,
            category=category,
            fact_text=fact_text,
            status=status,
            source_mode=practice_mode,
            source_turn_id=source_turn_id,
            now_iso=now_iso,
            allow_unblock=False,
        )

    def process_turn_memory_signals(
        self,
        *,
        auth_token: str | None,
        session_id: str | None,
        user_text: str,
        practice_mode: str,
        extracted_candidates: Sequence[tuple[str, str]],
        source_turn_id: str = "",
    ) -> PendingMemoryAction | None:
        """Process NL remember/forget commands or extracted facts according to hybrid memory mode."""
        session = self._auth.get_active_session(auth_token, session_id)
        if session is None:
            return None

        memory_mode = self.get_memory_mode(auth_token, session_id)
        if is_recall_question(user_text):
            return None
        cmd = parse_natural_memory_command(user_text)

        # 1) Explicit NL Forget command ALWAYS requires confirmation (even in Smart Auto-Save / Off).
        if cmd is not None and cmd.action == "forget":
            existing = self.list_memories(auth_token, session_id)
            if cmd.clear_all:
                if not existing:
                    return None
                action = PendingMemoryAction(
                    action_id=uuid.uuid4().hex,
                    action_type="forget",
                    prompt_text=(
                        f"**Confirm Forget Request:** Permanently delete all {len(existing)} "
                        "saved personal memory item(s)? Deleted items will not be restored automatically."
                    ),
                    forget_memory_ids=[m.memory_id for m in existing],
                    forget_all=True,
                )
            else:
                matches = []
                q = (cmd.target_query or "").lower()
                for m in existing:
                    if cmd.category and m.category == cmd.category:
                        matches.append(m)
                    elif q and (q in m.fact_text.lower() or m.fact_text.lower() in q):
                        matches.append(m)
                if not matches:
                    return None
                preview = "; ".join(
                    f"{CATEGORY_LABELS.get(m.category, m.category)}: {m.fact_text}"
                    for m in matches[:4]
                )
                action = PendingMemoryAction(
                    action_id=uuid.uuid4().hex,
                    action_type="forget",
                    prompt_text=(
                        f"**Confirm Forget Request:** Permanently delete matching memory item(s): "
                        f"**{preview}**?"
                    ),
                    forget_memory_ids=[m.memory_id for m in matches],
                )
            with self._lock:
                self._pending_actions[auth_token or ""] = action
            return action

        if memory_mode == MEMORY_MODE_OFF:
            return None

        approved_records = self.list_memories(auth_token, session_id, status="approved")
        approved_keys = {m.normalized_key for m in approved_records}
        now_iso = _utc_now_iso()

        # 2) Explicit NL Remember command
        if cmd is not None and cmd.action == "remember" and cmd.category and cmd.fact_text:
            label = CATEGORY_LABELS.get(cmd.category, cmd.category)
            norm_key = f"{cmd.category}:{cmd.fact_text.lower()}"
            conflict_desc = self._find_conflict_with_approved(
                cmd.category, cmd.fact_text, user_text, approved_records
            )
            tombstoned = self._is_tombstoned(session, auth_token, cmd.category, cmd.fact_text)

            if (
                memory_mode == MEMORY_MODE_SMART_AUTO_SAVE
                and not conflict_desc
                and not tombstoned
                and _is_clear_non_uncertain_fact_for_autosave(cmd.fact_text, user_text)
            ):
                if norm_key not in approved_keys:
                    saved = self._upsert_fact_for_session(
                        session,
                        auth_token,
                        category=cmd.category,
                        fact_text=cmd.fact_text,
                        status="approved",
                        practice_mode="explicit_command",
                        source_turn_id=source_turn_id,
                        now_iso=now_iso,
                    )
                    if saved is not None:
                        self._set_auto_save_notice(
                            auth_token,
                            f"Saved to Personal Memory (Smart Auto-Save): {label}: {cmd.fact_text}.",
                        )
                return None

            prompt = (
                f"**Confirm Memory Update:** {conflict_desc}?"
                if conflict_desc
                else (
                    f"**Confirm Remember Request:** Save **{label}: {cmd.fact_text}** "
                    "to your approved personal memory across all practice modes?"
                )
            )
            action = PendingMemoryAction(
                action_id=uuid.uuid4().hex,
                action_type="remember",
                prompt_text=prompt,
                candidates=[(cmd.category, cmd.fact_text)],
            )
            with self._lock:
                self._pending_actions[auth_token or ""] = action
            return action

        # 3) Passive Gemini-extracted candidates
        auto_saved: list[tuple[str, str]] = []
        need_confirm: list[tuple[str, str]] = []
        conflict_notes: list[str] = []
        temp_episode_msg = is_temporary_activity_message(user_text)

        for raw_cat, raw_fact in extracted_candidates:
            safe = sanitize_personal_fact(raw_cat, raw_fact, is_passive_extraction=True)
            if safe is None:
                continue
            clean_cat, clean_fact = safe
            if temp_episode_msg and clean_cat in ("hobby", "interest"):
                continue
            norm_key = f"{clean_cat}:{clean_fact.lower()}"
            if norm_key in approved_keys:
                continue

            if memory_mode == MEMORY_MODE_SMART_AUTO_SAVE:
                if not _is_clear_non_uncertain_fact_for_autosave(clean_fact, user_text):
                    continue
                conflict_desc = self._find_conflict_with_approved(
                    clean_cat, clean_fact, user_text, approved_records
                )
                if conflict_desc:
                    pending_saved = self._upsert_fact_for_session(
                        session,
                        auth_token,
                        category=clean_cat,
                        fact_text=clean_fact,
                        status="pending",
                        practice_mode=practice_mode,
                        source_turn_id=source_turn_id,
                        now_iso=now_iso,
                    )
                    if pending_saved is not None and pending_saved.status == "pending":
                        need_confirm.append((clean_cat, clean_fact))
                        conflict_notes.append(conflict_desc)
                    continue

                saved = self._upsert_fact_for_session(
                    session,
                    auth_token,
                    category=clean_cat,
                    fact_text=clean_fact,
                    status="approved",
                    practice_mode=practice_mode,
                    source_turn_id=source_turn_id,
                    now_iso=now_iso,
                )
                if saved is not None and saved.status == "approved":
                    auto_saved.append((clean_cat, clean_fact))
                    approved_records.append(saved)
                    approved_keys.add(norm_key)
                continue

            # Default: Ask Before Saving
            saved = self._upsert_fact_for_session(
                session,
                auth_token,
                category=clean_cat,
                fact_text=clean_fact,
                status="pending",
                practice_mode=practice_mode,
                source_turn_id=source_turn_id,
                now_iso=now_iso,
            )
            if saved is not None and saved.status == "pending":
                need_confirm.append((clean_cat, clean_fact))

        if auto_saved:
            saved_summary = "; ".join(
                f"{CATEGORY_LABELS.get(c, c)}: {f}" for c, f in auto_saved[:3]
            )
            self._set_auto_save_notice(
                auth_token,
                f"Saved to Personal Memory (Smart Auto-Save): {saved_summary}.",
            )

        if need_confirm:
            summary = "; ".join(
                f"{CATEGORY_LABELS.get(c, c)}: {f}" for c, f in need_confirm[:3]
            )
            if conflict_notes:
                prompt_text = (
                    f"**Confirm Conflicting Memory Update?** {conflict_notes[0]}. "
                    "Click **Confirm / Approve** to update, or **Reject / Cancel** to keep your existing memory."
                )
            else:
                prompt_text = (
                    f"**Approve Personal Memory Suggestion(s)?** Detected: **{summary}**. "
                    "Click **Confirm / Approve** to use this across future chats & modes, or **Reject / Cancel** to discard."
                )
            action = PendingMemoryAction(
                action_id=uuid.uuid4().hex,
                action_type="approve_candidates",
                prompt_text=prompt_text,
                candidates=need_confirm,
            )
            with self._lock:
                self._pending_actions[auth_token or ""] = action
            return action

        return None

    def confirm_pending_action(
        self, auth_token: str | None, session_id: str | None
    ) -> str:
        """Execute the currently pending NL remember/forget or candidate approval."""
        session = self._require_session(auth_token, session_id)
        pending = self.get_pending_action(auth_token)
        if pending is None:
            return "No pending memory confirmation right now."

        if pending.action_type == "forget":
            if pending.forget_all:
                count = self.clear_all_memories(auth_token, session_id)
                return f"Deleted {count} personal memory item(s)."
            deleted = 0
            for mid in pending.forget_memory_ids:
                try:
                    self.delete_memory(auth_token, session_id, mid)
                    deleted += 1
                except AuthorizationError:
                    pass
            self.clear_pending_action(auth_token)
            return f"Removed {deleted} personal memory item(s); they will not be restored automatically."

        if pending.action_type == "remember":
            added = 0
            for cat, fact in pending.candidates:
                self.add_or_update_manual_memory(
                    auth_token,
                    session_id,
                    category=cat,
                    fact_text=fact,
                    approve=True,
                    source_mode="explicit_command",
                    allow_unblock=True,
                )
                added += 1
            self.clear_pending_action(auth_token)
            return f"Saved and approved {added} personal memory item(s)."

        # approve_candidates
        approved_count = 0
        now_iso = _utc_now_iso()
        if session.is_guest or not session.user_id:
            approved_count = self.approve_all_pending(auth_token, session_id)
        else:
            cand_keys = {f"{c}:{f.lower()}" for c, f in pending.candidates}
            for item in self._store.list_personal_memories(session.user_id, status="pending"):
                if item.normalized_key in cand_keys:
                    self._store.approve_personal_memory(session.user_id, item.memory_id, now_iso)
                    approved_count += 1
        self.clear_pending_action(auth_token)
        return f"Approved {approved_count} personal memory item(s)."

    def reject_pending_action(
        self, auth_token: str | None, session_id: str | None
    ) -> str:
        """Cancel pending command or reject pending extracted suggestions (with tombstones)."""
        self._require_session(auth_token, session_id)
        pending = self.get_pending_action(auth_token)
        if pending is None:
            return "No pending memory prompt to dismiss."

        if pending.action_type == "approve_candidates":
            cand_keys = {f"{c}:{f.lower()}" for c, f in pending.candidates}
            for item in self.list_memories(auth_token, session_id, status="pending"):
                if item.normalized_key in cand_keys:
                    try:
                        self.delete_memory(auth_token, session_id, item.memory_id)
                    except AuthorizationError:
                        pass
            self.clear_pending_action(auth_token)
            return "Dismissed suggested personal memory item(s)."

        self.clear_pending_action(auth_token)
        return "Cancelled memory request; nothing was changed."

    def _group_valid_approved(
        self, auth_token: str | None, session_id: str | None
    ) -> dict[str, list[str]]:
        """Group strictly valid, approved personal memories cleanly by normalized category."""
        grouped: dict[str, list[str]] = {c: [] for c in PERSONAL_MEMORY_CATEGORIES}
        for item in self.list_memories(auth_token, session_id, status="approved"):
            safe = sanitize_personal_fact(
                item.category, item.fact_text, is_passive_extraction=False
            )
            if safe is None:
                continue
            clean_cat, clean_fact = safe
            bucket = grouped.setdefault(clean_cat, [])
            if clean_fact not in bucket:
                bucket.append(clean_fact)
        return grouped

    def evaluate_name_usage_policy(
        self,
        auth_token: str | None,
        session_id: str | None,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
        user_text: str = "",
    ) -> tuple[bool, list[str], bool]:
        """Return `(allow_direct_address, tracked_names, is_exempt_recall)`."""
        session = self._auth.get_active_session(auth_token, session_id)
        if session is None:
            return True, [], False

        pref_name = ""
        if self.is_enabled(auth_token, session_id):
            grouped = self._group_valid_approved(auth_token, session_id)
            if grouped["preferred_name"]:
                pref_name = grouped["preferred_name"][0]

        display = session.display_name if session.is_authenticated else ""
        tracked_names = collect_student_names_for_control(pref_name, display)
        if not tracked_names:
            return True, [], False

        recall_target = classify_recall_question(user_text)
        if recall_target in ("preferred_name", "all"):
            return True, tracked_names, True

        assistant_msgs = [
            str(m.get("content") or "")
            for m in (history or [])
            if isinstance(m, Mapping) and m.get("role") == "assistant"
        ]
        recent_window = assistant_msgs[-NAME_COOLDOWN_ASSISTANT_MESSAGES:]
        recently_used = any(
            text_contains_student_name(msg, tracked_names) for msg in recent_window
        )
        return (not recently_used), tracked_names, False

    def build_name_usage_prompt_directive(
        self,
        auth_token: str | None,
        session_id: str | None,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
        user_text: str = "",
    ) -> str:
        """Build a concise prompt pacing rule based on recent assistant name usage."""
        allow_direct, tracked_names, is_exempt_recall = self.evaluate_name_usage_policy(
            auth_token, session_id, history=history, user_text=user_text
        )
        if not tracked_names:
            return ""
        if is_exempt_recall:
            return (
                "Name-usage pacing (name recall question): state the saved preferred name "
                "directly and accurately."
            )
        if not allow_direct:
            return (
                "Name-usage pacing (REQUIRED): Do NOT address or greet the student by name "
                "in this reply—respond naturally without using their name."
            )
        return (
            "Name-usage pacing: You may optionally address the student by name at most once "
            "if completely natural, or omit it cleanly."
        )

    def apply_name_usage_control(
        self,
        auth_token: str | None,
        session_id: str | None,
        reply_text: str,
        *,
        history: Sequence[Mapping[str, Any]] | None = None,
        user_text: str = "",
    ) -> str:
        """Enforce max 1 direct-address name per 5 normal replies while preserving facts & grammar."""
        raw = str(reply_text or "")
        if not raw.strip():
            return raw
        allow_direct, tracked_names, is_exempt_recall = self.evaluate_name_usage_policy(
            auth_token, session_id, history=history, user_text=user_text
        )
        if not tracked_names or is_exempt_recall:
            return raw
        return strip_direct_address_name(raw, tracked_names, allow_one=allow_direct)

    def build_approved_personal_prompt_lines(
        self,
        auth_token: str | None,
        session_id: str | None,
        *,
        current_user_message: str = "",
        practice_mode: str = "",
        history: Sequence[Mapping[str, Any]] | None = None,
    ) -> list[str]:
        """Return bounded plain-text lines of relevant approved personal facts for Gemini."""
        session = self._auth.get_active_session(auth_token, session_id)
        if session is None or not self.is_enabled(auth_token, session_id):
            return []

        grouped = self._group_valid_approved(auth_token, session_id)
        if not any(grouped.values()):
            return []

        filter_for_relevance = bool(current_user_message or practice_mode or history is not None)
        lines: list[str] = []
        if grouped["preferred_name"]:
            safe_name = " ".join(
                _UNSAFE_MARKUP_RE.sub(" ", grouped["preferred_name"][0]).split()
            ).strip()[:40]
            if safe_name:
                lines.append(f"Student name: {safe_name}")
        for cat in ("hobby", "interest", "education", "career_goal", "learning_preference"):
            vals = grouped.get(cat) or []
            if filter_for_relevance:
                vals = [
                    v
                    for v in vals
                    if is_personal_fact_relevant(
                        cat,
                        v,
                        current_user_message,
                        practice_mode=practice_mode,
                        history=history,
                    )
                ]
            if vals:
                label = CATEGORY_LABELS[cat]
                joined = "; ".join(vals[:4])
                lines.append(f"{label}: {joined}"[:150])

        total = 0
        bounded: list[str] = []
        for line in lines:
            if total + len(line) > MAX_PERSONAL_PROMPT_CHARS:
                break
            bounded.append(line)
            total += len(line)
        return bounded

    def build_recall_prompt_context(
        self, auth_token: str | None, session_id: str | None, user_text: str | None
    ) -> str:
        """Build grounded recall summary context (0 API calls) when student asks what SpeakMate remembers."""
        target = classify_recall_question(user_text)
        if target is None:
            return ""
        session = self._auth.get_active_session(auth_token, session_id)
        if session is None:
            return ""

        if not self.is_enabled(auth_token, session_id):
            return (
                "Direct memory recall question detected while Personal Memory is OFF/PAUSED: "
                "answer the student's question FIRST (even in role-play modes) by honestly stating "
                "that Personal Memory is currently turned off so you cannot access saved profile "
                "facts without guessing, then smoothly resume practice."
            )

        grouped = self._group_valid_approved(auth_token, session_id)
        has_any = any(grouped.values())

        if target == "all":
            if not has_any:
                return (
                    "Direct memory summary request: Answer FIRST (even in role-play modes)—no "
                    "personal facts are currently saved and approved in My Memory. Acknowledge "
                    "honestly that nothing is saved/approved yet without assuming or inventing facts."
                )
            parts: list[str] = []
            if grouped["preferred_name"]:
                parts.append(f"Preferred Name: {grouped['preferred_name'][0]}")
            for cat in ("hobby", "interest", "education", "career_goal", "learning_preference"):
                if grouped[cat]:
                    parts.append(f"{CATEGORY_LABELS[cat]}: {', '.join(grouped[cat][:4])}")
            summary = " | ".join(parts)
            return (
                "Direct memory summary request: Answer FIRST before resuming practice/role-play. "
                f"Summarize ONLY these approved facts without inventing unlisted ones: {summary}"
            )[:420]

        if target == "goal":
            career_vals = grouped["career_goal"]
            learn_vals = grouped["learning_preference"]
            if not career_vals and not learn_vals:
                return (
                    "Direct memory question target (Goals): Answer FIRST (even in role-play "
                    "modes)—no approved career or English learning goal is saved yet. Acknowledge "
                    "this honestly without assuming, then return smoothly to practice."
                )
            goal_parts = []
            if career_vals:
                goal_parts.append(f"Career Goal: {', '.join(career_vals[:3])}")
            if learn_vals:
                goal_parts.append(f"Learning Preference/Goal: {', '.join(learn_vals[:3])}")
            return (
                "Direct memory question target (Goals): Answer FIRST before resuming role-play, "
                f"using ONLY these approved saved goals: {' | '.join(goal_parts)}"
            )[:380]

        cat_vals = grouped.get(target, [])
        label = CATEGORY_LABELS.get(target, target)
        if not cat_vals:
            return (
                f"Direct memory question target ({label}): Answer FIRST (even in role-play "
                f"modes): No approved {label} is saved yet. Acknowledge honestly that it is unknown/"
                "not saved without guessing, then return smoothly to practice."
            )
        return (
            f"Direct memory question target ({label}): Answer FIRST before resuming role-play, "
            f"using ONLY the approved {label}: {', '.join(cat_vals[:4])}"
        )[:360]

    def get_personalized_opening_message(
        self,
        *,
        auth_token: str | None,
        session_id: str | None,
        practice_mode: str | None,
        is_returning: bool = False,
    ) -> str:
        """Compute local personalized opening greeting (0 API calls) for active session."""
        session = self._auth.get_active_session(auth_token, session_id)
        if session is None:
            return get_practice_mode(practice_mode).opening_message

        enabled = self.is_enabled(auth_token, session_id)
        approved = (
            self.list_memories(auth_token, session_id, status="approved")
            if enabled
            else []
        )
        return build_personalized_opening_message(
            practice_mode or DEFAULT_PRACTICE_MODE,
            display_name=session.display_name if session.is_authenticated else None,
            approved_memories=approved,
            personal_memory_enabled=enabled,
            is_returning=is_returning,
            is_guest=session.is_guest,
        )
