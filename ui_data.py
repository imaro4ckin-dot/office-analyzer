"""
ui_data.py — Character SVG portraits, Dundie Awards, Office quote banks,
and FeatureUnion-aware NLP explainability helpers.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Character Metadata & Hand-Crafted Inline SVG Portraits
# ---------------------------------------------------------------------------

CHARACTER_PROFILES: dict[str, dict[str, str]] = {
    "Michael": {
        "full_name": "Michael Scott",
        "role": "Regional Manager",
        "initials": "MS",
        "color": "#1D4ED8",
        "soft_bg": "#EFF6FF",
        "emoji": "☕",
        "tagline": "World's Best Boss, improv enthusiast, and hopeless romantic.",
    },
    "Dwight": {
        "full_name": "Dwight Schrute",
        "role": "Assistant to the Regional Manager",
        "initials": "DS",
        "color": "#B45309",
        "soft_bg": "#FFFBEB",
        "emoji": "🥬",
        "tagline": "Beet farmer, volunteer sheriff's deputy, and top paper salesman.",
    },
    "Jim": {
        "full_name": "Jim Halpert",
        "role": "Senior Sales Representative",
        "initials": "JH",
        "color": "#0F766E",
        "soft_bg": "#F0FDFA",
        "emoji": "📎",
        "tagline": "Master prankster, deadpan camera-glancer, and Pam's biggest fan.",
    },
    "Pam": {
        "full_name": "Pam Beesly",
        "role": "Receptionist / Office Administrator",
        "initials": "PB",
        "color": "#BE185D",
        "soft_bg": "#FDF2F8",
        "emoji": "🎨",
        "tagline": "Watercolor artist, prank accomplice, and voice of Scranton reason.",
    },
    "Andy": {
        "full_name": "Andy Bernard",
        "role": "Regional Director in Charge of Sales",
        "initials": "AB",
        "color": "#B91C1C",
        "soft_bg": "#FEF2F2",
        "emoji": "🪕",
        "tagline": "Cornell alum, Here Comes Treble a cappella star, and Nard Dog.",
    },
    "Angela": {
        "full_name": "Angela Martin",
        "role": "Head of Accounting",
        "initials": "AM",
        "color": "#6D28D9",
        "soft_bg": "#F5F3FF",
        "emoji": "🐈",
        "tagline": "Party Planning Committee chair, strict rule-keeper, and cat devotee.",
    },
    "Kevin": {
        "full_name": "Kevin Malone",
        "role": "Accountant & Scrantonicity Drummer",
        "initials": "KM",
        "color": "#4D7C0F",
        "soft_bg": "#F7FEE7",
        "emoji": "🍲",
        "tagline": "Famous chili chef, M&M connoisseur, and master of few words.",
    },
    "Oscar": {
        "full_name": "Oscar Martinez",
        "role": "Senior Accountant",
        "initials": "OM",
        "color": "#0369A1",
        "soft_bg": "#E0F2FE",
        "emoji": "📊",
        "tagline": "Actually... resident fact-checker, origami fan, and Voice of Accounting.",
    },
    "Erin": {
        "full_name": "Erin Hannon",
        "role": "Receptionist",
        "initials": "EH",
        "color": "#EA580C",
        "soft_bg": "#FFF7ED",
        "emoji": "☀️",
        "tagline": "Perpetually cheerful, disposable-camera enthusiast, and boiled Gatorade connoisseur.",
    },
    "Ryan": {
        "full_name": "Ryan Howard",
        "role": "Temp / Former VP / WUPHF Founder",
        "initials": "RH",
        "color": "#334155",
        "soft_bg": "#F1F5F9",
        "emoji": "💼",
        "tagline": "Business school grad, cheesy pita starter, and serial startup dreamer.",
    },
    "Darryl": {
        "full_name": "Darryl Philbin",
        "role": "Warehouse Foreman / Athlead",
        "initials": "DP",
        "color": "#047857",
        "soft_bg": "#ECFDF5",
        "emoji": "🎹",
        "tagline": "Coolest guy in Scranton, Dunder Mifflin jingle writer, and warehouse boss.",
    },
    "Phyllis": {
        "full_name": "Phyllis Vance",
        "role": "Sales Representative",
        "initials": "PV",
        "color": "#9333EA",
        "soft_bg": "#FAF5FF",
        "emoji": "🧶",
        "tagline": "Sweet-voiced knitter, Bob Vance's wife, and quiet Scranton powerhouse.",
    },
}

DEFAULT_PROFILE: dict[str, str] = {
    "full_name": "Dunder Mifflin Staff",
    "role": "Scranton Branch",
    "initials": "DM",
    "color": "#0F2A44",
    "soft_bg": "#EFF6FF",
    "emoji": "📎",
    "tagline": "Member of the Scranton branch.",
}


def get_character_svg(character: str | None, size: int = 56) -> str:
    """Return a crisp, self-contained inline SVG character portrait."""
    char = character or ""
    prof = get_profile(char)
    bg = prof["soft_bg"]
    ring = prof["color"]

    if char == "Michael":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#DBEAFE" stroke="#1D4ED8" stroke-width="2.5"/>'
            '<path d="M13 58 C15 45, 49 45, 51 58 Z" fill="#1E293B"/>'
            '<polygon points="32,45 27,58 37,58" fill="#F8FAFC"/>'
            '<polygon points="32,46 30,57 32,59 34,57" fill="#1D4ED8"/>'
            '<circle cx="32" cy="27" r="11.5" fill="#F3C6A5"/>'
            '<path d="M20 26 C20 14, 44 13, 44 25 C41 20, 24 20, 20 26 Z" fill="#27272A"/>'
            '<circle cx="28" cy="27" r="1.5" fill="#18181B"/><circle cx="36" cy="27" r="1.5" fill="#18181B"/>'
            '<path d="M27 32 Q32 36 37 32" stroke="#7C2D12" stroke-width="1.8" fill="none" stroke-linecap="round"/>'
            '<rect x="43" y="42" width="10" height="10" rx="2" fill="#FFFFFF" stroke="#0F2A44" stroke-width="1.4"/>'
            '<path d="M53 44 C56 44, 56 50, 53 50" stroke="#0F2A44" stroke-width="1.4" fill="none"/>'
        )
    elif char == "Dwight":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#FEF3C7" stroke="#B45309" stroke-width="2.5"/>'
            '<path d="M13 58 C15 45, 49 45, 51 58 Z" fill="#D97706"/>'
            '<polygon points="32,45 29,58 35,58" fill="#78350F"/>'
            '<circle cx="32" cy="27" r="11.5" fill="#F4C7A1"/>'
            '<path d="M20 26 C21 15, 31 15, 32 21 C33 15, 43 15, 44 26 C40 20, 24 20, 20 26 Z" fill="#6B4226"/>'
            '<rect x="22.5" y="23.5" width="8.5" height="6" rx="1.5" fill="rgba(255,255,255,0.35)" stroke="#78350F" stroke-width="1.5"/>'
            '<rect x="33" y="23.5" width="8.5" height="6" rx="1.5" fill="rgba(255,255,255,0.35)" stroke="#78350F" stroke-width="1.5"/>'
            '<line x1="31" y1="26" x2="33" y2="26" stroke="#78350F" stroke-width="1.5"/>'
            '<circle cx="26.8" cy="26.5" r="1.3" fill="#18181B"/><circle cx="37.2" cy="26.5" r="1.3" fill="#18181B"/>'
            '<line x1="28" y1="33.5" x2="36" y2="33.5" stroke="#7C2D12" stroke-width="1.8" stroke-linecap="round"/>'
        )
    elif char == "Jim":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#CCFBF1" stroke="#0F766E" stroke-width="2.5"/>'
            '<path d="M13 58 C15 45, 49 45, 51 58 Z" fill="#F8FAFC" stroke="#CBD5E1" stroke-width="1"/>'
            '<polygon points="32,46 29.5,58 34.5,58" fill="#0F766E"/>'
            '<circle cx="32" cy="28" r="11" fill="#F3C6A5"/>'
            '<path d="M19 27 C19 14, 45 14, 45 26 C42 22, 37 19, 31 22 C26 20, 22 23, 19 27 Z" fill="#5C4033"/>'
            '<circle cx="28" cy="28" r="1.4" fill="#18181B"/><circle cx="36" cy="28" r="1.4" fill="#18181B"/>'
            '<path d="M28 33.5 Q34 35.5 37 32" stroke="#7C2D12" stroke-width="1.8" fill="none" stroke-linecap="round"/>'
        )
    elif char == "Pam":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#FCE7F3" stroke="#BE185D" stroke-width="2.5"/>'
            '<path d="M18 27 C16 42, 20 48, 24 48 L40 48 C44 48, 48 42, 46 27 C46 14, 18 14, 18 27 Z" fill="#9A4C2E"/>'
            '<path d="M14 58 C16 46, 48 46, 50 58 Z" fill="#DB2777"/>'
            '<path d="M26 47 L32 54 L38 47 Z" fill="#FDF2F8"/>'
            '<circle cx="32" cy="28" r="10.5" fill="#F7CEB0"/>'
            '<path d="M21 25 C24 19, 40 19, 43 25 C39 20, 25 20, 21 25 Z" fill="#9A4C2E"/>'
            '<circle cx="28.2" cy="28" r="1.4" fill="#18181B"/><circle cx="35.8" cy="28" r="1.4" fill="#18181B"/>'
            '<path d="M28 33 Q32 36.2 36 33" stroke="#9D174D" stroke-width="1.7" fill="none" stroke-linecap="round"/>'
        )
    elif char == "Andy":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#FEE2E2" stroke="#B91C1C" stroke-width="2.5"/>'
            '<path d="M13 58 C15 45, 49 45, 51 58 Z" fill="#B91C1C"/>'
            '<polygon points="32,45 27,54 37,54" fill="#FFFFFF"/>'
            '<polygon points="32,48 27,46 27,50" fill="#1E3A8A"/><polygon points="32,48 37,46 37,50" fill="#1E3A8A"/>'
            '<circle cx="32" cy="27" r="11" fill="#F4C7A1"/>'
            '<path d="M21 25 C21 15, 43 15, 43 25 C39 19, 27 19, 21 25 Z" fill="#784B2A"/>'
            '<circle cx="28" cy="27" r="1.4" fill="#18181B"/><circle cx="36" cy="27" r="1.4" fill="#18181B"/>'
            '<path d="M27 32 Q32 36.5 37 32" stroke="#7C2D12" stroke-width="1.8" fill="none" stroke-linecap="round"/>'
        )
    elif char == "Angela":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#EDE9FE" stroke="#6D28D9" stroke-width="2.5"/>'
            '<circle cx="32" cy="14" r="6" fill="#EAB308"/>'
            '<path d="M14 58 C16 46, 48 46, 50 58 Z" fill="#6D28D9"/>'
            '<path d="M27 46 L32 51 L37 46 Z" fill="#F5F3FF"/>'
            '<circle cx="32" cy="28" r="10.5" fill="#FAD7BE"/>'
            '<path d="M21 27 C21 16, 43 16, 43 27 C39 21, 25 21, 21 27 Z" fill="#EAB308"/>'
            '<circle cx="28.2" cy="28" r="1.3" fill="#18181B"/><circle cx="35.8" cy="28" r="1.3" fill="#18181B"/>'
            '<line x1="29" y1="33.5" x2="35" y2="33.5" stroke="#7C2D12" stroke-width="1.6" stroke-linecap="round"/>'
        )
    elif char == "Kevin":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#ECFCCB" stroke="#4D7C0F" stroke-width="2.5"/>'
            '<path d="M11 58 C13 44, 51 44, 53 58 Z" fill="#334155"/>'
            '<polygon points="32,45 27,58 37,58" fill="#F8FAFC"/>'
            '<polygon points="32,46 29.5,58 34.5,58" fill="#4D7C0F"/>'
            '<circle cx="32" cy="28" r="12.5" fill="#F4C7A1"/>'
            '<path d="M19 27 C19 22, 22 20, 23 24 Z" fill="#3F2E21"/>'
            '<path d="M45 27 C45 22, 42 20, 41 24 Z" fill="#3F2E21"/>'
            '<circle cx="27.5" cy="28" r="1.4" fill="#18181B"/><circle cx="36.5" cy="28" r="1.4" fill="#18181B"/>'
            '<path d="M27 33.5 Q32 37.5 37 33.5" stroke="#7C2D12" stroke-width="1.9" fill="none" stroke-linecap="round"/>'
        )
    elif char == "Oscar":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#E0F2FE" stroke="#0369A1" stroke-width="2.5"/>'
            '<path d="M13 58 C15 45, 49 45, 51 58 Z" fill="#0369A1"/>'
            '<polygon points="32,45 28,58 36,58" fill="#F8FAFC"/>'
            '<circle cx="32" cy="27" r="11" fill="#E0AC84"/>'
            '<path d="M20 26 C20 14, 44 14, 44 25 C40 19, 24 19, 20 26 Z" fill="#18181B"/>'
            '<circle cx="28" cy="27" r="1.4" fill="#18181B"/><circle cx="36" cy="27" r="1.4" fill="#18181B"/>'
            '<path d="M28 33 L36 32.5" stroke="#7C2D12" stroke-width="1.7" stroke-linecap="round"/>'
        )
    elif char == "Erin":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#FFF7ED" stroke="#EA580C" stroke-width="2.5"/>'
            '<path d="M18 27 C16 42, 20 49, 24 49 L40 49 C44 49, 48 42, 46 27 C46 14, 18 14, 18 27 Z" fill="#7C2D12"/>'
            '<path d="M14 58 C16 46, 48 46, 50 58 Z" fill="#EA580C"/>'
            '<circle cx="32" cy="28" r="10.5" fill="#FAD7BE"/>'
            '<path d="M21 25 C24 18, 40 18, 43 25 C39 20, 25 20, 21 25 Z" fill="#7C2D12"/>'
            '<circle cx="28.2" cy="28" r="1.4" fill="#18181B"/><circle cx="35.8" cy="28" r="1.4" fill="#18181B"/>'
            '<path d="M27 32.5 Q32 37 37 32.5" stroke="#9A3412" stroke-width="1.8" fill="none" stroke-linecap="round"/>'
        )
    elif char == "Ryan":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#F1F5F9" stroke="#334155" stroke-width="2.5"/>'
            '<path d="M13 58 C15 45, 49 45, 51 58 Z" fill="#0F172A"/>'
            '<polygon points="32,45 28,58 36,58" fill="#E2E8F0"/>'
            '<circle cx="32" cy="27" r="11" fill="#F3C6A5"/>'
            '<path d="M20 26 C20 14, 44 14, 44 25 C39 18, 25 18, 20 26 Z" fill="#1E293B"/>'
            '<path d="M24 33 Q32 39 40 33" stroke="#334155" stroke-width="1.6" fill="none"/>'
            '<circle cx="28" cy="27" r="1.4" fill="#18181B"/><circle cx="36" cy="27" r="1.4" fill="#18181B"/>'
            '<line x1="29" y1="33" x2="35" y2="33" stroke="#7C2D12" stroke-width="1.5" stroke-linecap="round"/>'
        )
    elif char == "Darryl":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#ECFDF5" stroke="#047857" stroke-width="2.5"/>'
            '<path d="M12 58 C14 45, 50 45, 52 58 Z" fill="#1E3A8A"/>'
            '<circle cx="32" cy="27" r="11.5" fill="#8D5524"/>'
            '<path d="M21 24 C21 15, 43 15, 43 24 Z" fill="#18181B"/>'
            '<path d="M26 33 Q32 38 38 33" stroke="#18181B" stroke-width="2" fill="none"/>'
            '<circle cx="28" cy="27" r="1.4" fill="#18181B"/><circle cx="36" cy="27" r="1.4" fill="#18181B"/>'
            '<path d="M28 32.5 Q32 35.5 36 32.5" stroke="#3F1D0B" stroke-width="1.6" fill="none" stroke-linecap="round"/>'
        )
    elif char == "Phyllis":
        body = (
            '<circle cx="32" cy="32" r="30" fill="#FAF5FF" stroke="#9333EA" stroke-width="2.5"/>'
            '<path d="M18 28 C16 38, 20 44, 24 44 L40 44 C44 44, 48 38, 46 28 C46 14, 18 14, 18 28 Z" fill="#92400E"/>'
            '<path d="M13 58 C15 46, 49 46, 51 58 Z" fill="#9333EA"/>'
            '<circle cx="32" cy="28" r="11" fill="#F7CEB0"/>'
            '<circle cx="28" cy="28" r="1.3" fill="#18181B"/><circle cx="36" cy="28" r="1.3" fill="#18181B"/>'
            '<rect x="23" y="25" width="7" height="5" rx="1" fill="none" stroke="#6B21A8" stroke-width="1.2"/>'
            '<rect x="34" y="25" width="7" height="5" rx="1" fill="none" stroke="#6B21A8" stroke-width="1.2"/>'
            '<path d="M28 33.5 Q32 36.5 36 33.5" stroke="#9D174D" stroke-width="1.6" fill="none" stroke-linecap="round"/>'
        )
    else:
        body = (
            f'<circle cx="32" cy="32" r="30" fill="{bg}" stroke="{ring}" stroke-width="2.5"/>'
            f'<text x="32" y="38" text-anchor="middle" font-size="18" font-weight="800" fill="{ring}">{prof["initials"]}</text>'
        )

    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 64 64" style="display:block;flex-shrink:0;">{body}</svg>'


# ---------------------------------------------------------------------------
# Vibe Clusters & Dundie Awards
# ---------------------------------------------------------------------------

VIBE_PROFILES: dict[int, dict[str, str]] = {
    0: {
        "name": "Scranton Bullpen Chatter",
        "icon": "📎",
        "color": "#B45309",
        "soft_bg": "#FFFBEB",
        "description": "Everyday Dunder Mifflin dialogue, stories, and workplace narration.",
    },
    1: {
        "name": "Conference Room Q&A",
        "icon": "❓",
        "color": "#0F2A44",
        "soft_bg": "#E6EEF5",
        "description": "Questions, cross-examinations, and confused desk-side check-ins.",
    },
    2: {
        "name": "Hesitation & Doubt",
        "icon": "😬",
        "color": "#0F766E",
        "soft_bg": "#ECFDF5",
        "description": "Awkward hedging, 'I don't know...' stalling, and second-guessing.",
    },
    3: {
        "name": "High-Energy Exclamation",
        "icon": "⚡",
        "color": "#6D28D9",
        "soft_bg": "#F5F3FF",
        "description": "Shouts, celebrations, alarms, and dramatic conference-room interruptions.",
    },
    4: {
        "name": "Panic & Denial",
        "icon": "🚨",
        "color": "#B91C1C",
        "soft_bg": "#FEF2F2",
        "description": "Frantic refusals and classic 'No! No! No!' emergency energy.",
    },
}

DUNDIE_AWARDS: list[dict[str, Any]] = [
    {"threshold": 100, "title": "Bushiest Beaver Award", "icon": "🦫"},
    {"threshold": 300, "title": "Whitest Sneakers Award", "icon": "👟"},
    {"threshold": 500, "title": "Fine Work Award", "icon": "📋"},
    {"threshold": 800, "title": "Hottest in the Office", "icon": "🔥"},
    {"threshold": 1200, "title": "World's Best Boss", "icon": "🏆"},
]

# ---------------------------------------------------------------------------
# Sticky-Note Sample Quotes, Preset Fax Scenes & Authentic Quiz Bank
# ---------------------------------------------------------------------------

SAMPLE_QUOTES: list[dict[str, str]] = [
    {
        "label": "Bears & Beets",
        "text": "Fact: Bears eat beets. Bears. Beets. Battlestar Galactica.",
        "hint": "Jim impersonating Dwight (S3E20)",
        "note_bg": "#FEF08A",
    },
    {
        "label": "Chili's Dundies",
        "text": "I feel God in this Chili's tonight.",
        "hint": "Pam's Dundies speech (S2E01)",
        "note_bg": "#FCE7F3",
    },
    {
        "label": "Few Word Do Trick",
        "text": "Why waste time say lot word when few word do trick?",
        "hint": "Kevin's SeaWorld efficiency (S8E02)",
        "note_bg": "#DCFCE7",
    },
    {
        "label": "Superstitious",
        "text": "I'm not superstitious, but I am a little stitious.",
        "hint": "Michael Scott (S4E01)",
        "note_bg": "#DBEAFE",
    },
    {
        "label": "Identity Theft",
        "text": "Identity theft is not a joke, Jim! Millions of families suffer every year!",
        "hint": "Dwight Schrute (S3E20)",
        "note_bg": "#FFEDD5",
    },
    {
        "label": "Famous Chili",
        "text": "The trick is to undercook the onions. Everybody is going to get to know each other in the pot.",
        "hint": "Kevin's chili cold open (S5E24)",
        "note_bg": "#ECFCCB",
    },
    {
        "label": "Save Bandit!",
        "text": "Save Bandit!",
        "hint": "Angela during the fire drill (S5E13)",
        "note_bg": "#EDE9FE",
    },
    {
        "label": "Cornell & Tuna",
        "text": "Sorry I annoyed you with my friendship, Big Tuna!",
        "hint": "Andy Bernard (S3E06)",
        "note_bg": "#FEE2E2",
    },
]

PRESET_SCENES: dict[str, str] = {
    "Explain Like I'm Five (S5E09)": "\n".join([
        "Why don't you explain this to me like I'm five.",
        "Your mommy and daddy give you ten dollars to open up a lemonade stand. So you go out and you buy cups and you buy lemons and you buy sugar. And now you find out that it only costs you nine dollars.",
        "Ho-ho!",
        "So you have an extra dollar.",
        "Yeah.",
        "So you can give that dollar back to Mommy and Daddy, but guess what? Next summer...",
        "I'll be six.",
    ]),
    "Sales Floor Chaos": "\n".join([
        "Fact: Bears eat beets. Bears. Beets. Battlestar Galactica.",
        "Identity theft is not a joke, Jim! Millions of families suffer every year!",
        "Nope, definitely wasn't me. Pretty sure it was Big Tuna.",
        "Everybody stay calm! What is the procedure?!",
        "Sorry I annoyed you with my friendship, Big Tuna!",
    ]),
    "Accounting Drama": "\n".join([
        "The trick is to undercook the onions. Everybody is going to get to know each other in the pot.",
        "Ugh, Kevin, why are there crumbs all over the senator's ledger?",
        "Actually, we have to spend the surplus by the end of the day.",
        "Dunder Mifflin, this is Pam!",
        "Rit-dit-dit-do-doo! Big Tuna, let's jam with Here Comes Treble!",
    ]),
}

QUIZ_BANK: list[dict[str, str]] = [
    {
        "quote": "I'm not superstitious, but I am a little stitious.",
        "speaker": "Michael",
        "context": "Season 4, Ep 1 — Fun Run",
    },
    {
        "quote": "Would I rather be feared or loved? Easy. Both. I want people to be afraid of how much they love me.",
        "speaker": "Michael",
        "context": "Season 2, Ep 6 — The Fight",
    },
    {
        "quote": "Sometimes I'll start a sentence, and I don't even know where it's going. I just hope I find it along the way.",
        "speaker": "Michael",
        "context": "Season 5, Ep 11 — The Duel",
    },
    {
        "quote": "Identity theft is not a joke, Jim! Millions of families suffer every year!",
        "speaker": "Dwight",
        "context": "Season 3, Ep 20 — Product Recall",
    },
    {
        "quote": "Whenever I'm about to do something, I think, would an idiot do that? And if they would, I do not do that thing.",
        "speaker": "Dwight",
        "context": "Season 3, Ep 16 — Business School",
    },
    {
        "quote": "Before I do anything I ask myself, 'Would an idiot do that?' Wait — Schrute Farms beets are undefeated.",
        "speaker": "Dwight",
        "context": "Dwight classic monologue",
    },
    {
        "quote": "Fact: Bears eat beets. Bears. Beets. Battlestar Galactica.",
        "speaker": "Jim",
        "context": "Season 3, Ep 20 — Product Recall (Jim dressed as Dwight)",
    },
    {
        "quote": "Wait, what is a rundown? Yeah, definitely working hard on that rundown right now.",
        "speaker": "Jim",
        "context": "Season 5, Ep 21 — Broke",
    },
    {
        "quote": "Right now this is just a job. If I advance any higher in this company, this would be my career. And, well, if this were my career, I'd have to throw myself in front of a train.",
        "speaker": "Jim",
        "context": "Season 2, Ep 3 — Office Olympics",
    },
    {
        "quote": "I feel God in this Chili's tonight.",
        "speaker": "Pam",
        "context": "Season 2, Ep 1 — The Dundies",
    },
    {
        "quote": "Dunder Mifflin, this is Pam. Oh hey Jim, did you see the mural I painted?",
        "speaker": "Pam",
        "context": "Reception & Art",
    },
    {
        "quote": "There's a lot of beauty in ordinary things. Isn't that kind of the point?",
        "speaker": "Pam",
        "context": "Season 9, Ep 23 — Finale",
    },
    {
        "quote": "Sorry I annoyed you with my friendship!",
        "speaker": "Andy",
        "context": "Season 3, Ep 6 — Diwali",
    },
    {
        "quote": "I wish there was a way to know you're in the good old days before you've actually left them.",
        "speaker": "Andy",
        "context": "Season 9, Ep 23 — Finale",
    },
    {
        "quote": "I went to Cornell. Ever heard of it? Big Tuna, we should totally jam with my a cappella group!",
        "speaker": "Andy",
        "context": "Here Comes Treble pride",
    },
    {
        "quote": "Save Bandit!",
        "speaker": "Angela",
        "context": "Season 5, Ep 13 — Stress Relief",
    },
    {
        "quote": "I don't back down. My sister and I used to be best friends, and we haven't spoken in sixteen years. Over some disagreement I don't even remember.",
        "speaker": "Angela",
        "context": "Season 4 — Angela talking head",
    },
    {
        "quote": "Ugh, the senator and I are hosting a very dignified reception. No orange streamers.",
        "speaker": "Angela",
        "context": "Party Planning Committee",
    },
    {
        "quote": "Why waste time say lot word when few word do trick?",
        "speaker": "Kevin",
        "context": "Season 8, Ep 2 — The Incentive",
    },
    {
        "quote": "The trick is to undercook the onions. Everybody is going to get to know each other in the pot.",
        "speaker": "Kevin",
        "context": "Season 5, Ep 24 — Casual Friday",
    },
    {
        "quote": "I just want to lie on the beach and eat hot dogs. That's all I've ever wanted.",
        "speaker": "Kevin",
        "context": "Season 3, Ep 22 — Beach Games",
    },
    {
        "quote": "Your mommy and daddy give you ten dollars to open up a lemonade stand. So you go out and you buy cups and you buy lemons and you buy sugar.",
        "speaker": "Oscar",
        "context": "Season 5, Ep 9 — The Surplus",
    },
    {
        "quote": "Actually, there are no words in the English language that describe how uncomfortable this is.",
        "speaker": "Oscar",
        "context": "Classic Oscar fact-check",
    },
    {
        "quote": "We have to spend that by the end of the day or it will be deducted from next year's budget.",
        "speaker": "Oscar",
        "context": "Season 5, Ep 9 — The Surplus",
    },
]

COURSE_CONCEPTS: list[dict[str, str]] = [
    {
        "deck": "Bias Variance Slides",
        "topics": "Train/Test Split, High-Bias vs. High-Variance Models, Learning Curves",
        "implemented": "Stratified 85/15 split, Logistic Regression baseline vs. KNN/RF, and learning_curve.png.",
    },
    {
        "deck": "KNN & Distance Metrics",
        "topics": "KNN Classification, K Overfit/Underfit Curve, Euclidean / Manhattan / Cosine Distances, Feature Scaling",
        "implemented": "KNeighborsClassifier (Cosine), StandardScaler on SVD-50, and K-tuning across L2/L1/Cosine (knn_tuning.png).",
    },
    {
        "deck": "DHBW Ensemble Methods",
        "topics": "Diverse Learners (SVM, NB, KNN, RF), Bagging + OOB, Hard vs. Soft Voting, Boosting + Early Stopping, 3-Fold CV Stacking, Permutation Importance",
        "implemented": "Random Forest (OOB score), Hard vs. Soft Voting comparison, 3-fold OOF Stacked XGBoost with early stopping, and permutation_importance.png.",
    },
    {
        "deck": "Unsupervised Learning (Clustering)",
        "topics": "Dimensionality Reduction, K-Means Clustering, Elbow Method, Silhouette Score",
        "implemented": "50-component SVD + K-Means (k=5 dialogue vibes) with Elbow & Silhouette analysis (clustering_elbow.png).",
    },
    {
        "deck": "Recommender Systems",
        "topics": "Content-Based Filtering, Cosine Similarity, SVD (A ≈ U Σ V^T)",
        "implemented": "Informational Content-Based Quote Recommender using Cosine Similarity (separate from classification) + SVD latent features.",
    },
    {
        "deck": "Evaluation Metrics",
        "topics": "Confusion Matrix, Class Imbalance, Precision, Recall, F1-Score, PR Curve, ROC Curve & ROC-AUC",
        "implemented": "Macro-F1, Precision/Recall per character, Confusion Matrices, PR Curves (pr_curves.png), and ROC-AUC (roc_curves.png).",
    },
    {
        "deck": "CNN / Image Modeling",
        "topics": "Linear Model Limitations, Feature Extraction & Vector Representations",
        "implemented": "Compared linear boundaries (Logistic Regression / LinearSVC) against non-linear tree ensembles; images replaced by vector SVG portraits.",
    },
]

DIAGNOSTIC_PLOTS: list[dict[str, str]] = [
    {
        "file": "confusion_matrices.png",
        "title": "Confusion Matrices (Logistic Regression vs. Stacked XGBoost)",
        "category": "10_Evaluation_Metrics",
        "description": "Side-by-side confusion matrices on the held-out split across all 8 Scranton speakers.",
    },
    {
        "file": "roc_curves.png",
        "title": "Multi-Class ROC Curves & AUC",
        "category": "10_Evaluation_Metrics",
        "description": "One-vs-Rest ROC curves and AUC scores comparing Logistic Regression and Stacked XGBoost.",
    },
    {
        "file": "pr_curves.png",
        "title": "Precision–Recall Curves (Imbalanced Classes)",
        "category": "10_Evaluation_Metrics",
        "description": "Precision-Recall curves and Average Precision (AP) per character — essential when Michael has 7× more lines than Oscar.",
    },
    {
        "file": "permutation_importance.png",
        "title": "Permutation Feature Importance (Black-Box Interpretability)",
        "category": "DHBW_Ensemble Methods",
        "description": "Macro-F1 drop when each base model's out-of-fold probabilities are randomly permuted inside Stacked XGBoost.",
    },
    {
        "file": "knn_tuning.png",
        "title": "KNN Tuning: Influence of K & Distance Metrics",
        "category": "Session3_KNN_Distance_Metrics",
        "description": "Validation accuracy across k=1..101 comparing Cosine (TF-IDF) vs. Euclidean L2 & Manhattan L1 (Scaled SVD-50).",
    },
    {
        "file": "learning_curve.png",
        "title": "Learning Curve (Bias–Variance Tradeoff)",
        "category": "Bias Variance Slides",
        "description": "Training vs. validation F1-macro score across increasing training sizes.",
    },
    {
        "file": "clustering_elbow.png",
        "title": "K-Means Elbow & Silhouette Analysis",
        "category": "21_Clustering",
        "description": "Inertia and silhouette scores across k=2..10 on 50-component SVD embeddings.",
    },
    {
        "file": "clusters_pca_static.png",
        "title": "SVD 2D Projection of Vibe Clusters",
        "category": "21_Clustering",
        "description": "2D scatter projection of sampled Scranton lines colored by K-Means dialogue vibe.",
    },
    {
        "file": "eda_line_counts.png",
        "title": "Class Imbalance EDA (Top 15 Speakers)",
        "category": "10_Evaluation_Metrics",
        "description": "Speaker line counts across the combined 63,968-line corpus showing class imbalance.",
    },
]


# ---------------------------------------------------------------------------
# FeatureUnion-Aware Explainability & Summary Helpers
# ---------------------------------------------------------------------------

def get_profile(character: str | None) -> dict[str, str]:
    """Return profile dict for a character, with a safe fallback."""
    if not character:
        return DEFAULT_PROFILE
    return CHARACTER_PROFILES.get(character, {
        **DEFAULT_PROFILE,
        "full_name": character,
        "initials": character[:2].upper(),
    })


def _get_word_branch(artifacts: Any):
    """Return (word_vectorizer, n_word_features) from either FeatureUnion or TfidfVectorizer."""
    tfidf = artifacts.tfidf
    if hasattr(tfidf, "transformer_list"):
        word_vec = dict(tfidf.transformer_list)["word"]
        n_word = len(word_vec.get_feature_names_out())
        return word_vec, n_word
    n_word = len(tfidf.get_feature_names_out())
    return tfidf, n_word


def summarize_prediction(result: dict[str, Any]) -> dict[str, Any]:
    """Derive confidences, runner-ups, base-model vote agreement, and recommender matches."""
    lr_probs: dict[str, float] = result.get("lr_probs") or {}
    svc_probs: dict[str, float] = result.get("svc_probs") or {}
    cnb_probs: dict[str, float] = result.get("cnb_probs") or {}
    knn_probs: dict[str, float] = result.get("knn_probs") or {}
    rf_probs: dict[str, float] = result.get("rf_probs") or {}
    soft_probs: dict[str, float] = result.get("soft_voting_probs") or lr_probs
    xgb_probs: dict[str, float] = result.get("xgb_probs") or soft_probs

    lr_pred = result.get("lr_prediction")
    svc_pred = result.get("svc_prediction")
    cnb_pred = result.get("cnb_prediction")
    knn_pred = result.get("knn_prediction")
    rf_pred = result.get("rf_prediction")
    hard_pred = result.get("hard_voting_prediction")
    soft_pred = result.get("soft_voting_prediction")
    xgb_pred = result.get("xgb_prediction") or result.get("primary_prediction")

    lr_sorted = sorted(lr_probs.items(), key=lambda kv: kv[1], reverse=True)
    soft_sorted = sorted(soft_probs.items(), key=lambda kv: kv[1], reverse=True)
    xgb_sorted = sorted(xgb_probs.items(), key=lambda kv: kv[1], reverse=True)

    base_votes = [p for p in [lr_pred, svc_pred, cnb_pred, knn_pred, rf_pred] if p]
    agree_count = sum(1 for p in base_votes if p == xgb_pred)

    return {
        "lr_conf": lr_probs.get(lr_pred, 0.0) if lr_pred else 0.0,
        "svc_pred": svc_pred,
        "svc_conf": svc_probs.get(svc_pred, 0.0) if svc_pred else 0.0,
        "cnb_pred": cnb_pred,
        "cnb_conf": cnb_probs.get(cnb_pred, 0.0) if cnb_pred else 0.0,
        "knn_pred": knn_pred,
        "knn_conf": knn_probs.get(knn_pred, 0.0) if knn_pred else 0.0,
        "rf_pred": rf_pred,
        "rf_conf": rf_probs.get(rf_pred, 0.0) if rf_pred else 0.0,
        "hard_pred": hard_pred,
        "soft_pred": soft_pred,
        "soft_conf": soft_probs.get(soft_pred, 0.0) if soft_pred else 0.0,
        "xgb_conf": xgb_probs.get(xgb_pred, 0.0) if xgb_pred else 0.0,
        "lr_runner_up": lr_sorted[1] if len(lr_sorted) > 1 else (None, 0.0),
        "soft_runner_up": soft_sorted[1] if len(soft_sorted) > 1 else (None, 0.0),
        "xgb_runner_up": xgb_sorted[1] if len(xgb_sorted) > 1 else (None, 0.0),
        "agree": bool(lr_pred and xgb_pred and lr_pred == xgb_pred),
        "agree_count": agree_count,
        "total_base_models": len(base_votes),
        "consensus_speaker": xgb_pred,
        "consensus_conf": float(result.get("primary_confidence", xgb_probs.get(xgb_pred, 0.0) if xgb_pred else 0.0)),
        "ordered_chars": [c for c, _ in xgb_sorted],
        "similar_quotes": result.get("similar_quotes") or [],
    }


def compute_token_contributions(
    clean_text: str,
    character: str,
    artifacts: Any,
) -> list[dict[str, float | str]]:
    """
    Compute per-word/n-gram Logistic Regression linear contributions (tfidf_value * coef)
    using the interpretable word branch of FeatureUnion.
    """
    if not clean_text or not character or character not in artifacts.classes_:
        return []

    class_idx = artifacts.classes_.index(character)
    word_vec, n_word = _get_word_branch(artifacts)
    vec = word_vec.transform([clean_text])
    nonzero_cols = vec.nonzero()[1]
    if len(nonzero_cols) == 0:
        return []

    feature_names = word_vec.get_feature_names_out()
    coefs = artifacts.lr.coef_[class_idx, :n_word]

    items: list[dict[str, float | str]] = []
    for col_idx in nonzero_cols:
        tfidf_val = float(vec[0, col_idx])
        weight = float(coefs[col_idx])
        items.append({
            "term": str(feature_names[col_idx]),
            "tfidf": tfidf_val,
            "weight": weight,
            "contribution": tfidf_val * weight,
        })

    items.sort(key=lambda d: abs(float(d["contribution"])), reverse=True)
    return items


def get_character_top_terms(
    character: str,
    artifacts: Any,
    top_k: int = 12,
) -> tuple[list[dict[str, float | str]], list[dict[str, float | str]]]:
    """Return top positive and negative word/bigram/trigram terms for a character."""
    if not character or character not in artifacts.classes_:
        return [], []

    class_idx = artifacts.classes_.index(character)
    word_vec, n_word = _get_word_branch(artifacts)
    coefs = artifacts.lr.coef_[class_idx, :n_word]
    feature_names = word_vec.get_feature_names_out()

    pos_idx = coefs.argsort()[-top_k:][::-1]
    neg_idx = coefs.argsort()[:top_k]

    pos_terms = [{"term": str(feature_names[i]), "weight": float(coefs[i])} for i in pos_idx]
    neg_terms = [{"term": str(feature_names[i]), "weight": float(coefs[i])} for i in neg_idx]
    return pos_terms, neg_terms


def get_head_to_head_terms(
    char_a: str,
    char_b: str,
    artifacts: Any,
    top_k: int = 10,
) -> list[dict[str, float | str]]:
    """Return most discriminating word/n-gram terms between two characters."""
    if (
        not char_a
        or not char_b
        or char_a == char_b
        or char_a not in artifacts.classes_
        or char_b not in artifacts.classes_
    ):
        return []

    idx_a = artifacts.classes_.index(char_a)
    idx_b = artifacts.classes_.index(char_b)
    word_vec, n_word = _get_word_branch(artifacts)
    diff = artifacts.lr.coef_[idx_a, :n_word] - artifacts.lr.coef_[idx_b, :n_word]
    feature_names = word_vec.get_feature_names_out()

    top_a = diff.argsort()[-top_k:][::-1]
    top_b = diff.argsort()[:top_k]
    seen: set[int] = set()
    rows: list[dict[str, float | str]] = []
    for i in list(top_a) + list(top_b):
        if i in seen:
            continue
        seen.add(i)
        rows.append({
            "term": str(feature_names[i]),
            "diff": float(diff[i]),
            "favors": char_a if diff[i] >= 0 else char_b,
        })

    rows.sort(key=lambda d: float(d["diff"]))
    return rows
