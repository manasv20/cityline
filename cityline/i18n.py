"""Languages. Sentences are translated where they are spoken; anything missing falls back to English.

The translations in translations.json are machine-made and the word lists below were written by Claude.
A fluent speaker must check both before real use, the emergency ones first.
"""

import json
import re
from pathlib import Path

TABLE_FILE = Path(__file__).with_name("translations.json")
TABLE = json.loads(TABLE_FILE.read_text()) if TABLE_FILE.exists() else {}

# code -> name shown on the page, consent line, call button, yes, no
LANGS = {
    "en": ("English", "This call is being recorded. I consent to talking to an AI agent.", "Call me", "Yes, I consent", "No"),
    "es": ("Español", "Esta llamada se está grabando. Acepto hablar con un agente de IA.", "Llámame", "Sí, acepto", "No"),
    "zh": ("中文", "本次通话正在录音。我同意与人工智能助手通话。", "给我打电话", "是的，我同意", "不同意"),
    "ru": ("Русский", "Этот звонок записывается. Я согласен разговаривать с ИИ-агентом.", "Позвоните мне", "Да, согласен", "Нет"),
    "hi": ("हिन्दी", "यह कॉल रिकॉर्ड की जा रही है। मैं एआई एजेंट से बात करने के लिए सहमत हूँ।", "मुझे कॉल करें", "हाँ, मैं सहमत हूँ", "नहीं"),
}

# Words from the other languages, added to the English rules. No word boundaries: they don't work for these scripts.
YES = r"sí|si,|claro|acepto|de acuerdo|是|好的|好|同意|可以|да|согласен|согласна|хорошо|हाँ|हां|हा|जी|ठीक|सहमत|হ্যাঁ|হ্যা|জি|ঠিক|সম্মত"
NO = r"no acepto|不同意|不要|不行|不是|нет|не согласен|не согласна|नहीं|नही|না"
DANGER = (
    r"disparos?|pistola|cuchillo|apuñalad|sangrando|incendio|no respira|inconsciente|"
    r"枪|刀子|流血|着火|起火|失火|不呼吸|昏迷|"
    r"выстрел|стреля|пистолет|оружие|нож|кровь|пожар|не дышит|без сознания|"
    r"गोली|बंदूक|चाकू|खून|आग लग|सांस नहीं|बेहोश|"
    r"গুলি|বন্দুক|ছুরি|রক্ত|আগুন লেগে|শ্বাস নিচ্ছে না|অজ্ঞান"
)
DONT_KNOW = r"no sé|no se la dirección|不知道|не знаю|पता नहीं|नहीं पता|জানি না"
NOTHING_MORE = r"no gracias|nada más|不用了|没有了|нет спасибо|больше ничего|नहीं धन्यवाद|बस इतना ही|না ধন্যবাদ"
NOISE = r"ruido|música|fiesta|噪音|音乐|派对|шум|музык|вечеринк|शोर|संगीत|पार्टी|আওয়াজ|গান|পার্টি"
FIREWORKS = r"fuegos artificiales|cohetes|petardos|烟花|鞭炮|爆竹|фейерверк|салют|петард|पटाख|आतिशबाज|আতশবাজি|পটকা"
NOT_COVERED = r"abogado|el tiempo|llover|律师|天气|下雨|адвокат|погода|дождь|वकील|मौसम|बारिश|আইনজীবী|আবহাওয়া|বৃষ্টি"
FINE = r"multa|罚款|штраф|जुर्माना|জরিমানা"

BOROUGHS = {
    "Manhattan": "曼哈顿|曼哈頓|Манхэттен[е]?|मैनहट्टन|मैनहेतन|मैनहैटन|ম্যানহাটন",
    "Brooklyn": "布鲁克林|Бруклин[е]?|ब्रुकलिन|ব্রুকলিন",
    "Queens": "皇后区|Куинс[е]?|क्वींस|कुईन्स|কুইন্স",
    "Bronx": "布朗克斯|Бронкс[е]?|ब्रोंक्स|ব্রঙ্কস",
    "Staten Island": "史泰登岛|斯塔滕岛|Статен-?Айленд[е]?|स्टेटन आइलैंड|স্ট্যাটেন আইল্যান্ড",
}


def tr(lang, text, **values):
    """`text` in the caller's language, with {placeholders} filled in."""
    translated = TABLE.get(lang, {}).get(text, text)
    return translated.format(**values) if values else translated


def english_boroughs(text):
    """The address lookup and the borough check read English names."""
    # In Chinese speech, Whisper writes the house number 1 as "E" or "一". "East" is written out, so it is left alone.
    text = re.sub(r"(?<=[\u4e00-\u9fff])[E一]\s*(?=[A-Z][a-z])", " 1 ", text)
    for name, others in BOROUGHS.items():
        text = re.sub(others, f" {name} ", text)
    return " ".join(text.split())
