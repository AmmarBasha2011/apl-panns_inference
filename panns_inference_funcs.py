"""مولّد تلقائياً — مكتبة panns_inference لـ APL.

مكتبة panns_inference للغة APL.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية panns_inference، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

PANNS_INFERENCE_FUNCS = {
    "بانس_ينفيرينك_بيتورتش_وتيلس_حشو_فراميويس_اوتبوت": "panns_inference.pytorch_utils.pad_framewise_output",
    "بانس_ينفيرينك_بيتورتش_وتيلس_دو_ميكسوب": "panns_inference.pytorch_utils.do_mixup",
    "بانس_ينفيرينك_بيتورتش_وتيلس_موف_بيانات_إلى_ديفيك": "panns_inference.pytorch_utils.move_data_to_device",
    "بانس_ينفيرينك_بيتورتش_وتيلس_نيريست_ينتيربولاتور": "panns_inference.pytorch_utils.NearestInterpolator",
    "بانس_ينفيرينك_بيتورتش_وتيلس_نيريست_ينتيربولاتور_فوروارد": "panns_inference.pytorch_utils.NearestInterpolator.forward",
    "بانس_ينفيرينك_بيتورتش_وتيلس_ينتيربولاتور": "panns_inference.pytorch_utils.Interpolator",
    "بانس_ينفيرينك_بيتورتش_وتيلس_ينتيربولاتور_فوروارد": "panns_inference.pytorch_utils.Interpolator.forward",
    "بانس_ينفيرينك_موديلس_كن_14": "panns_inference.models.Cnn14",
    "بانس_ينفيرينك_موديلس_كن_14_ديسيسيون_ليفيل_أقصى": "panns_inference.models.Cnn14_DecisionLevelMax",
    "بانس_ينفيرينك_موديلس_كن_14_ديسيسيون_ليفيل_أقصى_فوروارد": "panns_inference.models.Cnn14_DecisionLevelMax.forward",
    "بانس_ينفيرينك_موديلس_كن_14_ديسيسيون_ليفيل_أقصى_ينيت_ويغت": "panns_inference.models.Cnn14_DecisionLevelMax.init_weight",
    "بانس_ينفيرينك_موديلس_كن_14_فوروارد": "panns_inference.models.Cnn14.forward",
    "بانس_ينفيرينك_موديلس_كن_14_ينيت_ويغت": "panns_inference.models.Cnn14.init_weight",
    "بانس_ينفيرينك_موديلس_كونف_بلوك": "panns_inference.models.ConvBlock",
    "بانس_ينفيرينك_موديلس_كونف_بلوك_فوروارد": "panns_inference.models.ConvBlock.forward",
    "بانس_ينفيرينك_موديلس_كونف_بلوك_ينيت_ويغت": "panns_inference.models.ConvBlock.init_weight",
    "بانس_ينفيرينك_موديلس_ينيت_بن": "panns_inference.models.init_bn",
    "بانس_ينفيرينك_موديلس_ينيت_لير": "panns_inference.models.init_layer",
    "بانس_ينفيرينك_ينفيرينك_إنشاء_فولدير": "panns_inference.inference.create_folder",
    "بانس_ينفيرينك_ينفيرينك_اوديو_تاجينج": "panns_inference.inference.AudioTagging",
    "بانس_ينفيرينك_ينفيرينك_اوديو_تاجينج_ينفيرينك": "panns_inference.inference.AudioTagging.inference",
    "بانس_ينفيرينك_ينفيرينك_جلب_فيلينام": "panns_inference.inference.get_filename",
    "بانس_ينفيرينك_ينفيرينك_ساوند_يفينت_ديتيكتيون": "panns_inference.inference.SoundEventDetection",
    "بانس_ينفيرينك_ينفيرينك_ساوند_يفينت_ديتيكتيون_ينفيرينك": "panns_inference.inference.SoundEventDetection.inference",
}

PANNS_INFERENCE_CONSTS = {
}

IMPORT_MODULES = ['panns_inference', 'panns_inference.inference', 'panns_inference.models', 'panns_inference.pytorch_utils']
IMPORT_CHECK = r"(?<![\w.])(?:panns_inference)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

PANNS_INFERENCE_HELP = [
    "# panns_inference - مكتبة panns_inference للغة APL",
]

_PANNS_INFERENCE_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _panns_inference_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in PANNS_INFERENCE_CONSTS:
        return PANNS_INFERENCE_CONSTS[word]
    if word in PANNS_INFERENCE_FUNCS:
        return PANNS_INFERENCE_FUNCS[word] + (open_paren or "")
    return match.group(0)


def PANNS_INFERENCE_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _PANNS_INFERENCE_TOKEN.sub(_panns_inference_replace, text)
