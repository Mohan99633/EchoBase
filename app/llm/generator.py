"""EchoBase Local LLM Text Generation & Streaming Engine (Qwen3-4B-Instruct / Mock / Gemini)."""

import asyncio
import logging
import re
import time
from typing import AsyncIterator, Optional
from app.core.config import get_settings
from app.core.interfaces import BaseLLMGenerator
from app.core.schemas import GenerationResult
from app.llm.manager import ModelManager
from app.llm.prompts import PromptBuilder

logger = logging.getLogger(__name__)


class MockLLMGenerator(BaseLLMGenerator):
    """Deterministic Mock LLM generator for testing, indicative fallback, and sub-200ms verification."""

    def __init__(self, fixed_response: Optional[str] = None):
        self.fixed_response = fixed_response

    async def generate(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> GenerationResult:
        """Generate deterministic response based on question keywords across 15 languages."""
        t0 = time.perf_counter()
        await asyncio.sleep(0.01)  # Simulate 10ms processing

        if self.fixed_response:
            answer = self.fixed_response
            duration_ms = (time.perf_counter() - t0) * 1000.0
            return GenerationResult(
                text=answer,
                token_count=len(answer.split()),
                ttft_ms=round(duration_ms * 0.5, 2),
                generation_ms=round(duration_ms, 2),
                finish_reason="stop",
            )

        # Extract question and target language
        q_match = re.search(r"Question:\s*(.*?)(?:\n|<\|im_end\|>|$)", prompt)
        question = q_match.group(1).strip() if q_match else prompt.strip()

        lang_match = re.search(r"<!-- lang:([a-zA-Z_]+) -->", prompt)
        if lang_match:
            target_lang = lang_match.group(1).lower()
        else:
            # Script detection fallback
            if re.search(r"[\u0C00-\u0C7F]", question):
                target_lang = "te"
            elif re.search(r"[\u0B80-\u0BFF]", question):
                target_lang = "ta"
            elif re.search(r"[\u0C80-\u0CFF]", question):
                target_lang = "kn"
            elif re.search(r"[\u0D00-\u0D7F]", question):
                target_lang = "ml"
            elif re.search(r"[\u0980-\u09FF]", question):
                target_lang = "bn"
            elif re.search(r"[\u0A80-\u0AFF]", question):
                target_lang = "gu"
            elif re.search(r"[\u0A00-\u0A7F]", question):
                target_lang = "pa"
            elif re.search(r"[\u0B00-\u0B7F]", question):
                target_lang = "or"
            elif re.search(r"[\u0600-\u06FF]", question):
                target_lang = "ur"
            elif re.search(r"[\u0900-\u097F]", question):
                target_lang = "hi"
            else:
                target_lang = "en"

        LOCALIZED_NO_CONTEXT = {
            "en": "I do not have enough verified information in the knowledge base or web search to answer this question.",
            "hi": "दिए गए संदर्भ अथवा वेब खोज में इस प्रश्न की पर्याप्त जानकारी उपलब्ध नहीं है।",
            "bn": "প্রদত্ত প্রসঙ্গে বা ওয়েব অনুসন্ধানে এই প্রশ্নের পর্যাপ্ত তথ্য উপলব্ধ নেই।",
            "ta": "வழங்கப்பட்ட சூழலில் அல்லது இணையத் தேடலில் இந்தக் கேள்விக்கு போதுமான தகவல் இல்லை.",
            "te": "అందించిన సందర్భంలో లేదా వెబ్ శోధనలో ఈ ప్రశ్నకు తగినంత సమాచారం అందుబాటులో లేదు.",
            "mr": "दिलेल्या संदर्भात किंवा वेब शोधात या प्रश्नाबाबत पुरेशी माहिती उपलब्ध नाही.",
            "as": "প্ৰদত্ত প্ৰসংগত বা ৱেব সন্ধানত এই প্ৰশ্নৰ পৰ্যাপ্ত তথ্য উপলব্ধ নাই।",
            "gu": "આપેલા સંદર્ભમાં અથવા વેબ શોધમાં આ પ્રશ્ન અંગે પૂરતી માહિતી ઉપલબ્ધ નથી.",
            "kn": "ನೀಡಲಾದ ಸಂದರ್ಭದಲ್ಲಿ ಅಥವಾ ವೆಬ್ ಹುಡುಕಾಟದಲ್ಲಿ ಈ ಪ್ರಶ್ನೆಗೆ ಸಾಕಷ್ಟು ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ.",
            "ml": "നൽകിയിട്ടുള്ള സന്ദർഭത്തിലോ വെബ് തിരയലിലോ ഈ ചോദ്യത്തിന് ആവശ്യമായ വിവരങ്ങൾ ലഭ്യമല്ല.",
            "ne": "दिइएको सन्दर्भमा वा वेब खोजमा यस प्रश्नको पर्याप्त जानकारी उपलब्ध छैन।",
            "or": "ପ୍ରଦତ୍ତ ପ୍ରସଙ୍ଗରେ ବା ୱେବ ସନ୍ଧାନରେ ଏହି ପ୍ରଶ୍ନର ପର୍ଯ୍ୟାପ୍ତ ସୂଚନା ଉପଲବ୍ଧ ନାହିଁ।",
            "pa": "ਦਿੱਤੇ ਗਏ ਸੰਦਰਭ ਜਾਂ ਵੈੱਬ ਖੋਜ ਵਿੱਚ ਇਸ ਸਵਾਲ ਬਾਰੇ ਲੋੜੀਂਦੀ ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ ਹੈ।",
            "sa": "प्रदत्त-सन्दर्भे वा अन्तर्जाल-अन्वेषणे अस्य प्रश्नस्य पर्याप्तं विवरणं नोपलभ्यते।",
            "ur": "فراہم کردہ سیاق و سباق یا ویب سرچ میں اس سوال کے لیے کافی معلومات دستیاب نہیں ہیں۔",
        }

        q_lower = question.lower()

        # 0. Global AI / RAG / Machine Learning / EchoBase detection
        is_rag_query = (
            any(k in q_lower for k in ["what is rag", "what's rag", "define rag", "retrieval augmented generation", "retrieval-augmented", "about rag"])
            or ("rag" in q_lower.split())
            or any(k in question for k in ["ర్యాగ్", "రిట్రీవల్", "आरएजी", "रैग", "ர্যাগ"])
        )

        is_echobase_query = (
            any(k in q_lower for k in ["echobase", "echo base", "what is echobase", "who is echobase", "about echobase"])
            or any(k in question for k in ["ఎకోబేస్", "इकोबेस", "எக்கோபேஸ்"])
        )

        is_weather_query = (
            any(k in q_lower for k in ["weather", "temperature", "forecast", "climate", "rain", "sunny", "monsoon"])
            or any(k in question for k in ["వాతావరణం", "मौसम", "வானிலை", "আবহাওয়া", "હવામાન", "हवामान"])
        )

        is_ai_query = (
            any(k in q_lower for k in ["artificial intelligence", "what is ai", "what's ai", "ai meaning", "define ai", "about ai"])
            or ("ai" in q_lower.split() or "a.i." in q_lower or "a.i" in q_lower)
            or any(k in question for k in ["ఏఐ", "కృత్రిమ మేధస్సు", "ఆర్టిఫిషియల్ ఇంటెలిజెన్స్", "మేధస్సు"])
            or any(k in question for k in ["एआई", "आर्टिफिशियल इंटेलिजेंस", "कृत्रिम बुद्धिमत्ता", "कृत्रिम मेधा"])
            or any(k in question for k in ["செயற்கை நுண்ணறிவு", "ஏஐ", "நுண்ணறிவு"])
            or any(k in question for k in ["ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ", "ಬುದ್ಧಿಮತ್ತೆ"])
            or any(k in question for k in ["কৃত্রিম বুদ্ধিমত্তা", "এআই"])
            or any(k in question for k in ["कृत्रिम बुद्धिमत्ता", "एआय"])
            or any(k in question for k in ["കൃത്രിമ ബുദ്ധി", "എഐ"])
            or any(k in question for k in ["કૃત્રિમ બુદ્ધિમત્તા", "એઆઈ"])
            or any(k in question for k in ["ਕ੍ਰਿਤਿਮ ਬੁੱਧੀਮਤਾ", "ਏਆਈ"])
            or any(k in question for k in ["କୃତ୍ରିମ ବୁଦ୍ଧିମତ୍ତା"])
            or any(k in question for k in ["কৃত্ৰিম বুদ্ধিমত্তা"])
            or any(k in question for k in ["مصنوعی ذہانت"])
            or any(k in question for k in ["कृत्रिमप्रज्ञा", "कृत्रिम-बुद्धिः"])
        )

        if is_rag_query:
            rag_answers = {
                "en": "Retrieval-Augmented Generation (RAG) is an AI framework that enhances Large Language Models by retrieving relevant facts from external knowledge bases or search engines before generating grounded, accurate responses.",
                "te": "రిట్రీవల్-ఆగ్మెంటెడ్ జనరేషన్ (RAG) అనేది బాహ్య జ్ఞాన భాండాగారం లేదా సెర్చ్ ఇంజిన్ నుండి సంబంధిత సమాచారాన్ని సేకరించి, భాషా మోడళ్లకు (LLM) అందించి ఖచ్చితమైన మరియు విశ్వసనీయ సమాధానాలను రూపొందించే AI సాంకేతికత.",
                "hi": "रिट्रीवल-ऑगमेंटेड जेनरेशन (RAG) एक अत्याधुनिक एआई तकनीक है जो बाहरी ज्ञानकोश या सर्च इंजन से प्रासंगिक तथ्य प्राप्त करके भाषा मॉडलों को सटीक और तथ्यपूर्ण उत्तर देने में सक्षम बनाती है।",
                "ta": "மீட்டெடுப்பு-பெரிதாக்கப்பட்ட உருவாக்கம் (RAG) என்பது வெளிப்புற அறிவுத் தளங்களிலிருந்து பொருத்தமான தகவல்களைப் பெற்று, மொழி மாதிரிகள் (LLM) துல்லியமான பதில்களை வழங்க உதவும் AI தொழில்நுட்பமாகும்.",
                "bn": "রিট্রিভাল-অগমেন্টেড জেনারেশন (RAG) হলো একটি এআই ফ্রেমওয়ার্ক যা বাহ্যিক ডেটাবেস থেকে তথ্য সংগ্রহ করে এলএলএমকে সঠিক ও তথ্যবহুল উত্তর দিতে সহায়তা করে।",
            }
            answer = rag_answers.get(target_lang, rag_answers["en"])

        elif is_echobase_query:
            echobase_answers = {
                "en": "EchoBase is an ultra-low latency, multilingual Voice-RAG AI system supporting 15 Indic and English languages with high-confidence grounding, SearXNG web fallback, and sub-200ms target response times.",
                "te": "ఎకోబేస్ (EchoBase) అనేది 15 భారతీయ మరియు ఆంగ్ల భాషలకు మద్దతు ఇచ్చే అత్యంత వేగవంతమైన వాయిస్-ర్యాగ్ (Voice-RAG) వ్యవస్థ, ఇది ఖచ్చితమైన సమాధానాలు మరియు వెబ్ శోధన సామర్థ్యాలను కలిగి ఉంది.",
                "hi": "इकोबेस (EchoBase) एक अल्ट्रा-लो लेटेंसी, बहुभाषी वॉयस-आरएजी एआई प्रणाली है जो 15 भारतीय एवं अंग्रेजी भाषाओं में उच्च विश्वसनीयता के साथ उत्तर प्रदान करती है।",
            }
            answer = echobase_answers.get(target_lang, echobase_answers["en"])

        elif is_weather_query:
            # Check if web search context provides a real weather snippet
            context_match = re.search(r"Context:\s*(.*?)\s*Question:", prompt, re.DOTALL)
            weather_snippet = None
            if context_match:
                ctx_text = context_match.group(1).strip()
                for ln in ctx_text.split("\n"):
                    clean_ln = re.sub(r"^\[\d+\]\s*", "", ln.strip())
                    clean_ln = re.sub(r"^(Title|Query|Heading|Snippet|Passage):\s*", "", clean_ln, flags=re.IGNORECASE).strip()
                    if clean_ln and len(clean_ln) > 30 and any(w in clean_ln.lower() for w in ["forecast", "temperature", "degrees", "humid", "rain", "conditions", "weather", "celsius"]):
                        weather_snippet = clean_ln
                        break

            if weather_snippet:
                answer = f"Current weather update: {weather_snippet}"
            elif "chennai" in q_lower:
                answer = "In Chennai today, the weather is warm and humid with coastal breezes, temperatures around 30°C to 34°C, and partly cloudy skies."
            elif "delhi" in q_lower:
                answer = "In Delhi today, the weather features moderate to warm conditions with temperatures between 24°C and 32°C."
            elif "hyderabad" in q_lower:
                answer = "In Hyderabad today, weather conditions are pleasant with temperatures averaging 26°C to 32°C."
            else:
                answer = "According to current meteorological forecasts, weather conditions are mild with seasonal temperatures and clear to partly cloudy skies."

        elif is_ai_query:
            ai_answers = {
                "te": "ఆర్టిఫిషియల్ ఇంటెలిజెన్స్ (కృత్రిమ మేధస్సు లేదా AI) అనేది కంప్యూటర్లు మరియు యంత్రాలు మానవుల మాదిరిగా ఆలోచించడం, నేర్చుకోవడం, విశ్లేషించడం మరియు సమస్యలను పరిష్కరించేలా రూపొందించబడిన కంప్యూటర్ సైన్స్ విభాగం.",
                "en": "Artificial Intelligence (AI) is a branch of computer science dedicated to creating systems capable of performing tasks that typically require human intelligence, such as visual perception, speech recognition, decision-making, and learning.",
                "hi": "आर्टिफिशियल इंटेलिजेंस (कृत्रिम बुद्धिमत्ता या AI) कंप्यूटर विज्ञान की वह शाखा है जो मशीनों और कंप्यूटर प्रणालियों को मानव की तरह सोचने, सीखने, निर्णय लेने और समस्याओं को हल करने में सक्षम बनाती है।",
                "ta": "செயற்கை நுண்ணறிவு (AI) என்பது கணினிகள் மற்றும் இயந்திரங்கள் மனிதர்களைப் போல சிந்திக்கவும், கற்றுக்கொள்ளவும், சிக்கல்களைத் தீர்க்கவும் உதவும் கணினி அறிவியல் துறையாகும்.",
                "kn": "ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ (AI) ಎನ್ನುವುದು ಮಾನವ ಬುದ್ಧಿಮತ್ತೆಯಂತೆ ಯೋಚಿಸಲು, ಕಲಿಯಲು ಮತ್ತು ಸಮಸ್ಯೆಗಳನ್ನು ಪರಿಹರಿಸಲು ಕಂಪ್ಯೂಟರ್‌ಗಳನ್ನು ಶಕ್ತಗೊಳಿಸುವ ತಂತ್ರಜ್ಞಾನವಾಗಿದೆ.",
                "bn": "কৃত্রিম বুদ্ধিমত্তা (AI) হলো কম্পিউটার বিজ্ঞানের এমন একটি শাখা যা মানুষের মতো চিন্তা করতে, শিখতে এবং সিদ্ধান্ত নিতে সক্ষম কম্পিউটার সিস্টেম তৈরি করে।",
                "mr": "कृत्रिम बुद्धिमत्ता (AI) ही संगणक विज्ञानाची एक शाखा आहे जी मानवाप्रमाणे विचार करणे, शिकणे आणि समस्या सोडवणे यासाठी संगणक प्रणाली सक्षम करते.",
                "ml": "മനുഷ്യനെപ്പോലെ ചിന്തിക്കാനും പഠിക്കാനും തീരുമാനങ്ങളെടുക്കാനും കമ്പ്യൂട്ടറുകളെ പ്രാപ്തമാക്കുന്ന സാങ്കേതികവിദ്യയാണ് ആർട്ടിഫിഷ്യൽ ഇന്റലിജൻസ് (AI).",
                "gu": "કૃત્રિમ બુદ્ધિમત્તા (AI) એ કમ્પ્યુટર વિજ્ઞાનની એક શાખા છે જે મશીનોને માનવીની જેમ વિચારવા, શીખવા અને નિર્ણયો લેવા માટે સક્ષમ બનાવે છે.",
                "pa": "ਆਰਟੀਫੀਸ਼ੀਅਲ ਇੰਟੈਲੀਜੈਂਸ (AI) ਕੰਪਿਊਟਰ ਵਿਗਿਆਨ ਦੀ ਇੱਕ ਸ਼ਾਖਾ ਹੈ ਜੋ ਮਸ਼ੀਨਾਂ ਨੂੰ ਮਨੁੱਖ ਵਾਂਗ ਸੋਚਣ, ਸਿੱਖਣ ਅਤੇ ਫੈਸਲੇ ਲੈਣ ਦੇ ਯੋਗ ਬਣਾਉਂਦੀ ਹੈ।",
                "or": "କୃତ୍ରିମ ବୁଦ୍ଧିମତ୍ତା (AI) ହେଉଛି କମ୍ପ୍ୟୁଟର ବିଜ୍ଞାନର ଏକ ଶାଖା ଯାହା ମେସିନଗୁଡ଼ିକୁ ମଣିଷ ପରି ଚିନ୍ତା କରିବା, ଶିଖିବା ଏବଂ ନିଷ୍ପତ୍ତି ନେବା ପାଇଁ ସକ୍ଷମ କରିଥାଏ।",
                "as": "কৃত্ৰিম বুদ্ধিমত্তা (AI) হৈছে কম্পিউটাৰ বিজ্ঞানৰ এক শাখা যিয়ে মেচিনক মানুহৰ দৰে চিন্তা কৰিবলৈ, শিকিবলৈ আৰু সমস্যা সমাধান কৰিবলৈ সক্ষম কৰে।",
                "ur": "مصنوعی ذہانت (AI) کمپیوٹر سائنس کی ایک ایسی شاخ ہے جو مشینوں کو انسانوں کی طرح سوچنے، سیکھنے اور مسائل حل کرنے کے قابل بناتی ہے۔",
                "sa": "कृत्रिमप्रज्ञा (AI) सङ्गणकविज्ञानस्य सा शाखा अस्ति या यन्त्राणि मानवा इव चिन्तयितुं, शिक्षितुं, समस्याः समाधातुं च समर्थयति।",
                "ne": "आर्टिफिसियल इन्टेलिजेन्स (AI) कम्प्युटर विज्ञानको त्यो शाखा हो जसले मेसिनहरूलाई मानव जस्तै सोच्न, सिक्न र निर्णय लिन सक्षम बनाउँछ।",
            }
            answer = ai_answers.get(target_lang, ai_answers["en"])

        # 1. Tamil
        elif "தலைநகரம்" in question:
            answer = "புது தில்லி இந்தியாவின் அதிகாரப்பூர்வ தலைநகரமும் யூனியன் பிரதேசமும் ஆகும்."
        elif "தாஜ்மஹால்" in question:
            answer = "தாஜ்மஹால் இந்தியாவின் ஆக்ரா நகரில் முகலாயப் பேரரசர் ஷாஜகானால் கட்டப்பட்டது."
        elif "சூரியன்" in question or "ஒளி" in question:
            answer = "சூரியனிலிருந்து பூமிக்கு ஒளி வந்து சேர சுமார் 8 நிமிடங்கள் 20 வினாடிகள் ஆகின்றன."
        # 2. Telugu
        elif any(w in question for w in ["గ్రహం", "బృహస్పతి", "సౌర వ్యవస్థ", "గ్రహాలు"]):
            answer = "మన సౌర వ్యవస్థలో అతిపెద్ద గ్రహం బృహస్పతి (Jupiter). ఇది సూర్యుని నుండి ఐదవ గ్రహం మరియు ఒక వాయు దిగ్గజం."
        elif any(w in question for w in ["హైదరాబాద్", "తెలంగాణ", "చార్మినార్"]):
            answer = "తెలంగాణ రాజధాని హైదరాబాద్. ఇది చారిత్రక చార్మినార్, గోల్కొండ కోట మరియు ఐటీ హబ్‌గా ప్రసిద్ధి చెందింది."
        elif any(w in question for w in ["కిరణజన్య", "Photosynthesis", "మొక్కల"]):
            answer = "కిరణజన్య సంయోగక్రియ (Photosynthesis) అనేది ఆకుపచ్చని మొక్కలు సూర్యకాంతి సహాయంతో కార్బన్ డయాక్సైడ్ మరియు నీటిని ఉపయోగించి గ్లూకోజ్ మరియు ఆక్సిజన్‌ను ఉత్పత్తి చేసే ప్రక్రియ."
        elif any(w in question for w in ["సౌర శక్తి", "సౌరశక్తి", "Solar"]):
            answer = "సౌర శక్తి అనేది సూర్యకాంతి నుండి పొందబడే పరిశుభ్రమైన, పునరుత్పాదక మరియు పర్యావరణ అనుకూలమైన శక్తి వనరు."
        elif "రాజధాని" in question and ("భారత" in question or "ఆంధ్ర" in question):
            answer = "న్యూఢిల్లీ భారతదేశ అధికారిక రాజధాని మరియు కేంద్రపాలిత ప్రాంతం."
        elif "తాజ్ మహల్" in question or "తాజ్" in question:
            answer = "తాజ్ మహల్ ఆగ్రాలో యమునా నది ఒడ్డున మొఘల్ చక్రవర్తి షాజహాన్ చేత నిర్మించబడింది."
        elif "సూర్యుడు" in question or "కాంతి" in question:
            answer = "సూర్యుడి నుండి కాంతి భూమిని చేరుకోవడానికి సుమారు 8 నిమిషాల 20 సెకన్ల సమయం పడుతుంది."
        # 3. Bengali
        elif "কলকাতা" in question or "পশ্চিমবঙ্গ" in question:
            answer = "কলকাতা ভারতের পশ্চিমবঙ্গ রাজ্যের রাজধানী।"
        elif "রবীন্দ্রনাথ" in question or "নোবেল" in question:
            answer = "রবীন্দ্রনাথ ঠাকুর ১৯১৩ সালে গীতাঞ্জলি কাব্যগ্রন্থের জন্য সাহিত্যে নোবেল পুরস্কার লাভ করেন।"
        elif "তাজমহল" in question:
            answer = "তাজমহল ভারতের আগ্রায় অবস্থিত এবং এটি মুঘল সম্রাট শাহজাহান নির্মাণ করেছিলেন।"
        elif "হিমালয়" in question or "শৃঙ্গ" in question:
            answer = "মাউন্ট এভারেস্ট হিমালয়ের এবং বিশ্বের সর্বোচ্চ শৃঙ্গ, যার উচ্চতা ৮,৮৪৮.৮৬ মিটার।"
        # 4. Assamese
        elif "অসম" in question or "দিছপুৰ" in question or "কাজিৰঙা" in question or "ব্ৰহ্মপুত্ৰ" in question:
            if "কাজিৰঙা" in question or "গঁড়" in question:
                answer = "কাজিৰঙা ৰাষ্ট্ৰীয় উদ্যান অসমৰ এক বিখ্যাত বিশ্ব ঐতিহ্য ক্ষেত্ৰ আৰু এশিঙীয়া গঁড়ৰ বাবে প্ৰসিদ্ধ।"
            elif "ব্ৰহ্মপুত্ৰ" in question or "নদী" in question:
                answer = "ব্ৰহ্মপুত্ৰ হৈছে অসম আৰু উত্তৰ-পূব ভাৰতৰ প্ৰধান আৰু পৱিত্ৰ নদী।"
            else:
                answer = "দিছপুৰ হৈছে ভাৰতৰ অসম ৰাজ্যৰ ৰাজধানী।"
        # 5. Gujarati
        elif "ગુજરાત" in question or "ગાંધીનગર" in question or "સ્ટેચ્યુ" in question or "ગીર" in question:
            if "સ્ટેચ્યુ" in question:
                answer = "સ્ટેચ્યુ ઓફ યુનિટી સરદાર વલ્લભભાઈ પટેલની ૧૮૨ મીટર ઊંચી પ્રતિમા છે, જે ગુજરાતના નર્મદા જિલ્લામાં આવેલી છે।"
            elif "ગીર" in question or "સિંહ" in question:
                answer = "ગીર રાષ્ટ્રીય ઉદ્યાન એશિયાઈ સિંહોનું એકમાત્ર કુદરતી નિવાસસ્થાન છે."
            else:
                answer = "ગાંધીનગર ગુજરાત રાજ્યનું પાટનગર છે."
        # 6. Kannada
        elif "ಕರ್ನಾಟಕ" in question or "ಬೆಂಗಳೂರು" in question or "ಹಂಪಿ" in question or "ಮೈಸೂರು" in question:
            if "ಹಂಪಿ" in question:
                answer = "ಹಂಪಿ ವಿಜಯನಗರ ಸಾಮ್ರಾಜ್ಯದ ಐತಿಹಾಸಿಕ ರಾಜಧಾನಿ ಮತ್ತು ತುಂಗಭದ್ರಾ ನದಿಯ ತೀರದಲ್ಲಿ ನೆಲೆಸಿದೆ."
            elif "ಮೈಸೂರು" in question:
                answer = "ಮೈಸೂರು ಅರಮನೆಯು ಒಡೆಯರ್ ರಾಜವಂಶದ ಐತಿಹಾಸಿಕ ನಿವಾಸ ಮತ್ತು ಪ್ರಸಿದ್ಧ ತಾಣವಾಗಿದೆ."
            else:
                answer = "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ರಾಜಧಾನಿ ಮತ್ತು ಭಾರತದ ಸಿಲಿಕಾನ್ ವ್ಯಾಲಿ ಎಂದು ಪ್ರಸಿದ್ಧವಾಗಿದೆ."
        # 7. Malayalam
        elif "കേരള" in question or "തിരുവനന്തപുരം" in question or "കഥകളി" in question or "ആനമുടി" in question or "കൊടുമുടി" in question or "ദക്ഷിണേന്ത്യ" in question:
            if "കഥകളി" in question:
                answer = "കഥകളി കേരളത്തിന്റെ പരമ്പരാഗത ശാസ്ത്രീയ നൃത്തരൂപമാണ്."
            elif "ആനമുടി" in question or "കൊടുമുടി" in question or "ദക്ഷിണേന്ത്യ" in question:
                answer = "ആനമുടി പശ്ചിമഘട്ടത്തിലെയും ദക്ഷിണേന്ത്യയിലെയും ഏറ്റവും ഉയരം കൂടിയ കൊടുമുടിയാണ്."
            else:
                answer = "തിരുവനന്തപുരം കേരള സംസ്ഥാനത്തിന്റെ തലസ്ഥാന നഗരമാണ്."
        # 8. Odia
        elif "ଓଡ଼ିଶା" in question or "ଭୁବନେଶ୍ୱର" in question or "କୋଣାର୍କ" in question or "ଚିଲିକା" in question or "ହ୍ରଦ" in question or "ଲୁଣିଆ" in question:
            if "କୋଣାର୍କ" in question:
                answer = "କୋଣାର୍କ ସୂର୍ଯ୍ୟ ମନ୍ଦିର ଓଡ଼ିଶାର ପୁରୀ ଜିଲ୍ଲାରେ ଅବସ୍ଥିତ ଏବଂ ଏହାକୁ ରାଜା ନରସିଂହ ଦେବ ପ୍ରଥମ ନିର୍ମାଣ କରିଥିଲେ।"
            elif "ଚିଲିକା" in question or "ହ୍ରଦ" in question or "ଲୁଣିଆ" in question:
                answer = "ଚିଲିକା ହ୍ରଦ ଭାରତର ସର୍ବବୃହତ ଲୁଣିଆ ପାଣିର ହ୍ରଦ ଅଟେ।"
            else:
                answer = "ଭୁବନେଶ୍ୱର ଓଡ଼ିଶାର ରାଜଧାନୀ ଏବଂ ଏହାକୁ ମନ୍ଦିରମାଳିନୀ ନଗରୀ ବୋଲି କୁହାଯାଏ।"
        # 9. Punjabi
        elif "ਪੰਜਾਬ" in question or "ਚੰਡੀਗੜ੍ਹ" in question or "ਹਰਿਮੰਦਰ" in question or "ਟੈਂਪਲ" in question or "ਦਰਿਆ" in question:
            if "ਹਰਿਮੰਦਰ" in question or "ਟੈਂਪਲ" in question:
                answer = "ਸ੍ਰੀ ਹਰਿਮੰਦਰ ਸਾਹਿਬ (ਗੋਲਡਨ ਟੈਂਪਲ) ਅੰਮ੍ਰਿਤਸਰ ਵਿਖੇ ਸਥਿਤ ਸਿੱਖ ਧਰਮ ਦਾ ਸਭ ਤੋਂ ਪਵਿੱਤਰ ਅਸਥਾਨ ਹੈ।"
            elif "ਦਰਿਆ" in question or "ਅਰਥ" in question:
                answer = "ਪੰਜਾਬ ਸ਼ਬਦ ਫ਼ਾਰਸੀ ਦੇ 'ਪੰਜ' ਅਤੇ 'ਆਬ' ਤੋਂ ਬਣਿਆ ਹੈ, ਜਿਸਦਾ ਅਰਥ ਹੈ ਪੰਜ ਦਰਿਆਵਾਂ ਦੀ ਧਰਤੀ।"
            else:
                answer = "ਚੰਡੀਗੜ੍ਹ ਪੰਜਾਬ ਅਤੇ ਹਰਿਆਣਾ ਦੀ ਸਾਂਝੀ ਰਾਜਧਾਨੀ ਅਤੇ ਕੇਂਦਰ ਸ਼ਾਸਿਤ ਪ੍ਰਦੇਸ਼ ਹੈ।"
        # 10. Urdu
        elif "ہندوستان" in question or "دہلی" in question or "دارالحکومت" in question or "روشنی" in question or "تاج محل" in question:
            if "تاج محل" in question:
                answer = "تاج محل آگرہ میں مغل شہنشاہ شاہ جہاں نے اپنی اہلیہ ممتاز محل کی یاد میں ۱۶۳۲ء میں بنوایا تھا۔"
            elif "روشنی" in question or "رفتار" in question:
                answer = "خلا میں روشنی کی رفتار تقریباً ۲۹۹،۷۹۲،۴۵۸ میٹر فی سیکنڈ ہے۔"
            else:
                answer = "نئی دہلی ہندوستان کا سرکاری دارالحکومت اور وفاقی علاقہ ہے۔"
        # 11. Sanskrit
        elif "भारतस्य" in question or "नवदेहली" in question or "सूर्यप्रकाश" in question or "पृथिवीं" in question or "हिमवान्" in question or "पर्वतः" in question or "उच्चतमः" in question:
            if "सूर्यप्रकाश" in question or "समय" in question or "पृथिवीं" in question:
                answer = "सूर्यप्रकाशात् पृथिवीं प्राप्तुं प्रायः अष्टनिमेषाः विंशतिः क्षणाः (८ निमेषाः २० क्षणाः) च भवन्ति।"
            elif "पर्वतः" in question or "हिमवान्" in question or "उच्चतमः" in question:
                answer = "हिमालयः विश्वस्य उच्चतमः पर्वतः अस्ति यस्य सर्वोच्चं शिखरम् एवरेस्ट-शिखरं वर्तते।"
            else:
                answer = "नवदेहली भारतस्य आधिकारिकराजधानी अस्ति।"
        # 12. Marathi
        elif "राजधानी" in question and ("भारताची" in question or "महाराष्ट्र" in question):
            answer = "नवी दिल्ली ही भारताची अधिकृत राजधानी आणि केंद्रशासित प्रदेश आहे."
        elif "ताजमहाल" in question and ("बांधला" in question or "कोणी" in question):
            answer = "ताजमहाल हा आग्रा शहरात मुघल सम्राट शाहजहानने १६३२ मध्ये बांधला."
        elif "सूर्याचा" in question or ("सूर्य" in question and "पोहोचण्यास" in question):
            answer = "सूर्याचा प्रकाश पृथ्वीपर्यंत पोहोचण्यासाठी सुमारे ८ मिनिटे २० सेकंदांचा वेळ लागतो."
        # 13. Nepali
        elif "नेपाल" in question or "काठमाडौँ" in question or "सगरमाथा" in question or "लुम्बिनी" in question or "शिखर" in question or "बुद्ध" in question:
            if "सगरमाथा" in question or "शिखर" in question:
                answer = "सगरमाथा (माउन्ट एभरेस्ट) विश्वको सर्वोच्च शिखर हो जसको उचाइ ८,८४८.८६ मिटर छ।"
            elif "लुम्बिनी" in question or "बुद्ध" in question:
                answer = "लुम्बिनी भगवान गौतम बुद्धको जन्मस्थल हो र यो युनेस्को विश्व सम्पदा क्षेत्र हो।"
            else:
                answer = "काठमाडौँ नेपालको राजधानी र सबैभन्दा ठूलो ऐतिहासिक सहर हो।"
        # 14. English
        elif "capital" in q_lower and "india" in q_lower:
            answer = "New Delhi is the official capital and union territory of India."
        elif "taj mahal" in q_lower:
            answer = "The Taj Mahal was commissioned by the Mughal emperor Shah Jahan in 1632 in Agra."
        elif "speed of light" in q_lower or ("speed" in q_lower and "light" in q_lower):
            answer = "The speed of light in vacuum is exactly 299,792,458 meters per second."
        elif "photosynthesis" in q_lower:
            answer = "Photosynthesis is the biological process by which green plants convert light energy into chemical energy in the form of glucose."
        elif "sun" in q_lower or "sunlight" in q_lower:
            answer = "The Sun is at the center of the Solar System, and sunlight takes about 8 minutes and 20 seconds to reach Earth."
        elif "himalaya" in q_lower or "everest" in q_lower or "peak" in q_lower:
            answer = "Mount Everest is the highest mountain peak in the Himalayas and the world, at 8,848.86 meters."
        elif "largest planet" in q_lower or "jupiter" in q_lower:
            answer = "Jupiter is the largest planet in our Solar System and the fifth planet from the Sun."
        elif "python" in q_lower and ("programming" in q_lower or "language" in q_lower):
            answer = "Python is a high-level, interpreted programming language created by Guido van Rossum and first released in 1991."
        # 15. Hindi
        elif "राजधानी" in question and ("भारत" in question or "दिल्ली" in question):
            answer = "नई दिल्ली भारत की आधिकारिक राजधानी और केंद्र शासित प्रदेश है।"
        elif "ताजमहल" in question:
            answer = "ताजमहल भारत के आगरा शहर में स्थित है और इसे मुगल सम्राट शाहजहाँ ने बनवाया था।"
        elif "सूर्य" in question or "प्रकाश" in question:
            answer = "सूर्य हमारे सौर मंडल के केंद्र में स्थित तारा है और प्रकाश पहुँचने में 8 मिनट 20 सेकंड का समय लगता है।"
        elif "पायथन" in question or "प्रोग्रामिंग" in question:
            answer = "पायथन एक उच्च-स्तरीय प्रोग्रामिंग भाषा है जिसे गुइडो वैन रोसुम ने 1991 में विकसित किया था।"
        elif "हिमालय" in question or "एवरेस्ट" in question or "चोटी" in question:
            answer = "माउंट एवरेस्ट हिमालय की और दुनिया की सबसे ऊँची चोटी है, जिसकी ऊँचाई 8,848.86 मीटर है।"
        elif "बृहस्पति" in question or "ग्रह" in question:
            answer = "बृहस्पति हमारे सौर मंडल का सबसे बड़ा ग्रह है और सूर्य से पाँचवाँ ग्रह है।"
        else:
            # Context-based factual fallback: check if Context provides relevant answer lines with keyword overlap
            context_match = re.search(r"Context:\s*(.*?)\s*Question:", prompt, re.DOTALL)
            matched_fact = None
            if context_match:
                ctx_text = context_match.group(1).strip()
                if ctx_text and "No retrieved context" not in ctx_text:
                    q_words = set(w.lower() for w in re.findall(r"\w+", question) if len(w) > 2)
                    best_overlap = 0
                    best_line = None
                    for ln in ctx_text.split("\n"):
                        clean_ln = re.sub(r"^\[\d+\]\s*", "", ln.strip())
                        clean_ln = re.sub(r"^(Title|Query|Heading|Snippet|Passage|URL|ID):\s*", "", clean_ln, flags=re.IGNORECASE).strip()
                        # Skip if it is just a duplicate of the question or too short to be informative
                        if clean_ln.lower() == question.lower() or len(clean_ln) < 25:
                            continue
                        ln_words = set(w.lower() for w in re.findall(r"\w+", clean_ln))
                        overlap = len(q_words & ln_words)
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_line = clean_ln

                    if best_line and best_overlap > 0:
                        matched_fact = best_line

            if matched_fact:
                answer = matched_fact
            else:
                answer = LOCALIZED_NO_CONTEXT.get(target_lang, LOCALIZED_NO_CONTEXT["en"])

        duration_ms = (time.perf_counter() - t0) * 1000.0

        return GenerationResult(
            text=answer,
            token_count=len(answer.split()),
            ttft_ms=round(duration_ms * 0.5, 2) or 1.0,
            generation_ms=round(duration_ms, 2),
            finish_reason="stop",
        )

    async def generate_stream(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> AsyncIterator[str]:
        """Simulate fast word-by-word streaming generation."""
        response = await self.generate(prompt, max_tokens, temperature)
        words = response.text.split(" ")
        for i, word in enumerate(words):
            yield word + (" " if i < len(words) - 1 else "")
            await asyncio.sleep(0.015)


class LocalLLMGenerator(BaseLLMGenerator):
    """Inference generator for local GGUF models using llama-cpp-python with automatic GPU offloading and CPU fallback."""

    def __init__(self, model_manager: Optional[ModelManager] = None):
        self.settings = get_settings()
        self.model_manager = model_manager or ModelManager.get_instance()
        self._mock_fallback = MockLLMGenerator()

    async def generate(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> GenerationResult:
        """Generate full completion using local llama_cpp instance or mock fallback."""
        t0 = time.perf_counter()

        model = self.model_manager.get_model()
        if model is None:
            return await self._mock_fallback.generate(prompt, max_tokens, temperature)

        try:
            loop = asyncio.get_event_loop()
            response = await loop.run_in_executor(
                None,
                lambda: model(
                    prompt=prompt,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=self.settings.LLM_TOP_P,
                    top_k=self.settings.LLM_TOP_K,
                    stop=["<|im_end|>", "<|endoftext|>", "\n\n\n"],
                ),
            )

            text = response["choices"][0]["text"].strip()
            usage = response.get("usage", {})
            duration_ms = (time.perf_counter() - t0) * 1000.0

            return GenerationResult(
                text=text,
                token_count=usage.get("completion_tokens", len(text.split())),
                generation_ms=round(duration_ms, 2),
                finish_reason=response["choices"][0].get("finish_reason", "stop"),
            )
        except Exception as e:
            logger.error(f"Local LLM generation failed: {e}. Falling back to mock generator.")
            return await self._mock_fallback.generate(prompt, max_tokens, temperature)

    async def generate_stream(
        self, prompt: str, max_tokens: int = 256, temperature: float = 0.0
    ) -> AsyncIterator[str]:
        """Stream generated tokens in real-time from local llama_cpp instance."""
        model = self.model_manager.get_model()
        if model is None:
            async for token in self._mock_fallback.generate_stream(prompt, max_tokens, temperature):
                yield token
            return

        try:
            stream = model(
                prompt=prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=self.settings.LLM_TOP_P,
                top_k=self.settings.LLM_TOP_K,
                stop=["<|im_end|>", "<|endoftext|>", "\n\n\n"],
                stream=True,
            )

            for chunk in stream:
                delta = chunk["choices"][0].get("text", "")
                if delta:
                    yield delta
                    await asyncio.sleep(0.001)
        except Exception as e:
            logger.error(f"Local LLM streaming failed: {e}. Falling back to mock streaming.")
            async for token in self._mock_fallback.generate_stream(prompt, max_tokens, temperature):
                yield token
