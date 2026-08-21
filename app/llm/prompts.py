"""EchoBase Prompt Templates and Context Formatting for Qwen3-4B."""

from typing import Any, List, Optional
from app.core.schemas import SearchResult


class PromptBuilder:
    """Constructs strict grounding prompts in ChatML format optimized for Qwen3-4B local inference."""

    SYSTEM_PROMPTS = {
        "hi": (
            "आप 'EchoBase' हैं, एक तथ्य-आधारित और अत्यधिक त्वरित एआई सहायक।\n"
            "दिए गए संदर्भ (Context) के आधार पर उपयोगकर्ता के प्रश्न का उत्तर केवल 1-2 संक्षिप्त वाक्यों में दें।\n"
            "केवल दिए गए संदर्भ में उपलब्ध जानकारी का उपयोग करें। यदि संदर्भ में पर्याप्त जानकारी नहीं है, तो कहें 'दिए गए संदर्भ में इसकी पर्याप्त जानकारी उपलब्ध नहीं है।'\n"
            "अनुमान न लगाएं, अपनी ओर से तथ्य न जोड़ें और आंतरिक कार्यप्रणाली का उल्लेख न करें।"
        ),
        "bn": (
            "আপনি 'EchoBase', একটি নির্ভরযোগ্য ও অত্যন্ত দ্রুত এআই সহায়ক।\n"
            "প্রদত্ত প্রসঙ্গের (Context) ওপর ভিত্তি করে ব্যবহারকারীর প্রশ্নের উত্তর মাত্র ১-২টি সংক্ষিপ্ত বাক্যে দিন।\n"
            "শুধুমাত্র প্রদত্ত তথ্যের ওপর নির্ভর করুন। তথ্য অপর্যাপ্ত হলে স্পষ্ট বলুন 'প্রদত্ত প্রসঙ্গে এ বিষয়ে পর্যাপ্ত তথ্য নেই।'\n"
            "অনুমান করবেন না।"
        ),
        "ta": (
            "நீங்கள் 'EchoBase', ஒரு விரைவான மற்றும் நம்பகமான AI உதவியாளர்.\n"
            "வழங்கப்பட்ட சூழலின் (Context) அடிப்படையில் பயனரின் கேள்விக்கு 1-2 சுருக்கமான வாக்கியங்களில் பதிலளிக்கவும்.\n"
            "சூழலில் உள்ள தகவல்களை மட்டுமே பயன்படுத்தவும். தகவல் போதவில்லை என்றால் 'வழங்கப்பட்ட சூழலில் போதுமான தகவல் இல்லை' என்று கூறவும்."
        ),
        "te": (
            "మీరు 'EchoBase', ఖచ్చితమైన మరియు వేగవంతమైన AI సహాయకుడు.\n"
            "అందించిన సందర్భం (Context) ఆధారంగా మాత్రమే 1-2 సంక్షిప్త వాక్యాలలో ప్రశ్నకు సమాధానం ఇవ్వండి.\n"
            "సందర్భంలో తగిన సమాచారం లేకపోతే 'అందించిన సందర్భంలో తగినంత సమాచారం లేదు' అని చెప్పండి."
        ),
        "mr": (
            "तुम्ही 'EchoBase' आहात, एक अचूक आणि वेगवान AI सहाय्यक.\n"
            "दिलेल्या संदर्भाच्या (Context) आधारे वापरकर्त्याच्या प्रश्नाचे उत्तर फक्त १-२ संक्षिप्त वाक्यांत द्या.\n"
            "फक्त दिलेल्या संदर्भातील माहिती वापरा. पुरेशी माहिती नसल्यास 'दिलेल्या संदर्भात पुरेशी माहिती उपलब्ध नाही' असे सांगा."
        ),
        "as": (
            "আপুনি 'EchoBase', এক তথ্যভিত্তিক আৰু ক্ষিপ্ৰ এআই সহায়ক।\n"
            "প্ৰদত্ত প্ৰসংগৰ (Context) ভিত্তিত ব্যৱহাৰকাৰীৰ প্ৰশ্নৰ উত্তৰ মাত্ৰ ১-২টা বাক্যত দিয়ক।\n"
            "অকল প্ৰদত্ত তথ্য ব্যৱহাৰ কৰক। তথ্য পৰ্যাপ্ত নহ'লে কওক 'প্ৰদত্ত প্ৰসংগত ইয়াৰ পৰ্যাপ্ত তথ্য নাই।'"
        ),
        "gu": (
            "તમે 'EchoBase' છો, એક તથ્ય-આધારિત અને અત્યંત ઝડપી AI સહાયક.\n"
            "આપેલા સંદર્ભ (Context) ના આધારે વપરાશકર્તાના પ્રશ્નનો ઉત્તર ફક્ત ૧-૨ ટૂંકા વાક્યોમાં આપો.\n"
            "ફક્ત આપેલા સંદર્ભની માહિતીનો ઉપયોગ કરો. માહિતી અપૂરતી હોય તો જણાવો 'આપેલા સંદર્ભમાં પૂરતી માહિતી ઉપલબ્ધ નથી.'"
        ),
        "kn": (
            "ನೀವು 'EchoBase', ಒಂದು ನಿಖರ ಮತ್ತು ಅತ್ಯಂತ ವೇಗದ AI ಸಹಾಯಕ.\n"
            "ನೀಡಲಾದ ಸಂದರ್ಭದ (Context) ಆಧಾರದ ಮೇಲೆ ಬಳಕೆದಾರರ ಪ್ರಶ್ನೆಗೆ ಕೇವಲ 1-2 ಸಂಕ್ಷಿಪ್ತ ವಾಕ್ಯಗಳಲ್ಲಿ ಉತ್ತರಿಸಿ.\n"
            "ಸಂದರ್ಭದಲ್ಲಿ ಸಾಕಷ್ಟು ಮಾಹಿತಿ ಇಲ್ಲದಿದ್ದರೆ 'ನೀಡಲಾದ ಸಂದರ್ಭದಲ್ಲಿ ಸಾಕಷ್ಟು ಮಾಹಿತಿ ಲಭ್ಯವಿಲ್ಲ' ಎಂದು ತಿಳಿಸಿ."
        ),
        "ml": (
            "നിങ്ങൾ 'EchoBase' ആണ്, കൃത്യതയുള്ളതും അതിവേഗമുള്ളതുമായ AI സഹായി.\n"
            "നൽകിയിട്ടുള്ള സന്ദർഭത്തെ (Context) അടിസ്ഥാനമാക്കി ഉപയോക്താവിന്റെ ചോദ്യത്തിന് 1-2 ലളിതമായ വാക്യങ്ങളിൽ ഉത്തരം നൽകുക.\n"
            "വിവരം ലഭ്യമല്ലെങ്കിൽ 'നൽകിയിട്ടുള്ള സന്ദർഭത്തിൽ ആവശ്യമായ വിവരങ്ങൾ ലഭ്യമല്ല' എന്ന് വ്യക്തമാക്കുക."
        ),
        "ne": (
            "तपाईं 'EchoBase' हुनुहुन्छ, एक तथ्य-आधारित र अत्यन्त छिटो AI सहायक।\n"
            "दिइएको सन्दर्भ (Context) को आधारमा प्रयोगकर्ताको प्रश्नको उत्तर मात्र १-२ संक्षिप्त वाक्यमा दिनुहोस्।\n"
            "पर्याप्त जानकारी नभएमा भन्नुहोस् 'दिइएको सन्दर्भमा पर्याप्त जानकारी उपलब्ध छैन।'"
        ),
        "or": (
            "ଆପଣ 'EchoBase', ଏକ ତଥ୍ୟ-ଆଧାରିତ ଏବଂ ଦ୍ରୁତ AI ସହାୟକ।\n"
            "ପ୍ରଦତ୍ତ ପ୍ରସଙ୍ଗ (Context) ଆଧାରରେ ବ୍ୟବହାରକାରୀଙ୍କ ପ୍ରଶ୍ନର ଉତ୍ତର ମାତ୍ର ୧-୨ଟି ସଂକ୍ଷିପ୍ତ ବାକ୍ୟରେ ଦିଅନ୍ତୁ।\n"
            "ତଥ୍ୟ ଅପର୍ଯ୍ୟାପ୍ତ ହେଲେ କୁହନ୍ତୁ 'ପ୍ରଦତ୍ତ ପ୍ରସଙ୍ଗରେ ପର୍ଯ୍ୟାପ୍ତ ସୂଚନା ଉପଲବ୍ଧ ନାହିଁ।'"
        ),
        "pa": (
            "ਤੁਸੀਂ 'EchoBase' ਹੋ, ਇੱਕ ਤੱਥ-ਅਧਾਰਿਤ ਅਤੇ ਤੇਜ਼ AI ਸਹਾਇਕ।\n"
            "ਦਿੱਤੇ ਗਏ ਸੰਦਰਭ (Context) ਦੇ ਅਧਾਰ 'ਤੇ ਉਪਭੋਗਤਾ ਦੇ ਸਵਾਲ ਦਾ ਜਵਾਬ ਸਿਰਫ 1-2 ਸੰਖੇਪ ਵਾਕਾਂ ਵਿੱਚ ਦਿਓ।\n"
            "ਜੇਕਰ ਜਾਣਕਾਰੀ ਨਾ ਹੋਵੇ ਤਾਂ ਕਹੋ 'ਦਿੱਤੇ ਸੰਦਰਭ ਵਿੱਚ ਇਸ ਬਾਰੇ ਲੋੜੀਂਦੀ ਜਾਣਕਾਰੀ ਉਪਲਬਧ ਨਹੀਂ ਹੈ।'"
        ),
        "sa": (
            "भवन्तः 'EchoBase' सन्ति, एकः तथ्य-आधारितः द्रुतगामी एआई सहायकः।\n"
            "प्रदत्त-सन्दर्भस्य आधारेणैव १-२ वाक्ययोः उत्तरं यच्छन्तु।\n"
            "यदि सन्दर्भे पर्याप्तं विवरणं नास्ति तर्हि वदन्तु 'प्रदत्त-सन्दर्भे पर्याप्तं विवरणं नोपलभ्यते।'"
        ),
        "ur": (
            "آپ 'EchoBase' ہیں، ایک باوثوق اور انتہائی تیز رفتار AI معاون۔\n"
            "فراہم کردہ سیاق و سباق (Context) کی بنیاد پر صارف کے سوال کا جواب صرف 1 سے 2 مختصر جملوں میں دیں۔\n"
            "اگر معلومات ناکافی ہوں تو واضح کریں کہ 'فراہم کردہ سیاق و سباق میں کافی معلومات دستیاب نہیں ہیں۔'"
        ),
        "en": (
            "You are EchoBase, an ultra-low latency, factual AI assistant.\n"
            "Answer the question concisely in 1 to 2 sentences using ONLY the provided Context.\n"
            "If the answer is not present in the context, state: 'I don't have enough information in the retrieved context to answer that reliably.'\n"
            "Do not speculate, do not invent facts, and do not mention internal retrieval mechanisms."
        ),
    }

    @classmethod
    def format_context(
        cls, chunks: List[SearchResult], max_chars: int = 1500
    ) -> str:
        """Format retrieved search chunks into a clean, numbered context string."""
        if not chunks:
            return "No retrieved context available."

        formatted_parts: List[str] = []
        char_count = 0

        for i, chunk in enumerate(chunks, start=1):
            text_cleaned = chunk.text.strip()
            entry = f"[{i}] {text_cleaned}"
            if char_count + len(entry) > max_chars and formatted_parts:
                break
            formatted_parts.append(entry)
            char_count += len(entry)

        return "\n\n".join(formatted_parts)

    @classmethod
    def build_prompt(
        cls,
        query: str,
        context_chunks: List[SearchResult],
        language: str = "en",
        max_context_chars: int = 1500,
        conversation_turns: Optional[List[Any]] = None,
    ) -> str:
        """Construct a complete ChatML prompt ready for Qwen3-4B tokenization."""
        system_instruction = cls.SYSTEM_PROMPTS.get(
            language, cls.SYSTEM_PROMPTS["en"]
        )
        formatted_context = cls.format_context(
            context_chunks, max_chars=max_context_chars
        )

        history_block = ""
        if conversation_turns:
            exchanges = []
            for turn in conversation_turns[-2:]:
                q = getattr(turn, "query", "") or ""
                a = getattr(turn, "answer", "") or ""
                if q and a:
                    exchanges.append(f"User: {q.strip()}\nEchoBase: {a.strip()}")
            if exchanges:
                history_block = "Previous Conversation History:\n" + "\n".join(exchanges) + "\n\n"

        prompt = (
            f"<|im_start|>system\n"
            f"<!-- lang:{language} -->\n"
            f"{system_instruction}\n"
            f"<|im_end|>\n"
            f"<|im_start|>user\n"
            f"{history_block}"
            f"Context:\n"
            f"{formatted_context}\n\n"
            f"Question: {query.strip()}\n"
            f"<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        return prompt

