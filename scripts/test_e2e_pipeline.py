"""EchoBase End-to-End Multilingual Pipeline Test.

Simulates a real user interaction across 15 languages:
Input -> Routing -> Retrieval -> Gemini LLM -> Output
"""

import asyncio
import time
import argparse
import logging
from typing import List, Tuple

from app.core.schemas import QueryRequest
from app.orchestrator.pipeline import RAGOrchestrator
from app.retrieval.service import HybridRetrievalService
from app.indexing.vector_store import QdrantVectorStore
from app.indexing.bm25_index import BM25Index
from app.indexing.embeddings import LocalSentenceEmbedder
from app.retrieval.reranker import LocalCrossEncoderReranker
from app.llm.generator import MockLLMGenerator

# For testing, we might import GeminiLLMGenerator later once implemented
# from app.llm.generator import GeminiLLMGenerator 

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger("test_e2e_pipeline")

# 150 test queries (10 per language)
TEST_QUERIES = [
    # English
    ("en", "What is the capital of India?"),
    ("en", "How do I make chicken biryani?"),
    ("en", "Explain the theory of relativity."),
    ("en", "What are the symptoms of dengue?"),
    ("en", "Who won the 2011 cricket world cup?"),
    ("en", "What is photosynthesis?"),
    ("en", "How to file income tax return in India?"),
    ("en", "What is the distance between Earth and Moon?"),
    ("en", "Who wrote the national anthem of India?"),
    ("en", "What is machine learning?"),

    # Hindi
    ("hi", "भारत की राजधानी क्या है?"),
    ("hi", "चिकन बिरयानी कैसे बनाते हैं?"),
    ("hi", "सापेक्षता का सिद्धांत समझाएं।"),
    ("hi", "डेंगू के लक्षण क्या हैं?"),
    ("hi", "2011 का क्रिकेट विश्व कप किसने जीता?"),
    ("hi", "प्रकाश संश्लेषण क्या है?"),
    ("hi", "भारत में इनकम टैक्स रिटर्न कैसे फाइल करें?"),
    ("hi", "पृथ्वी और चंद्रमा के बीच की दूरी कितनी है?"),
    ("hi", "भारत का राष्ट्रगान किसने लिखा?"),
    ("hi", "मशीन लर्निंग क्या है?"),
    
    # Assamese
    ("as", "ভাৰতৰ ৰাজধানী কি?"),
    ("as", "চিকেন বিৰিয়ানি কেনেকৈ বনাব লাগে?"),
    ("as", "আপেক্ষিকতাবাদৰ তত্ত্বটো বুজাই দিয়ক।"),
    ("as", "ডেংগুৰ লক্ষণবোৰ কি কি?"),
    ("as", "২০১১ চনৰ ক্ৰিকেট বিশ্বকাপ কোনে জিকিছিল?"),
    ("as", "সালোকসংশ্লেষণ কি?"),
    ("as", "ভাৰতত আয়কৰ ৰিটাৰ্ণ কেনেকৈ দাখিল কৰিব?"),
    ("as", "পৃথিৱী আৰু চন্দ্ৰৰ মাজৰ দূৰত্ব কিমান?"),
    ("as", "ভাৰতৰ ৰাষ্ট্ৰীয় সংগীত কোনে লিখিছিল?"),
    ("as", "কৃত্ৰিম বুদ্ধিমত্তা কি?"),
    
    # Bengali
    ("bn", "ভারতের রাজধানী কি?"),
    ("bn", "চিকেন বিরিয়ানি কীভাবে তৈরি করবেন?"),
    ("bn", "আপেক্ষিকতার তত্ত্বটি ব্যাখ্যা করুন।"),
    ("bn", "ডেঙ্গুর লক্ষণগুলি কী কী?"),
    ("bn", "২০১১ সালের ক্রিকেট বিশ্বকাপ কে জিতেছিল?"),
    ("bn", "সালোকসংশ্লেষ কী?"),
    ("bn", "ভারতে কীভাবে আয়কর রিটার্ন দাখিল করবেন?"),
    ("bn", "পৃথিবী ও চাঁদের মধ্যে দূরত্ব কত?"),
    ("bn", "ভারতের জাতীয় সঙ্গীত কে লিখেছেন?"),
    ("bn", "মেশিন লার্নিং কী?"),
    
    # Gujarati
    ("gu", "ભારતની રાજધાની કઈ છે?"),
    ("gu", "ચિકન બિરયાની કેવી રીતે બનાવવી?"),
    ("gu", "સાપેક્ષતાનો સિદ્ધાંત સમજાવો."),
    ("gu", "ડેન્ગ્યુના લક્ષણો શું છે?"),
    ("gu", "૨૦૧૧ નો ક્રિકેટ વર્લ્ડ કપ કોણે જીત્યો?"),
    ("gu", "પ્રકાશસંશ્લેષણ એટલે શું?"),
    ("gu", "ભારતમાં ઇન્કમ ટેક્સ રિટર્ન કેવી રીતે ફાઇલ કરવું?"),
    ("gu", "પૃથ્વી અને ચંદ્ર વચ્ચેનું અંતર કેટલું છે?"),
    ("gu", "ભારતનું રાષ્ટ્રગીત કોણે લખ્યું?"),
    ("gu", "મશીન લર્નિંગ એટલે શું?"),

    # Kannada
    ("kn", "ಭಾರತದ ರಾಜಧಾನಿ ಯಾವುದು?"),
    ("kn", "ಚಿಕನ್ ಬಿರಿಯಾನಿ ಮಾಡುವುದು ಹೇಗೆ?"),
    ("kn", "ಸಾಪೇಕ್ಷತಾ ಸಿದ್ಧಾಂತವನ್ನು ವಿವರಿಸಿ."),
    ("kn", "ಡೆಂಗ್ಯೂ ಲಕ್ಷಣಗಳು ಯಾವುವು?"),
    ("kn", "2011 ರ ಕ್ರಿಕೆಟ್ ವಿಶ್ವಕಪ್ ಗೆದ್ದವರು ಯಾರು?"),
    ("kn", "ದ್ಯುತಿಸಂಶ್ಲೇಷಣೆ ಎಂದರೇನು?"),
    ("kn", "ಭಾರತದಲ್ಲಿ ಆದಾಯ ತೆರಿಗೆ ರಿಟರ್ನ್ ಸಲ್ಲಿಸುವುದು ಹೇಗೆ?"),
    ("kn", "ಭೂಮಿ ಮತ್ತು ಚಂದ್ರನ ನಡುವಿನ ಅಂತರವೆಷ್ಟು?"),
    ("kn", "ಭಾರತದ ರಾಷ್ಟ್ರಗೀತೆಯನ್ನು ಬರೆದವರು ಯಾರು?"),
    ("kn", "ಯಂತ್ರ ಕಲಿಕೆ ಎಂದರೇನು?"),

    # Malayalam
    ("ml", "ഇന്ത്യയുടെ തലസ്ഥാനം ഏതാണ്?"),
    ("ml", "ചിക്കൻ ബിരിയാണി എങ്ങനെ ഉണ്ടാക്കാം?"),
    ("ml", "ആപേക്ഷികതാ സിദ്ധാന്തം വിശദീകരിക്കുക."),
    ("ml", "ഡെങ്കിപ്പനിയുടെ ലക്ഷണങ്ങൾ എന്തൊക്കെയാണ്?"),
    ("ml", "2011 ലെ ക്രിക്കറ്റ് ലോകകപ്പ് വിജയിച്ചത് ആരാണ്?"),
    ("ml", "പ്രകാശസംശ്ലേഷണം എന്നാൽ എന്ത്?"),
    ("ml", "ഇന്ത്യയിൽ ഇൻകം ടാക്സ് റിട്ടേൺ എങ്ങനെ ഫയൽ ചെയ്യാം?"),
    ("ml", "ഭൂമിയും ചന്ദ്രനും തമ്മിലുള്ള അകലം എത്രയാണ്?"),
    ("ml", "ഇന്ത്യയുടെ ദേശീയഗാനം എഴുതിയത് ആരാണ്?"),
    ("ml", "മെഷീൻ ലേണിംഗ് എന്നാൽ എന്ത്?"),

    # Marathi
    ("mr", "भारताची राजधानी कोणती आहे?"),
    ("mr", "चिकन बिर्याणी कशी बनवतात?"),
    ("mr", "सापेक्षतेचा सिद्धांत स्पष्ट करा."),
    ("mr", "डेंग्यूची लक्षणे कोणती आहेत?"),
    ("mr", "२०११ चा क्रिकेट विश्वचषक कोणी जिंकला?"),
    ("mr", "प्रकाशसंश्लेषण म्हणजे काय?"),
    ("mr", "भारतात इन्कम टॅक्स रिटर्न कसे फाइल करावे?"),
    ("mr", "पृथ्वी आणि चंद्रामधील अंतर किती आहे?"),
    ("mr", "भारताचे राष्ट्रगीत कोणी लिहिले?"),
    ("mr", "मशीन लर्निंग म्हणजे काय?"),

    # Nepali
    ("ne", "भारतको राजधानी कुन हो?"),
    ("ne", "चिकन बिरयानी कसरी बनाउने?"),
    ("ne", "सापेक्षताको सिद्धान्त व्याख्या गर्नुहोस्।"),
    ("ne", "डेंगुको लक्षणहरू के-के हुन्?"),
    ("ne", "सन् २०११ को क्रिकेट विश्वकप कसले जित्यो?"),
    ("ne", "प्रकाश संश्लेषण भनेको के हो?"),
    ("ne", "भारतमा आयकर रिटर्न कसरी फाइल गर्ने?"),
    ("ne", "पृथ्वी र चन्द्रमा बीचको दूरी कति छ?"),
    ("ne", "भारतको राष्ट्रिय गान कसले लेखेको हो?"),
    ("ne", "मेसिन लर्निङ भनेको के हो?"),

    # Odia
    ("or", "ଭାରତର ରାଜଧାନୀ କ'ଣ?"),
    ("or", "ଚିକେନ ବିରିୟାନି କିପରି ପ୍ରସ୍ତୁତ କରିବେ?"),
    ("or", "ଆପେକ୍ଷିକତା ତତ୍ତ୍ୱ ବିଷୟରେ ବୁଝାନ୍ତୁ।"),
    ("or", "ଡେଙ୍ଗୁର ଲକ୍ଷଣଗୁଡ଼ିକ କ'ଣ?"),
    ("or", "୨୦୧୧ କ୍ରିକେଟ ବିଶ୍ୱକପ କିଏ ଜିତିଥିଲା?"),
    ("or", "ଆଲୋକଶ୍ଳେଷଣ କ'ଣ?"),
    ("or", "ଭାରତରେ ଆୟକର ରିଟର୍ଣ୍ଣ କିପରି ଦାଖଲ କରିବେ?"),
    ("or", "ପୃଥିବୀ ଏବଂ ଚନ୍ଦ୍ର ମଧ୍ୟରେ ଦୂରତା କେତେ?"),
    ("or", "ଭାରତର ଜାତୀୟ ସଂଗୀତ କିଏ ଲେଖିଛନ୍ତି?"),
    ("or", "ମେସିନ ଲର୍ଣ୍ଣିଂ କ'ଣ?"),

    # Punjabi
    ("pa", "ਭਾਰਤ ਦੀ ਰਾਜਧਾਨੀ ਕਿਹੜੀ ਹੈ?"),
    ("pa", "ਚਿਕਨ ਬਿਰਯਾਨੀ ਕਿਵੇਂ ਬਣਾਈਏ?"),
    ("pa", "ਸਾਪੇਖਤਾ ਦੇ ਸਿਧਾਂਤ ਦੀ ਵਿਆਖਿਆ ਕਰੋ।"),
    ("pa", "ਡെങ്കੂ ਦੇ ਲੱਛਣ ਕੀ ਹਨ?"),
    ("pa", "2011 ਦਾ ਕ੍ਰਿਕਟ ਵਿਸ਼ਵ ਕੱਪ ਕਿਸਨੇ ਜਿੱਤਿਆ?"),
    ("pa", "ਪ੍ਰਕਾਸ਼ ਸੰਸ਼ਲੇਸ਼ਣ ਕੀ ਹੈ?"),
    ("pa", "ਭਾਰਤ ਵਿੱਚ ਇਨਕਮ ਟੈਕਸ ਰਿਟਰਨ ਕਿਵੇਂ ਫਾਈਲ ਕਰੀਏ?"),
    ("pa", "ਧਰਤੀ ਅਤੇ ਚੰਦਰਮਾ ਵਿਚਕਾਰ ਕਿੰਨੀ ਦੂਰੀ ਹੈ?"),
    ("pa", "ਭਾਰਤ ਦਾ ਰਾਸ਼ਟਰੀ ਗੀਤ ਕਿਸਨੇ ਲਿਖਿਆ?"),
    ("pa", "ਮਸ਼ੀਨ ਲਰਨਿੰਗ ਕੀ ਹੈ?"),

    # Sanskrit
    ("sa", "भारतस्य राजधानी का अस्ति?"),
    ("sa", "चिकन बिरयानी कथं पचनीयम्?"),
    ("sa", "सापेक्षतासिद्धान्तं विशदीकुरुत।"),
    ("sa", "डेङ्गू-ज्वरस्य लक्षणानि कानि?"),
    ("sa", "२०११ तमे वर्षे क्रिकेट-विश्वचषकं केन विजितम्?"),
    ("sa", "प्रकाशसंश्लेषणं किम्?"),
    ("sa", "भारते आयकर-प्रत्यावर्तनं कथं करणीयम्?"),
    ("sa", "पृथिवीचन्द्रयोः मध्ये कियत् दूरम् अस्ति?"),
    ("sa", "भारतस्य राष्ट्रगानं केन रचितम्?"),
    ("sa", "यन्त्र-अधिगमः किम्?"),

    # Tamil
    ("ta", "இந்தியாவின் தலைநகரம் எது?"),
    ("ta", "சிக்கன் பிரியாணி எப்படி செய்வது?"),
    ("ta", "சார்பியல் கோட்பாட்டை விளக்குக."),
    ("ta", "டெங்குவின் அறிகுறிகள் என்ன?"),
    ("ta", "2011 கிரிக்கெட் உலகக் கோப்பையை வென்றது யார்?"),
    ("ta", "ஒளிச்சேர்க்கை என்றால் என்ன?"),
    ("ta", "இந்தியாவில் வருமான வரி கணக்கை எவ்வாறு தாக்கல் செய்வது?"),
    ("ta", "பூமிக்கும் சந்திரனுக்கும் இடையிலான தூரம் என்ன?"),
    ("ta", "இந்தியாவின் தேசிய கீதத்தை எழுதியவர் யார்?"),
    ("ta", "இயந்திர கற்றல் என்றால் என்ன?"),

    # Telugu
    ("te", "భారతదేశ రాజధాని ఏది?"),
    ("te", "చికెన్ బిర్యానీ ఎలా చేయాలి?"),
    ("te", "సాపేక్షతా సిద్ధాంతాన్ని వివరించండి."),
    ("te", "డెంగ్యూ లక్షణాలు ఏమిటి?"),
    ("te", "2011 క్రికెట్ ప్రపంచ కప్ ఎవరు గెలిచారు?"),
    ("te", "కిరణజన్య సంయోగక్రియ అంటే ఏమిటి?"),
    ("te", "భారతదేశంలో ఆదాయపు పన్ను రిటర్న్ ఎలా ఫైల్ చేయాలి?"),
    ("te", "భూమికి మరియు చంద్రునికి మధ్య ఉన్న దూరం ఎంత?"),
    ("te", "భారత జాతీయ గీతాన్ని ఎవరు రాశారు?"),
    ("te", "మెషిన్ లెర్నింగ్ అంటే ఏమిటి?"),

    # Urdu
    ("ur", "بھارت کا دارالحکومت کیا ہے؟"),
    ("ur", "چکن بریانی کیسے بنائیں؟"),
    ("ur", "نظریہ اضافیت کی وضاحت کریں۔"),
    ("ur", "ڈینگی کی علامات کیا ہیں؟"),
    ("ur", "2011 کا کرکٹ ورلڈ کپ کس نے جیتا؟"),
    ("ur", "ضیائی تالیف کیا ہے؟"),
    ("ur", "بھارت میں انکم ٹیکس ریٹرن کیسے فائل کریں؟"),
    ("ur", "زمین اور چاند کے درمیان کتنا فاصلہ ہے؟"),
    ("ur", "بھارت کا قومی ترانہ کس نے لکھا؟"),
    ("ur", "مشین لرننگ کیا ہے؟")
]

async def initialize_orchestrator() -> RAGOrchestrator:
    logger.info("Initializing RAG Orchestrator...")
    
    # Initialize components
    embedder = LocalSentenceEmbedder()
    vector_store = QdrantVectorStore()
    bm25 = BM25Index()
    reranker = LocalCrossEncoderReranker()
    
    from app.llm.gemini_generator import GeminiLLMGenerator
    generator = GeminiLLMGenerator()
    
    retrieval_svc = HybridRetrievalService(
        embedder=embedder,
        vector_store=vector_store,
        lexical_index=bm25,
        reranker=reranker,
    )
    
    orchestrator = RAGOrchestrator(
        retrieval_service=retrieval_svc,
        generator=generator,
    )
    
    logger.info("Orchestrator initialized successfully.")
    return orchestrator

async def run_e2e_test():
    orchestrator = await initialize_orchestrator()
    logger.info(f"Starting E2E test with {len(TEST_QUERIES)} queries across 15 languages.")
    
    results = {
        "success": 0,
        "no_result": 0,
        "failed": 0,
        "language_bleed": 0
    }
    
    start_time = time.time()
    
    for i, (lang, query) in enumerate(TEST_QUERIES):
        logger.info(f"[{i+1}/{len(TEST_QUERIES)}] Query [{lang}]: {query}")
        req = QueryRequest(query=query, language=lang, top_k=3)
        
        try:
            resp = await orchestrator.query(req)
            
            # Check for language bleed
            bleed = False
            for chunk in resp.retrieved_chunks:
                if chunk.metadata.language != lang:
                    logger.error(f"LANGUAGE BLEED DETECTED! Expected {lang}, got {chunk.metadata.language} for query '{query}'")
                    bleed = True
                    results["language_bleed"] += 1
                    break
                    
            if not bleed:
                if resp.status == "success":
                    results["success"] += 1
                    logger.info(f"  -> SUCCESS (Grounded: {resp.grounding.is_grounded})")
                elif resp.status == "no_result":
                    results["no_result"] += 1
                    logger.info(f"  -> NO RESULT")
                else:
                    results["failed"] += 1
                    logger.warning(f"  -> UNKNOWN STATUS: {resp.status}")
                    
        except Exception as e:
            logger.error(f"  -> FAILED with exception: {e}")
            results["failed"] += 1

    duration = time.time() - start_time
    logger.info(f"E2E Test completed in {duration:.2f} seconds.")
    logger.info(f"Results: {results}")

if __name__ == "__main__":
    asyncio.run(run_e2e_test())
