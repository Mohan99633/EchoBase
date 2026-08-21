"""EchoBase Production-Grade Dataset Ingestion Engine for AI4Bharat/MSMARCO-XI."""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from app.core.config import get_settings
from app.core.schemas import DocumentChunk
from app.data.chunker import IndicChunker
from app.data.cleaner import Deduplicator, TextCleaner
from app.data.storage import ChunkStorage

logger = logging.getLogger(__name__)

# Official Parquet Split Mapping for AI4Bharat/MSMARCO-XI
PARQUET_SPLITS = {
    "as": {"train": "train/asmtrain.parquet", "val": "validation/asmval.parquet"},
    "bn": {"train": "train/bentrain.parquet", "val": "validation/benval.parquet"},
    "gu": {"train": "train/gujtrain.parquet", "val": "validation/gujval.parquet"},
    "hi": {"train": "train/hintrain.parquet", "val": "validation/hinval.parquet"},
    "kn": {"train": "train/kantrain.parquet", "val": "validation/kanval.parquet"},
    "ml": {"train": "train/maltrain.parquet", "val": "validation/malval.parquet"},
    "mr": {"train": "train/martrain.parquet", "val": "validation/marval.parquet"},
    "ne": {"train": "train/neptrain.parquet", "val": "validation/nepval.parquet"},
    "or": {"train": "train/oritrain.parquet", "val": "validation/orival.parquet"},
    "pa": {"train": "train/pantrain.parquet", "val": "validation/panval.parquet"},
    "sa": {"train": "train/santrain.parquet", "val": "validation/sanval.parquet"},
    "ta": {"train": "train/tamtrain.parquet", "val": "validation/tamval.parquet"},
    "te": {"train": "validation/telval.parquet", "val": "validation/telval.parquet"},
    "ur": {"train": "train/urdtrain.parquet", "val": "validation/urdval.parquet"},
    "en": {"train": "train/hintrain.parquet", "val": "validation/hinval.parquet"},
}


class MSMARCOIngestionManager:
    """Production-grade streaming ingestion, deduplication, quality-filtering, and chunking."""

    def __init__(self, chunker: Optional[IndicChunker] = None, deduplicator: Optional[Deduplicator] = None):
        self.settings = get_settings()
        self.chunker = chunker or IndicChunker()
        self.deduplicator = deduplicator or Deduplicator()

    def get_bundled_sample_corpus(self, language: str = "hi") -> List[Dict[str, Any]]:
        """High-quality bundled bilingual & Indic test corpus across domains for offline execution."""
        samples_hi = [
            {"doc_id": "msmarco_hi_001", "title": "भारत की राजधानी", "text": "नई दिल्ली भारत की आधिकारिक राजधानी और केंद्र शासित प्रदेश है। यह भारत सरकार के तीनों अंगों: कार्यपालिका, विधायिका और न्यायपालिका का केंद्र है। राष्ट्रपति भवन, संसद भवन और सर्वोच्च न्यायालय यहीं स्थित हैं।", "language": "hi", "query": "भारत की राजधानी क्या है?"},
            {"doc_id": "msmarco_hi_002", "title": "ताजमहल का इतिहास", "text": "ताजमहल भारत के आगरा शहर में यमुना नदी के तट पर स्थित एक विश्व धरोहर स्थल है। इसे मुगल सम्राट शाहजहाँ ने अपनी प्रिय पत्नी मुमताज़ महल की याद में 1632 में बनवाना शुरू किया था। यह सफेद संगमरमर से बना एक उत्कृष्ट स्थापत्य स्मारक है।", "language": "hi", "query": "ताजमहल किसने और क्यों बनवाया था?"},
            {"doc_id": "msmarco_hi_003", "title": "सौर मंडल और सूर्य", "text": "सूर्य हमारे सौर मंडल के केंद्र में स्थित एक तारा है। यह अत्यधिक गर्म प्लाज्मा से बना है और सौर मंडल के कुल द्रव्यमान का लगभग 99.86% हिस्सा धारण करता है। पृथ्वी सहित सभी आठ ग्रह सूर्य की परिक्रमा करते हैं। सूर्य से पृथ्वी तक प्रकाश पहुँचने में लगभग 8 मिनट 20 सेकंड का समय लगता है।", "language": "hi", "query": "सूर्य से पृथ्वी तक प्रकाश आने में कितना समय लगता है?"},
            {"doc_id": "msmarco_hi_004", "title": "कंप्यूटर प्रोग्रामिंग भाषाएँ", "text": "पायथन (Python) एक उच्च-स्तरीय और अत्यधिक लोकप्रिय प्रोग्रामिंग भाषा है। इसे गुइडो वैन रोसुम द्वारा 1991 में विकसित किया गया था। पायथन की पठनीयता और व्यापक पुस्तकालयों के कारण इसका उपयोग डेटा विज्ञान, कृत्रिम बुद्धिमत्ता (AI), और वेब विकास में बड़े पैमाने पर होता है।", "language": "hi", "query": "पायथन भाषा का आविष्कार किसने किया?"},
            {"doc_id": "msmarco_hi_005", "title": "हिमालय पर्वतमाला", "text": "हिमालय एशिया में स्थित एक पर्वत शृंखला है जो भारतीय उपमहाद्वीप को तिब्बती पठार से अलग करती है। माउंट एवरेस्ट हिमालय की और दुनिया की सबसे ऊँची चोटी है, जिसकी ऊँचाई 8,848.86 मीटर है। गंगा, सिंधु और ब्रह्मपुत्र जैसी प्रमुख नदियाँ हिमालय से निकलती हैं।", "language": "hi", "query": "दुनिया की सबसे ऊँची पर्वत चोटी कौन सी है?"},
        ]

        samples_bn = [
            {"doc_id": "msmarco_bn_001", "title": "পশ্চিমবঙ্গের রাজধানী", "text": "কলকাতা ভারতের পশ্চিমবঙ্গ রাজ্যের রাজধানী। এটি পূর্ব ভারতের প্রধান শিক্ষা ও সাংস্কৃতিক কেন্দ্র। হুগলি নদীর পূর্ব তীরে এই ঐতিহাসিক শহরটি অবস্থিত।", "language": "bn", "query": "পশ্চিমবঙ্গের রাজধানী কোনটি?"},
            {"doc_id": "msmarco_bn_002", "title": "রবীন্দ্রনাথ ঠাকুর", "text": "রবীন্দ্রনাথ ঠাকুর ছিলেন একজন বিশ্বখ্যাত বাঙালি কবি, সাহিত্যিক ও দার্শনিক। ১৯১৩ সালে গীতাঞ্জলি কাব্যগ্রন্থের জন্য তিনি সাহিত্যে নোবেল পুরস্কার লাভ করেন। তিনিই প্রথম অ-ইউরোপীয় যিনি এই সম্মান পেয়েছিলেন।", "language": "bn", "query": "রবীন্দ্রনাথ ঠাকুর কত সালে নোবেল পুরস্কার পান?"},
            {"doc_id": "msmarco_bn_003", "title": "তাজমহল", "text": "তাজমহল ভারতের আগ্রায় অবস্থিত এবং এটি মুঘল সম্রাট শাহজাহান তাঁর স্ত্রী মমতাজ মহলের স্মরণে ১৬৩২ সালে নির্মাণ করেছিলেন। এটি যমুনা নদীর তীরে অবস্থিত একটি বিশ্ব ঐতিহ্যবাহী স্মৃতিস্তম্ভ।", "language": "bn", "query": "তাজমহল কে তৈরি করেছিলেন?"},
            {"doc_id": "msmarco_bn_004", "title": "হিমালয়ের শৃঙ্গ", "text": "হিমালয় পর্বতমালা এশিয়ার একটি সুবিশাল পর্বতমালা। মাউন্ট এভারেস্ট হিমালয়ের এবং বিশ্বের সর্বোচ্চ শৃঙ্গ, যার উচ্চতা ৮,৮৪৮.৮৬ মিটার।", "language": "bn", "query": "হিমালয়ের সর্বোচ্চ শৃঙ্গ কোনটি?"},
        ]

        samples_en = [
            {"doc_id": "msmarco_en_001", "title": "Capital of India", "text": "New Delhi is the official capital and union territory of India. It serves as the center for the executive, legislative, and judiciary branches of the Government of India.", "language": "en", "query": "What is the capital of India?"},
            {"doc_id": "msmarco_en_002", "title": "Taj Mahal History", "text": "The Taj Mahal is an ivory-white marble mausoleum on the right bank of the river Yamuna in Agra, India. It was commissioned in 1632 by the Mughal emperor Shah Jahan to house the tomb of his favourite wife, Mumtaz Mahal.", "language": "en", "query": "Who built the Taj Mahal and why?"},
            {"doc_id": "msmarco_en_003", "title": "Speed of Light", "text": "The speed of light in vacuum is exactly 299,792,458 meters per second (approximately 300,000 km/s). It is denoted by the letter c and is a universal physical constant fundamental in physics and Einstein's theory of relativity.", "language": "en", "query": "What is the speed of light in vacuum?"},
            {"doc_id": "msmarco_en_004", "title": "Photosynthesis", "text": "Photosynthesis is the biological process by which green plants, algae, and certain bacteria convert light energy into chemical energy in the form of glucose. It requires sunlight, carbon dioxide, and water, producing oxygen as a vital byproduct.", "language": "en", "query": "What are the primary inputs and outputs of photosynthesis?"},
        ]

        samples_ta = [
            {"doc_id": "msmarco_ta_001", "title": "இந்தியாவின் தலைநகரம்", "text": "புது தில்லி இந்தியாவின் அதிகாரப்பூர்வ தலைநகரமும் யூனியன் பிரதேசமும் ஆகும். இந்திய அரசின் நிர்வாகம், நாடாளுமன்றம் மற்றும் உச்ச நீதிமன்றம் இங்கு அமைந்துள்ளன.", "language": "ta", "query": "இந்தியாவின் தலைநகரம் எது?"},
            {"doc_id": "msmarco_ta_002", "title": "தாஜ்மஹால் வரலாறு", "text": "தாஜ்மஹால் இந்தியாவின் ஆக்ரா நகரில் யமுனை நதிக்கரையில் அமைந்துள்ள உலகப் புகழ்பெற்ற நினைவுச் சின்னமாகும். இதனை முகலாயப் பேரரசர் ஷாஜகான் தனது மனைவி மும்தாஜின் நினைவாக 1632 இல் கட்டினார்.", "language": "ta", "query": "தாஜ்மஹால் யாரால் கட்டப்பட்டது?"},
            {"doc_id": "msmarco_ta_003", "title": "சூரிய குடும்பம் மற்றும் சூரியன்", "text": "சூரியன் நமது சூரிய குடும்பத்தின் மையத்தில் அமைந்துள்ள ஒரு நட்சத்திரமாகும். சூரியனிலிருந்து பூமிக்கு ஒளி வந்து சேர சுமார் 8 நிமிடங்கள் 20 வினாடிகள் ஆகின்றன.", "language": "ta", "query": "சூரியனிலிருந்து பூமிக்கு ஒளி வர எவ்வளவு நேரம் ஆகும்?"},
        ]

        samples_te = [
            {"doc_id": "msmarco_te_001", "title": "భారతదేశ రాజధాని", "text": "న్యూఢిల్లీ భారతదేశ అధికారిక రాజధాని మరియు కేంద్రపాలిత ప్రాంతం. భారత ప్రభుత్వ కార్యనిర్వాహక, శాసన మరియు న్యాయ వ్యవస్థల ప్రధాన కేంద్రం ఇక్కడే ఉంది.", "language": "te", "query": "భారతదేశ రాజధాని ఏమిటి?"},
            {"doc_id": "msmarco_te_002", "title": "తాజ్ మహల్ చరిత్ర", "text": "తాజ్ మహల్ భారతదేశంలోని ఆగ్రా నగరంలో యమునా నది ఒడ్డున ఉన్న ప్రపంచ ప్రసిద్ధ కట్టడం. దీనిని మొఘల్ చక్రవర్తి షాజహాన్ తన ప్రియమైన భార్య ముంతాజ్ జ్ఞాపకార్థం 1632 లో నిర్మించాడు.", "language": "te", "query": "తాజ్ మహల్ ఎవరు నిర్మించారు?"},
            {"doc_id": "msmarco_te_003", "title": "సూర్యుడు మరియు కాంతి", "text": "సూర్యుడు మన సౌర వ్యవస్థకు కేంద్రంలో ఉన్న నక్షత్రం. సూర్యుడి నుండి కాంతి భూమిని చేరుకోవడానికి సుమారు 8 నిమిషాల 20 సెకన్ల సమయం పడుతుంది.", "language": "te", "query": "సూర్యుడి కాంతి భూమికి చేరడానికి ఎంత సమయం పడుతుంది?"},
        ]

        samples_mr = [
            {"doc_id": "msmarco_mr_001", "title": "भारताची राजधानी", "text": "नवी दिल्ली ही भारताची अधिकृत राजधानी आणि केंद्रशासित प्रदेश आहे. येथे भारताची संसद, राष्ट्रपती भवन आणि सर्वोच्च न्यायालय स्थित आहे.", "language": "mr", "query": "भारताची राजधानी कोणती आहे?"},
            {"doc_id": "msmarco_mr_002", "title": "ताजमहाल इतिहास", "text": "ताजमहाल हा आग्रा शहरात यमुना नदीच्या काठावर स्थित पांढऱ्या संगमरवराचा भव्य महाल आहे. हा महाल मुघल सम्राट शाहजहानने आपली पत्नी मुमताज हिच्या स्मरणार्थ १६३२ मध्ये बांधला.", "language": "mr", "query": "ताजमहाल कोणी बांधला?"},
            {"doc_id": "msmarco_mr_003", "title": "सूर्य आणि सौरमाला", "text": "सूर्य हा आपल्या सौरमालेच्या केंद्रस्थानी असलेला तारा आहे. सूर्याचा प्रकाश पृथ्वीपर्यंत पोहोचण्यासाठी सुमारे ८ मिनिटे २० सेकंदांचा वेळ लागतो.", "language": "mr", "query": "सूर्याचा प्रकाश पृथ्वीपर्यंत पोहोचण्यास किती वेळ लागतो?"},
        ]

        samples_as = [
            {"doc_id": "msmarco_as_001", "title": "অসমৰ ৰাজধানী", "text": "দিছপুৰ হৈছে ভাৰতৰ অসম ৰাজ্যৰ ৰাজধানী। গুৱাহাটী মহানগৰীৰ ভিতৰত দিছপুৰ অৱস্থিত আৰু ই ৰাজ্যখনৰ প্ৰশাসনিক কেন্দ্ৰ।", "language": "as", "query": "অসমৰ ৰাজধানী কি?"},
            {"doc_id": "msmarco_as_002", "title": "কাজিৰঙা ৰাষ্ট্ৰীয় উদ্যান", "text": "কাজিৰঙা ৰাষ্ট্ৰীয় উদ্যান অসমৰ এক বিখ্যাত বিশ্ব ঐতিহ্য ক্ষেত্ৰ। ই পৃথিৱীৰ এশিঙীয়া গঁড়ৰ অন্যতম প্ৰধান বাসস্থান আৰু জৈৱ বৈচিত্ৰ্যৰ বাবে জনাজাত।", "language": "as", "query": "কাজিৰঙা ৰাষ্ট্ৰীয় উদ্যান কিহৰ বাবে বিখ্যাত?"},
            {"doc_id": "msmarco_as_003", "title": "ব্ৰহ্মপুত্ৰ নদী", "text": "ব্ৰহ্মপুত্ৰ হৈছে অসম আৰু উত্তৰ-পূব ভাৰতৰ প্ৰধান আৰু পৱিত্ৰ নদী। ই তিব্বতৰ পৰা ওলাই অসমৰ মাজেৰে বৈ গৈ বংগোপসাগৰত পৰিছে।", "language": "as", "query": "অসমৰ প্ৰধান নদী কোনখন?"},
        ]

        samples_gu = [
            {"doc_id": "msmarco_gu_001", "title": "ગુજરાતની રાજધાની", "text": "ગાંધીનગર ગુજરાત રાજ્યનું પાટનગર છે. તે સાબરમતી નદીના કિનારે આવેલું છે અને તેનું નામ રાષ્ટ્રપિતા મહાત્મા ગાંધીના નામ પરથી રાખવામાં આવ્યું છે.", "language": "gu", "query": "ગુજરાતની રાજધાની કઈ છે?"},
            {"doc_id": "msmarco_gu_002", "title": "સ્ટેચ્યુ ઓફ યુનિટી", "text": "સ્ટેચ્યુ ઓફ યુનિટી સરદાર વલ્લભભાઈ પટેલની ૧૮૨ મીટર ઊંચી પ્રતિમા છે, જે ગુજરાતના નર્મદા જિલ્લામાં કેવડિયા ખાતે આવેલી છે અને વિશ્વની સૌથી ઊંચી પ્રતિમા છે.", "language": "gu", "query": "સ્ટેચ્યુ ઓફ યુનિટી ક્યાં આવેલું છે?"},
            {"doc_id": "msmarco_gu_003", "title": "ગીર રાષ્ટ્રીય ઉદ્યાન", "text": "ગીર રાષ્ટ્રીય ઉદ્યાન એશિયાઈ સિંહોનું એકમાત્ર કુદરતી નિવાસસ્થાન છે, જે ગુજરાતના સૌરાષ્ટ્ર વિસ્તારમાં આવેલું છે.", "language": "gu", "query": "ગીરનું જંગલ શાના માટે પ્રખ્યાત છે?"},
        ]

        samples_kn = [
            {"doc_id": "msmarco_kn_001", "title": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ", "text": "ಬೆಂಗಳೂರು ಕರ್ನಾಟಕ ರಾಜ್ಯದ ರಾಜಧಾನಿ ಮತ್ತು ಭಾರತದ ಸಿಲಿಕಾನ್ ವ್ಯಾಲಿ ಹಾಗೂ ಪ್ರಮುಖ ತಂತ್ರಜ್ಞಾನ ಕೇಂದ್ರ ಎಂದು ಪ್ರಸಿದ್ಧವಾಗಿದೆ.", "language": "kn", "query": "ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ ಯಾವುದು?"},
            {"doc_id": "msmarco_kn_002", "title": "ಹಂಪಿ ಇತಿಹಾಸ", "text": "ಹಂಪಿ ವಿಜಯನಗರ ಸಾಮ್ರಾಜ್ಯದ ಐತಿಹಾಸಿಕ ರಾಜಧಾನಿ ಮತ್ತು ಯುನೆಸ್ಕೋ ವಿಶ್ವ ಪರಂಪರೆಯ ತಾಣವಾಗಿದೆ. ಇದು ತುಂಗಭದ್ರಾ ನದಿಯ ತೀರದಲ್ಲಿ ನೆಲೆಸಿದೆ.", "language": "kn", "query": "ಹಂಪಿ ಯಾವ ನದಿಯ ತೀರದಲ್ಲಿದೆ?"},
        ]

        samples_ml = [
            {"doc_id": "msmarco_ml_001", "title": "കേരളത്തിന്റെ തലസ്ഥാനം", "text": "തിരുവനന്തപുരം കേരള സംസ്ഥാനത്തിന്റെ തലസ്ഥാന നഗരമാണ്. ചരിത്രപ്രസിദ്ധമായ ശ്രീപത്മനാഭസ്വാമി ക്ഷേത്രം ഇവിടെയാണ് സ്ഥിതി ചെയ്യുന്നത്.", "language": "ml", "query": "കേരളത്തിന്റെ തലസ്ഥാനം ഏതാണ്?"},
            {"doc_id": "msmarco_ml_002", "title": "കഥകളി കലാരൂപം", "text": "കഥകളി കേരളത്തിന്റെ പരമ്പരാഗത ശാസ്ത്രീയ നൃത്തരൂപമാണ്. ഇത് അഭിനയം, നൃത്തം, സംഗീതം, വേഷവിധാനം എന്നിവയുടെ സമ്പൂർണ്ണ സമന്വയമാണ്.", "language": "ml", "query": "കേരളത്തിന്റെ ശാസ്ത്രീയ നൃത്തരൂപം ഏതാണ്?"},
        ]

        samples_ne = [
            {"doc_id": "msmarco_ne_001", "title": "नेपालको राजधानी", "text": "काठमाडौँ नेपालको राजधानी र सबैभन्दा ठूलो ऐतिहासिक सहर हो। यो काठमाडौँ उपत्यकामा अवस्थित छ।", "language": "ne", "query": "नेपालको राजधानी कुन हो?"},
            {"doc_id": "msmarco_ne_002", "title": "सगरमाथा", "text": "सगरमाथा (माउन्ट एभरेस्ट) विश्वको सर्वोच्च शिखर हो जसको उचाइ ८,८४८.८६ मिटर छ। यो नेपालको सोलुखुम्बु जिल्लामा हिमालय पर्वतमालामा पर्छ।", "language": "ne", "query": "विश्वको सर्वोच्च शिखर कुन हो?"},
        ]

        samples_or = [
            {"doc_id": "msmarco_or_001", "title": "ଓଡ଼ିଶାର ରାଜଧାନୀ", "text": "ଭୁବନେଶ୍ୱର ଓଡ଼ିଶାର ରାଜଧାନୀ ଏବଂ ଏହାକୁ ମନ୍ଦିរମାଳିନୀ ନଗରୀ ବୋଲି କୁହାଯାଏ। ଏଠାରେ ପ୍ରସିଦ୍ଧ ଲିଙ୍ଗରାଜ ମନ୍ଦିର ଅବସ୍ଥିତ।", "language": "or", "query": "ଓଡ଼ିଶାର ରାଜଧାନୀ କଣ?"},
            {"doc_id": "msmarco_or_002", "title": "କୋଣାର୍କ ସୂର୍ଯ୍ୟ ମନ୍ଦିର", "text": "କୋଣାର୍କ ସୂର୍ଯ୍ୟ ମନ୍ଦିର ଓଡ଼ିଶାର ପୁରୀ ଜିଲ୍ଲାରେ ଅବସ୍ଥିତ ଏକ ବିଶ୍ୱ ଐତିହ୍ୟ ସ୍ଥଳ। ଏହାକୁ ରାଜା ନରସିଂହ ଦେବ ପ୍ରଥମ ୧୩ଶ ଶତାବ୍ଦୀରେ ନିର୍ମାଣ କରିଥିଲେ।", "language": "or", "query": "କୋଣାର୍କ ସୂର୍ଯ୍ୟ ମନ୍ଦିର କିଏ ନିର୍ମାଣ କରିଥିଲେ?"},
        ]

        samples_pa = [
            {"doc_id": "msmarco_pa_001", "title": "ਪੰਜਾਬ ਦੀ ਰਾਜਧਾਨੀ", "text": "ਚੰਡੀਗੜ੍ਹ ਪੰਜਾਬ ਅਤੇ ਹਰਿਆਣਾ ਦੀ ਸਾਂਝੀ ਰਾਜਧਾਨੀ ਅਤੇ ਭਾਰਤ ਦਾ ਇੱਕ ਸੁੰਦਰ ਕੇਂਦਰ ਸ਼ਾਸਿਤ ਪ੍ਰਦੇਸ਼ ਹੈ।", "language": "pa", "query": "ਪੰਜਾਬ ਦੀ ਰਾਜਧਾਨੀ ਕਿਹੜੀ ਹੈ?"},
            {"doc_id": "msmarco_pa_002", "title": "ਸ੍ਰੀ ਹਰਿਮੰਦਰ ਸਾਹਿਬ", "text": "ਸ੍ਰੀ ਹਰਿਮੰਦਰ ਸਾਹਿਬ (ਗੋਲਡਨ ਟੈਂਪਲ) ਅੰਮ੍ਰਿਤਸਰ ਵਿਖੇ ਸਥਿਤ ਸਿੱਖ ਧਰਮ ਦਾ ਸਭ ਤੋਂ ਪਵਿੱਤਰ ਅਤੇ ਇਤਿਹਾਸਕ ਅਸਥਾਨ ਹੈ।", "language": "pa", "query": "ਗੋਲਡਨ ਟੈਂਪਲ ਕਿੱਥੇ ਸਥਿਤ ਹੈ?"},
        ]

        samples_sa = [
            {"doc_id": "msmarco_sa_001", "title": "भारतस्य राजधानी", "text": "नवदेहली भारतस्य आधिकारिकराजधानी अस्ति। अत्र भारतसर्वकारस्य सर्वे प्रमुखाङ्गानि राष्ट्रपतिभवनं संसद्भवनं च स्थितानि सन्ति।", "language": "sa", "query": "भारतस्य राजधानी का अस्ति?"},
            {"doc_id": "msmarco_sa_002", "title": "सूर्यप्रकाशस्य समयः", "text": "सूर्यः सौरमण्डलस्य केन्द्रस्थः तारा अस्ति। सूर्यप्रकाशात् पृथिवीं प्राप्तुं प्रायः अष्टनिमेषाः विंशतिः क्षणाः (८ निमेषाः २० क्षणाः) च भवन्ति।", "language": "sa", "query": "सूर्यप्रकाशः पृथिवीं प्राप्तुं कियत् समयं स्वीकरोति?"},
        ]

        samples_ur = [
            {"doc_id": "msmarco_ur_001", "title": "ہندوستان کا دارالحکومت", "text": "نئی دہلی ہندوستان کا سرکاری دارالحکومت اور وفاقی علاقہ ہے۔ یہاں پارلیمنٹ ہاؤس، راشٹرپتی بھون اور سپریم کورٹ واقع ہیں۔", "language": "ur", "query": "ہندوستان کا دارالحکومت کیا ہے؟"},
            {"doc_id": "msmarco_ur_002", "title": "تاج محل کی تاریخ", "text": "تاج محل آگرہ میں دریائے جمنا کے کنارے واقع ہے۔ اسے مغل شہنشاہ شاہ جہاں نے اپنی اہلیہ ممتاز محل کی یاد میں ۱۶۳۲ء میں بنوایا تھا۔", "language": "ur", "query": "تاج محل کس نے بنوایا تھا؟"},
        ]

        sample_map = {
            "hi": samples_hi, "bn": samples_bn, "en": samples_en, "ta": samples_ta,
            "te": samples_te, "mr": samples_mr, "as": samples_as, "gu": samples_gu,
            "kn": samples_kn, "ml": samples_ml, "ne": samples_ne, "or": samples_or,
            "pa": samples_pa, "sa": samples_sa, "ur": samples_ur,
        }

        if language in sample_map:
            return sample_map[language]
        else:
            all_s = []
            for s_list in sample_map.values():
                all_s.extend(s_list)
            return all_s

    def resolve_parquet_file(self, language: str, split: str = "val") -> Optional[Path]:
        """Locate cached parquet file or download from Hugging Face."""
        import pyarrow.parquet as pq
        from huggingface_hub import hf_hub_download

        if language not in PARQUET_SPLITS:
            return None

        split_key = "val" if split in ("val", "validation") else "train"
        rel_filename = PARQUET_SPLITS[language][split_key]

        # 1. Check local project raw dir
        local_raw = Path(self.settings.DATA_DIR) / "raw" / "msmarco_xi" / rel_filename
        if local_raw.exists() and local_raw.stat().st_size > 10000:
            return local_raw

        # 2. Check Hugging Face hub cache
        hf_cache_dir = Path(os.path.expanduser("~/.cache/huggingface/hub/datasets--ai4bharat--msmarco-xi/snapshots"))
        if hf_cache_dir.exists():
            for snap in hf_cache_dir.iterdir():
                cand = snap / rel_filename.replace("/", os.sep)
                if cand.exists() and cand.stat().st_size > 10000:
                    return cand

        # 3. Download via Hugging Face Hub
        try:
            logger.info(f"Downloading MSMARCO-XI parquet '{rel_filename}' for language '{language}'...")
            downloaded = hf_hub_download(
                repo_id="ai4bharat/MSMARCO-XI",
                filename=rel_filename,
                repo_type="dataset",
            )
            return Path(downloaded)
        except Exception as e:
            logger.warning(f"Could not download '{rel_filename}' from Hugging Face: {e}")
            return None

    def stream_passages_from_parquet(
        self,
        language: str = "hi",
        split: str = "val",
        limit_queries: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Stream normalized passages from parquet in low-memory batches."""
        import pyarrow.parquet as pq

        parquet_path = self.resolve_parquet_file(language=language, split=split)
        if not parquet_path or not parquet_path.exists():
            logger.warning(f"No parquet found for '{language}' split '{split}', falling back to sample corpus.")
            for sample in self.get_bundled_sample_corpus(language):
                yield sample
            return

        logger.info(f"Streaming passages from parquet: {parquet_path.name} ({language})...")
        parquet_file = pq.ParquetFile(str(parquet_path))

        query_count = 0
        for batch in parquet_file.iter_batches(batch_size=500):
            pylist = batch.to_pylist()
            for row in pylist:
                query_id = row.get("query_id") or f"{language}_{query_count}"
                if language == "en":
                    query_text = row.get("Eng_Query") or row.get("query", "")
                else:
                    query_text = row.get("query") or row.get("Eng_Query", "")

                passages_struct = row.get("passages") or {}
                if isinstance(passages_struct, dict):
                    if language == "en":
                        p_texts = passages_struct.get("English_passages") or []
                    else:
                        p_texts = passages_struct.get("Translated_passages") or []
                    is_sel_list = passages_struct.get("is_selected") or []
                else:
                    p_texts = []
                    is_sel_list = []

                if p_texts:
                    for p_idx, p_raw in enumerate(p_texts):
                        p_str = str(p_raw or "").strip()
                        if not p_str or len(p_str) < 15:
                            continue
                        is_sel = bool(is_sel_list[p_idx]) if p_idx < len(is_sel_list) else False
                        doc_id = f"msmarco_{language}_{query_id}_p{p_idx}"

                        yield {
                            "doc_id": doc_id,
                            "query_id": str(query_id),
                            "passage_id": str(p_idx),
                            "title": query_text,
                            "section": f"Passage {p_idx}",
                            "text": p_str,
                            "language": language,
                            "query": query_text,
                            "is_selected": is_sel,
                            "split": split,
                        }
                else:
                    # Fallback single text
                    t_val = row.get("text") or row.get("passage") or query_text
                    if t_val and len(str(t_val).strip()) >= 15:
                        yield {
                            "doc_id": f"msmarco_{language}_{query_id}",
                            "query_id": str(query_id),
                            "passage_id": "0",
                            "title": query_text,
                            "section": None,
                            "text": str(t_val).strip(),
                            "language": language,
                            "query": query_text,
                            "is_selected": False,
                            "split": split,
                        }

                query_count += 1
                if limit_queries and query_count >= limit_queries:
                    return

    def ingest_and_chunk(
        self,
        language: str = "hi",
        limit_queries: Optional[int] = 500,
        limit: Optional[int] = None,
        target_bytes: Optional[int] = None,
        use_sample: bool = False,
        output_filepath: Optional[Path] = None,
        min_quality_score: float = 0.20,
    ) -> List[DocumentChunk]:
        """Ingest, clean, deduplicate, chunk, and save passages for the given language."""
        eff_limit = limit if limit is not None else limit_queries
        if use_sample:
            raw_stream = self.get_bundled_sample_corpus(language)
            if eff_limit:
                raw_stream = raw_stream[:eff_limit]
        else:
            raw_stream = self.stream_passages_from_parquet(language=language, split="val", limit_queries=eff_limit)

        all_chunks: List[DocumentChunk] = []
        bytes_written = 0
        target_path = Path(output_filepath) if output_filepath else None

        # Prepare streaming output file
        out_fp = None
        if target_path:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            out_fp = open(target_path, "w", encoding="utf-8")

        try:
            for item in raw_stream:
                raw_text = item["text"]
                clean_text = TextCleaner.clean_text(raw_text)
                if not clean_text or len(clean_text) < 20:
                    continue

                is_dup, _ = self.deduplicator.is_duplicate(clean_text, language=language)
                if is_dup:
                    continue

                q_score = TextCleaner.compute_quality_score(clean_text, language=language)
                if q_score < min_quality_score:
                    continue

                doc_id = item["doc_id"]
                title = item.get("title")
                section = item.get("section")
                extra = {
                    "query_id": item.get("query_id", ""),
                    "passage_id": item.get("passage_id", ""),
                    "query": item.get("query", ""),
                    "is_selected": item.get("is_selected", False),
                    "split": item.get("split", "val"),
                }

                chunks = self.chunker.chunk_text(
                    text=clean_text,
                    doc_id=doc_id,
                    title=title,
                    section=section,
                    source=self.settings.DATASET_NAME,
                    language=language,
                    extra_metadata=extra,
                )

                for chunk in chunks:
                    all_chunks.append(chunk)
                    if out_fp:
                        line = json.dumps(chunk.model_dump(), ensure_ascii=False) + "\n"
                        out_fp.write(line)
                        bytes_written += len(line.encode("utf-8"))

                if target_bytes and bytes_written >= target_bytes:
                    break

        finally:
            if out_fp:
                out_fp.close()

        logger.info(
            f"Completed ingestion for '{language}': {len(all_chunks)} chunks, "
            f"{bytes_written / (1024*1024):.2f} MB saved to {target_path}."
        )
        return all_chunks
