"""EchoBase Cross-Lingual Coreference Resolution & Contextual Query Rewriter.

Resolves anaphora and pronouns across all 15 supported languages, linking current
user prompts back to antecedent entities from previous multi-turn dialogue steps.
"""

import logging
import re
from typing import Dict, List, Optional, Set, Tuple
from app.memory.session_manager import ConversationTurn, SessionMemory

logger = logging.getLogger(__name__)

MULTILINGUAL_PRONOUN_MAP: Dict[str, Set[str]] = {
    "en": {
        "it", "he", "she", "they", "his", "her", "its", "their", "this", "that",
        "him", "them", "himself", "herself", "itself", "these", "those", "there", "here"
    },
    "hi": {
        "वह", "उसका", "उसकी", "उसके", "उनका", "उनकी", "उनके", "इन्हें", "उन्हें",
        "यह", "ये", "वे", "इसकी", "इसके", "इसका", "उसने", "उन्होंने", "वहाँ", "यहाँ"
    },
    "te": {
        "ఆయన", "ఆమె", "దాని", "దీని", "వీరు", "వారు", "ఇతను", "ఈమె", "దీనిని",
        "ఆయనది", "ఆమెది", "దానిది", "వీరిది", "వారిది", "ఆయనకు", "ఆమెకు", "దానికి", "అక్కడ", "ఇక్కడ"
    },
    "ta": {
        "அவர்", "அது", "இது", "இதன்", "அவரது", "இவரது", "அவர்கள்", "இவர்கள்",
        "அதனை", "இதனை", "அவருக்கு", "இவருக்கு", "அதை", "இதை", "அங்கு", "அங்கே", "இங்கு", "இங்கே"
    },
    "kn": {
        "ಅವರು", "ಅದು", "ಇದು", "ಇದರ", "ಇವರ", "ಅವರ", "ಇದನ್ನು", "ಅದನ್ನು",
        "ಅವರಿಗೆ", "ಇವರಿಗೆ", "ಅವನ", "ಅವಳ", "ಅಲ್ಲಿ", "ಇಲ್ಲಿ"
    },
    "ml": {
        "അദ്ദേഹം", "അത്", "ഇത്", "ഇതിന്റെ", "അതിന്റെ", "അവർ", "ഇവർ",
        "അദ്ദേഹത്തിന്റെ", "അവളുടെ", "അവന്റെ", "ഇതിനെ", "അതിനെ", "അവിടെ", "ഇവിടെ"
    },
    "bn": {
        "তিনি", "তার", "তারটি", "এটি", "এটা", "ওটা", "এদের", "তাদের", "ওনার",
        "ইনি", "উনি", "তাহাকে", "উনাকে", "ইহার", "উহার", "সেখানে", "এখানে"
    },
    "mr": {
        "तो", "ती", "ते", "त्याचे", "तिचे", "त्यांचे", "हे", "याला", "त्याला",
        "यांचे", "ह्यांचे", "याची", "त्याची", "तिथे", "येथे", "तेथे"
    },
    "gu": {
        "તે", "તેણી", "તેમનું", "તેનું", "આનું", "તેઓ", "એનું", "એમને",
        "તેમને", "આમને", "એણે", "તેણે", "ત્યાં", "અહીં"
    },
    "pa": {
        "ਉਹ", "ਉਸਦਾ", "ਉਸਦੀ", "ਇਹਦਾ", "ਉਹਨਾਂ ਦਾ", "ਉਹਦਾ", "ਇਹਨਾਂ", "ਉਹਨਾਂ",
        "ਇਸਦਾ", "ਇਸਦੀ", "ਉੱਥੇ", "ਇੱਥੇ"
    },
    "or": {
        "ସେ", "ତାଙ୍କର", "ତାର", "ଏହା", "ଏହାର", "ସେମାନଙ୍କର", "ତାହା", "ତାହାକୁ",
        "ଏହାକୁ", "ସେମାନେ", "ସେଠାରେ", "ଏଠାରେ"
    },
    "as": {
        "তেওঁ", "তেখেতৰ", "তাৰ", "এইটো", "সেইটো", "এওঁ", "তেওঁৰ", "ইঁহতৰ",
        "সিহঁতৰ", "তেখেতক", "তাত", "ইয়াত"
    },
    "ne": {
        "उनी", "उनको", "ऊ", "यो", "त्यो", "यिनीहरूको", "उनीहरूको", "उनलाई",
        "यसको", "त्यसको", "त्यहाँ", "यहाँ"
    },
    "ur": {
        "وہ", "اس کا", "اس کی", "ان کا", "ان کی", "یہ", "انہیں", "اسے",
        "ان کے", "اس के", "انہوں نے", "اس نے", "وہاں", "یہاں"
    },
    "sa": {
        "सः", "सा", "तत्", "तस्य", "तस्याः", "एषः", "एषा", "एतत्", "तयोः", "तेषाम्", "तत्र", "अत्र"
    },
}

QUESTION_PREFIXES = {
    "en": {"what", "who", "where", "when", "why", "how", "which", "is", "are", "tell me about"},
    "hi": {"क्या", "कौन", "कहाँ", "कब", "क्यों", "कैसे", "किसका", "बताइए", "बारे में"},
    "te": {"ఏమిటి", "ఎవరు", "ఎక్కడ", "ఎప్పుడు", "ఎందుకు", "ఎలా", "గురించి", "చెప్పండి"},
    "ta": {"என்ன", "யார்", "எங்கே", "எப்போது", "ஏன்", "எப்படி", "பற்றி", "சொல்லுங்கள்"},
    "kn": {"ಏನು", "ಯಾರು", "ಎಲ್ಲಿ", "ಯಾವಾಗ", "ಏಕೆ", "ಹೇಗೆ", "ಬಗ್ಗೆ", "ಹೇಳಿ"},
    "ml": {"എന്ത്", "ആര്", "എവിടെ", "എപ്പോൾ", "എന്തുകൊണ്ട്", "എങ്ങനെ", "കുറിച്ച്", "പറയുക"},
    "bn": {"কী", "কে", "কোথায়", "কখন", "কেন", "কীভাবে", "সম্পর্কে", "বলুন"},
    "mr": {"काय", "कोण", "कुठे", "केव्हा", "का", "कसे", "बद्दल", "सांगा"},
    "gu": {"શું", "કોણ", "ક્યાં", "ક્યારે", "કેમ", "કેવી રીતે", "વિશે", "કહો"},
    "pa": {"ਕੀ", "ਕੌਣ", "ਕਿੱਥੇ", "ਕਦੋਂ", "ਕਿਉਂ", "ਕਿਵੇਂ", "ਬਾਰੇ", "ਦੱਸੋ"},
    "or": {"କ'ଣ", "କିଏ", "କେଉଁଠି", "କେବେ", "କାହିଁକି", "କିପରି", "ବିଷୟରେ", "କୁହନ୍ତୁ"},
    "as": {"কি", "কোন", "ক'ত", "কেতিয়া", "কিয়", "কেনেকৈ", "বিষয়ে", "কওক"},
    "ne": {"के", "को", "कहाँ", "कहिले", "किन", "कसरी", "बारे", "बताउनुहोस्"},
    "ur": {"کیا", "کون", "کہاں", "کب", "کیوں", "کیسے", "بارے میں", "بتائیں"},
}


class CrossLingualCoreferenceEngine:
    """Detects pronouns in queries across 15 languages and resolves antecedents from multi-turn history."""

    @classmethod
    def extract_subject_entity(cls, text: str, language: str = "en") -> Optional[str]:
        """Extract main subject entity from a query or answer."""
        if not text:
            return None

        cleaned = text.strip()
        clean_words = cleaned.split()
        if not clean_words:
            return None

        # Clean punctuation
        cleaned_no_punct = re.sub(r"[?!.,।॥'\"]", "", cleaned).strip()

        # Check for capitalized named entity pattern in Latin or prominent multi-word noun in Indic
        words = cleaned_no_punct.split()
        if language == "en":
            # Extract consecutive capitalized words or phrase after "is/are/about/of"
            match = re.search(r"(?:about|of|is|was|who is|what is)\s+([A-Z][A-Za-z0-9\s]+)", cleaned)
            if match:
                return match.group(1).strip()
            # Look for leading capitalized phrase
            cap_words = [
                w for w in words
                if w and w[0].isupper() and w.lower() not in {"what", "who", "where", "when", "why", "how", "tell", "is", "are"}
            ]
            if cap_words:
                return " ".join(cap_words)

        # For Indic scripts or general fallback, strip question words and return core noun phrase
        q_words = QUESTION_PREFIXES.get(language, set())
        core_tokens = [w for w in words if w.lower() not in q_words and len(w) > 1]
        if core_tokens:
            return " ".join(core_tokens[:3])

        return words[0] if words else None

    @classmethod
    def resolve_coreference(
        cls,
        current_query: str,
        language: str,
        session_memory: Optional[SessionMemory],
    ) -> Tuple[bool, str, Optional[str]]:
        """Resolve pronouns in current_query using session history.

        Returns:
            (is_rewritten, rewritten_query, resolved_entity)
        """
        if not session_memory or not session_memory.turns:
            return False, current_query, None

        pronouns = MULTILINGUAL_PRONOUN_MAP.get(language, MULTILINGUAL_PRONOUN_MAP["en"])
        query_words = current_query.strip().split()
        
        # Check if any word in the query matches a pronoun
        found_pronoun = None
        for word in query_words:
            cleaned_word = re.sub(r"[?!.,।॥'\"]", "", word).strip().lower()
            if cleaned_word in pronouns:
                found_pronoun = word
                break

        if not found_pronoun:
            return False, current_query, None

        # Retrieve antecedent entity from preceding turns
        antecedent = None
        for turn in reversed(session_memory.turns):
            # First check extracted entities in turn
            if turn.extracted_entities:
                antecedent = turn.extracted_entities[-1]
                break
            # Second check turn subject extraction
            extracted = cls.extract_subject_entity(turn.query, language=turn.language)
            if extracted:
                antecedent = extracted
                break
            # Third check assistant answer subject
            if turn.answer:
                extracted_ans = cls.extract_subject_entity(turn.answer, language=turn.language)
                if extracted_ans:
                    antecedent = extracted_ans
                    break

        if not antecedent:
            antecedent = session_memory.get_last_subject_or_entity()

        if not antecedent:
            return False, current_query, None

        # Replace pronoun with antecedent or prepend antecedent
        escaped_pronoun = re.escape(found_pronoun)
        rewritten = re.sub(rf"\b{escaped_pronoun}\b", antecedent, current_query, count=1)

        if rewritten == current_query:
            # If word boundary didn't match (common in some Indic agglutinative tokenizations), replace substring
            rewritten = current_query.replace(found_pronoun, antecedent, 1)

        logger.info(
            f"[Coreference Resolution] Lang: '{language}' | Original: '{current_query}' -> "
            f"Rewritten: '{rewritten}' (Resolved: '{antecedent}')"
        )
        return True, rewritten, antecedent
