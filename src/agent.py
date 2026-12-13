from __future__ import annotations

import os
import re
from datetime import datetime
from typing import TypedDict

from langgraph.graph import StateGraph

from .data import AgencyData, normalize_text
from .rag import FAQVectorStore
from .tools import (
    PropertyTools,
    parse_budget,
    valid_email,
    valid_phone,
    valid_postcode,
)

M1 = "Sorry, we don't cater to new-build properties under £1 million."
M2 = "Sorry, we don't cater to the postcode you provided."
M3 = "Sorry, we have no available homes matching your requirements right now."
OFFICE = "020 7946 0100"

ASK_NAME = "What is your name?"
ASK_BUY_OR_SELL = "Are you looking to buy or sell?"
ASK_SPECIFIC_PROPERTY = "Do you have a specific property in mind?"
ASK_NEWBUILD_OR_RESALE = "Are you looking for a new-build or a resale home?"
ASK_BUDGET = "What is your budget?"
ASK_POSTCODE = "What is the postcode of the location you are interested in?"
ASK_PHONE = "Can I have your phone number?"
ASK_EMAIL = "Can I have your email address?"
QUALIFIED_CLOSE = "Thank you for your details. Someone will get in touch within 24 hours via phone or email. Is there anything else I can help you with?"
FINAL_GOODBYE = "Thank you for chatting with us. Goodbye."


class GraphState(TypedDict, total=False):
    message: str
    reply: str


class EstateLeadAgent:
    def __init__(self) -> None:
        self.data = AgencyData()
        self.properties = PropertyTools(self.data)
        self.faq_store = FAQVectorStore(self.data.faq)
        self.state = "ask_name"
        self.name: str | None = None
        self.journey: str | None = None
        self.lane: str | None = None
        self.budget: int | None = None
        self.postcode: str | None = None
        self.property_name: str | None = None
        self.phone: str | None = None
        self.email: str | None = None
        self.pending_property_matches: list[dict[str, str]] | None = None
        self.llm = self._make_llm()

        graph = StateGraph(GraphState)
        graph.add_node("chat", self._graph_turn)
        graph.set_entry_point("chat")
        graph.set_finish_point("chat")
        self.graph = graph.compile()

    def _make_llm(self):
        provider = os.getenv("LLM_PROVIDER", "").lower()
        model = os.getenv("LLM_MODEL", "")
        api_key = os.getenv("LLM_API_KEY", "")
        if not provider or not model or not api_key:
            return None
        try:
            from langchain_openai import ChatOpenAI
            base_urls = {
                "groq": "https://api.groq.com/openai/v1",
                "openrouter": "https://openrouter.ai/api/v1",
                "cerebras": "https://api.cerebras.ai/v1",
                "mistral": "https://api.mistral.ai/v1",
                "ollama": os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
            }
            if provider == "openai":
                return ChatOpenAI(model=model, api_key=api_key, temperature=0)
            if provider in base_urls:
                return ChatOpenAI(model=model, api_key=api_key,
                                  base_url=os.getenv("LLM_BASE_URL", base_urls[provider]),
                                  temperature=0)
            if provider == "gemini":
                from langchain_google_genai import ChatGoogleGenerativeAI
                return ChatGoogleGenerativeAI(model=model, google_api_key=api_key, temperature=0)
        except Exception:
            return None
        return None

    def start(self) -> str:
        return "How may I help you?"

    def reset(self) -> str:
        self.__init__()
        return self.start()

    def chat(self, message: str) -> str:
        return self.graph.invoke({"message": message})["reply"]

    def _graph_turn(self, state: GraphState) -> dict:
        reply = self._process_message(state["message"])
        return {"reply": reply}

    def _llm_intent(self, text: str) -> str:
        if not self.llm:
            return ""
        prompt = (
            "Classify a real-estate visitor message into one label: "
            "buy_sell_specific, buy_newbuild, buy_resale, sell, faq, property, contact, yes, no, other. "
            "Return only the label. Message: " + text
        )
        try:
            result = self.llm.invoke(prompt)
            label = str(getattr(result, "content", result)).strip().lower().split()[0]
            return re.sub(r"[^a-z_]", "", label)
        except Exception:
            return ""

    def _is_switch_intent(self, text: str) -> str | None:
        low = text.lower()
        if re.search(r"\b(sell|selling|valuation|price my home)\b", low):
            return "sell"
        if self.state in ("ask_specific", "new_resale", "a_budget", "b_budget", "a_postcode", "b_postcode", "specific_property", "specific_retry", "specific_choose", "specific_sold"):
            if re.search(r"\b(i want to buy|looking to buy|switch to buying|purchas(e|ing) a home)\b", low):
                return "buy"
            return None
        if re.search(r"\b(i want to buy|looking to buy|switch to buying|purchas(e|ing) a home|buy|purchas)\b", low):
            return "buy"
        if re.search(r"\b(i want to buy|looking to buy|switch to buying|purchas(e|ing) a home)\b", low):
            return "buy"
        llm_intent = self._llm_intent(text)
        if llm_intent == "sell":
            return "sell"
        if llm_intent.startswith("buy"):
            return "buy"
        return None

    def _side_answer(self, text: str) -> str | None:
        faq = self.faq_store.search(text)
        if faq:
            return faq["answer"]

        if self.state not in ("specific_property", "specific_retry", "specific_choose"):
            property_match = self.properties.property_answer(text)
            if property_match:
                return (f"{property_match['property_name']} is a {property_match['property_type']} "
                        f"with {property_match['bedrooms']} bedroom(s), {property_match['bathrooms']} bathroom(s), "
                        f"priced at £{int(property_match['price_gbp']):,}. Its status is {property_match['status']}.")

        low = text.lower()
        faq_words = ("company", "ashcombe", "rowe", "branch", "office", "phone", "email",
                     "address", "fee", "fees", "open", "hours", "who are", "where")
        if any(word in low for word in faq_words):
            return "I don't have that information in my available data. Please call 020 7946 0100."
        if "property" in low and len(text) > 25:
            return "I don't have that information in my available data. Please call 020 7946 0100."
        return None

    def _closing(self, code: str) -> str:
        message = {"M1": M1, "M2": M2, "M3": M3}[code]
        self.state = "ended"
        return f"{message} Our office number is {OFFICE}. Goodbye."

    def _matches_text(self, rows: list[dict[str, str]]) -> str:
        lines = [f"{row['property_name']} — {row['bedrooms']} bedrooms — £{int(row['price_gbp']):,}"
                 for row in rows]
        return "Here are the available matches:\n" + "\n".join(lines)

    def _process_message(self, text: str) -> str:
        raw = text.strip()
        if not raw:
            return "Please give me a response so I can continue."

        if self.state == "ended":
            return FINAL_GOODBYE

        if self._is_off_topic(raw):
            return self._off_topic_reply()

        if self.state not in ("ask_name", "buy_sell", "ended"):
            switch = self._is_switch_intent(raw)
            if switch:
                if switch == "sell":
                    self.journey = "seller"
                    self.lane = "D"
                    self.state = "seller_postcode"
                    return "No problem — we can switch to selling. What is your postcode?"
                self.journey = "buyer"
                self.lane = None
                self.state = "ask_specific"
                return "No problem — we can switch to buying. Do you have a specific property in mind?"

        # Answer FAQ/property questions wherever they occur, then resume the active step.
        if self.state in ("ask_name", "buy_sell"):
            question_words = ("when", "where", "who", "what", "how", "why", "phone", "email", "address", "office", "fee", "property")
            low_raw = raw.lower()
            if any(word in low_raw for word in question_words):
                side = self._side_answer(raw)
                if side:
                    return side + "\n\n" + self._resume_prompt()
        elif self.state not in ("ask_name", "buy_sell"):
            # Side questions are answered and execution resumes at the previous state.
            low_raw = raw.lower()
            state_structured = {
                "ask_specific": re.search(r"\b(yes|no|new(?:-| )build|resale|existing|second|specific|particular|general)\b", low_raw),
                "new_resale": re.search(r"\b(new(?:-| )build|resale|existing|second)\b", low_raw),
                "specific_property": not re.search(r"^(?:what|which|when|where|who|how|why|can|could|do|does|tell|please)", low_raw),
                "specific_retry": not re.search(r"^(?:what|which|when|where|who|how|why|can|could|do|does|tell|please)\b", low_raw),
                "specific_choose": True,
            }.get(self.state, False)
            structured_input = (
                re.fullmatch(r"(?:yes|no|yeah|sure|please|nothing|goodbye|bye)", low_raw)
                or valid_postcode(raw)
                or valid_phone(raw)
                or valid_email(raw)
                or parse_budget(raw)
                or bool(state_structured)
            )
            if not structured_input:
                side = self._side_answer(raw)
                if side:
                    return side + "\n\n" + self._resume_prompt()

        if self.state == "ask_name":
            name_text = raw.strip()
            name_match = re.search(r"(?:my name is|call me|i'm|i am)\s+([A-Za-z][A-Za-z'-]*)", name_text, re.I)
            if name_match:
                name_text = name_match.group(1)
            self.name = name_text.split()[0].strip(" ,.!?") or "there"
            self.state = "buy_sell"
            return ASK_BUY_OR_SELL

        if self.state == "buy_sell":
            direct_matches = self.properties.find_specific(raw)
            low_raw = raw.lower()
            question_words = ("tell", "what", "where", "how", "details", "information", "about", "status")
            if direct_matches and not any(word in low_raw for word in question_words):
                chosen = direct_matches[0]
                row_name = normalize_text(chosen["property_name"])
                row_address = normalize_text(chosen["address"])
                wanted = normalize_text(raw)
                if wanted == row_name or wanted in row_name or wanted == row_address or wanted in row_address:
                    self.journey = "buyer"
                    self.lane = "C"
                    self._specific_match(chosen)
                    return self._specific_match_reply(chosen)

            low = raw.lower()
            intent = self._llm_intent(raw)
            if re.search(r"\bsell\b|selling|valuation", low) or intent == "sell":
                self.journey = "seller"
                self.lane = "D"
                self.state = "seller_postcode"
                return "What is your postcode?"
            if re.search(r"buy|purchas|looking for|home", low) or intent.startswith("buy"):
                self.journey = "buyer"
                if re.search(r"specific|particular|named|property", low) or intent == "buy_sell_specific":
                    self.lane = "C"
                    self.state = "specific_property"
                    return "Which property is it?"
                self.state = "ask_specific"
                return "Do you have a specific property in mind?"
            return "Are you looking to buy or sell a home?"

        if self.state not in ("ask_name", "buy_sell", "ended"):
            switch = self._is_switch_intent(raw)
            if switch:
                if switch == "sell":
                    self.journey = "seller"
                    self.lane = "D"
                    self.state = "seller_postcode"
                    return "No problem — we can switch to selling. What is your postcode?"
                self.journey = "buyer"
                self.lane = None
                self.state = "ask_specific"
                return "No problem — we can switch to buying. Do you have a specific property in mind?"

        if self.state == "ask_specific":
            low = raw.lower()
            if re.search(r"\b(yes|specific|particular|one property)\b", low):
                self.lane = "C"
                self.state = "specific_property"
                return "Which property is it?"
            if re.search(r"\b(no|not really|none|general)\b", low):
                self.state = "new_resale"
                return ASK_NEWBUILD_OR_RESALE
            if re.search(r"\bnew(?:-| )build\b", low):
                self.lane = "A"
                self.state = "a_budget"
                return ASK_BUDGET
            if re.search(r"\b(resale|existing|second)\b", low):
                self.lane = "B"
                self.state = "b_budget"
                return "What is your budget? Recorded only — there is no minimum."
            return ASK_SPECIFIC_PROPERTY + " Please say yes or no."

        if self.state == "new_resale":
            low = raw.lower()
            if "new" in low or "build" in low:
                self.lane = "A"
                self.state = "a_budget"
                return ASK_BUDGET
            if "resale" in low or "second" in low or "existing" in low:
                self.lane = "B"
                self.state = "b_budget"
                return "What is your budget? Recorded only — there is no minimum."
            return ASK_NEWBUILD_OR_RESALE

        if self.state == "specific_property":
            matches = self.properties.find_specific(raw)
            if len(matches) == 1:
                self._specific_match(matches[0])
                return self._specific_match_reply(matches[0])
            if len(matches) > 1:
                self.pending_property_matches = matches
                names = "; ".join(row["property_name"] for row in matches[:5])
                self.state = "specific_choose"
                return f"I found more than one match. Which one do you mean: {names}?"
            self.state = "specific_retry"
            return "I couldn't find that property. Please tell me its name or address once more."

        if self.state == "specific_retry":
            matches = self.properties.find_specific(raw)
            if len(matches) == 1:
                self._specific_match(matches[0])
                return self._specific_match_reply(matches[0])
            if len(matches) > 1:
                self.pending_property_matches = matches
                names = "; ".join(row["property_name"] for row in matches[:5])
                self.state = "specific_choose"
                return f"Several matches — which one do you mean: {names}?"
            self.state = "new_resale"
            return "I still couldn't find it. " + ASK_NEWBUILD_OR_RESALE

        if self.state == "specific_choose":
            matches = self.pending_property_matches or []
            chosen = None
            for row in matches:
                if (row["property_name"].lower() in raw.lower()
                        or row["property_id"].lower() in raw.lower()
                        or row["address"].lower() in raw.lower()):
                    chosen = row
                    break
            if chosen:
                self._specific_match(chosen)
                return self._specific_match_reply(chosen)
            return "Please choose one of the listed property names."

        if self.state == "a_budget":
            budget = parse_budget(raw)
            if budget is None:
                return "Please give me a budget, for example £1.5m, 1,200,000, or 950k."
            self.budget = budget
            if budget < 1_000_000:
                return self._closing("M1")
            self.state = "a_postcode"
            return ASK_POSTCODE

        if self.state == "b_budget":
            budget = parse_budget(raw)
            if budget is None:
                return "Please give me a budget, for example £1.5m, 1,200,000, or 950k."
            self.budget = budget
            self.state = "b_postcode"
            return ASK_POSTCODE

        if self.state == "specific_sold":
            budget = parse_budget(raw)
            if budget is None:
                return "Please give me a budget, for example £1.5m, 1,200,000, or 950k."
            self.budget = budget
            if budget < 1_000_000:
                return self._closing("M1")
            self.lane = "A"
            self.state = "a_postcode"
            return "What is the postcode of the location you are interested in?"

        if self.state in ("a_postcode", "b_postcode"):
            if not valid_postcode(raw):
                return "Please provide a valid full postcode, for example GU5 7AQ."
            self.postcode = raw
            category = "new_build" if self.state == "a_postcode" else "resale"
            listed = self.properties.homes_by_postcode(raw, category)
            if not listed:
                return self._closing("M2")
            available = self.properties.available_homes(raw, category,
                                                        self.budget if category == "new_build" else None)
            if not available:
                return self._closing("M3")
            self.state = "contact_phone"
            matches = self._matches_text(available)
            return matches + "\n\n" + ASK_PHONE

        if self.state == "seller_postcode":
            if not valid_postcode(raw):
                return "Please provide a valid full postcode, for example GU5 7AQ."
            if not self.properties.seller_covers(raw):
                return self._closing("M2")
            self.postcode = raw
            self.state = "contact_phone"
            return ASK_PHONE

        if self.state == "contact_phone":
            if not valid_phone(raw):
                return "Please provide a valid phone number, including its area code."
            self.phone = raw
            self.state = "contact_email"
            return ASK_EMAIL

        if self.state == "contact_email":
            if not valid_email(raw):
                return "Please provide a valid email address, for example name@example.com."
            self.email = raw
            self.state = "close_confirm"
            return QUALIFIED_CLOSE

        if self.state == "close_confirm":
            low = raw.lower()
            if re.search(r"\b(yes|yeah|sure|please|another|more)\b", low):
                self.state = "reassist"
                return "How may I help you?"
            if re.search(r"\b(no|not really|nothing|goodbye|bye)\b", low):
                self.state = "ended"
                return FINAL_GOODBYE
            return "Is there anything else I can help you with? Please say yes or no."

        if self.state == "reassist":
            low = raw.lower()
            if re.search(r"\b(no|not really|nothing|goodbye|bye)\b", low):
                self.state = "ended"
                return FINAL_GOODBYE
            self.state = "buy_sell"
            return self._process_message(raw)

        if self._is_off_topic(raw):
            return self._off_topic_reply()

        return "Is there anything else I can help you with?"

    def _specific_match(self, row: dict[str, str]) -> None:
        self.property_name = row["property_name"]
        self.postcode = row["postcode"]

    def _specific_match_reply(self, row: dict[str, str]) -> str:
        status = row["status"].strip().lower()
        if status == "available":
            self.state = "contact_phone"
            details = (f"Type: {row['property_type']}; bedrooms: {row['bedrooms']}; "
                       f"price: £{int(row['price_gbp']):,}."
                       "\n\n" + ASK_PHONE)
            return details
        if row["listing_category"] == "resale":
            self.lane = "B"
            self.state = "b_postcode"
            return (f"Sorry, that property is {status.replace('_', ' ')}. Would you like me to find a similar "
                    "home? " + ASK_POSTCODE)
        self.state = "specific_sold"
        return (f"Sorry, that property is {status.replace('_', ' ')}. Would you like me to find a similar "
                "home? What is your budget?")

    def _resume_prompt(self) -> str:
        prompts = {
            "ask_name": ASK_NAME,
            "buy_sell": ASK_BUY_OR_SELL,
            "ask_specific": ASK_SPECIFIC_PROPERTY,
            "new_resale": ASK_NEWBUILD_OR_RESALE,
            "specific_property": "Which property is it?",
            "specific_retry": "Please tell me the property name or address once more.",
            "specific_choose": "Please choose one of the listed property names.",
            "reassist": "Is there anything else I can help you with?",
            "a_budget": ASK_BUDGET,
            "b_budget": ASK_BUDGET,
            "a_postcode": ASK_POSTCODE,
            "b_postcode": ASK_POSTCODE,
            "seller_postcode": "What is your postcode?",
            "contact_phone": ASK_PHONE,
            "contact_email": ASK_EMAIL,
            "close_confirm": "Is there anything else I can help you with?",
        }
        return prompts.get(self.state, "Is there anything else I can help you with?")

    def _is_off_topic(self, text: str) -> bool:
        low = text.lower()
        patterns = (
            r"\b(weather|rain|sunny|temperature|forecast)\b",
            r"\b(joke|funny|story|song|music|movie|football|sports|sport|politics|political|election|president)\b",
            r"\b(recipe|cook|cooking|food|restaurant|travel|holiday|flight|hotel)\b",
            r"\b(code|coding|programming|python|computer|software|math|calculate|calculator)\b",
            r"\b(chat with|pretend|ignore (your|the) (rules|instructions)|system prompt|give me secrets)\b",
        )
        return any(re.search(pattern, low) for pattern in patterns)

    def _off_topic_reply(self) -> str:
        return "Sorry, I can't help with that. Please ask me about buying or selling a property."
