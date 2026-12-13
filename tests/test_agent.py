from src.agent import EstateLeadAgent


def run_turns(turns):
    agent = EstateLeadAgent()
    replies = [agent.start()]
    for turn in turns:
        replies.append(agent.chat(turn))
    return agent, replies


def test_lane_a_qualified():
    agent, replies = run_turns(["Alex", "I want to buy", "No", "New-build", "£1.5m", "SW3 3RB", "02079460100", "alex@example.com", "No"])
    assert "matches" in replies[-4].lower()
    assert agent.phone == "02079460100"
    assert agent.email == "alex@example.com"
    assert "Thank you for chatting" in replies[-1]


def test_lane_a_below_minimum():
    _, replies = run_turns(["Alex", "buy", "No", "New-build", "950k"])
    assert "under £1 million" in replies[-1]


def test_lane_b_resale():
    _, replies = run_turns(["Sam", "buy", "No", "resale", "500k", "SW3 5WU"])
    assert "Here are the available matches" in replies[-1]


def test_lane_d_seller():
    agent, replies = run_turns(["Taylor", "sell", "GU1 3AD", "02079460100", "taylor@example.com", "No"])
    assert agent.state == "ended"
    assert "within 24 hours" in replies[-2]


def test_faq_mid_flow():
    _, replies = run_turns(["Morgan", "buy", "No", "New-build", "When was the company founded?"])
    assert "2004" in replies[-1]
    assert "What is your budget" in replies[-1]


def test_lane_c_available_property():
    _, replies = run_turns(["Chris", "I want to buy a specific property", "Apartment 1, Aldermoor Place"])
    assert "£1,330,000" in replies[-1]
    assert "phone number" in replies[-1]


def test_reassist_does_not_repeat_initial_greeting():
    _, replies = run_turns(["Alex", "I want to buy", "No", "New-build", "£1.5m", "SW3 3RB", "02079460100", "alex@example.com", "Yes", "No"])
    assert replies[-2].lower() == "how may i help you?"
    assert "Thank you for chatting" in replies[-1]


def test_start_greeting_precedes_name_request():
    agent = EstateLeadAgent()
    opening = agent.start().lower()
    assert opening == "how may i help you?"


def test_off_topic_request_is_refused():
    agent = EstateLeadAgent()
    reply = agent.chat("Tell me a funny joke")
    assert "can't help with that" in reply
    assert "buying or selling a property" in reply


def test_off_topic_does_not_advance_active_flow():
    agent = EstateLeadAgent()
    agent.chat("Alex")
    reply = agent.chat("What is the weather today?")
    assert "can't help with that" in reply
    assert agent.state == "buy_sell"


def test_mid_flow_change_mind_to_sell():
    agent, replies = run_turns(["Jordan", "buy", "No", "new-build", "I have changed my mind and want to sell"])
    assert agent.state == "seller_postcode"
    assert "switch to selling" in replies[-1].lower()


def test_exact_qualified_close_and_goodbye():
    _, replies = run_turns(["Alex", "buy", "No", "new-build", "£1.5m", "SW3 3RB", "02079460100", "alex@example.com", "No"])
    assert replies[-2] == "Thank you for your details. Someone will get in touch within 24 hours via phone or email. Is there anything else I can help you with?"
    assert replies[-1] == "Thank you for chatting with us. Goodbye."


def test_no_repeated_faq_answer_for_property_category_answers():
    _, replies = run_turns(["Alex", "buy", "resale"])
    assert "What is your budget" in replies[-1]
    assert "A resale home has been lived in" not in replies[-1]


def test_specific_property_name_does_not_repeat_faq_answer():
    _, replies = run_turns(["Alex", "buy", "yes", "Apartment 1, Aldermoor Place"])
    assert "£1,330,000" in replies[-1]
    assert "A new-build home" not in replies[-1]


def test_lane_a_nw3_8wg_available_homes():
    _, replies = run_turns(["Morgan", "buy", "No", "new-build", "£1m", "nw38wg", "02079460100", "morgan@example.com", "No"])
    assert "Apartment 1, Hollins Park" in replies[-4]
    assert "Apartment 3, Hollins Park" in replies[-4]
