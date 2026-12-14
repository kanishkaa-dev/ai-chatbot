# NovaGear AI Chatbot (Task 4)

A commercial retrieval-based AI chatbot integrated into a live **NovaGear** e-commerce storefront, built with Python, Flask, and NumPy.

## Key Capabilities

1. **Hybrid Retrieval + Softmax AI Model (`chatbot/nlp.py`, `chatbot/train.py`, `chatbot/engine.py`)**
   - Extracts word unigrams, word bigrams, and character trigrams (for typo tolerance).
   - Combines a trained L2-regularized multinomial softmax classifier with max TF-IDF cosine similarity across 14 commercial intents and 115 predefined input patterns (`data/intents.json`).
   - Uses confidence + margin calibration for clean out-of-scope fallback handling.
2. **Instant Website Responses & Multi-Turn Slot Filling**
   - Sub-millisecond NLP inference over `POST /api/chat`.
   - Extracts order IDs (`ORD-1042`, `ORD-2089`, `ORD-3150`) and fills missing slots across conversation turns to display live order status cards.
3. **Seamless Storefront Integration (`templates/index.html`, `static/js/chatbot-widget.js`)**
   - Floating bottom-right chat widget with quick-reply chips, order cards, response latency badges, thumbs-up/down CSAT feedback, and human-agent ticket escalation.
   - Storefront buttons ("Ask AI", sample order cards, prompt chips) interact directly with the widget via `window.NovaChatbot`.
4. **Optimization & Testing (`evaluate.py`, `tests/test_chatbot.py`)**
   - Built-in **AI Lab & Metrics** section on the storefront for live query telemetry and running the 30-case held-out benchmark.

## Quick Start

```bash
# 1. Train model from predefined commercial patterns
python -m chatbot.train

# 2. Run held-out accuracy & latency evaluation
python evaluate.py

# 3. Run unit & API integration tests
python -m unittest discover -s tests -v

# 4. Launch the commercial website + chatbot server
python app.py
```

Open `http://127.0.0.1:5000` in your browser.
