# Finmetrix AI — NGX Pro Terminal (Render)

## Run locally
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy on Render
- Ensure `.python-version` contains `3.11.9`
- Render Start Command:
```bash
streamlit run app.py --server.port $PORT --server.address 0.0.0.0
```
- Clear build cache + redeploy after changing Python version/deps.
