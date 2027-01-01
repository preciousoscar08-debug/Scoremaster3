# SCOREMASTER V4 — Online-ready football prediction app

## What is included
- Streamlit mobile-friendly app (`app.py`)
- Historical feature engineering and score model (`core.py`)
- Chronological train/validation/test training (`train.py`)
- football-data.org v4 live fixtures and results connector (`football_api.py`)
- Bundled historical results, trained model and evaluation report
- Streamlit deployment configuration

## Live data setup
1. Create an API token at https://www.football-data.org/client/register.
2. Run the app and paste the token in the sidebar, or add this to Streamlit Community Cloud Secrets:

```toml
FOOTBALL_DATA_TOKEN = "paste-your-token-here"
```

3. Competition codes default to `PL,PD,BL1,SA,FL1,DED,PPL,BSA`. Your token plan determines which competitions are available. You can edit this list in the sidebar.
4. Press **Fetch latest results** to add finished matches since the latest stored date.
5. Press **Load upcoming fixtures** to fetch scheduled fixtures.
6. After adding results, press **Retrain SCOREMASTER on stored results**. Check the new chronological holdout metrics before relying on the model.

For the main domestic leagues, API competition codes are mapped to the matching historical league identifiers and team names are matched to the historical database where a close match exists. Unmatched teams are retained as new teams and receive conservative baseline features. The connector uses the `X-Auth-Token` header and the `/v4/matches` endpoint. Provider rate limits and competition coverage apply. Do not share your API token publicly.

## Run locally

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

## Deploy online with Streamlit Community Cloud
1. Create/sign in to GitHub.
2. Create a **public** repository named `scoremaster` (or another name).
3. Upload the contents of this folder to the repository root. Make sure `app.py`, `core.py`, `football_api.py`, `train.py`, `requirements.txt`, `match_history.csv`, `scoremaster_v3.joblib`, and `evaluation_report.json` are at the root.
4. Open https://share.streamlit.io and sign in with GitHub.
5. Choose **Create app**, select the repository, branch `main`, and main file path `app.py`, then deploy.
6. In the deployed app, open app settings → Secrets and add `FOOTBALL_DATA_TOKEN` as shown above.

Streamlit Community Cloud requires a GitHub account and authorization to access the repository. The app cannot be published into your personal account without you authorizing that connection. Official deployment instructions: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy.

## Important storage note
Streamlit Community Cloud's local filesystem should not be treated as permanent storage. Download the updated CSV after syncing results and keep a backup. For a durable production deployment, move match history to a persistent database/object store.

## Model limitations
The bundled training history ends on 2026-07-05. The bundled evaluation is modest (exact-score accuracy around 11.3%, top-three coverage around 30.6%). A live data feed does not automatically make the model accurate: sync verified results, retrain, and check the independent chronological holdout. No exact-score accuracy target such as 90% is promised.
