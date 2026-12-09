# Deploying to Google Cloud Run

The service is one container: REST, A2A and MCP over HTTP, behind an API key, a per-key rate limit and a daily
spend cap. The search index is built into the image, so there is no external vector database.

| Piece | Where |
|---|---|
| Image | Artifact Registry (`containers` repository) |
| Service | Cloud Run: scales to zero, max 1 instance, 2 vCPU / 2 GiB |
| Secrets | Secret Manager: `openai-api-key`, `investigator-api-keys` |
| Spend ledger | A Cloud Storage bucket mounted at `/state`, so the daily cap survives cold starts |
| CI/CD | `.github/workflows/deploy.yml`: tests → build → push → deploy → smoke test, authenticated by OIDC (no Google key in GitHub) |

## One-time setup

Run these once, with the [gcloud CLI](https://cloud.google.com/sdk/docs/install), logged in to your own project.
Replace the first three values.

```bash
PROJECT=your-project-id
REGION=us-central1
REPO=your-github-user/incident-investigator

gcloud config set project $PROJECT
gcloud services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com storage.googleapis.com

# 1. image registry and state bucket
gcloud artifacts repositories create containers --repository-format docker --location $REGION
gcloud storage buckets create gs://$PROJECT-investigator-state --location $REGION --uniform-bucket-level-access

# 2. secrets (typed in, never written to a file or a commit)
read -s -p "OpenAI key: " K && printf %s "$K" | gcloud secrets create openai-api-key --data-file=- && unset K
python -c "import secrets; print(secrets.token_urlsafe(32))"    # make an API key; keep it in your password manager
read -s -p "API keys (comma-separated): " K && printf %s "$K" | gcloud secrets create investigator-api-keys --data-file=- && unset K

# 3. two service accounts: one the service runs as, one GitHub deploys with
gcloud iam service-accounts create investigator-run
gcloud iam service-accounts create investigator-deploy
RUN_SA=investigator-run@$PROJECT.iam.gserviceaccount.com
DEPLOY_SA=investigator-deploy@$PROJECT.iam.gserviceaccount.com
for s in openai-api-key investigator-api-keys; do
  gcloud secrets add-iam-policy-binding $s --member serviceAccount:$RUN_SA --role roles/secretmanager.secretAccessor
done
gcloud storage buckets add-iam-policy-binding gs://$PROJECT-investigator-state \
  --member serviceAccount:$RUN_SA --role roles/storage.objectUser
for r in roles/run.admin roles/artifactregistry.writer; do
  gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$DEPLOY_SA --role $r
done
gcloud iam service-accounts add-iam-policy-binding $RUN_SA --member serviceAccount:$DEPLOY_SA \
  --role roles/iam.serviceAccountUser

# 4. let GitHub Actions (this repository only) act as the deploy account, with OIDC
gcloud iam workload-identity-pools create github --location global
gcloud iam workload-identity-pools providers create-oidc github --location global --workload-identity-pool github \
  --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping google.subject=assertion.sub,attribute.repository=assertion.repository \
  --attribute-condition "assertion.repository == '$REPO'"
POOL=$(gcloud iam workload-identity-pools describe github --location global --format 'value(name)')
gcloud iam service-accounts add-iam-policy-binding $DEPLOY_SA --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/$POOL/attribute.repository/$REPO"

# 5. tell the workflow where to deploy (repository variables, not secrets: none of these is sensitive)
gh variable set GCP_PROJECT --body $PROJECT
gh variable set GCP_REGION --body $REGION
gh variable set GCP_WIF_PROVIDER --body "$POOL/providers/github"
gh variable set GCP_DEPLOY_SA --body $DEPLOY_SA
gh variable set GCP_RUNTIME_SA --body $RUN_SA
gh variable set GCP_STATE_BUCKET --body $PROJECT-investigator-state
```

Then run the **deploy** workflow from the Actions tab, or push a `v*` tag.

**Second spending limit.** Also set a monthly budget on the OpenAI project that owns the key (OpenAI dashboard →
Limits), and a GCP budget alert. The daily cap in the code is the first line, and these two are the backstop.

## Calling it

```bash
URL=https://incident-investigator-....run.app
KEY=...   # one of the API keys

curl $URL/healthz
curl -X POST $URL/v1/investigate -H "Authorization: Bearer $KEY" -H "Content-Type: application/json" \
  -d '{"question": "Which services are affected if payments-db goes down?"}'
curl $URL/v1/usage -H "Authorization: Bearer $KEY"
curl $URL/a2a/.well-known/agent-card.json

# MCP (Claude Code):
claude mcp add --transport http investigator $URL/mcp/ --header "Authorization: Bearer $KEY"
```

## Running the same image locally

```bash
cp .env.example .env     # fill in OPENAI_API_KEY and INVESTIGATOR_API_KEYS
docker compose up --build
```
