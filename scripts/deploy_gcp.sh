#!/usr/bin/env bash
# Deploy from Google Cloud Shell, using the logged-in account and Secret Manager.
# The app remains private (Cloud Run IAM) unless scripts/enable_oauth.sh is run.
set -euo pipefail
cd "$(dirname "$0")/.."
PROJECT_ID="${1:-hr-projectt-518716}"
REGION="${REGION:-us-central1}"
LOCATION="${LOCATION:-global}"
MODEL="${LLM_MODEL_NAME:-gemini-3.5-flash-lite}"
SERVICE=plantdesk
TEMPLATE=plantdesk-guardrail
BUCKET="${PROJECT_ID}-plantdesk-docs"
SA_NAME=plantdesk-runtime
SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"
REPOSITORY=plantdesk
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/app:$(date +%Y%m%d-%H%M%S)"
gcloud config set project "$PROJECT_ID"
echo "Deploy PlantDesk to $PROJECT_ID ($REGION). Billing is required; usage may incur charges."
read -r -p "Continue? [y/N] " proceed
[[ "$proceed" == [Yy] ]] || exit 1
gcloud services enable run.googleapis.com aiplatform.googleapis.com storage.googleapis.com \
  modelarmor.googleapis.com artifactregistry.googleapis.com cloudbuild.googleapis.com \
  secretmanager.googleapis.com iam.googleapis.com
gcloud iam service-accounts describe "$SA" --project "$PROJECT_ID" >/dev/null 2>&1 || \
  gcloud iam service-accounts create "$SA_NAME" --display-name="PlantDesk runtime"
for role in roles/aiplatform.user roles/modelarmor.user; do
  gcloud projects add-iam-policy-binding "$PROJECT_ID" --member="serviceAccount:$SA" --role="$role" --quiet >/dev/null
done
gcloud storage buckets describe "gs://$BUCKET" >/dev/null 2>&1 || \
  gcloud storage buckets create "gs://$BUCKET" --location="$REGION" --uniform-bucket-level-access --public-access-prevention
gcloud storage buckets add-iam-policy-binding "gs://$BUCKET" --member="serviceAccount:$SA" --role=roles/storage.objectUser >/dev/null
gcloud model-armor templates describe "$TEMPLATE" --location="$REGION" >/dev/null 2>&1 || \
  gcloud model-armor templates create "$TEMPLATE" --location="$REGION" \
    --pi-and-jailbreak-filter-settings-enforcement=enabled \
    --pi-and-jailbreak-filter-settings-confidence-level=high \
    --basic-config-filter-enforcement=enabled \
    --malicious-uri-filter-settings-enforcement=enabled
gcloud artifacts repositories describe "$REPOSITORY" --location="$REGION" >/dev/null 2>&1 || \
  gcloud artifacts repositories create "$REPOSITORY" --repository-format=docker --location="$REGION"

# Secret values are not echoed or written to disk. Existing values are reused.
secret() {
  local id="$1"; local prompt="$2"; local required="${3:-yes}"; local value
  if ! gcloud secrets describe "$id" >/dev/null 2>&1; then
    read -r -s -p "$prompt: " value
    echo
    if [[ -z "$value" ]]; then
      if [[ "$required" == yes ]]; then echo "Required credential missing: $id" >&2; exit 1; else return 0; fi
    fi
    printf '%s' "$value" | gcloud secrets create "$id" --replication-policy=automatic --data-file=- >/dev/null
    unset value
  fi
  gcloud secrets add-iam-policy-binding "$id" --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor --quiet >/dev/null
}
secret plantdesk-qdrant-url "Qdrant Cloud cluster URL"
secret plantdesk-qdrant-key "Qdrant Cloud API key"
secret plantdesk-jina-key "Jina API key"
secret plantdesk-groq-key "Groq API key for optional fallback (Enter to skip)" no
secret plantdesk-langsmith-key "LangSmith API key for optional traces/eval (Enter to skip)" no

SECRETS="QDRANT_URL=plantdesk-qdrant-url:latest,QDRANT_API_KEY=plantdesk-qdrant-key:latest,JINA_API_KEY=plantdesk-jina-key:latest"
if gcloud secrets describe plantdesk-groq-key >/dev/null 2>&1; then SECRETS+=",GROQ_API_KEY=plantdesk-groq-key:latest"; fi
if gcloud secrets describe plantdesk-langsmith-key >/dev/null 2>&1; then SECRETS+=",LANGSMITH_API_KEY=plantdesk-langsmith-key:latest"; fi
ENV="PROJECT_ID=$PROJECT_ID,LOCATION=$LOCATION,GCS_BUCKET_NAME=$BUCKET,LLM_MODEL_NAME=$MODEL,QDRANT_COLLECTION_NAME=plantdesk_maintenance,QDRANT_NOISY_COLLECTION_NAME=plantdesk_noisy,MODEL_ARMOR_LOCATION=$REGION,MODEL_ARMOR_TEMPLATE_ID=$TEMPLATE,GUARDRAIL_PROVIDER=model_armor,GUARDRAIL_FAIL_OPEN_INPUT=false,GUARDRAIL_FAIL_OPEN_OUTPUT=false,AUTO_INGEST=false,LANGSMITH_TRACING=false"

echo "Building container..."
gcloud builds submit --tag "$IMAGE" --timeout=25m .
echo "Indexing document corpus with a one-off Cloud Run job..."
gcloud run jobs deploy "${SERVICE}-ingest" --image "$IMAGE" --region "$REGION" \
  --service-account "$SA" --command python --args ingest.py --memory 2Gi --cpu 1 \
  --task-timeout 20m --max-retries 0 --set-env-vars "$ENV" --set-secrets "$SECRETS"
gcloud run jobs execute "${SERVICE}-ingest" --region "$REGION" --wait
echo "Deploying private service..."
gcloud run deploy "$SERVICE" --image "$IMAGE" --region "$REGION" \
  --service-account "$SA" --no-allow-unauthenticated --port 8080 \
  --memory 2Gi --cpu 1 --min-instances 0 --max-instances 1 --concurrency 8 \
  --timeout 180 --set-env-vars "$ENV,REQUIRE_OAUTH=false" --set-secrets "$SECRETS"
URL="$(gcloud run services describe "$SERVICE" --region "$REGION" --format='value(status.url)')"
echo "Service URL: $URL (Cloud Run IAM protected)"
echo "To use privately in Cloud Shell: gcloud run services proxy $SERVICE --region=$REGION --port=8080"
echo "Open Cloud Shell Web Preview port 8080. Or configure Google OAuth using scripts/enable_oauth.sh."
