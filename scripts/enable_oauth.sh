#!/usr/bin/env bash
# Run after deploying. Create an OAuth Web client in the Google Auth Platform console,
# using the exact redirect URI printed here. Never paste credentials in chat.
set -euo pipefail
PROJECT_ID="${1:-hr-projectt-518716}"
REGION="${REGION:-us-central1}"
SERVICE=plantdesk
SA="plantdesk-runtime@${PROJECT_ID}.iam.gserviceaccount.com"
gcloud config set project "$PROJECT_ID"
URL="$(gcloud run services describe "$SERVICE" --region="$REGION" --format='value(status.url)')"
echo "OAuth redirect URI: ${URL}/oauth2callback"
echo "Create a Google OAuth Web application client and add the above exact authorized redirect URI."
read -rp "OAuth client ID: " CLIENT
read -rsp "OAuth client secret: " SECRET; echo
read -rp "Google email to allow (one address): " EMAIL
[[ -n "$CLIENT" && -n "$SECRET" && "$EMAIL" == *@* ]] || exit 1
# Pipe TOML to Secret Manager, never commit it.
COOKIE="$(python3 -c 'import secrets; print(secrets.token_urlsafe(48))')"
auth_data() {
  printf '[auth]\nredirect_uri = "%s/oauth2callback"\ncookie_secret = "%s"\nclient_id = "%s"\nclient_secret = "%s"\nserver_metadata_url = "https://accounts.google.com/.well-known/openid-configuration"\n' "$URL" "$COOKIE" "$CLIENT" "$SECRET"
}
if gcloud secrets describe plantdesk-oauth >/dev/null 2>&1; then
  auth_data | gcloud secrets versions add plantdesk-oauth --data-file=- >/dev/null
else
  auth_data | gcloud secrets create plantdesk-oauth --data-file=- --replication-policy=automatic >/dev/null
fi
unset SECRET COOKIE
gcloud secrets add-iam-policy-binding plantdesk-oauth --member="serviceAccount:$SA" --role=roles/secretmanager.secretAccessor --quiet >/dev/null
# First apply the fail-closed OAuth requirement while still IAM-private.
gcloud run services update "$SERVICE" --region "$REGION" --update-env-vars="REQUIRE_OAUTH=true,ALLOWED_USER_EMAILS=$EMAIL" --update-secrets="/app/.streamlit/secrets.toml=plantdesk-oauth:latest"
read -rp "Allow network-public access (Google login and email allowlist still required)? [y/N] " ANSWER
[[ "$ANSWER" == [Yy] ]] || exit 0
gcloud run services add-iam-policy-binding "$SERVICE" --region "$REGION" --member=allUsers --role=roles/run.invoker
echo "OAuth-protected URL: $URL"
