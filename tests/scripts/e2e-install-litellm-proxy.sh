#!/usr/bin/env bash
# Usage: e2e-install-litellm-proxy.sh NAMESPACE OPENAI_MODEL [OPENAI_TOKEN_FILE]
# Set LITELLM_ANTHROPIC_TOKEN_FILE to also enable ci-claude.
# Outputs the proxy URL and enabled aliases. The client key lives in llm-creds-litellm.
set -euo pipefail

namespace=${1:?namespace required}
model=${2:?OpenAI model required}
token_file=${3:-/var/run/credentials/token}
image=${LITELLM_PROXY_IMAGE:-ghcr.io/berriai/litellm@sha256:83ead050a8e93842f3468a6cad3c43a0abb267915cdc84a0db8354cfd42dfd7c}
[[ ${image} =~ ^[a-zA-Z0-9._/:@-]+$ ]] || { echo 'Invalid LiteLLM image reference' >&2; exit 1; }
[[ ${model} =~ ^[a-zA-Z0-9._:-]+$ ]] || { echo 'Invalid OpenAI model ID' >&2; exit 1; }

umask 077
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
tr -d '[:space:]' < "$token_file" > "$tmp/upstream-key"
[[ -s "$tmp/upstream-key" ]] || { echo 'Missing OpenAI CI key' >&2; exit 1; }
python3 -c 'import secrets, sys; sys.stdout.write("sk-" + secrets.token_hex(32))' > "$tmp/proxy-key"

kube() { oc -n "$namespace" "$@"; }
apply_secret() {
    kube create secret generic "$@" --dry-run=client -o yaml | kube apply --server-side -f - >&2
}
python3 - "$tmp" <<'PY'
import pathlib, secrets, sys
root = pathlib.Path(sys.argv[1])
password = secrets.token_hex(32)
(root / 'db-password').write_text(password)
(root / 'db-url').write_text(f'postgresql://litellm:{password}@litellm-db:5432/litellm')
PY
upstream_files=()
extra_models=""
client_models='["ci-openai"]'
if [[ -n "${LITELLM_ANTHROPIC_TOKEN_FILE:-}" ]]; then
    test -s "${LITELLM_ANTHROPIC_TOKEN_FILE:?Anthropic credential required}"
    tr -d '[:space:]' < "$LITELLM_ANTHROPIC_TOKEN_FILE" > "$tmp/anthropic-key"
    test -s "$tmp/anthropic-key"
    upstream_files+=(--from-file=ANTHROPIC_API_KEY="$tmp/anthropic-key")
    extra_models=$(cat <<'YAML'
      - model_name: ci-claude
        litellm_params:
          model: anthropic/claude-sonnet-5-5
          api_key: os.environ/ANTHROPIC_API_KEY
YAML
)
    client_models='["ci-openai","ci-claude"]'
fi
apply_secret litellm-proxy-credentials "${upstream_files[@]}" \
    --from-file=OPENAI_API_KEY="$tmp/upstream-key" \
    --from-file=LITELLM_ADMIN_KEY="$tmp/proxy-key" \
    --from-file=DATABASE_URL="$tmp/db-url"
apply_secret litellm-db-credentials --from-file=POSTGRESQL_PASSWORD="$tmp/db-password"

kube apply -f - >&2 <<EOF
apiVersion: v1
kind: ConfigMap
metadata:
  name: litellm-proxy
data:
  config.yaml: |
    model_list:
      - model_name: ci-openai
        litellm_params:
          model: "openai/${model}"
          api_key: os.environ/OPENAI_API_KEY
${extra_models}
    general_settings:
      master_key: os.environ/LITELLM_ADMIN_KEY # wokeignore:rule=master
      database_url: os.environ/DATABASE_URL
---
apiVersion: apps/v1
kind: Deployment
metadata:
  name: litellm-proxy
spec:
  replicas: 1
  selector:
    matchLabels:
      app: litellm-proxy
  template:
    metadata:
      labels:
        app: litellm-proxy
    spec:
      automountServiceAccountToken: false
      containers:
        - name: proxy
          image: "${image}"
          args: ["--config", "/etc/litellm/config.yaml", "--host", "0.0.0.0", "--port", "4000"]
          envFrom:
            - secretRef:
                name: litellm-proxy-credentials
          ports:
            - containerPort: 4000
          readinessProbe:
            httpGet:
              path: /health/readiness
              port: 4000
          volumeMounts:
            - name: config
              mountPath: /etc/litellm
              readOnly: true
      volumes:
        - name: config
          configMap:
            name: litellm-proxy
---
apiVersion: v1
kind: Service
metadata:
  name: litellm-proxy
spec:
  selector:
    app: litellm-proxy
  ports:
    - port: 4000
      targetPort: 4000
EOF
kube apply -f - >&2 <<'EOF'
apiVersion: apps/v1
kind: Deployment
metadata:
  name: litellm-db
spec:
  strategy:
    type: Recreate
  selector:
    matchLabels:
      app: litellm-db
  template:
    metadata:
      labels:
        app: litellm-db
    spec:
      automountServiceAccountToken: false
      containers:
        - name: postgres
          image: registry.redhat.io/rhel9/postgresql-16:latest
          envFrom:
            - secretRef:
                name: litellm-db-credentials
          env:
            - name: POSTGRESQL_USER
              value: litellm
            - name: POSTGRESQL_DATABASE
              value: litellm
          readinessProbe:
            exec:
              command: [pg_isready, -h, '127.0.0.1', -U, litellm, -d, litellm]
---
apiVersion: v1
kind: Service
metadata:
  name: litellm-db
spec:
  selector:
    app: litellm-db
  ports:
    - port: 5432
---
apiVersion: route.openshift.io/v1
kind: Route
metadata:
  name: litellm-proxy
spec:
  to:
    kind: Service
    name: litellm-proxy
  tls:
    termination: edge
    insecureEdgeTerminationPolicy: None
EOF
kube rollout restart deployment/litellm-db >&2
kube rollout status deployment/litellm-db --timeout=180s >&2
# Ensure a repeat invocation picks up the regenerated key and any config change.
kube rollout restart deployment/litellm-proxy >&2
kube rollout status deployment/litellm-proxy --timeout=180s >&2
host=$(kube get route litellm-proxy -o jsonpath='{.spec.host}')
[[ -n "$host" ]] || { echo 'LiteLLM Route has no host' >&2; exit 1; }
# Use a per-run certificate rather than relying on the cluster ingress CA.
openssl req -x509 -newkey rsa:2048 -nodes -days 2 -subj '/CN=LiteLLM E2E' \
    -addext "subjectAltName=DNS:${host}" -keyout "$tmp/route.key" -out "$tmp/route.crt" >&2
python3 - "$tmp" <<'PY' | kube patch route litellm-proxy --type=merge --patch-file=/dev/stdin >&2
import json, pathlib, sys
root = pathlib.Path(sys.argv[1])
print(json.dumps({'spec': {'tls': {
    'certificate': (root / 'route.crt').read_text(),
    'key': (root / 'route.key').read_text(),
}}}))
PY
kube exec -i deployment/litellm-proxy -- python - "$host" "$client_models" "$(<"$tmp/route.crt")" > "$tmp/client-key" <<'PY'
import json, os, ssl, sys, time, urllib.error, urllib.request

context = ssl.create_default_context(cadata=sys.argv[3])

def request(url, key, payload, anthropic=False):
    headers = {'Content-Type': 'application/json'}
    if anthropic:
        headers.update({'x-api-key': key, 'anthropic-version': '2023-06-01'})
    else:
        headers['Authorization'] = 'Bearer ' + key
    req = urllib.request.Request(url, json.dumps(payload).encode(), headers)
    with urllib.request.urlopen(req, timeout=60, context=context) as response:
        return json.load(response)

admin_url = 'http://127.0.0.1:4000/key/generate'
client_key = request(admin_url, os.environ['LITELLM_ADMIN_KEY'], {'models': json.loads(sys.argv[2])})['key']
try:
    request(admin_url, client_key, {'models': json.loads(sys.argv[2])})
except urllib.error.HTTPError as exc:
    if exc.code not in (401, 403):
        raise
else:
    raise RuntimeError('LiteLLM client key unexpectedly has key-management access')
for model in json.loads(sys.argv[2]):
    anthropic = model == 'ci-claude'
    path = '/v1/messages' if anthropic else '/v1/chat/completions'
    payload = {'model': model, 'messages': [{'role': 'user', 'content': 'Reply with OK.'}]}
    if anthropic:
        payload['max_tokens'] = 64
    for attempt in range(15):
        try:
            result = request(f'https://{sys.argv[1]}{path}', client_key, payload, anthropic)
            break
        except urllib.error.URLError as exc:
            # Allow time for the router to pick up the new certificate.
            if attempt == 14 or not isinstance(exc.reason, ssl.SSLCertVerificationError):
                raise
            time.sleep(2)
    if not result.get('content' if anthropic else 'choices'):
        raise RuntimeError(f"LiteLLM HTTPS probe returned no completion for {model}")
sys.stdout.write(client_key)
PY
[[ -s "$tmp/client-key" ]] || exit 1
apply_secret llm-creds-litellm --from-file=LITELLM_API_KEY="$tmp/client-key" \
    --from-file=litellm-ca.crt="$tmp/route.crt"
printf 'LITELLM_BASE_URL=https://%s/v1\nLITELLM_MODEL=ci-openai\n' "$host"
if [[ -n "${LITELLM_ANTHROPIC_TOKEN_FILE:-}" ]]; then
    printf 'LITELLM_ANTHROPIC_MODEL=ci-claude\n'
fi
