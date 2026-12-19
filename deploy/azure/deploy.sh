#!/usr/bin/env bash
# Deploy the receipt demo (demo/server.py) to Azure Container Apps.
#
#   ACR=<registry name> deploy/azure/deploy.sh      build the image (linux/amd64) with Docker, push it to the Azure
#                                                   Container Registry and deploy it (creates everything on the first
#                                                   run, a new revision afterwards)
#   BUILD=acr ACR=... deploy/azure/deploy.sh        build in the registry instead (ACR Tasks; no Docker needed, but not
#                                                   allowed on some subscriptions, such as free trials)
#   ENV_NAME=<name> ENV_RG=<group> ACR=... deploy/azure/deploy.sh
#                                                   use an existing Container Apps environment from another resource
#                                                   group (some subscriptions allow only one per region)
#   deploy/azure/deploy.sh stage DIR                only assemble the Docker build context in DIR
#                                                   (then: docker build -f DIR/deploy/azure/Dockerfile DIR)
#
# Needs: az (logged in), Docker (unless BUILD=acr), the model weights in $MODEL (see README.md), an existing ACR.
# The app scales to zero: nothing runs, and nothing is billed for CPU, while nobody uses it; the first request after an
# idle period waits for the container to start and load the model (12 s when measured; longer if the image is pulled).
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
MODEL=${MODEL:-models/ft/full256_rapidocr_2560_5ep/epoch4}
BASE=models/SmolVLM-256M-Instruct
RG=${RG:-receipt-extraction}
LOCATION=${LOCATION:-centralindia}
ENV_NAME=${ENV_NAME:-receipt-extraction-env}
ENV_RG=${ENV_RG:-$RG}
APP=${APP:-receipt-extraction}
IMAGE=${IMAGE:-receipt-extraction}
TAG=${TAG:-$(date +%Y%m%d%H%M%S)}
BUILD=${BUILD:-docker}

stage() {  # copy only what the demo reads into $1, at the same paths as in the project
    local dir=$1
    [[ -f "$ROOT/$MODEL/model.safetensors" ]] || { echo "missing $MODEL/model.safetensors (model weights are not in git)" >&2; exit 1; }
    rm -rf "$dir" && mkdir -p "$dir"
    cd "$ROOT"
    local files=(requirements.txt deploy/azure/Dockerfile deploy/azure/requirements-server.txt deploy/azure/requirements-ocr.txt
                 src/common.py src/run_model.py src/prompt_short.txt
                 demo/server.py demo/index.html demo/rapidocr_rows.py splits/test_manual10.txt
                 "$MODEL"/config.json "$MODEL"/generation_config.json "$MODEL"/model.safetensors)
    for f in "$BASE"/*; do [[ $(basename "$f") == model.safetensors ]] || files+=("$f"); done  # processor files only
    for name in $(cat splits/test_manual10.txt); do files+=("test/receipt_images/$name.jpg" "ocr_dataset/test/$name.txt"); done
    for f in "${files[@]}"; do mkdir -p "$dir/$(dirname "$f")" && cp "$f" "$dir/$f"; done
    chmod -R a+rX "$dir"  # the container runs as a non-root user (the weights are saved owner-only)
    echo "build context: $dir ($(du -sh "$dir" | cut -f1), ${#files[@]} files)"
}

if [[ ${1:-} == stage ]]; then
    stage "${2:?usage: deploy.sh stage DIR}"
    exit 0
fi

: "${ACR:?set ACR to the name of your Azure Container Registry}"
CTX=$(mktemp -d)
trap 'rm -rf "$CTX"' EXIT
stage "$CTX"

az group create -n "$RG" -l "$LOCATION" -o none
if ! az containerapp env show -n "$ENV_NAME" -g "$ENV_RG" -o none 2>/dev/null; then
    az containerapp env create -n "$ENV_NAME" -g "$ENV_RG" -l "$LOCATION" --logs-destination none -o none
fi
ENV_ID=$(az containerapp env show -n "$ENV_NAME" -g "$ENV_RG" --query id -o tsv)

# A managed identity that may pull from the registry (no registry password stored in the app).
IDENTITY_ID=$(az identity create -n "$APP" -g "$RG" -l "$LOCATION" --query id -o tsv)
PRINCIPAL_ID=$(az identity show --ids "$IDENTITY_ID" --query principalId -o tsv)
ACR_ID=$(az acr show -n "$ACR" --query id -o tsv)
SERVER=$(az acr show -n "$ACR" --query loginServer -o tsv)
az role assignment create --assignee-object-id "$PRINCIPAL_ID" --assignee-principal-type ServicePrincipal \
    --role AcrPull --scope "$ACR_ID" -o none

if [[ $BUILD == acr ]]; then
    az acr build -r "$ACR" -t "$IMAGE:$TAG" -f "$CTX/deploy/azure/Dockerfile" "$CTX"
else
    az acr login -n "$ACR"
    docker buildx build --platform linux/amd64 -t "$SERVER/$IMAGE:$TAG" -f "$CTX/deploy/azure/Dockerfile" --push "$CTX"
fi

if az containerapp show -n "$APP" -g "$RG" -o none 2>/dev/null; then
    az containerapp update -n "$APP" -g "$RG" --image "$SERVER/$IMAGE:$TAG" -o none
else
    az containerapp create -n "$APP" -g "$RG" --environment "$ENV_ID" \
        --image "$SERVER/$IMAGE:$TAG" --registry-server "$SERVER" --registry-identity "$IDENTITY_ID" \
        --user-assigned "$IDENTITY_ID" --ingress external --target-port 8000 \
        --cpu 2 --memory 4Gi --min-replicas 0 --max-replicas 1 -o none
fi
echo "live: https://$(az containerapp show -n "$APP" -g "$RG" --query properties.configuration.ingress.fqdn -o tsv)"
