#!/usr/bin/env bash
# Build the image (which trains the model), then test the demo, the quality gate and ARM support.
# Usage: scripts/build_and_check.sh IMAGE VERSION
# Leaves the model files in ./image-artifacts, so a release ships exactly what was checked.
set -euo pipefail

image=$1
version=$2
container=reviews-check
python=.venv/bin/python

docker buildx build --load --build-arg MODEL_VERSION="$version" -t "$image" .

docker rm -f "$container" >/dev/null 2>&1 || true
# The same limits as on the server (deploy/docker-compose.yml).
docker run -d --name "$container" -p 8000:8000 --memory 640m --read-only --tmpfs /tmp "$image"
trap 'docker logs "$container" | tail -40; docker rm -f "$container" >/dev/null' EXIT

curl --retry 20 --retry-delay 2 --retry-all-errors -fsS localhost:8000/health >/dev/null
curl -fsS localhost:8000/ | grep -q '<title>'
# The point of the project: the 2022 recipe misses "not", the rebuild does not.
curl -fsS localhost:8000/compare -H 'content-type: application/json' \
  -d '{"text": "The crust is not good."}' \
  | jq -e '[.old.sentiment, .new.sentiment] == ["positive", "negative"]'
curl -fsS localhost:8000/metrics | grep '^reviews_scored_total{sentiment="negative"} 1.0'
docker stats --no-stream --format 'Memory: {{.MemUsage}}' "$container"

# The newest release holds the metrics to beat. Before the first release there are none.
released=$(mktemp)
latest=$(gh release list --limit 1 --json tagName --jq '.[0].tagName // ""')
if [ -n "$latest" ]; then
  gh release download "$latest" --pattern metrics.json --output "$released" --clobber
fi
docker exec -i "$container" $python -m restaurant_sentiment.gate --released - <"$released"

# The model and the encoder also have to give the right answers on ARM servers.
# Training is cached, so only the API is rebuilt.
docker run --rm --privileged tonistiigi/binfmt --install arm64 >/dev/null
docker buildx build --load --platform linux/arm64 --build-arg MODEL_VERSION="$version" \
  -t reviews-arm64 .
docker run --rm --platform linux/arm64 reviews-arm64 $python -m restaurant_sentiment.predict \
  "The crust is good." "The crust is not good." | tee /dev/stderr | cut -d' ' -f1 \
  | diff - <(printf 'positive\nnegative\n')

rm -rf image-artifacts
docker cp "$container:/app/artifacts" image-artifacts
