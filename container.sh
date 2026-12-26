#!/usr/bin/env bash
# Long-lived experiment container for new_transformer_repro.
#   ./container.sh build    build the image
#   ./container.sh start    start the container (kept running; reuses an existing one)
#   ./container.sh exec CMD run a command inside, e.g. ./container.sh exec python experiments/...
#   ./container.sh shell    interactive shell
#   ./container.sh status   show container state
set -euo pipefail
cd "$(dirname "$0")"
IMAGE=new-transformer:cpu
NAME=new_transformer
DOCKER="sudo -n docker"

case "${1:-status}" in
  build)
    $DOCKER build -t $IMAGE \
      --build-arg http_proxy="${http_proxy:-}" \
      --build-arg https_proxy="${https_proxy:-}" \
      --build-arg no_proxy="${no_proxy:-}" .
    ;;
  start)
    if $DOCKER ps -a --format '{{.Names}}' | grep -qx $NAME; then
      $DOCKER start $NAME >/dev/null
    else
      $DOCKER run -d --name $NAME --restart unless-stopped --network host \
        --shm-size=16g -v "$(pwd):/work" -w /work $IMAGE >/dev/null
    fi
    $DOCKER ps --filter name=^/$NAME$ --format '{{.Names}}  {{.Image}}  {{.Status}}'
    ;;
  exec)
    shift
    $DOCKER exec -w /work $NAME "$@"
    ;;
  shell)
    $DOCKER exec -it -w /work $NAME bash
    ;;
  status)
    $DOCKER ps -a --filter name=^/$NAME$ --format '{{.Names}}  {{.Image}}  {{.Status}}'
    ;;
  *)
    echo "usage: $0 {build|start|exec CMD...|shell|status}" >&2
    exit 2
    ;;
esac
