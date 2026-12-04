#!/bin/bash
# Run a command in its own systemd scope with a hard RAM cap, so a runaway job
# gets OOM-killed alone instead of taking down the Claude Desktop app scope.
# usage: ./run_capped.sh [MEM=12G] cmd...
MEM=${MEM:-12G}
exec systemd-run --user --scope --quiet -p MemoryMax=$MEM -p MemorySwapMax=0 "$@"
