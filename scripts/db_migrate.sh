#!/usr/bin/env bash
# scripts/db_migrate.sh
# Run Alembic migrations inside Docker or locally.
# Usage:
#   ./scripts/db_migrate.sh              # apply all pending migrations
#   ./scripts/db_migrate.sh downgrade -1 # roll back one step
#   ./scripts/db_migrate.sh revision --autogenerate -m "add index"

set -euo pipefail

COMMAND=${1:-upgrade}
ARGS=${2:-head}

echo "==> Running Alembic: $COMMAND $ARGS"

cd "$(dirname "$0")/../backend"

# If running inside Docker, exec into the backend container
if [ -f /.dockerenv ]; then
  alembic "$COMMAND" "$ARGS"
else
  # Local — ensure we use the virtualenv if present
  if [ -d ".venv" ]; then
    source .venv/bin/activate
  fi
  alembic "$COMMAND" "$ARGS"
fi

echo "==> Migration complete"