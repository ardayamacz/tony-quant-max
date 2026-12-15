#!/usr/bin/env bash
# Publish only fast-forwards. Reuse the validated result after documentation-only changes.
set -euo pipefail
if git diff --cached --quiet; then
  echo "No changed reports."
  exit 0
fi
base=$(git rev-parse HEAD)
git commit -m "${1:?supply a report commit message}"
for attempt in 1 2; do
  if git push origin HEAD:refs/heads/main; then
    exit 0
  fi
  git fetch --no-tags origin refs/heads/main
  current=$(git rev-parse FETCH_HEAD)
  if [[ "$current" == "$(git rev-parse HEAD)" ]]; then
    exit 0
  fi
  if [[ "$current" == "$base" || "$attempt" == 2 ]]; then
    echo "::error::Push failed without a recoverable documentation change."
    exit 1
  fi
  # Compare entire trees. This also works in a shallow checkout.
  if ! git diff --quiet "$base" "$current" -- . ':(exclude)README.md' ':(exclude)AUDIT_V7.md' ':(exclude)docs/**'; then
    echo "::error::Data or code changed during this run. Repeat from the new main revision."
    exit 1
  fi
  echo "::notice::Only documentation changed. Retry the original report commit once."
  git rebase --onto "$current" "$base" HEAD
done
exit 1
