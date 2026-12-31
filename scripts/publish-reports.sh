#!/usr/bin/env bash
# Publish only fast-forwards. Reuse the validated result after documentation-only changes.
set -euo pipefail
if git diff --cached --quiet; then
  echo "No changed reports."
  exit 0
fi
# A missed close may produce a separate, hashed simulation during intraday recovery.
replays=output/xtony/replay_v1
if [[ -d "$replays" ]] && ! git diff --cached --quiet -- output/xtony/intraday.json; then
  if replay=$(python replay_xtony.py); then
    if [[ "$replay" =~ ^output/xtony/replay_v1/[0-9]{4}-[0-9]{2}-[0-9]{2}(-recheck)?\.json\.gz$ ]]; then
      git add -f -- "$replay"
    fi
  else
    echo "::warning::Skipping unverified historical replay"
  fi
fi
if ! git diff --cached --quiet --no-renames --diff-filter=MDTUXB -- "$replays"; then
  echo "::error::An existing historical simulation changed."
  exit 1
fi
# Only the current views may move. Previous bytes of both ledgers and all
# dated snapshots must already be present in the checked-out parent tree.
technical=output/xtony/technical_v1
if ! git diff --cached --quiet --no-renames --diff-filter=MDTUXB -- "$technical" ||
   ! git diff --quiet -- "$technical"; then
  echo "::error::Append-only technical record changed or not staged."
  exit 1
fi
weighted=output/xtony/weighted_v1
if ! git diff --cached --quiet --no-renames --diff-filter=MDTUXB -- "$weighted" ||
   ! git diff --quiet -- "$weighted"; then
  echo "::error::A sealed minute simulation changed."
  exit 1
fi
if ! git diff --cached --quiet -- "$weighted"; then
  python weighted_book.py verify
fi
sade=output/xtony/sade_shadow_v1
if ! git diff --cached --quiet --no-renames --diff-filter=MDTUXB -- "$sade" ||
   ! git diff --quiet -- "$sade"; then
  echo "::error::A sealed SADE record changed."
  exit 1
fi
if ! git diff --cached --quiet -- "$sade"; then
  python sade_shadow.py verify
fi
horizons=output/xtony/horizon_shadow_v1
if ! git diff --cached --quiet -- "$horizons"; then
  if ! git diff --cached --quiet --no-renames --diff-filter=MDTUXB -- "$horizons" ||
     ! git diff --quiet -- "$horizons"; then
    echo "::error::Append-only shadow record changed or not staged."
    exit 1
  fi
  python horizon_shadow.py verify
fi
protected=(output/xtony/feedback_v1 output/xtony/research_v1)
if ! git diff --cached --quiet -- "${protected[@]}"; then
  while IFS= read -r -d '' file; do
    if [[ ! "$file" =~ ^output/xtony/research_v1/(index|desk|reference|drift|desk_error)\.json$ ||
          ( ! -f "$file" && "$file" != output/xtony/research_v1/desk_error.json ) || -L "$file" ]]; then
      echo "::error::Append-only record changed: $file"
      exit 1
    fi
  done < <(git diff --cached --name-only --no-renames --diff-filter=MDTUXB -z -- "${protected[@]}")
  if ! git diff --quiet -- "${protected[@]}" output/xtony/feedback.json output/xtony/decision_watch.json; then
    echo "::error::Ledger has unstaged changes."
    exit 1
  fi
  python ops_xtony.py seal
  git add -f output/xtony/research_v1/snapshots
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
