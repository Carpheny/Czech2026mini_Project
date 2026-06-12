#!/usr/bin/env bash
set -euo pipefail

REPO_URL="https://github.com/Carpheny/Czech2026mini_Project.git"
BRANCH="main"

echo "Target repo: ${REPO_URL}"
echo "Target branch: ${BRANCH}"

git remote remove origin 2>/dev/null || true
git remote add origin "${REPO_URL}"
git fetch origin "${BRANCH}"

git checkout -B "${BRANCH}"

# Keep source files, datasets, figures, PDFs, and result CSVs.
# Ignore local macOS, Python, and LaTeX build files.
touch .gitignore
for pattern in \
  ".DS_Store" \
  "__pycache__/" \
  "*.pyc" \
  "*.aux" \
  "*.log" \
  "*.nav" \
  "*.out" \
  "*.snm" \
  "*.toc" \
  "*.synctex.gz" \
  "desktop-tutorial/"
do
  grep -qxF "${pattern}" .gitignore || echo "${pattern}" >> .gitignore
done

git add -A
git rm --cached -f --ignore-unmatch desktop-tutorial >/dev/null 2>&1 || true

if git diff --cached --quiet origin/"${BRANCH}"; then
  echo "No changes to commit."
else
  commit_id="$(git commit-tree "$(git write-tree)" -p origin/"${BRANCH}" -m "Add final mini-project version.")"
  git update-ref "refs/heads/${BRANCH}" "${commit_id}"
  git reset --mixed HEAD >/dev/null
  echo "Created commit: ${commit_id}"
fi

if [[ -n "${GITHUB_TOKEN:-}" ]]; then
  echo "Pushing with GITHUB_TOKEN from environment..."
  git -c http.extraHeader="AUTHORIZATION: bearer ${GITHUB_TOKEN}" push -u origin "${BRANCH}"
else
  echo "Pushing with your local GitHub login..."
  git push -u origin "${BRANCH}"
fi

echo "Done."
