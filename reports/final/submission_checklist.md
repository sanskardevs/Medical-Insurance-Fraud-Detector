# Submission checklist

- [x] Original Assignment 36 requirements checked at course-compendium pages 1 and 25; original university document remains local.
- [x] Units I–V mapped to code and phase execution evidence; no marks are self-awarded.
- [x] Separate 40M synthetic benchmark figures verified from saved reports; no rerun; instructor acceptance remains unconfirmed.
- [x] Pipeline full-profile pilot smoke completed with Units I–V verified artifact reuse.
- [x] Python compilation, 134-test suite, and pip checks in both existing environments passed.
- [x] Local data, model artifacts, virtual environments, credentials, Memmap/HDF5/large Parquet outputs, and redundant ZIPs are excluded from Git.
- [x] Prospective publication files are enumerated in `publish_allowlist.txt` and audited for size, absolute machine paths, and credential patterns in `repository_audit.json`.
- [x] Final report archive contains only final reports and selected evidence; archive integrity is recorded in `repository_audit.json`.
- [ ] Initial commit not created: the managed workspace denied `.git` creation. The current request authorizes the destination below. In a normal terminal, run:

  ```bash
  cd /path/to/Medical-Insurance-Fraud-Detector
  git init -b main
  git --literal-pathspecs add --pathspec-from-file=reports/final/publish_allowlist.txt
  python3 - <<'PY'
  from pathlib import Path
  import subprocess
  expected = set(Path("reports/final/publish_allowlist.txt").read_text().splitlines())
  raw = subprocess.run(["git", "diff", "--cached", "--name-only", "-z"], check=True, capture_output=True).stdout
  staged = {p for p in raw.decode().split("\0") if p}
  if staged != expected:
      raise SystemExit(f"Staged set mismatch; missing={sorted(expected-staged)}, unexpected={sorted(staged-expected)}")
  sizes = sorted(((Path(p).stat().st_size, p) for p in staged), reverse=True)
  print(f"Verified {len(staged)} staged files, {sum(size for size, _ in sizes)} bytes; largest={sizes[0]}")
  PY
  git diff --cached --check
  git diff --cached --stat
  git status --short --branch
  git config --get user.name
  git config --get user.email
  gh auth status --hostname github.com
  git commit -m "Complete Assignment 36 medical claims fraud detection pipeline"
  ```

- [ ] The remote branch could not be checked here because `github.com` did not resolve. Configure the user-authorized remote and confirm `main` is empty before pushing:

  ```bash
  git remote add origin https://github.com/sanskardevs/Medical-Insurance-Fraud-Detector.git
  git remote get-url origin
  git ls-remote --heads origin main
  ```

  If `git ls-remote` returns a `main` commit, stop and inspect the existing history; do not force-push. If it returns no branch, push and compare local and remote SHAs:

  ```bash
  git push -u origin main
  git rev-parse HEAD
  git ls-remote --heads origin main
  ```
